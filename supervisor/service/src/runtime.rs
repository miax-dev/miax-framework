//! Runtime process manager: starts the configured runtime in its own process
//! group, waits for readiness, stops it gracefully, and recovers it after
//! crashes. Implements the control server's [`RuntimeController`].
//!
//! All lifecycle work runs on one worker thread so operations are applied in
//! order; status reads and operation lookups use shared snapshots.

use crate::config::{Config, RecoveryConfig, RuntimeConfig};
use crate::logging::{Level, Logger};
use crate::readiness::HttpTarget;
use crate::state::StateStore;
use crate::time;
use miax_supervisor_protocol::{
    CommandParams, ControlCommand, ControlError, ControlErrorCode, OperationResult,
    OperationSnapshot, OperationState, ProgressPercentage, RecoveryStatus, RuntimeExit,
    RuntimeSnapshot, RuntimeState, StatusReport, SupervisorLifecycle, SupervisorSnapshot,
};
use miax_supervisor_server::RuntimeController;
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};
use uuid::Uuid;

const TICK: Duration = Duration::from_millis(200);
const STOP_POLL: Duration = Duration::from_millis(100);
const READINESS_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_OUTPUT_LINE: u64 = 16 * 1024;

pub const SUPERVISOR_VERSION: &str = match option_env!("ROSCOE_SUPERVISOR_VERSION") {
    Some(version) => version,
    None => env!("CARGO_PKG_VERSION"),
};

/// Local package builds keep the product version and add an immutable build identity.
pub fn installed_supervisor_version() -> &'static str {
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION.get_or_init(|| {
        std::env::current_exe()
            .ok()
            .and_then(|path| path.canonicalize().ok())
            .and_then(|path| {
                path.ancestors()
                    .skip(1)
                    .find_map(|directory| {
                        semver::Version::parse(directory.file_name()?.to_str()?).ok()
                    })
                    .map(|version| version.to_string())
            })
            .filter(|name| {
                semver::Version::parse(name).is_ok_and(|version| {
                    version.build.as_str().starts_with("local.")
                        && version
                            .cmp_precedence(
                                &semver::Version::parse(SUPERVISOR_VERSION).expect("crate version"),
                            )
                            .is_eq()
                })
            })
            .unwrap_or_else(|| SUPERVISOR_VERSION.to_owned())
    })
}

pub(crate) fn same_supervisor_build(left: &semver::Version, right: &semver::Version) -> bool {
    if left.build.as_str().starts_with("local.") || right.build.as_str().starts_with("local.") {
        left == right
    } else {
        left.cmp_precedence(right).is_eq()
    }
}

enum Message {
    Command {
        operation_id: Uuid,
        command: ControlCommand,
    },
    /// Stop the runtime and hold it stopped (no recovery, no start commands)
    /// while its package is replaced.
    Suspend {
        reply: mpsc::Sender<Result<(), ControlError>>,
    },
    /// End a suspension and start the runtime again if it should run. With
    /// `trial`, a failed start does not count toward recovery and the runtime
    /// stays suspended so the caller can restore the previous version.
    Resume {
        trial: bool,
        reply: mpsc::Sender<Result<(), ControlError>>,
    },
    HealthResult {
        generation: u64,
        result: Result<(), String>,
    },
    Shutdown,
}

struct Shared {
    status: Mutex<StatusReport>,
    operations: Mutex<HashMap<Uuid, OperationSnapshot>>,
    shutting_down: AtomicBool,
    state: StateStore,
}

pub struct RuntimeManager {
    shared: Arc<Shared>,
    sender: Mutex<mpsc::Sender<Message>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

/// Runtime behavior used by service shutdown, control commands and package activation.
pub trait ManagedRuntime: RuntimeController {
    fn shutdown(&self);
    fn suspend(&self) -> Result<(), ControlError>;
    fn resume(&self, trial: bool) -> Result<(), ControlError>;
}

impl ManagedRuntime for RuntimeManager {
    fn shutdown(&self) {
        RuntimeManager::shutdown(self);
    }

    fn suspend(&self) -> Result<(), ControlError> {
        RuntimeManager::suspend(self)
    }

    fn resume(&self, trial: bool) -> Result<(), ControlError> {
        RuntimeManager::resume(self, trial)
    }
}

impl RuntimeManager {
    /// Start the worker, which applies the persisted disabled flag and
    /// autostart policy immediately.
    pub fn start(
        config: &Config,
        state: StateStore,
        supervisor_log: Logger,
        runtime_log: Logger,
    ) -> Self {
        let shared = Arc::new(Shared {
            status: Mutex::new(StatusReport {
                runtime: RuntimeSnapshot {
                    state: RuntimeState::Stopped,
                    pid: None,
                    since: None,
                    exit: None,
                },
                supervisor: SupervisorSnapshot {
                    lifecycle: SupervisorLifecycle::Stopped,
                    version: installed_supervisor_version().to_owned(),
                    recovery: None,
                    message: None,
                    launched_by_launcher: false,
                },
                packages: None,
            }),
            operations: Mutex::new(HashMap::new()),
            shutting_down: AtomicBool::new(false),
            state,
        });
        let (sender, receiver) = mpsc::channel();
        let readiness = config
            .runtime
            .readiness
            .as_ref()
            .and_then(|readiness| HttpTarget::parse(&readiness.url).ok());
        let worker = Worker {
            shared: Arc::clone(&shared),
            runtime: RuntimeSettings::from_config(&config.runtime),
            readiness,
            recovery: RecoverySettings::from(&config.recovery),
            sender: sender.clone(),
            receiver,
            pending: VecDeque::new(),
            log: supervisor_log,
            runtime_log,
            child: None,
            disabled: false,
            suspended: false,
            failures: 0,
            next_attempt: None,
            lifecycle: SupervisorLifecycle::Stopped,
            message: None,
            runtime_state: RuntimeState::Stopped,
            pid: None,
            since: None,
            last_exit: None,
            next_health_check: None,
            health_check_in_flight: None,
            health_failures: 0,
            health_generation: 0,
        };
        let handle = thread::Builder::new()
            .name("runtime-manager".to_owned())
            .spawn(move || worker.run())
            .expect("runtime manager thread starts");

        Self {
            shared,
            sender: Mutex::new(sender),
            worker: Mutex::new(Some(handle)),
        }
    }

    /// Stop the runtime gracefully and end the worker. New operations are
    /// rejected from this point.
    pub fn shutdown(&self) {
        self.shared.shutting_down.store(true, Ordering::SeqCst);
        if let Ok(sender) = self.sender.lock() {
            let _ = sender.send(Message::Shutdown);
        }
        let handle = self.worker.lock().ok().and_then(|mut worker| worker.take());
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }

    pub fn status_report(&self) -> Option<StatusReport> {
        self.shared.status.lock().ok().map(|status| status.clone())
    }

    /// Stop the runtime and keep it stopped until [`Self::resume`]. Blocks
    /// until the runtime has stopped.
    pub fn suspend(&self) -> Result<(), ControlError> {
        self.call(|reply| Message::Suspend { reply })
    }

    /// Resume after [`Self::suspend`], starting the runtime and waiting for
    /// readiness when its lifecycle says it should run. With `trial`, a failed
    /// start leaves the runtime suspended and does not count as a failure.
    pub fn resume(&self, trial: bool) -> Result<(), ControlError> {
        self.call(|reply| Message::Resume { trial, reply })
    }

    fn call(
        &self,
        message: impl FnOnce(mpsc::Sender<Result<(), ControlError>>) -> Message,
    ) -> Result<(), ControlError> {
        let unavailable = || {
            error(
                ControlErrorCode::RuntimeUnavailable,
                "the runtime manager has stopped",
            )
        };
        let (reply, response) = mpsc::channel();
        self.sender
            .lock()
            .map_err(|_| unavailable())?
            .send(message(reply))
            .map_err(|_| unavailable())?;
        response.recv().map_err(|_| unavailable())?
    }
}

impl RuntimeController for RuntimeManager {
    fn status(&self) -> Result<StatusReport, ControlError> {
        self.status_report()
            .ok_or_else(|| error(ControlErrorCode::InternalError, "status is unavailable"))
    }

    fn start_operation(
        &self,
        command: ControlCommand,
        _params: CommandParams,
    ) -> Result<Uuid, ControlError> {
        if !command.is_operation() || command.is_package_command() {
            return Err(error(
                ControlErrorCode::UnsupportedCommand,
                &format!("{} is not a runtime operation", command.name()),
            ));
        }
        if self.shared.shutting_down.load(Ordering::SeqCst) {
            return Err(error(
                ControlErrorCode::RuntimeUnavailable,
                "the supervisor is shutting down",
            ));
        }
        match command {
            ControlCommand::Start | ControlCommand::Restart | ControlCommand::Repair
                if self.shared.state.is_disabled() =>
            {
                return Err(disabled_error());
            }
            _ => {}
        }

        let operation_id = Uuid::new_v4();
        {
            let mut operations =
                self.shared.operations.lock().map_err(|_| {
                    error(ControlErrorCode::InternalError, "operations unavailable")
                })?;
            operations.insert(
                operation_id,
                OperationSnapshot {
                    operation_id,
                    state: OperationState::Accepted,
                    sequence: 0,
                    percentage: None,
                    message: None,
                    result: None,
                },
            );
        }
        let sent = self
            .sender
            .lock()
            .map_err(|_| {
                error(
                    ControlErrorCode::InternalError,
                    "runtime manager unavailable",
                )
            })?
            .send(Message::Command {
                operation_id,
                command,
            });
        if sent.is_err() {
            if let Ok(mut operations) = self.shared.operations.lock() {
                operations.remove(&operation_id);
            }
            return Err(error(
                ControlErrorCode::RuntimeUnavailable,
                "the runtime manager has stopped",
            ));
        }
        Ok(operation_id)
    }

    fn get_operation(&self, operation_id: Uuid) -> Result<OperationSnapshot, ControlError> {
        self.shared
            .operations
            .lock()
            .map_err(|_| error(ControlErrorCode::InternalError, "operations unavailable"))?
            .get(&operation_id)
            .cloned()
            .ok_or_else(|| error(ControlErrorCode::OperationNotFound, "unknown operation ID"))
    }
}

fn error(code: ControlErrorCode, message: &str) -> ControlError {
    ControlError {
        code,
        message: message.to_owned(),
    }
}

fn disabled_error() -> ControlError {
    error(
        ControlErrorCode::RuntimeDisabled,
        "the runtime is disabled; enable it first",
    )
}

struct RuntimeSettings {
    command: Vec<String>,
    working_directory: Option<std::path::PathBuf>,
    environment: Vec<(String, String)>,
    autostart: bool,
    stop_timeout: Duration,
    readiness_timeout: Duration,
    readiness_interval: Duration,
    health_interval: Duration,
    health_timeout: Duration,
    health_failure_threshold: u32,
}

impl RuntimeSettings {
    fn from_config(config: &RuntimeConfig) -> Self {
        let (readiness_timeout, readiness_interval) = config
            .readiness
            .as_ref()
            .map(|readiness| {
                (
                    Duration::from_secs(readiness.timeout_secs),
                    Duration::from_millis(readiness.interval_ms),
                )
            })
            .unwrap_or((Duration::ZERO, Duration::from_millis(250)));
        Self {
            command: config.command.clone(),
            working_directory: config.working_directory.clone(),
            environment: config
                .environment
                .iter()
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            autostart: config.autostart,
            stop_timeout: Duration::from_secs(config.stop_timeout_secs),
            readiness_timeout,
            readiness_interval,
            health_interval: Duration::from_secs(config.health.interval_secs),
            health_timeout: Duration::from_secs(config.health.timeout_secs),
            health_failure_threshold: config.health.failure_threshold,
        }
    }
}

struct RecoverySettings {
    policy: RecoveryConfig,
    stable_after: Duration,
}

impl From<&RecoveryConfig> for RecoverySettings {
    fn from(config: &RecoveryConfig) -> Self {
        Self {
            policy: RecoveryConfig {
                initial_delay_ms: config.initial_delay_ms,
                max_delay_secs: config.max_delay_secs,
                max_attempts: config.max_attempts,
                stable_after_secs: config.stable_after_secs,
            },
            stable_after: Duration::from_secs(config.stable_after_secs),
        }
    }
}

struct RunningChild {
    child: Child,
    pid: u32,
    started: Instant,
}

enum Readiness {
    Ready,
    Exited(ExitStatus),
    TimedOut,
    Interrupted,
}

struct Worker {
    shared: Arc<Shared>,
    runtime: RuntimeSettings,
    readiness: Option<HttpTarget>,
    recovery: RecoverySettings,
    sender: mpsc::Sender<Message>,
    receiver: mpsc::Receiver<Message>,
    pending: VecDeque<Message>,
    log: Logger,
    runtime_log: Logger,
    child: Option<RunningChild>,
    disabled: bool,
    /// The runtime's package is being replaced; see [`Message::Suspend`].
    suspended: bool,
    /// Consecutive failures since the runtime last stayed up for
    /// `stable_after`; persisted so supervisor restarts within the same boot
    /// do not reset it.
    failures: u32,
    next_attempt: Option<(Instant, SystemTime)>,
    lifecycle: SupervisorLifecycle,
    message: Option<String>,
    runtime_state: RuntimeState,
    pid: Option<u32>,
    since: Option<String>,
    last_exit: Option<RuntimeExit>,
    next_health_check: Option<Instant>,
    health_check_in_flight: Option<u64>,
    health_failures: u32,
    health_generation: u64,
}

impl Worker {
    fn run(mut self) {
        self.boot();
        loop {
            let message = match self.pending.pop_front() {
                Some(message) => Some(message),
                None => match self.receiver.recv_timeout(TICK) {
                    Ok(message) => Some(message),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => Some(Message::Shutdown),
                },
            };
            match message {
                Some(Message::Shutdown) => {
                    self.shutdown();
                    return;
                }
                Some(Message::Command {
                    operation_id,
                    command,
                }) => self.handle(operation_id, command),
                Some(Message::Suspend { reply }) => {
                    self.suspend();
                    let _ = reply.send(Ok(()));
                }
                Some(Message::Resume { trial, reply }) => {
                    let _ = reply.send(self.resume(trial));
                }
                Some(Message::HealthResult { generation, result }) => {
                    self.health_result(generation, result);
                }
                None => {}
            }
            self.tick();
        }
    }

    fn boot(&mut self) {
        self.disabled = self.shared.state.is_disabled();
        self.failures = self.shared.state.load_recovery().consecutive_failures;
        self.persist_failures();

        if self.disabled {
            self.lifecycle = SupervisorLifecycle::Disabled;
            self.log.info("runtime is disabled; not starting it");
            self.publish();
        } else if self.failures > self.recovery.policy.max_attempts {
            self.lifecycle = SupervisorLifecycle::NeedsRepair;
            self.message = Some(format!(
                "the runtime failed {} consecutive times; repair is required",
                self.failures
            ));
            self.log
                .warn("runtime needs repair after repeated failures; not starting it");
            self.publish();
        } else if self.runtime.autostart {
            self.lifecycle = SupervisorLifecycle::Running;
            self.publish();
            let _ = self.start_runtime(None);
        } else {
            self.lifecycle = SupervisorLifecycle::Stopped;
            self.publish();
        }
    }

    fn tick(&mut self) {
        if let Some(running) = &mut self.child {
            match running.child.try_wait() {
                Ok(Some(status)) => {
                    let pid = running.pid;
                    self.invalidate_health_check();
                    self.child = None;
                    signal_group(pid, libc::SIGKILL);
                    self.record_exit(status, false);
                    self.runtime_state = RuntimeState::Failed;
                    self.pid = None;
                    self.record_failure(format!(
                        "the runtime exited unexpectedly ({})",
                        describe_exit(status)
                    ));
                }
                Ok(None) => {
                    if self.failures > 0 && running.started.elapsed() >= self.recovery.stable_after
                    {
                        self.failures = 0;
                        self.persist_failures();
                        self.log
                            .info("runtime has been stable; consecutive failure count reset");
                        self.publish();
                    }
                }
                Err(wait_error) => self
                    .log
                    .error(&format!("cannot check runtime process: {wait_error}")),
            }
        }

        if self.child.is_some()
            && self.health_check_in_flight.is_none()
            && self
                .next_health_check
                .is_some_and(|deadline| Instant::now() >= deadline)
        {
            self.start_health_check();
        }

        if self.lifecycle == SupervisorLifecycle::Recovering
            && !self.suspended
            && self.child.is_none()
            && self
                .next_attempt
                .is_some_and(|(deadline, _)| Instant::now() >= deadline)
        {
            self.next_attempt = None;
            self.log.info(&format!(
                "recovery attempt {} of {}",
                self.failures, self.recovery.policy.max_attempts
            ));
            let _ = self.start_runtime(None);
        }
    }

    fn handle(&mut self, operation_id: Uuid, command: ControlCommand) {
        let op = Some(operation_id);
        self.progress(op, OperationState::Running, Some(0), None);
        if self.suspended
            && matches!(
                command,
                ControlCommand::Start
                    | ControlCommand::Restart
                    | ControlCommand::Repair
                    | ControlCommand::Enable
            )
        {
            self.finish(
                operation_id,
                Err(error(
                    ControlErrorCode::PackageBusy,
                    "the runtime is being updated; try again when the update has finished",
                )),
            );
            return;
        }
        let result = match command {
            ControlCommand::Start => self.command_start(op),
            ControlCommand::Stop => {
                self.command_stop(op);
                Ok(())
            }
            ControlCommand::Restart => self.command_restart(op),
            ControlCommand::Enable => self.command_enable(op),
            ControlCommand::Disable => self.command_disable(op),
            ControlCommand::Repair => self.command_repair(op),
            other => Err(error(
                ControlErrorCode::UnsupportedCommand,
                &format!("{} is not a runtime operation", other.name()),
            )),
        };
        self.finish(operation_id, result);
    }

    fn suspend(&mut self) {
        self.log.info("suspending the runtime for a package change");
        self.next_attempt = None;
        self.stop_child();
        self.suspended = true;
        self.message = Some("the runtime is being updated".to_owned());
        self.publish();
    }

    fn resume(&mut self, trial: bool) -> Result<(), ControlError> {
        self.suspended = false;
        self.message = None;
        let should_run = !self.disabled
            && matches!(
                self.lifecycle,
                SupervisorLifecycle::Running | SupervisorLifecycle::Recovering
            );
        if !should_run || self.child.is_some() {
            self.publish();
            return Ok(());
        }
        self.log.info(if trial {
            "starting the updated runtime"
        } else {
            "starting the runtime after a package change"
        });
        self.lifecycle = SupervisorLifecycle::Running;
        let failures = self.failures;
        let result = self.start_runtime(None);
        if result.is_err() && trial {
            // The caller restores the previous version and resumes again.
            self.failures = failures;
            self.persist_failures();
            self.next_attempt = None;
            self.lifecycle = SupervisorLifecycle::Running;
            self.suspended = true;
            self.message = Some("the updated runtime did not become ready".to_owned());
            self.publish();
        }
        result
    }

    fn command_start(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        if self.disabled {
            return Err(disabled_error());
        }
        if self.child.is_some() {
            self.progress(
                op,
                OperationState::Running,
                Some(100),
                Some("The runtime is already running"),
            );
            return Ok(());
        }
        if self.lifecycle == SupervisorLifecycle::NeedsRepair {
            self.reset_failures();
        }
        self.next_attempt = None;
        self.lifecycle = SupervisorLifecycle::Running;
        self.message = None;
        self.log.info("start requested");
        self.start_runtime(op)
    }

    fn command_stop(&mut self, op: Option<Uuid>) {
        self.log.info("stop requested");
        self.next_attempt = None;
        if self.child.is_some() {
            self.progress(
                op,
                OperationState::Running,
                Some(20),
                Some("Stopping runtime"),
            );
            self.stop_child();
        }
        self.lifecycle = if self.disabled {
            SupervisorLifecycle::Disabled
        } else if self.lifecycle == SupervisorLifecycle::NeedsRepair {
            SupervisorLifecycle::NeedsRepair
        } else {
            SupervisorLifecycle::Paused
        };
        if self.lifecycle == SupervisorLifecycle::Paused {
            self.message = None;
        }
        self.publish();
    }

    fn command_restart(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        if self.disabled {
            return Err(disabled_error());
        }
        self.log.info("restart requested");
        self.next_attempt = None;
        if self.child.is_some() {
            self.progress(
                op,
                OperationState::Running,
                Some(10),
                Some("Stopping runtime"),
            );
            self.stop_child();
        }
        if self.lifecycle == SupervisorLifecycle::NeedsRepair {
            self.reset_failures();
        }
        self.lifecycle = SupervisorLifecycle::Running;
        self.message = None;
        self.start_runtime(op)
    }

    fn command_enable(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        if !self.disabled {
            self.progress(
                op,
                OperationState::Running,
                Some(100),
                Some("The runtime is already enabled"),
            );
            return Ok(());
        }
        self.shared.state.set_disabled(false).map_err(|io_error| {
            self.log
                .error(&format!("cannot clear the disabled flag: {io_error}"));
            error(
                ControlErrorCode::InternalError,
                "could not persist the enabled state",
            )
        })?;
        self.disabled = false;
        self.log.info("runtime enabled");
        if self.runtime.autostart {
            self.lifecycle = SupervisorLifecycle::Running;
            self.message = None;
            self.start_runtime(op)
        } else {
            self.lifecycle = SupervisorLifecycle::Stopped;
            self.publish();
            Ok(())
        }
    }

    fn command_disable(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        self.shared.state.set_disabled(true).map_err(|io_error| {
            self.log
                .error(&format!("cannot persist the disabled flag: {io_error}"));
            error(
                ControlErrorCode::InternalError,
                "could not persist the disabled state",
            )
        })?;
        self.disabled = true;
        self.next_attempt = None;
        self.log.info("runtime disabled");
        if self.child.is_some() {
            self.progress(
                op,
                OperationState::Running,
                Some(20),
                Some("Stopping runtime"),
            );
            self.stop_child();
        }
        self.lifecycle = SupervisorLifecycle::Disabled;
        self.message = None;
        self.publish();
        Ok(())
    }

    fn command_repair(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        if self.disabled {
            return Err(disabled_error());
        }
        self.log.info("repair requested");
        self.reset_failures();
        self.next_attempt = None;
        self.message = None;
        if self.child.is_some() {
            self.lifecycle = SupervisorLifecycle::Running;
            self.publish();
            self.progress(
                op,
                OperationState::Running,
                Some(100),
                Some("Recovery state cleared; the runtime is running"),
            );
            return Ok(());
        }
        self.lifecycle = SupervisorLifecycle::Running;
        self.start_runtime(op)
    }

    /// Spawn the runtime and wait for readiness. Failures count toward the
    /// recovery limit and schedule the next attempt.
    fn start_runtime(&mut self, op: Option<Uuid>) -> Result<(), ControlError> {
        self.progress(
            op,
            OperationState::Running,
            Some(10),
            Some("Starting runtime"),
        );

        let executable = &self.runtime.command[0];
        let mut command = Command::new(executable);
        command
            .args(&self.runtime.command[1..])
            .envs(self.runtime.environment.iter().cloned())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        if let Some(directory) = &self.runtime.working_directory {
            command.current_dir(directory);
        }

        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(spawn_error) => {
                self.log
                    .error(&format!("cannot start runtime {executable}: {spawn_error}"));
                self.runtime_state = RuntimeState::Failed;
                self.pid = None;
                self.since = Some(time::now_rfc3339());
                let reason = format!("the runtime could not be started ({})", spawn_error.kind());
                self.record_failure(reason.clone());
                return Err(error(ControlErrorCode::RuntimeUnavailable, &reason));
            }
        };
        let pid = child.id();
        if let Some(stdout) = child.stdout.take() {
            pump_output(stdout, "stdout", self.runtime_log.clone());
        }
        if let Some(stderr) = child.stderr.take() {
            pump_output(stderr, "stderr", self.runtime_log.clone());
        }
        self.child = Some(RunningChild {
            child,
            pid,
            started: Instant::now(),
        });
        self.health_generation = self.health_generation.wrapping_add(1);
        self.health_failures = 0;
        self.health_check_in_flight = None;
        self.next_health_check = None;
        self.runtime_state = RuntimeState::Starting;
        self.pid = Some(pid);
        self.since = Some(time::now_rfc3339());
        self.log.info(&format!("runtime process {pid} started"));
        self.publish();
        self.progress(
            op,
            OperationState::Running,
            Some(30),
            Some("Waiting for the runtime to become ready"),
        );

        match self.wait_ready() {
            Readiness::Ready => {
                self.runtime_state = RuntimeState::Running;
                self.since = Some(time::now_rfc3339());
                self.lifecycle = SupervisorLifecycle::Running;
                self.message = None;
                self.health_failures = 0;
                self.next_health_check = self
                    .readiness
                    .as_ref()
                    .map(|_| Instant::now() + self.runtime.health_interval);
                self.log.info(&format!("runtime process {pid} is ready"));
                self.publish();
                self.progress(
                    op,
                    OperationState::Running,
                    Some(100),
                    Some("The runtime is running"),
                );
                Ok(())
            }
            Readiness::Exited(status) => {
                self.child = None;
                signal_group(pid, libc::SIGKILL);
                self.record_exit(status, false);
                self.runtime_state = RuntimeState::Failed;
                self.pid = None;
                let reason = format!(
                    "the runtime exited before becoming ready ({})",
                    describe_exit(status)
                );
                self.record_failure(reason.clone());
                Err(error(ControlErrorCode::RuntimeUnavailable, &reason))
            }
            Readiness::TimedOut => {
                self.log.warn(&format!(
                    "runtime process {pid} did not become ready in time; stopping it"
                ));
                self.stop_child();
                self.runtime_state = RuntimeState::Failed;
                let reason = format!(
                    "the runtime did not become ready within {} seconds",
                    self.runtime.readiness_timeout.as_secs()
                );
                self.record_failure(reason.clone());
                Err(error(ControlErrorCode::RuntimeUnavailable, &reason))
            }
            Readiness::Interrupted => {
                self.log.info("start interrupted by a stop request");
                self.stop_child();
                Err(error(
                    ControlErrorCode::RuntimeUnavailable,
                    "the start was interrupted by a stop request",
                ))
            }
        }
    }

    fn wait_ready(&mut self) -> Readiness {
        let started = Instant::now();
        loop {
            if self.shared.shutting_down.load(Ordering::SeqCst) {
                return Readiness::Interrupted;
            }
            while let Ok(message) = self.receiver.try_recv() {
                self.pending.push_back(message);
            }
            if self.pending.iter().any(|message| {
                matches!(
                    message,
                    Message::Shutdown
                        | Message::Command {
                            command: ControlCommand::Stop | ControlCommand::Disable,
                            ..
                        }
                )
            }) {
                return Readiness::Interrupted;
            }

            let Some(running) = &mut self.child else {
                return Readiness::Interrupted;
            };
            match running.child.try_wait() {
                Ok(Some(status)) => return Readiness::Exited(status),
                Ok(None) => {}
                Err(wait_error) => {
                    self.log
                        .error(&format!("cannot check runtime process: {wait_error}"));
                }
            }

            let Some(target) = &self.readiness else {
                return Readiness::Ready;
            };
            if target.is_ready(READINESS_PROBE_TIMEOUT) {
                return Readiness::Ready;
            }
            if started.elapsed() >= self.runtime.readiness_timeout {
                return Readiness::TimedOut;
            }
            thread::sleep(self.runtime.readiness_interval);
        }
    }

    /// Request a stop: SIGTERM to the process group, then SIGKILL after the
    /// configured timeout.
    fn stop_child(&mut self) {
        self.invalidate_health_check();
        let Some(mut running) = self.child.take() else {
            return;
        };
        let pid = running.pid;
        self.runtime_state = RuntimeState::Stopping;
        self.since = Some(time::now_rfc3339());
        self.publish();
        self.log.info(&format!("stopping runtime process {pid}"));
        signal_group(pid, libc::SIGTERM);

        let deadline = Instant::now() + self.runtime.stop_timeout;
        let status = loop {
            match running.child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if Instant::now() >= deadline => {
                    self.log.warn(&format!(
                        "runtime process {pid} did not stop within {} seconds; killing it",
                        self.runtime.stop_timeout.as_secs()
                    ));
                    signal_group(pid, libc::SIGKILL);
                    break running.child.wait().ok();
                }
                Ok(None) => thread::sleep(STOP_POLL),
                Err(wait_error) => {
                    self.log
                        .error(&format!("cannot wait for runtime process: {wait_error}"));
                    signal_group(pid, libc::SIGKILL);
                    break running.child.wait().ok();
                }
            }
        };
        // Remove any helpers left in the runtime's process group.
        signal_group(pid, libc::SIGKILL);

        if let Some(status) = status {
            self.record_exit(status, true);
        }
        self.runtime_state = RuntimeState::Stopped;
        self.pid = None;
        self.since = Some(time::now_rfc3339());
        self.log.info(&format!("runtime process {pid} stopped"));
        self.publish();
    }

    fn invalidate_health_check(&mut self) {
        self.health_generation = self.health_generation.wrapping_add(1);
        self.health_check_in_flight = None;
        self.next_health_check = None;
        self.health_failures = 0;
    }

    fn start_health_check(&mut self) {
        let Some(target) = &self.readiness else {
            self.next_health_check = None;
            return;
        };
        if self.child.is_none() {
            self.next_health_check = None;
            return;
        }
        let generation = self.health_generation;
        let target = target.clone();
        let timeout = self.runtime.health_timeout;
        let sender = self.sender.clone();
        self.health_check_in_flight = Some(generation);
        self.next_health_check = None;
        let spawn = thread::Builder::new()
            .name("runtime-health-check".to_owned())
            .spawn(move || {
                let result = target.check(timeout);
                let _ = sender.send(Message::HealthResult { generation, result });
            });
        if let Err(error) = spawn {
            self.health_result(
                generation,
                Err(format!("could not start health check: {error}")),
            );
        }
    }

    fn health_result(&mut self, generation: u64, result: Result<(), String>) {
        if self.health_check_in_flight != Some(generation)
            || self.health_generation != generation
            || self.child.is_none()
            || self.suspended
        {
            return;
        }
        self.health_check_in_flight = None;
        match result {
            Ok(()) => {
                if self.health_failures > 0 {
                    self.log.record(
                        Level::Info,
                        "health.check.recovered",
                        "runtime readiness check recovered",
                        serde_json::json!({"consecutive_failures": self.health_failures}),
                    );
                }
                self.health_failures = 0;
                self.next_health_check = Some(Instant::now() + self.runtime.health_interval);
            }
            Err(reason) => {
                self.health_failures = self.health_failures.saturating_add(1);
                self.log.record(
                    Level::Warn,
                    "health.check.failed",
                    "runtime readiness check failed",
                    serde_json::json!({
                        "pid": self.pid,
                        "consecutive_failures": self.health_failures,
                        "failure_threshold": self.runtime.health_failure_threshold,
                        "reason": reason,
                    }),
                );
                if self.health_failures >= self.runtime.health_failure_threshold {
                    let failures = self.health_failures;
                    let failure_reason = format!(
                        "runtime readiness check failed {failures} consecutive times: {reason}"
                    );
                    self.log.record(
                        Level::Warn,
                        "runtime.health.restart",
                        "restarting runtime after consecutive readiness failures",
                        serde_json::json!({
                            "pid": self.pid,
                            "consecutive_failures": failures,
                            "reason": failure_reason,
                        }),
                    );
                    self.stop_child();
                    self.runtime_state = RuntimeState::Failed;
                    self.pid = None;
                    self.record_failure(failure_reason);
                } else {
                    self.next_health_check = Some(Instant::now() + self.runtime.health_interval);
                }
            }
        }
    }

    fn record_exit(&mut self, status: ExitStatus, requested: bool) {
        let at = time::now_rfc3339();
        if !requested {
            self.log.warn(&format!(
                "runtime process exited unexpectedly ({})",
                describe_exit(status)
            ));
        }
        self.last_exit = Some(RuntimeExit {
            code: status.code(),
            signal: status.signal(),
            requested,
            at: at.clone(),
        });
        self.since = Some(at);
    }

    fn record_failure(&mut self, reason: String) {
        self.failures = self.failures.saturating_add(1);
        self.persist_failures();
        let max_attempts = self.recovery.policy.max_attempts;
        if self.failures > max_attempts {
            self.lifecycle = SupervisorLifecycle::NeedsRepair;
            self.next_attempt = None;
            self.message = Some(format!(
                "{reason}; automatic recovery stopped after {max_attempts} attempts"
            ));
            self.log.error(&format!(
                "runtime needs repair: {} consecutive failures",
                self.failures
            ));
        } else {
            let delay = self.recovery.policy.backoff(self.failures);
            self.lifecycle = SupervisorLifecycle::Recovering;
            self.next_attempt = Some((Instant::now() + delay, SystemTime::now() + delay));
            self.message = Some(reason);
            self.log.warn(&format!(
                "runtime failure {}; next recovery attempt in {} ms",
                self.failures,
                delay.as_millis()
            ));
        }
        self.publish();
    }

    fn reset_failures(&mut self) {
        self.failures = 0;
        self.persist_failures();
    }

    fn persist_failures(&self) {
        if let Err(io_error) = self.shared.state.save_recovery(self.failures) {
            self.log
                .error(&format!("cannot persist the recovery state: {io_error}"));
        }
    }

    fn shutdown(&mut self) {
        self.log.info("supervisor shutting down; stopping runtime");
        self.next_attempt = None;
        self.stop_child();
        if !self.disabled && self.lifecycle != SupervisorLifecycle::NeedsRepair {
            self.lifecycle = SupervisorLifecycle::Stopped;
        }
        self.message = Some("the supervisor is shutting down".to_owned());
        self.publish();

        while let Ok(message) = self.receiver.try_recv() {
            self.pending.push_back(message);
        }
        let shutting_down = || {
            error(
                ControlErrorCode::RuntimeUnavailable,
                "the supervisor is shutting down",
            )
        };
        for message in std::mem::take(&mut self.pending) {
            match message {
                Message::Command { operation_id, .. } => {
                    self.finish(operation_id, Err(shutting_down()));
                }
                Message::Suspend { reply } | Message::Resume { reply, .. } => {
                    let _ = reply.send(Err(shutting_down()));
                }
                Message::HealthResult { .. } => {}
                Message::Shutdown => {}
            }
        }
    }

    fn snapshot(&self) -> StatusReport {
        let recovery = (self.failures > 0
            || matches!(
                self.lifecycle,
                SupervisorLifecycle::Recovering | SupervisorLifecycle::NeedsRepair
            ))
        .then(|| RecoveryStatus {
            attempt: self.failures,
            next_attempt_at: self
                .next_attempt
                .map(|(_, wall_clock)| time::rfc3339(wall_clock)),
        });
        StatusReport {
            runtime: RuntimeSnapshot {
                state: self.runtime_state.clone(),
                pid: self.pid,
                since: self.since.clone(),
                exit: self.last_exit.clone(),
            },
            supervisor: SupervisorSnapshot {
                lifecycle: self.lifecycle,
                version: installed_supervisor_version().to_owned(),
                recovery,
                message: self.message.clone(),
                launched_by_launcher: false,
            },
            packages: None,
        }
    }

    fn publish(&self) {
        let snapshot = self.snapshot();
        if let Err(io_error) = self.shared.state.save_status(&snapshot) {
            self.log
                .error(&format!("cannot persist the status snapshot: {io_error}"));
        }
        if let Ok(mut status) = self.shared.status.lock() {
            *status = snapshot;
        }
    }

    fn progress(
        &self,
        operation_id: Option<Uuid>,
        state: OperationState,
        percentage: Option<u8>,
        message: Option<&str>,
    ) {
        let Some(operation_id) = operation_id else {
            return;
        };
        let Ok(mut operations) = self.shared.operations.lock() else {
            return;
        };
        if let Some(operation) = operations.get_mut(&operation_id) {
            operation.sequence += 1;
            operation.state = state;
            operation.percentage =
                percentage.and_then(|value| ProgressPercentage::try_from(value).ok());
            if let Some(message) = message {
                operation.message = Some(message.to_owned());
            }
        }
    }

    fn finish(&self, operation_id: Uuid, result: Result<(), ControlError>) {
        let runtime = self.snapshot().runtime;
        let Ok(mut operations) = self.shared.operations.lock() else {
            return;
        };
        if let Some(operation) = operations.get_mut(&operation_id) {
            operation.sequence += 1;
            match result {
                Ok(()) => {
                    operation.state = OperationState::Succeeded;
                    operation.percentage = ProgressPercentage::try_from(100).ok();
                    operation.result = Some(OperationResult::Succeeded {
                        runtime: Some(runtime),
                        packages: None,
                    });
                }
                Err(control_error) => {
                    operation.state = OperationState::Failed;
                    operation.message = Some(control_error.message.clone());
                    operation.result = Some(OperationResult::Failed {
                        error: control_error,
                    });
                }
            }
        }
    }
}

pub(crate) fn signal_group(pid: u32, signal: libc::c_int) {
    if let Ok(group) = libc::pid_t::try_from(pid)
        && group > 1
    {
        unsafe {
            libc::kill(-group, signal);
        }
    }
}

fn describe_exit(status: ExitStatus) -> String {
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("exit code {code}"),
        (None, Some(signal)) => format!("signal {signal}"),
        _ => "unknown status".to_owned(),
    }
}

/// Copy runtime output lines into the runtime log with a timestamp and stream
/// name. The runtime is responsible for keeping secrets and conversation
/// content out of its own output.
pub(crate) fn pump_output(reader: impl Read + Send + 'static, stream: &'static str, log: Logger) {
    let spawned = thread::Builder::new()
        .name(format!("runtime-{stream}"))
        .spawn(move || {
            let mut reader = BufReader::new(reader);
            let mut line = Vec::new();
            loop {
                line.clear();
                match (&mut reader)
                    .take(MAX_OUTPUT_LINE)
                    .read_until(b'\n', &mut line)
                {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if !line.ends_with(b"\n") {
                            line.push(b'\n');
                        }
                        let mut record = format!("{} {stream} ", time::now_rfc3339()).into_bytes();
                        record.extend_from_slice(&line);
                        log.write_raw(&record);
                    }
                }
            }
        });
    if let Err(spawn_error) = spawned {
        eprintln!("miax-supervisor: cannot capture runtime {stream}: {spawn_error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn three_consecutive_readiness_failures_restart_and_count_as_recovery() {
        let directory =
            std::env::temp_dir().join(format!("miax-health-recovery-{}", Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let requests = Arc::new(AtomicUsize::new(0));
        let server_requests = Arc::clone(&requests);
        let stop_server = Arc::new(AtomicBool::new(false));
        let server_stop = Arc::clone(&stop_server);
        let server = thread::spawn(move || {
            while !server_stop.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut request = [0; 1024];
                        let _ = stream.read(&mut request);
                        let status = match server_requests.fetch_add(1, Ordering::SeqCst) {
                            0 | 3 => "200 OK",
                            _ => "503 Unavailable",
                        };
                        let _ = write!(
                            stream,
                            "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let config: Config = toml::from_str(&format!(
            r#"
            [control]
            socket = {socket:?}
            [runtime]
            command = ["/bin/sleep", "30"]
            [runtime.readiness]
            url = "http://{address}/health/ready"
            timeout_secs = 5
            interval_ms = 10
            [runtime.health]
            interval_secs = 1
            timeout_secs = 1
            failure_threshold = 3
            [recovery]
            initial_delay_ms = 60000
            max_delay_secs = 60
            max_attempts = 5
            stable_after_secs = 300
            [logs]
            directory = {logs:?}
            [state]
            directory = {state:?}
            "#,
            socket = directory.join("control.sock"),
            logs = directory.join("logs"),
            state = directory.join("state"),
            address = address,
        ))
        .unwrap();
        let state = StateStore::open(&config.state.directory).unwrap();
        std::fs::create_dir_all(&config.logs.directory).unwrap();
        let log = Logger::new(
            crate::logging::RotatingFile::open(
                config.logs.directory.join("supervisor.log"),
                1 << 20,
                2,
            )
            .unwrap(),
        );
        let runtime_log = Logger::new(
            crate::logging::RotatingFile::open(
                config.logs.directory.join("runtime.log"),
                1 << 20,
                2,
            )
            .unwrap(),
        );
        let manager = RuntimeManager::start(&config, state, log, runtime_log);

        let deadline = Instant::now() + Duration::from_secs(12);
        let status = loop {
            let status = manager.status_report();
            if status.as_ref().is_some_and(|status| {
                status.supervisor.lifecycle == SupervisorLifecycle::Recovering
            }) {
                break status;
            }
            if Instant::now() >= deadline {
                break status;
            }
            thread::sleep(Duration::from_millis(50));
        };
        manager.shutdown();
        stop_server.store(true, Ordering::SeqCst);
        server.join().unwrap();
        let status = status.expect("runtime status should be available");
        assert_eq!(status.supervisor.lifecycle, SupervisorLifecycle::Recovering);
        assert_eq!(status.runtime.state, RuntimeState::Failed);
        assert_eq!(
            status
                .supervisor
                .recovery
                .as_ref()
                .map(|recovery| recovery.attempt),
            Some(1)
        );
        let lines = std::fs::read_to_string(directory.join("logs/supervisor.log")).unwrap();
        let records = lines
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert!(records.iter().all(|record| {
            record["time"].as_str().is_some()
                && record["level"].as_str().is_some()
                && record["component"] == "supervisor"
                && record["logger"] == "miax.supervisor"
                && record["event"].as_str().is_some()
                && record["message"].as_str().is_some()
                && record["attributes"].is_object()
        }));
        let failures = records
            .iter()
            .filter(|record| record["event"] == "health.check.failed")
            .collect::<Vec<_>>();
        assert_eq!(failures.len(), 5);
        assert_eq!(failures[0]["attributes"]["consecutive_failures"], 1);
        assert_eq!(failures[1]["attributes"]["consecutive_failures"], 2);
        assert_eq!(failures[2]["attributes"]["consecutive_failures"], 1);
        assert_eq!(failures[4]["attributes"]["consecutive_failures"], 3);
        assert_eq!(
            records
                .iter()
                .filter(|record| record["event"] == "health.check.recovered")
                .count(),
            1
        );
        assert_eq!(
            records
                .iter()
                .filter(|record| record["event"] == "runtime.health.restart")
                .count(),
            1
        );
        assert!(
            records
                .iter()
                .find(|record| record["event"] == "runtime.health.restart")
                .is_some_and(|record| {
                    record["attributes"]["reason"]
                        .as_str()
                        .is_some_and(|reason| reason.contains("3 consecutive times"))
                })
        );
        std::fs::remove_dir_all(directory).unwrap();
    }
}
