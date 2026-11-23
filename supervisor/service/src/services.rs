//! Auxiliary services (for example a database) that the supervisor starts
//! before the runtime, restarts with backoff and stops after the runtime.
//!
//! A service that is not ready in time does not block the runtime: the
//! runtime is expected to degrade or wait while the service keeps recovering.

use crate::config::{RecoveryConfig, ServiceConfig};
use crate::logging::{Logger, RotatingFile};
use crate::runtime::{pump_output, signal_group};
use std::net::{TcpStream, ToSocketAddrs};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(100);

pub struct ServiceManager {
    services: Vec<(String, Arc<AtomicBool>, JoinHandle<()>)>,
}

impl ServiceManager {
    /// Start every service and wait, up to each readiness timeout, for it to
    /// become ready.
    pub fn start(
        configs: &[ServiceConfig],
        recovery: &RecoveryConfig,
        logs_directory: &Path,
        max_bytes: u64,
        max_files: u32,
        log: &Logger,
    ) -> Result<Self, String> {
        let mut services = Vec::new();
        for config in configs {
            let name = format!("service-{}.log", config.name);
            let output = RotatingFile::open(logs_directory.join(&name), max_bytes, max_files)
                .map(Logger::new)
                .map_err(|error| format!("cannot open {name}: {error}"))?;
            let stop = Arc::new(AtomicBool::new(false));
            let (ready, ready_receiver) = mpsc::channel();
            let supervised = Supervised {
                config: config.clone(),
                recovery: recovery.clone(),
                log: log.clone(),
                output,
                stop: Arc::clone(&stop),
                ready: Some(ready),
            };
            let thread = thread::Builder::new()
                .name(format!("service-{}", config.name))
                .spawn(move || supervised.run())
                .map_err(|error| format!("cannot supervise service {}: {error}", config.name))?;
            let wait = config
                .readiness
                .as_ref()
                .map_or(Duration::from_secs(5), |readiness| {
                    Duration::from_secs(readiness.timeout_secs)
                });
            if ready_receiver
                .recv_timeout(wait + Duration::from_secs(1))
                .is_err()
            {
                log.warn(&format!(
                    "service {} is not ready; starting the runtime anyway",
                    config.name
                ));
            }
            services.push((config.name.clone(), stop, thread));
        }
        Ok(Self { services })
    }

    /// Stop the services in reverse start order.
    pub fn shutdown(self) {
        for (_, stop, _) in &self.services {
            stop.store(true, Ordering::SeqCst);
        }
        for (name, _, thread) in self.services.into_iter().rev() {
            if thread.join().is_err() {
                eprintln!("miax-supervisor: service {name} supervisor panicked");
            }
        }
    }
}

struct Supervised {
    config: ServiceConfig,
    recovery: RecoveryConfig,
    log: Logger,
    output: Logger,
    stop: Arc<AtomicBool>,
    ready: Option<mpsc::Sender<()>>,
}

impl Supervised {
    fn stopping(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    fn run(mut self) {
        let name = self.config.name.clone();
        let mut failures = 0u32;
        while !self.stopping() {
            let started = Instant::now();
            let outcome = self.run_once();
            if self.stopping() {
                break;
            }
            if started.elapsed() >= Duration::from_secs(self.recovery.stable_after_secs) {
                failures = 0;
            }
            failures += 1;
            if failures > self.recovery.max_attempts {
                self.log.error(&format!(
                    "service {name} failed {} times in a row ({outcome}); not restarting it",
                    failures - 1
                ));
                break;
            }
            let delay = self.recovery.backoff(failures);
            self.log.warn(&format!(
                "service {name} stopped ({outcome}); restarting in {} ms",
                delay.as_millis()
            ));
            let resume = Instant::now() + delay;
            while Instant::now() < resume && !self.stopping() {
                thread::sleep(POLL);
            }
        }
    }

    /// Prepare, start and watch one service process; returns why it ended.
    fn run_once(&mut self) -> String {
        let name = self.config.name.clone();
        if let Some(prepare) = &self.config.prepare {
            match self.command(prepare).status() {
                Ok(status) if status.success() => {}
                Ok(status) => return format!("preparation failed with {status}"),
                Err(error) => return format!("preparation could not run: {error}"),
            }
        }
        let mut child = match self.command(&self.config.command).spawn() {
            Ok(child) => child,
            Err(error) => return format!("could not start: {error}"),
        };
        let pid = child.id();
        self.log
            .info(&format!("service {name} started (pid {pid})"));
        if let Some(stdout) = child.stdout.take() {
            pump_output(stdout, "stdout", self.output.clone());
        }
        if let Some(stderr) = child.stderr.take() {
            pump_output(stderr, "stderr", self.output.clone());
        }

        let deadline = self.config.readiness.as_ref().map(|readiness| {
            (
                Instant::now() + Duration::from_secs(readiness.timeout_secs),
                Duration::from_millis(readiness.interval_ms),
            )
        });
        let mut announced = deadline.is_none();
        if announced {
            self.announce_ready();
        }
        let mut next_probe = Instant::now();
        loop {
            if self.stopping() {
                self.stop_child(&mut child);
                return "stopped".to_owned();
            }
            match child.try_wait() {
                Ok(Some(status)) => {
                    signal_group(pid, libc::SIGKILL);
                    return format!("exited with {status}");
                }
                Ok(None) => {}
                Err(error) => {
                    self.stop_child(&mut child);
                    return format!("cannot be watched: {error}");
                }
            }
            if !announced
                && let (Some((until, interval)), Some(readiness)) =
                    (deadline, &self.config.readiness)
                && Instant::now() >= next_probe
            {
                if tcp_ready(&readiness.tcp) {
                    self.log.info(&format!("service {name} is ready"));
                    self.announce_ready();
                    announced = true;
                } else if Instant::now() >= until {
                    self.log
                        .warn(&format!("service {name} did not become ready in time"));
                    // Keep it running: it may still finish starting.
                    self.announce_ready();
                    announced = true;
                }
                next_probe = Instant::now() + interval;
            }
            thread::sleep(POLL);
        }
    }

    fn announce_ready(&mut self) {
        if let Some(ready) = self.ready.take() {
            let _ = ready.send(());
        }
    }

    fn command(&self, argv: &[String]) -> Command {
        let mut command = Command::new(&argv[0]);
        command
            .args(&argv[1..])
            .envs(self.config.environment.iter())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0);
        if let Some(directory) = &self.config.working_directory {
            command.current_dir(directory);
        }
        command
    }

    fn stop_child(&self, child: &mut Child) {
        let pid = child.id();
        self.log.info(&format!(
            "stopping service {} (pid {pid})",
            self.config.name
        ));
        if let Ok(pid) = libc::pid_t::try_from(pid) {
            unsafe {
                libc::kill(pid, self.config.stop_signal.number());
            }
        }
        let deadline = Instant::now() + Duration::from_secs(self.config.stop_timeout_secs);
        while Instant::now() < deadline {
            if matches!(child.try_wait(), Ok(Some(_))) {
                break;
            }
            thread::sleep(POLL);
        }
        if matches!(child.try_wait(), Ok(None)) {
            self.log.warn(&format!(
                "service {} did not stop in time; killing it",
                self.config.name
            ));
        }
        signal_group(pid, libc::SIGKILL);
        let _ = child.wait();
    }
}

fn tcp_ready(address: &str) -> bool {
    address
        .to_socket_addrs()
        .ok()
        .and_then(|mut addresses| addresses.next())
        .is_some_and(|address| TcpStream::connect_timeout(&address, Duration::from_secs(1)).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ServiceReadiness, StopSignal};
    use std::collections::BTreeMap;
    use std::net::TcpListener;

    #[test]
    fn service_is_prepared_started_restarted_and_stopped() {
        let directory =
            std::env::temp_dir().join(format!("miax-services-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let marker = directory.join("prepared");
        let script = format!(
            "import socket,time\ns=socket.socket();s.bind(('127.0.0.1',{port}));s.listen()\ntime.sleep(0.5)"
        );
        let config = ServiceConfig {
            name: "test".into(),
            command: vec!["python3".into(), "-c".into(), script],
            prepare: Some(vec!["touch".into(), marker.display().to_string()]),
            working_directory: None,
            environment: BTreeMap::new(),
            readiness: Some(ServiceReadiness {
                tcp: format!("127.0.0.1:{port}"),
                timeout_secs: 10,
                interval_ms: 50,
            }),
            stop_signal: StopSignal::Int,
            stop_timeout_secs: 5,
        };
        let recovery = RecoveryConfig {
            initial_delay_ms: 50,
            max_delay_secs: 1,
            max_attempts: 5,
            stable_after_secs: 300,
        };
        let log =
            Logger::new(RotatingFile::open(directory.join("supervisor.log"), 1 << 20, 2).unwrap());
        let manager =
            ServiceManager::start(&[config], &recovery, &directory, 1 << 20, 2, &log).unwrap();
        assert!(marker.exists());
        assert!(tcp_ready(&format!("127.0.0.1:{port}")));
        thread::sleep(Duration::from_millis(1500));
        manager.shutdown();
        let text = std::fs::read_to_string(directory.join("supervisor.log")).unwrap();
        assert!(text.contains("restarting in"));
        assert!(text.contains("stopping service test"));
        std::fs::remove_dir_all(directory).unwrap();
    }
}
