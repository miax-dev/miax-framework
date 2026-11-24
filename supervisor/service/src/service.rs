//! Reusable service assembly, with an application-supplied control composition.

use crate::auth::PeerPolicy;
use crate::config::Config;
use crate::control::Controller;
use crate::handover::{Handover, LauncherAwareController};
use crate::incident::{self, IncidentContext};
use crate::logging::{Logger, RUNTIME_LOG, RotatingFile, SUPERVISOR_LOG};
use crate::packages::PackageService;
use crate::runtime::{ManagedRuntime, RuntimeManager, SUPERVISOR_VERSION};
use crate::services::ServiceManager;
use crate::state::{SessionRecord, StateStore};
use crate::time;
use miax_supervisor_packages::PackagesConfig;
use miax_supervisor_server::{RuntimeController, UnixControlServer};
use std::fs::{DirBuilder, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const SIGNAL_POLL: Duration = Duration::from_millis(200);
#[derive(Debug, Eq, PartialEq)]
pub enum Exit {
    Stopped,
    /// A supervisor switch was requested; the launcher takes over.
    HandOver,
}

/// Specialize runtime behavior or control composition while reusing service lifecycle.
pub trait Supervisor {
    /// Customize the effective package configuration without changing its file.
    fn configure_packages(
        &self,
        _config: &Config,
        _packages: &mut PackagesConfig,
        _supervisor_log: &Logger,
    ) -> Result<(), String> {
        Ok(())
    }

    fn start_runtime(
        &self,
        config: &Config,
        state: StateStore,
        supervisor_log: Logger,
        runtime_log: Logger,
    ) -> Result<Arc<dyn ManagedRuntime>, String> {
        Ok(Arc::new(RuntimeManager::start(
            config,
            state,
            supervisor_log,
            runtime_log,
        )))
    }

    fn controller(
        &self,
        runtime: Arc<dyn ManagedRuntime>,
        packages: Option<Arc<PackageService>>,
    ) -> Arc<dyn RuntimeController> {
        Arc::new(Controller::new(runtime, packages))
    }
}

#[derive(Default)]
pub struct DefaultSupervisor;

impl Supervisor for DefaultSupervisor {}

pub fn run(config_path: &Path) -> Result<Exit, String> {
    run_with(config_path, &DefaultSupervisor)
}

pub fn run_with(config_path: &Path, supervisor: &dyn Supervisor) -> Result<Exit, String> {
    let config = Config::load(config_path).map_err(|error| error.to_string())?;

    create_directory(&config.logs.directory, 0o750)?;
    let state = StateStore::open(&config.state.directory)
        .map_err(|error| format!("cannot open state directory: {error}"))?;
    let _instance_lock = lock_instance(&state.path("supervisor.lock"))?;

    let session = SessionRecord {
        started_at: time::now_rfc3339(),
        pid: std::process::id(),
        version: SUPERVISOR_VERSION.to_owned(),
    };
    let previous = state
        .begin_session(&session)
        .map_err(|error| format!("cannot record supervisor session: {error}"))?;
    // Capture the incident before this run appends to the logs.
    let incident = previous.unclean.then(|| {
        incident::write_bundle(&IncidentContext {
            logs_directory: &config.logs.directory,
            state: &state,
            keep: config.incidents.keep,
            previous_session: previous.record.as_ref(),
            runtime_executable: &config.runtime.command[0],
        })
    });

    let open_log = |name: &str| {
        RotatingFile::open(
            config.logs.directory.join(name),
            config.logs.max_bytes,
            config.logs.max_files,
        )
        .map(Logger::new)
        .map_err(|error| format!("cannot open {name}: {error}"))
    };
    let log = open_log(SUPERVISOR_LOG)?;
    let runtime_log = open_log(RUNTIME_LOG)?;
    log.info(&format!(
        "supervisor {SUPERVISOR_VERSION} starting (pid {})",
        std::process::id()
    ));
    match incident {
        Some(Ok(path)) => log.warn(&format!(
            "previous supervisor run ended uncleanly; incident bundle written to {}",
            path.display()
        )),
        Some(Err(error)) => log.error(&format!(
            "previous supervisor run ended uncleanly; cannot write incident bundle: {error}"
        )),
        None => {}
    }

    let terminate = Arc::new(AtomicBool::new(false));
    for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
        signal_hook::flag::register(signal, Arc::clone(&terminate))
            .map_err(|error| format!("cannot install signal handler: {error}"))?;
    }

    let handover = Arc::new(Handover::from_environment(
        state.clone(),
        Arc::clone(&terminate),
    ));
    if handover.launched_by_launcher() {
        log.info("started by miax-launcher");
    }
    if let Some(notice) = handover.launcher_notice() {
        log.warn(&format!("launcher: {notice}"));
    }

    // Finish interrupted package operations before the runtime they may have
    // been replacing starts.
    let packages = match &config.packages {
        Some(packages_config) => {
            let mut packages_config = packages_config.clone();
            supervisor.configure_packages(&config, &mut packages_config, &log)?;
            let service =
                PackageService::new(&packages_config, &state, Arc::clone(&handover), log.clone())?;
            service.recover();
            Some(Arc::new(service))
        }
        None => None,
    };

    let services = match ServiceManager::start(
        &config.services,
        &config.recovery,
        &config.logs.directory,
        config.logs.max_bytes,
        config.logs.max_files,
        &log,
    ) {
        Ok(services) => services,
        Err(error) => {
            if let Some(packages) = &packages {
                packages.shutdown();
            }
            log.error(&format!("cannot start services: {error}"));
            return Err(error);
        }
    };

    let manager = match supervisor.start_runtime(&config, state.clone(), log.clone(), runtime_log) {
        Ok(runtime) => runtime,
        Err(error) => {
            if let Some(packages) = &packages {
                packages.shutdown();
            }
            services.shutdown();
            log.error(&format!("cannot start runtime management: {error}"));
            return Err(error);
        }
    };

    if let Some(packages) = &packages {
        packages.attach_runtime(Arc::clone(&manager));
    }

    let controller = supervisor.controller(Arc::clone(&manager), packages.clone());
    let result = serve(&config, controller, &handover, &log, &terminate);

    if let Some(packages) = &packages {
        packages.shutdown();
    }
    manager.shutdown();
    services.shutdown();
    if let Err(error) = state.mark_clean_shutdown() {
        log.error(&format!("cannot record clean shutdown: {error}"));
    }
    match &result {
        Ok(()) if handover.switch_requested() => {
            log.info("supervisor stopped; handing over to miax-launcher");
            return Ok(Exit::HandOver);
        }
        Ok(()) => log.info("supervisor stopped"),
        Err(message) => log.error(&format!("supervisor stopped after an error: {message}")),
    }
    result.map(|()| Exit::Stopped)
}

fn serve(
    config: &Config,
    controller: Arc<dyn RuntimeController>,
    handover: &Arc<Handover>,
    log: &Logger,
    terminate: &AtomicBool,
) -> Result<(), String> {
    if let Some(parent) = config.control.socket.parent() {
        create_directory(parent, 0o755)?;
    }
    let policy = PeerPolicy::new(
        config.control.allowed_users.clone(),
        config.control.allowed_groups.clone(),
    );
    let denial_log = log.clone();
    let controller: Arc<dyn RuntimeController> = Arc::new(LauncherAwareController::new(
        controller,
        Arc::clone(handover),
    ));
    let server = UnixControlServer::bind(
        &config.control.socket,
        config.control.socket_mode,
        controller,
        move |peer| {
            let allowed = policy.authorize(peer);
            if !allowed {
                denial_log.warn(&format!(
                    "denied control connection from uid {}",
                    peer.user_id
                ));
            }
            allowed
        },
    )
    .map_err(|error| {
        format!(
            "cannot bind control socket {}: {error}",
            config.control.socket.display()
        )
    })?;
    log.info(&format!(
        "control socket listening at {}",
        config.control.socket.display()
    ));

    let (shutdown, shutdown_receiver) = mpsc::channel();
    let server_thread = thread::Builder::new()
        .name("control-server".to_owned())
        .spawn(move || server.run(shutdown_receiver))
        .map_err(|error| format!("cannot start control server: {error}"))?;

    while !terminate.load(Ordering::SeqCst) && !server_thread.is_finished() {
        thread::sleep(SIGNAL_POLL);
    }
    if handover.switch_requested() {
        log.info("supervisor switch requested");
    } else if terminate.load(Ordering::SeqCst) {
        log.info("termination signal received");
    }
    let _ = shutdown.send(());
    match server_thread.join() {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(format!("control server failed: {error}")),
        Err(_) => Err("control server panicked".to_owned()),
    }
}

fn create_directory(path: &Path, mode: u32) -> Result<(), String> {
    DirBuilder::new()
        .recursive(true)
        .mode(mode)
        .create(path)
        .map_err(|error| format!("cannot create {}: {error}", path.display()))
}

fn lock_instance(path: &Path) -> Result<File, String> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|error| format!("cannot open instance lock: {error}"))?;
    let locked = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if locked != 0 {
        return Err("another supervisor is already running with this state directory".to_owned());
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use miax_supervisor_packages::LocalImportSourceConfig;

    struct RejectRuntime;

    impl Supervisor for RejectRuntime {
        fn start_runtime(
            &self,
            _config: &Config,
            _state: StateStore,
            _supervisor_log: Logger,
            _runtime_log: Logger,
        ) -> Result<Arc<dyn ManagedRuntime>, String> {
            Err("host runtime startup rejected".to_owned())
        }
    }

    #[test]
    fn service_uses_host_runtime_and_surfaces_startup_failure() {
        let directory = std::env::temp_dir().join(format!("miax-service-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let config = directory.join("supervisor.toml");
        std::fs::write(
            &config,
            format!(
                r#"
[control]
socket = {socket:?}
[runtime]
command = ["/must-not-start"]
[logs]
directory = {logs:?}
[state]
directory = {state:?}
"#,
                socket = directory.join("control.sock"),
                logs = directory.join("logs"),
                state = directory.join("state"),
            ),
        )
        .unwrap();
        let result = run_with(&config, &RejectRuntime);
        assert_eq!(result, Err("host runtime startup rejected".to_owned()));
        assert!(!directory.join("control.sock").exists());
        std::fs::remove_dir_all(directory).unwrap();
    }

    struct InvalidPackageSource;

    impl Supervisor for InvalidPackageSource {
        fn configure_packages(
            &self,
            _config: &Config,
            packages: &mut PackagesConfig,
            _supervisor_log: &Logger,
        ) -> Result<(), String> {
            packages.local_import_sources.insert(
                "host".to_owned(),
                LocalImportSourceConfig {
                    directory: "relative".into(),
                    package_prefix: "host-".into(),
                },
            );
            Ok(())
        }
    }

    #[test]
    fn host_package_configuration_is_validated_without_rewriting_the_file() {
        let directory = std::env::temp_dir().join(format!("miax-service-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("supervisor.toml");
        let contents = format!(
            r#"
[control]
socket = {socket:?}
[runtime]
command = ["/must-not-start"]
[logs]
directory = {logs:?}
[state]
directory = {state:?}
[packages]
local_bundle_directory = {bundle:?}
components_directory = {components:?}
"#,
            socket = directory.join("control.sock"),
            logs = directory.join("logs"),
            state = directory.join("state"),
            bundle = directory.join("bundle"),
            components = directory.join("components"),
        );
        std::fs::write(&path, &contents).unwrap();

        let error = run_with(&path, &InvalidPackageSource).unwrap_err();
        assert!(error.contains("local import source \"host\""));
        assert_eq!(std::fs::read_to_string(path).unwrap(), contents);
        assert!(!directory.join("control.sock").exists());
        std::fs::remove_dir_all(directory).unwrap();
    }
}
