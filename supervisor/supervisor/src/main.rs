use miax_supervisor::auth::PeerPolicy;
use miax_supervisor::config::Config;
use miax_supervisor::control::Controller;
use miax_supervisor::handover::{HANDOVER_EXIT_CODE, Handover, LauncherAwareController};
use miax_supervisor::incident::{self, IncidentContext};
use miax_supervisor::logging::{Logger, RUNTIME_LOG, RotatingFile, SUPERVISOR_LOG};
use miax_supervisor::packages::PackageService;
use miax_supervisor::runtime::{RuntimeManager, SUPERVISOR_VERSION};
use miax_supervisor::state::{SessionRecord, StateStore};
use miax_supervisor::time;
use miax_supervisor_protocol::PROTOCOL_VERSION;
use miax_supervisor_server::{RuntimeController, UnixControlServer};
use std::fs::{DirBuilder, File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const SIGNAL_POLL: Duration = Duration::from_millis(200);
const USAGE: &str = "usage: miax-supervisor --config <path> | --version";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [flag] if flag == "--version" || flag == "-V" => {
            println!(
                "miax-supervisor {SUPERVISOR_VERSION} (control protocol {}.{})",
                PROTOCOL_VERSION.major, PROTOCOL_VERSION.minor
            );
            ExitCode::SUCCESS
        }
        [flag, path] if flag == "--config" => match run(Path::new(path)) {
            Ok(Exit::Stopped) => ExitCode::SUCCESS,
            Ok(Exit::HandOver) => ExitCode::from(HANDOVER_EXIT_CODE),
            Err(message) => {
                eprintln!("miax-supervisor: {message}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}

enum Exit {
    Stopped,
    /// A supervisor switch was requested; the launcher takes over.
    HandOver,
}

fn run(config_path: &Path) -> Result<Exit, String> {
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
            let service =
                PackageService::new(packages_config, &state, Arc::clone(&handover), log.clone())?;
            service.recover();
            Some(Arc::new(service))
        }
        None => None,
    };

    let manager = Arc::new(RuntimeManager::start(
        &config,
        state.clone(),
        log.clone(),
        runtime_log,
    ));

    if let Some(packages) = &packages {
        packages.attach_runtime(Arc::clone(&manager));
    }

    let controller = Arc::new(Controller::new(Arc::clone(&manager), packages.clone()));
    let result = serve(&config, controller, &handover, &log, &terminate);

    if let Some(packages) = &packages {
        packages.shutdown();
    }
    manager.shutdown();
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
    controller: Arc<Controller>,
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
