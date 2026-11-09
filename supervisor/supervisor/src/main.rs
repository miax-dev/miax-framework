use miax_supervisor::auth::PeerPolicy;
use miax_supervisor::config::Config;
use miax_supervisor::incident::{self, IncidentContext};
use miax_supervisor::logging::{Logger, RUNTIME_LOG, RotatingFile, SUPERVISOR_LOG};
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
            Ok(()) => ExitCode::SUCCESS,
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

fn run(config_path: &Path) -> Result<(), String> {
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

    let manager = Arc::new(RuntimeManager::start(
        &config,
        state.clone(),
        log.clone(),
        runtime_log,
    ));

    let result = serve(&config, &manager, &log, &terminate);

    manager.shutdown();
    if let Err(error) = state.mark_clean_shutdown() {
        log.error(&format!("cannot record clean shutdown: {error}"));
    }
    match &result {
        Ok(()) => log.info("supervisor stopped"),
        Err(message) => log.error(&format!("supervisor stopped after an error: {message}")),
    }
    result
}

fn serve(
    config: &Config,
    manager: &Arc<RuntimeManager>,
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
    let controller: Arc<dyn RuntimeController> = manager.clone();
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
    if terminate.load(Ordering::SeqCst) {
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
