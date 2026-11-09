//! `miax-launcher`: the minimal process the service manager starts instead of
//! the supervisor. It runs the current supervisor version, forwards
//! termination signals and, when the supervisor exits with the hand-over code
//! after requesting a switch, starts the requested version and restores the
//! previous one if the new version does not become healthy in time.
//!
//! The launcher is independent of the runtime and of the package mechanism so
//! it can always bring back a working supervisor; keep it small.

mod config;
mod health;
mod logging;
mod state;

use config::Config;
use state::{Install, LauncherState, Store, SwitchRequest, Switching};
use std::cmp::Ordering as CmpOrdering;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitCode, ExitStatus, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const USAGE: &str = "usage: miax-launcher --config <path> | --check-supervisor <version> --config <path> | --check-stopped --config <path> | --version";

/// Exit code the supervisor uses after writing a switch request.
const HANDOVER_EXIT: i32 = 75;
const EXIT_USAGE: u8 = 64;
const EXIT_SOFTWARE: u8 = 70;
const EXIT_CONFIG: u8 = 78;

/// Environment passed to every supervisor the launcher starts.
const ENV_LAUNCHER: &str = "MIAX_LAUNCHER";
const ENV_NOTICE: &str = "MIAX_LAUNCHER_NOTICE";
const ENV_FAILED_VERSIONS: &str = "MIAX_LAUNCHER_FAILED_VERSIONS";

const POLL: Duration = Duration::from_millis(100);
const HEALTH_INTERVAL: Duration = Duration::from_millis(500);
const HEALTH_PROBE_TIMEOUT: Duration = Duration::from_secs(2);
const RESTART_DELAY: Duration = Duration::from_secs(1);

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [flag] if flag == "--version" || flag == "-V" => {
            println!("miax-launcher {VERSION}");
            ExitCode::SUCCESS
        }
        [maintain, flag, config, script, source, launcher, version]
            if maintain == "--maintain-service" && flag == "--config" =>
        {
            match maintain_service(Path::new(config), script, [source, launcher, version]) {
                Ok(status) => {
                    ExitCode::from(status.code().unwrap_or(i32::from(EXIT_SOFTWARE)) as u8)
                }
                Err(error) => {
                    eprintln!("service maintenance failed: {error}");
                    ExitCode::from(EXIT_SOFTWARE)
                }
            }
        }
        [check, flag, path] if check == "--check-stopped" && flag == "--config" => {
            let result = Config::load(Path::new(path)).and_then(|config| {
                if !config.state_directory.join(state::LOCK_FILE).is_file() {
                    return Err("launcher lock is missing; cannot confirm shutdown".to_owned());
                }
                let store =
                    Store::open(&config.state_directory).map_err(|error| error.to_string())?;
                let _lock = store.lock().map_err(|error| error.to_string())?;
                if config.socket.exists() {
                    return Err("supervisor socket still exists".to_owned());
                }
                Ok(())
            });
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("service shutdown check failed: {error}");
                    ExitCode::from(EXIT_SOFTWARE)
                }
            }
        }
        [check, version, flag, path] if check == "--check-supervisor" && flag == "--config" => {
            let result = Config::load(Path::new(path)).and_then(|config| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|error| error.to_string())?;
                runtime.block_on(health::probe(&config.socket, version, HEALTH_PROBE_TIMEOUT))
            });
            match result {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("supervisor health check failed: {error}");
                    ExitCode::from(EXIT_SOFTWARE)
                }
            }
        }
        [flag, path] if flag == "--config" => match Launcher::new(Path::new(path)) {
            Ok(mut launcher) => match launcher
                .run()
                .and_then(|code| launcher.check_logging().map(|()| code))
            {
                Ok(code) => ExitCode::from(code),
                Err(message) => {
                    log(&format!("error: {message}"));
                    ExitCode::from(EXIT_SOFTWARE)
                }
            },
            Err(message) => {
                log(&format!("error: {message}"));
                ExitCode::from(EXIT_CONFIG)
            }
        },
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}

fn maintain_service(
    config: &Path,
    script: &str,
    arguments: [&String; 3],
) -> Result<ExitStatus, String> {
    if unsafe { libc::geteuid() } != 0 {
        return Err("administrator approval is required".to_owned());
    }
    let root = config.parent().ok_or("config directory is missing")?;
    let lock = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(root.join(".service-maintenance.lock"))
        .map_err(|error| error.to_string())?;
    if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        return Err("another service update is running; wait for it to finish".to_owned());
    }
    // Keep the lock in the script as well, even if its parent is interrupted.
    if unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_SETFD, 0) } != 0 {
        return Err(io::Error::last_os_error().to_string());
    }
    Command::new("/bin/bash")
        .arg(script)
        .args(arguments)
        .status()
        .map_err(|error| error.to_string())
}

enum Health {
    Healthy,
    Failed(String),
    /// The launcher was asked to stop while waiting.
    Stopped(ExitStatus),
}

struct Launcher {
    config: Config,
    config_path: PathBuf,
    store: Store,
    _lock: File,
    pending_signal: Arc<AtomicUsize>,
    terminating: Arc<AtomicBool>,
    runtime: tokio::runtime::Runtime,
}

impl Launcher {
    fn new(config_path: &Path) -> Result<Self, String> {
        let config = Config::load(config_path)?;
        let store = Store::open(&config.state_directory)
            .map_err(|error| format!("cannot open state directory: {error}"))?;
        let lock = store
            .lock()
            .map_err(|error| format!("cannot lock state directory: {error}"))?;
        if let Some(logs) = &config.logs {
            logging::configure(logs)
                .map_err(|error| format!("cannot initialize launcher logs: {error}"))?;
        }
        let pending_signal = Arc::new(AtomicUsize::new(0));
        let terminating = Arc::new(AtomicBool::new(false));
        for signal in [signal_hook::consts::SIGTERM, signal_hook::consts::SIGINT] {
            signal_hook::flag::register_usize(signal, Arc::clone(&pending_signal), signal as usize)
                .and_then(|_| signal_hook::flag::register(signal, Arc::clone(&terminating)))
                .map_err(|error| format!("cannot install signal handler: {error}"))?;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| format!("cannot start async runtime: {error}"))?;
        Ok(Self {
            config,
            config_path: config_path.to_path_buf(),
            store,
            _lock: lock,
            pending_signal,
            terminating,
            runtime,
        })
    }

    fn run(&mut self) -> Result<u8, String> {
        log(&format!("launcher {VERSION} starting"));
        let mut state = self.store.load().map_err(|error| error.to_string())?;
        self.recover(&mut state)
            .map_err(|error| error.to_string())?;

        loop {
            self.check_logging()?;
            if self.terminating.load(Ordering::SeqCst) {
                return Ok(0);
            }
            let install = self
                .resolve_current(&mut state)
                .map_err(|error| error.to_string())?;
            let mut child = self.spawn(&install, &state).map_err(|error| {
                format!(
                    "cannot start supervisor {} at {}: {error}",
                    install.version,
                    install.path.display()
                )
            })?;
            let capture = if logging::configured() {
                match logging::Capture::start(&mut child) {
                    Ok(capture) => Some(capture),
                    Err(error) => {
                        self.stop(&mut child);
                        return Err(format!("cannot capture supervisor output: {error}"));
                    }
                }
            } else {
                None
            };
            log(&format!(
                "started supervisor {} (pid {})",
                install.version,
                child.id()
            ));

            let status = if state.switching.is_some() {
                match self.await_health(&mut child, &install.version) {
                    Health::Healthy => {
                        log(&format!("supervisor {} is healthy", install.version));
                        state.switching = None;
                        self.store.save(&state).map_err(|error| error.to_string())?;
                        self.wait(&mut child)
                    }
                    Health::Failed(reason) => {
                        log(&format!(
                            "supervisor {} failed the hand-over: {reason}",
                            install.version
                        ));
                        self.stop(&mut child);
                        drop(capture);
                        self.check_logging()?;
                        self.roll_back(&mut state, &reason)
                            .map_err(|error| error.to_string())?;
                        continue;
                    }
                    Health::Stopped(status) => status,
                }
            } else {
                self.wait(&mut child)
            };
            drop(capture);
            self.check_logging()?;

            if self.terminating.load(Ordering::SeqCst) {
                log(&format!("supervisor stopped ({})", describe(status)));
                return Ok(exit_code(status));
            }
            if status.code() == Some(HANDOVER_EXIT) {
                match self.store.take_switch_request() {
                    Ok(Some(request)) => self
                        .accept_switch(&mut state, request)
                        .map_err(|error| error.to_string())?,
                    Ok(None) => {
                        log(
                            "supervisor exited for a hand-over without a switch request; restarting it",
                        );
                        thread::sleep(RESTART_DELAY);
                    }
                    Err(error) => {
                        log(&format!(
                            "cannot read the switch request: {error}; restarting the current supervisor"
                        ));
                        thread::sleep(RESTART_DELAY);
                    }
                }
                continue;
            }
            log(&format!("supervisor exited ({})", describe(status)));
            return Ok(exit_code(status));
        }
    }

    /// Resolve state left by an interrupted launcher: an unconfirmed switch
    /// is rolled back to the known-good version, then a pending switch request
    /// is applied.
    fn recover(&self, state: &mut LauncherState) -> io::Result<()> {
        if let Some(switching) = &state.switching {
            log(&format!(
                "the switch to supervisor {} was interrupted before it reported healthy",
                switching.to.version
            ));
            self.roll_back(state, "was interrupted before it reported healthy")?;
        }
        if let Some(request) = self.store.take_switch_request()? {
            self.accept_switch(state, request)?;
        }
        Ok(())
    }

    /// Return the version to start, discovering an installed version when the
    /// state has none or the recorded one is no longer usable.
    fn resolve_current(&self, state: &mut LauncherState) -> io::Result<Install> {
        if let Some(current) = &state.current
            && self.usable(current)
        {
            return Ok(current.clone());
        }
        if let Some(current) = &state.current {
            log(&format!(
                "supervisor {} at {} is not usable",
                current.version,
                current.path.display()
            ));
        }
        if state.switching.is_some() {
            self.roll_back(state, "is not usable")?;
            if let Some(current) = &state.current {
                return Ok(current.clone());
            }
        }
        if let Some(previous) = state.previous.take().filter(|install| self.usable(install)) {
            log(&format!("using previous supervisor {}", previous.version));
            state.current = Some(previous.clone());
            self.store.save(state)?;
            return Ok(previous);
        }
        let discovered = self.discover(state).ok_or_else(|| {
            io::Error::other(format!(
                "no usable supervisor found under {}",
                self.config.versions_directory.display()
            ))
        })?;
        log(&format!(
            "using installed supervisor {} at {}",
            discovered.version,
            discovered.path.display()
        ));
        state.current = Some(discovered.clone());
        self.store.save(state)?;
        Ok(discovered)
    }

    /// Highest installed version, preferring versions that have not failed.
    fn discover(&self, state: &LauncherState) -> Option<Install> {
        let entries = fs::read_dir(&self.config.versions_directory).ok()?;
        let mut installs: Vec<Install> = entries
            .filter_map(Result::ok)
            .filter_map(|entry| entry.file_name().into_string().ok())
            .filter(|name| validate_version(name).is_ok() && name != "current")
            .filter_map(|version| {
                let path = self
                    .config
                    .versions_directory
                    .join(&version)
                    .join(&self.config.executable);
                self.validate_install(&version, &path)
                    .ok()
                    .map(|path| Install { version, path })
            })
            .collect();
        installs.sort_by(|left, right| {
            state
                .is_failed(&right.version)
                .cmp(&state.is_failed(&left.version))
                .then_with(|| compare_versions(&left.version, &right.version))
        });
        installs.pop()
    }

    fn accept_switch(
        &self,
        state: &mut LauncherState,
        request: Result<SwitchRequest, String>,
    ) -> io::Result<()> {
        let validated = match request {
            Err(reason) => Err(format!("the supervisor switch was rejected: {reason}")),
            Ok(request) => match self.validate_request(&request, state) {
                Ok(path) => Ok((request, path)),
                Err(reason) => Err(format!(
                    "the switch to supervisor {} was rejected: {reason}",
                    request.version
                )),
            },
        };
        match validated {
            Err(reason) => {
                log(&reason);
                state.notice = Some(reason);
            }
            Ok((request, path)) => {
                let target = Install {
                    version: request.version,
                    path,
                };
                if state.current.as_ref() == Some(&target) {
                    log(&format!("supervisor {} is already current", target.version));
                } else {
                    log(&format!("switching to supervisor {}", target.version));
                    if request.retry_failed {
                        state
                            .failed
                            .retain(|failed| failed.version != target.version);
                    }
                    state.switching = Some(Switching {
                        from: state.current.clone(),
                        to: target.clone(),
                        prior_previous: state.previous.clone(),
                        started_at: state::now(),
                    });
                    state.previous = state.current.replace(target);
                    state.notice = None;
                }
            }
        }
        self.store.save(state)
    }

    /// Undo an unconfirmed switch: record the version as failed so it is not
    /// retried automatically and restore the version that was running before.
    fn roll_back(&self, state: &mut LauncherState, reason: &str) -> io::Result<()> {
        let Some(switching) = state.switching.take() else {
            return Ok(());
        };
        let failed = &switching.to.version;
        state.mark_failed(failed, reason);
        let restored = switching
            .from
            .clone()
            .filter(|install| self.usable(install))
            .or_else(|| {
                switching
                    .prior_previous
                    .clone()
                    .filter(|install| self.usable(install))
            });
        state.notice = Some(match &restored {
            Some(install) => format!(
                "supervisor {failed} {reason}; restored supervisor {}",
                install.version
            ),
            None => format!("supervisor {failed} {reason}; no previous supervisor was usable"),
        });
        state.previous = switching
            .prior_previous
            .filter(|install| Some(install) != restored.as_ref());
        state.current = restored;
        log(state.notice.as_deref().unwrap_or_default());
        self.store.save(state)
    }

    fn validate_request(
        &self,
        request: &SwitchRequest,
        state: &LauncherState,
    ) -> Result<PathBuf, String> {
        if state.is_failed(&request.version) && !request.retry_failed {
            return Err("this version previously failed to become healthy".to_owned());
        }
        let path = self.validate_install(&request.version, &request.path)?;
        if let Some(expected) = &request.sha256 {
            let actual = sha256_file(&path)
                .map_err(|error| format!("cannot hash {}: {error}", path.display()))?;
            if !actual.eq_ignore_ascii_case(expected.trim()) {
                return Err(format!("SHA-256 of {} does not match", path.display()));
            }
        }
        Ok(path)
    }

    /// The executable must resolve inside `<versions_directory>/<version>/`,
    /// be a regular executable file and not be writable by others.
    fn validate_install(&self, version: &str, path: &Path) -> Result<PathBuf, String> {
        validate_version(version)?;
        let versions = fs::canonicalize(&self.config.versions_directory).map_err(|error| {
            format!(
                "versions directory {}: {error}",
                self.config.versions_directory.display()
            )
        })?;
        let resolved =
            fs::canonicalize(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let version_directory = versions.join(version);
        if !resolved.starts_with(&version_directory) || resolved == version_directory {
            return Err(format!(
                "{} is not inside {}",
                resolved.display(),
                version_directory.display()
            ));
        }
        let metadata =
            fs::metadata(&resolved).map_err(|error| format!("{}: {error}", resolved.display()))?;
        let mode = metadata.permissions().mode();
        if !metadata.is_file() || mode & 0o111 == 0 {
            return Err(format!("{} is not an executable file", resolved.display()));
        }
        if mode & 0o002 != 0 {
            return Err(format!("{} is writable by others", resolved.display()));
        }
        Ok(resolved)
    }

    fn usable(&self, install: &Install) -> bool {
        self.validate_install(&install.version, &install.path)
            .is_ok_and(|path| path == install.path)
    }

    fn spawn(&self, install: &Install, state: &LauncherState) -> io::Result<Child> {
        let mut command = Command::new(&install.path);
        command
            .arg("--config")
            .arg(&self.config_path)
            .env(ENV_LAUNCHER, "1")
            .stdin(Stdio::null());
        if logging::configured() {
            command.stdout(Stdio::piped()).stderr(Stdio::piped());
        }
        match &state.notice {
            Some(notice) => command.env(ENV_NOTICE, notice),
            None => command.env_remove(ENV_NOTICE),
        };
        let failed: Vec<&str> = state
            .failed
            .iter()
            .map(|failed| failed.version.as_str())
            .collect();
        if failed.is_empty() {
            command.env_remove(ENV_FAILED_VERSIONS);
        } else {
            command.env(ENV_FAILED_VERSIONS, failed.join(","));
        }
        command.spawn()
    }

    /// Wait for the supervisor to exit, forwarding termination signals.
    fn wait(&self, child: &mut Child) -> ExitStatus {
        loop {
            if logging::error().is_some() {
                self.stop(child);
                return ExitStatus::from_raw(i32::from(EXIT_SOFTWARE) << 8);
            }
            match child.try_wait() {
                Ok(Some(status)) => return status,
                Ok(None) => {}
                Err(error) => {
                    log(&format!("cannot wait for the supervisor: {error}"));
                    return ExitStatus::from_raw(1 << 8);
                }
            }
            self.forward_signal(child);
            thread::sleep(POLL);
        }
    }

    fn await_health(&self, child: &mut Child, version: &str) -> Health {
        let deadline = Instant::now() + self.config.health_timeout;
        let mut last_error = String::from("no answer");
        loop {
            if let Some(error) = logging::error() {
                return Health::Failed(format!("cannot retain supervisor output: {error}"));
            }
            match child.try_wait() {
                Ok(Some(status)) if self.terminating.load(Ordering::SeqCst) => {
                    return Health::Stopped(status);
                }
                Ok(Some(status)) => {
                    return Health::Failed(format!(
                        "exited before it reported healthy ({})",
                        describe(status)
                    ));
                }
                Ok(None) => {}
                Err(error) => return Health::Failed(format!("cannot be observed: {error}")),
            }
            self.forward_signal(child);
            if self.terminating.load(Ordering::SeqCst) {
                return Health::Stopped(self.wait(child));
            }
            if Instant::now() >= deadline {
                return Health::Failed(format!(
                    "did not report healthy within {} s ({last_error})",
                    self.config.health_timeout.as_secs()
                ));
            }
            match self.runtime.block_on(health::probe(
                &self.config.socket,
                version,
                HEALTH_PROBE_TIMEOUT,
            )) {
                Ok(()) => return Health::Healthy,
                Err(error) => last_error = error,
            }
            thread::sleep(HEALTH_INTERVAL);
        }
    }

    fn forward_signal(&self, child: &Child) {
        let signal = self.pending_signal.swap(0, Ordering::SeqCst);
        if signal != 0 {
            log(&format!("forwarding signal {signal} to the supervisor"));
            send_signal(child, signal as libc::c_int);
        }
    }

    fn check_logging(&self) -> Result<(), String> {
        match logging::error() {
            Some(error) => Err(format!("cannot retain launcher/supervisor output: {error}")),
            None => Ok(()),
        }
    }

    /// Stop a supervisor that failed the hand-over: SIGTERM, then SIGKILL
    /// after the stop timeout.
    fn stop(&self, child: &mut Child) {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return;
        }
        send_signal(child, libc::SIGTERM);
        let deadline = Instant::now() + self.config.stop_timeout;
        while Instant::now() < deadline {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            thread::sleep(POLL);
        }
        log("supervisor did not stop in time; killing it");
        let _ = child.kill();
        let _ = child.wait();
    }
}

fn send_signal(child: &Child, signal: libc::c_int) {
    if let Ok(pid) = libc::pid_t::try_from(child.id()) {
        unsafe {
            libc::kill(pid, signal);
        }
    }
}

/// Version directory names: no separators, no leading dot, limited alphabet.
fn validate_version(version: &str) -> Result<(), String> {
    let valid = !version.is_empty()
        && version.len() <= 64
        && !version.starts_with('.')
        && version
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || "._+-".contains(character));
    if valid {
        Ok(())
    } else {
        Err(format!("invalid supervisor version {version:?}"))
    }
}

/// Compare dotted versions numerically where both parts are numbers.
fn compare_versions(left: &str, right: &str) -> CmpOrdering {
    let parts = |version: &str| -> Vec<String> {
        version.split(['.', '-', '+']).map(str::to_owned).collect()
    };
    let (left, right) = (parts(left), parts(right));
    for (left, right) in left.iter().zip(right.iter()) {
        let ordering = match (left.parse::<u64>(), right.parse::<u64>()) {
            (Ok(left), Ok(right)) => left.cmp(&right),
            _ => left.cmp(right),
        };
        if ordering != CmpOrdering::Equal {
            return ordering;
        }
    }
    left.len().cmp(&right.len())
}

fn sha256_file(path: &Path) -> io::Result<String> {
    use sha2::{Digest, Sha256};
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn exit_code(status: ExitStatus) -> u8 {
    match (status.code(), status.signal()) {
        (Some(code), _) => u8::try_from(code).unwrap_or(1),
        (None, Some(signal)) => u8::try_from(128 + signal).unwrap_or(1),
        _ => 1,
    }
}

fn describe(status: ExitStatus) -> String {
    match (status.code(), status.signal()) {
        (Some(code), _) => format!("exit code {code}"),
        (None, Some(signal)) => format!("signal {signal}"),
        _ => "unknown status".to_owned(),
    }
}

fn log(message: &str) {
    logging::record(message);
}

/// RFC 3339 UTC timestamp for log lines, without a date/time dependency.
fn utc_timestamp() -> String {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0);
    let (days, time) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 {
        month_index + 3
    } else {
        month_index - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        time / 3_600,
        time % 3_600 / 60,
        time % 60
    )
}
