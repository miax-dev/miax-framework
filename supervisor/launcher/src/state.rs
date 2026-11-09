//! Launcher state in the supervisor state directory.
//!
//! - `launcher.json` (owned by the launcher): the current and previous
//!   supervisor versions, an unconfirmed switch, failed versions and the
//!   notice shown in the supervisor's status message.
//! - `supervisor-switch.json` (written by the supervisor before it exits with
//!   the hand-over code): the version to switch to.

use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const STATE_FILE: &str = "launcher.json";
pub const SWITCH_REQUEST_FILE: &str = "supervisor-switch.json";
pub const LOCK_FILE: &str = "launcher.lock";

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Install {
    pub version: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Switching {
    pub from: Option<Install>,
    pub to: Install,
    /// `previous` before the switch, restored together with `from`.
    pub prior_previous: Option<Install>,
    pub started_at: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FailedVersion {
    pub version: String,
    pub reason: String,
    pub at: u64,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct LauncherState {
    pub current: Option<Install>,
    pub previous: Option<Install>,
    /// Present while a newly selected version has not yet reported healthy.
    pub switching: Option<Switching>,
    pub failed: Vec<FailedVersion>,
    pub notice: Option<String>,
}

impl LauncherState {
    pub fn is_failed(&self, version: &str) -> bool {
        self.failed.iter().any(|failed| failed.version == version)
    }

    pub fn mark_failed(&mut self, version: &str, reason: &str) {
        self.failed.retain(|failed| failed.version != version);
        self.failed.push(FailedVersion {
            version: version.to_owned(),
            reason: reason.to_owned(),
            at: now(),
        });
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct SwitchRequest {
    pub version: String,
    pub path: PathBuf,
    /// Optional lowercase hex SHA-256 of the executable.
    #[serde(default)]
    pub sha256: Option<String>,
    /// Allow a version that previously failed to become healthy.
    #[serde(default)]
    pub retry_failed: bool,
}

pub struct Store {
    directory: PathBuf,
}

impl Store {
    pub fn open(directory: &Path) -> io::Result<Self> {
        fs::create_dir_all(directory)?;
        Ok(Self {
            directory: directory.to_path_buf(),
        })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    /// Hold an exclusive lock for the launcher's lifetime so two launchers
    /// never manage the same installation.
    pub fn lock(&self) -> io::Result<File> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(self.path(LOCK_FILE))?;
        if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::other(
                "another launcher is already running with this state directory",
            ));
        }
        Ok(file)
    }

    pub fn load(&self) -> io::Result<LauncherState> {
        match fs::read(self.path(STATE_FILE)) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{STATE_FILE} is unreadable: {error}"),
                )
            }),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(LauncherState::default()),
            Err(error) => Err(error),
        }
    }

    pub fn save(&self, state: &LauncherState) -> io::Result<()> {
        let mut bytes = serde_json::to_vec_pretty(state).map_err(io::Error::other)?;
        bytes.push(b'\n');
        write_atomic(&self.path(STATE_FILE), &bytes)
    }

    /// Read and remove the pending switch request. The request is removed
    /// before the switch is recorded, so a crash in between keeps the
    /// running version instead of retrying the switch in a loop.
    pub fn take_switch_request(&self) -> io::Result<Option<Result<SwitchRequest, String>>> {
        let path = self.path(SWITCH_REQUEST_FILE);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error),
        };
        fs::remove_file(&path)?;
        sync_directory(&self.directory);
        Ok(Some(serde_json::from_slice(&bytes).map_err(|error| {
            format!("{SWITCH_REQUEST_FILE} is unreadable: {error}")
        })))
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".tmp");
    let temporary = PathBuf::from(temporary);
    {
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o640)
            .custom_flags(libc::O_NOFOLLOW)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    fs::rename(&temporary, path)?;
    if let Some(parent) = path.parent() {
        sync_directory(parent);
    }
    Ok(())
}

fn sync_directory(directory: &Path) {
    if let Ok(directory) = File::open(directory) {
        let _ = directory.sync_all();
    }
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}
