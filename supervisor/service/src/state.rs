//! Supervisor state persisted in the state directory: the disabled flag,
//! the consecutive-failure count, the clean-shutdown marker and the last
//! status snapshot used by incident bundles.

use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};

pub const DISABLED_FILE: &str = "disabled";
pub const RECOVERY_FILE: &str = "recovery.json";
pub const SESSION_FILE: &str = "session.json";
pub const CLEAN_SHUTDOWN_FILE: &str = "clean-shutdown";
pub const STATUS_FILE: &str = "status.json";

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct RecoveryRecord {
    /// Boot time of the machine when the count was recorded; a different
    /// boot resets the count.
    pub boot_time: Option<i64>,
    pub consecutive_failures: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SessionRecord {
    pub started_at: String,
    pub pid: u32,
    pub version: String,
}

pub struct PreviousSession {
    /// The previous supervisor run did not record a clean shutdown.
    pub unclean: bool,
    pub record: Option<SessionRecord>,
}

#[derive(Clone)]
pub struct StateStore {
    directory: PathBuf,
}

impl StateStore {
    pub fn open(directory: &Path) -> io::Result<Self> {
        fs::create_dir_all(directory)?;
        Ok(Self {
            directory: directory.to_path_buf(),
        })
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.directory.join(name)
    }

    pub fn is_disabled(&self) -> bool {
        self.path(DISABLED_FILE).exists()
    }

    pub fn set_disabled(&self, disabled: bool) -> io::Result<()> {
        if disabled {
            write_atomic(&self.path(DISABLED_FILE), b"disabled\n")
        } else {
            match fs::remove_file(self.path(DISABLED_FILE)) {
                Err(error) if error.kind() != io::ErrorKind::NotFound => Err(error),
                _ => Ok(()),
            }
        }
    }

    /// Load the failure count, resetting it after a fresh machine boot.
    pub fn load_recovery(&self) -> RecoveryRecord {
        let current_boot = boot_time();
        let record: RecoveryRecord = fs::read(self.path(RECOVERY_FILE))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .unwrap_or_default();
        if current_boot.is_none() || record.boot_time != current_boot {
            return RecoveryRecord {
                boot_time: current_boot,
                consecutive_failures: 0,
            };
        }
        record
    }

    pub fn save_recovery(&self, consecutive_failures: u32) -> io::Result<()> {
        let record = RecoveryRecord {
            boot_time: boot_time(),
            consecutive_failures,
        };
        write_json(&self.path(RECOVERY_FILE), &record)
    }

    /// Record the start of this supervisor run and report whether the
    /// previous run ended without a clean shutdown.
    pub fn begin_session(&self, record: &SessionRecord) -> io::Result<PreviousSession> {
        let previous: Option<SessionRecord> = fs::read(self.path(SESSION_FILE))
            .ok()
            .and_then(|bytes| serde_json::from_slice(&bytes).ok());
        let had_session = self.path(SESSION_FILE).exists();
        let clean = self.path(CLEAN_SHUTDOWN_FILE).exists();
        match fs::remove_file(self.path(CLEAN_SHUTDOWN_FILE)) {
            Err(error) if error.kind() != io::ErrorKind::NotFound => return Err(error),
            _ => {}
        }
        write_json(&self.path(SESSION_FILE), record)?;
        Ok(PreviousSession {
            unclean: had_session && !clean,
            record: previous,
        })
    }

    pub fn mark_clean_shutdown(&self) -> io::Result<()> {
        write_atomic(
            &self.path(CLEAN_SHUTDOWN_FILE),
            format!("{}\n", crate::time::now_rfc3339()).as_bytes(),
        )
    }

    pub fn save_status<T: Serialize>(&self, status: &T) -> io::Result<()> {
        write_json(&self.path(STATUS_FILE), status)
    }
}

fn write_json<T: Serialize>(path: &Path, value: &T) -> io::Result<()> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    bytes.push(b'\n');
    write_atomic(path, &bytes)
}

pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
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
    fs::rename(&temporary, path)
}

/// Machine boot time in seconds since the Unix epoch, if available.
#[cfg(target_os = "macos")]
pub fn boot_time() -> Option<i64> {
    let mut value = libc::timeval {
        tv_sec: 0,
        tv_usec: 0,
    };
    let mut size = std::mem::size_of::<libc::timeval>();
    let result = unsafe {
        libc::sysctlbyname(
            c"kern.boottime".as_ptr(),
            (&raw mut value).cast(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    (result == 0).then_some(value.tv_sec)
}

#[cfg(not(target_os = "macos"))]
pub fn boot_time() -> Option<i64> {
    let stat = fs::read_to_string("/proc/stat").ok()?;
    stat.lines()
        .find_map(|line| line.strip_prefix("btime "))
        .and_then(|value| value.trim().parse().ok())
}
