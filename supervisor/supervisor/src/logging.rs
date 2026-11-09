//! Size-bounded rotating log files.
//!
//! The supervisor log records lifecycle events only. Callers must not pass
//! secrets, environment values or conversation content to [`Logger`].

use crate::time;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub const SUPERVISOR_LOG: &str = "supervisor.log";
pub const RUNTIME_LOG: &str = "runtime.log";

/// Appends to `path` and rotates to `path.1` .. `path.N` when the next write
/// would exceed `max_bytes`. `max_files` counts the active file too.
pub struct RotatingFile {
    path: PathBuf,
    max_bytes: u64,
    max_files: u32,
    file: File,
    size: u64,
}

impl RotatingFile {
    pub fn open(path: PathBuf, max_bytes: u64, max_files: u32) -> io::Result<Self> {
        let file = open_append(&path)?;
        let size = file.metadata()?.len();
        Ok(Self {
            path,
            max_bytes: max_bytes.max(1),
            max_files: max_files.max(1),
            file,
            size,
        })
    }

    pub fn write_record(&mut self, record: &[u8]) -> io::Result<()> {
        let record = &record[..record.len().min(self.max_bytes as usize)];
        if self.size > 0 && self.size + record.len() as u64 > self.max_bytes {
            self.rotate()?;
        }
        self.file.write_all(record)?;
        self.size += record.len() as u64;
        Ok(())
    }

    fn rotate(&mut self) -> io::Result<()> {
        self.file.flush()?;
        if self.max_files > 1 {
            let _ = fs::remove_file(rotated_path(&self.path, self.max_files - 1));
            for index in (1..self.max_files - 1).rev() {
                let from = rotated_path(&self.path, index);
                if from.exists() {
                    fs::rename(&from, rotated_path(&self.path, index + 1))?;
                }
            }
            fs::rename(&self.path, rotated_path(&self.path, 1))?;
            self.file = open_append(&self.path)?;
        } else {
            self.file.set_len(0)?;
        }
        self.size = 0;
        Ok(())
    }
}

pub fn rotated_path(path: &Path, index: u32) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{index}"));
    PathBuf::from(name)
}

fn open_append(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o640)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

#[derive(Clone, Copy)]
pub enum Level {
    Info,
    Warn,
    Error,
}

impl Level {
    fn as_str(self) -> &'static str {
        match self {
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
        }
    }
}

/// Thread-safe line logger over a [`RotatingFile`].
#[derive(Clone)]
pub struct Logger {
    file: Arc<Mutex<RotatingFile>>,
}

impl Logger {
    pub fn new(file: RotatingFile) -> Self {
        Self {
            file: Arc::new(Mutex::new(file)),
        }
    }

    pub fn log(&self, level: Level, message: &str) {
        let line = format!(
            "{} {} {}\n",
            time::rfc3339(SystemTime::now()),
            level.as_str(),
            message
        );
        self.write_raw(line.as_bytes());
    }

    pub fn info(&self, message: &str) {
        self.log(Level::Info, message);
    }

    pub fn warn(&self, message: &str) {
        self.log(Level::Warn, message);
    }

    pub fn error(&self, message: &str) {
        self.log(Level::Error, message);
    }

    pub fn write_raw(&self, record: &[u8]) {
        let Ok(mut file) = self.file.lock() else {
            return;
        };
        if let Err(error) = file.write_record(record) {
            eprintln!("miax-supervisor: cannot write log: {error}");
        }
    }
}
