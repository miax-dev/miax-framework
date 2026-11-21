//! Size-bounded rotating log files.
//!
//! The supervisor log records lifecycle events only. Callers must not pass
//! secrets, environment values or conversation content to [`Logger`].

use crate::time;
pub use miax_supervisor_logging::{RotatingFile, rotated_path};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

pub const SUPERVISOR_LOG: &str = "supervisor.log";
pub const RUNTIME_LOG: &str = "runtime.log";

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
