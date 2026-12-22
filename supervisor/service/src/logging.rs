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
            Self::Info => "info",
            Self::Warn => "warning",
            Self::Error => "error",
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
        self.record(level, "supervisor.log", message, serde_json::json!({}));
    }

    pub fn record(&self, level: Level, event: &str, message: &str, attributes: serde_json::Value) {
        let line = serde_json::json!({
            "time": time::rfc3339_millis(SystemTime::now()),
            "level": level.as_str(),
            "component": "supervisor",
            "logger": "miax.supervisor",
            "event": event,
            "message": message,
            "attributes": attributes,
        });
        match serde_json::to_vec(&line) {
            Ok(mut bytes) => {
                bytes.push(b'\n');
                self.write_raw(&bytes);
            }
            Err(error) => eprintln!("miax-supervisor: cannot encode log record: {error}"),
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn records_use_the_shared_json_lines_shape() {
        let directory =
            std::env::temp_dir().join(format!("miax-supervisor-log-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&directory).unwrap();
        let path = directory.join("supervisor.log");
        let file = RotatingFile::open(path.clone(), 4096, 2).unwrap();
        Logger::new(file).record(
            Level::Warn,
            "health.check.failed",
            "runtime readiness check failed",
            serde_json::json!({"consecutive_failures": 1}),
        );
        let contents = fs::read_to_string(&path).unwrap();
        let record: serde_json::Value = serde_json::from_str(contents.trim()).unwrap();
        assert_eq!(record["component"], "supervisor");
        assert_eq!(record["logger"], "miax.supervisor");
        assert_eq!(record["event"], "health.check.failed");
        assert_eq!(record["level"], "warning");
        assert_eq!(record["attributes"]["consecutive_failures"], 1);
        assert!(
            record["time"]
                .as_str()
                .is_some_and(|time| time.len() == 24 && time.as_bytes()[19] == b'.')
        );
        fs::remove_dir_all(directory).unwrap();
    }
}
