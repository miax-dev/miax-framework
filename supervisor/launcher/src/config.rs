//! The launcher reads the supervisor's own TOML file: its `[launcher]`
//! section plus the logs, state directory and control socket it shares with the
//! supervisor. Other sections are ignored.

use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug)]
pub struct Config {
    /// Directory holding one subdirectory per installed supervisor version,
    /// `<versions_directory>/<version>/...`.
    pub versions_directory: PathBuf,
    /// Executable path relative to a version directory, used to find
    /// installed versions when no launcher state exists yet.
    pub executable: PathBuf,
    pub health_timeout: Duration,
    pub stop_timeout: Duration,
    pub state_directory: PathBuf,
    pub socket: PathBuf,
    pub logs: Option<LogsConfig>,
}

#[derive(Deserialize)]
struct File {
    launcher: LauncherSection,
    state: StateSection,
    control: ControlSection,
    logs: Option<LogsConfig>,
}

#[derive(Debug, Deserialize)]
pub struct LogsConfig {
    pub directory: PathBuf,
    #[serde(default = "default_log_bytes")]
    pub max_bytes: u64,
    #[serde(default = "default_log_files")]
    pub max_files: u32,
}

fn default_log_bytes() -> u64 {
    10 * 1024 * 1024
}
fn default_log_files() -> u32 {
    5
}

#[derive(Deserialize)]
struct LauncherSection {
    versions_directory: PathBuf,
    #[serde(default = "default_executable")]
    executable: PathBuf,
    #[serde(default = "default_health_timeout_secs")]
    health_timeout_secs: u64,
    #[serde(default = "default_stop_timeout_secs")]
    stop_timeout_secs: u64,
}

#[derive(Deserialize)]
struct StateSection {
    directory: PathBuf,
}

#[derive(Deserialize)]
struct ControlSection {
    socket: PathBuf,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("cannot read config {}: {error}", path.display()))?;
        let file: File = toml::from_str(&text)
            .map_err(|error| format!("invalid config {}: {error}", path.display()))?;
        let launcher = file.launcher;
        if !launcher.versions_directory.is_absolute() {
            return Err("launcher.versions_directory must be an absolute path".to_owned());
        }
        if launcher.executable.is_absolute()
            || launcher.executable.as_os_str().is_empty()
            || launcher
                .executable
                .components()
                .any(|component| !matches!(component, std::path::Component::Normal(_)))
        {
            return Err(
                "launcher.executable must be a relative path inside a version directory".to_owned(),
            );
        }
        if launcher.health_timeout_secs == 0 {
            return Err("launcher.health_timeout_secs must be positive".to_owned());
        }
        if let Some(logs) = &file.logs
            && (!logs.directory.is_absolute() || logs.max_bytes == 0 || logs.max_files == 0)
        {
            return Err("logs.directory must be absolute and log limits must be positive".into());
        }
        Ok(Self {
            versions_directory: launcher.versions_directory,
            executable: launcher.executable,
            health_timeout: Duration::from_secs(launcher.health_timeout_secs),
            stop_timeout: Duration::from_secs(launcher.stop_timeout_secs),
            state_directory: file.state.directory,
            socket: file.control.socket,
            logs: file.logs,
        })
    }
}

fn default_executable() -> PathBuf {
    PathBuf::from("miax-supervisor")
}

fn default_health_timeout_secs() -> u64 {
    30
}

fn default_stop_timeout_secs() -> u64 {
    30
}
