//! Supervisor configuration. The consuming application writes this TOML file;
//! MIAX supplies only the mechanism.

use miax_supervisor_packages::PackagesConfig;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Deserialize)]
pub struct Config {
    pub control: ControlConfig,
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub recovery: RecoveryConfig,
    pub logs: LogsConfig,
    #[serde(default)]
    pub incidents: IncidentsConfig,
    pub state: StateConfig,
    /// Optional package management; package commands answer
    /// `packages_not_configured` without it.
    #[serde(default)]
    pub packages: Option<PackagesConfig>,
    /// Auxiliary services started before the runtime and stopped after it.
    #[serde(default)]
    pub services: Vec<ServiceConfig>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ServiceConfig {
    pub name: String,
    pub command: Vec<String>,
    /// Idempotent command run before every start, for example to initialize
    /// a data directory.
    pub prepare: Option<Vec<String>>,
    pub working_directory: Option<PathBuf>,
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    pub readiness: Option<ServiceReadiness>,
    #[serde(default)]
    pub stop_signal: StopSignal,
    #[serde(default = "default_stop_timeout_secs")]
    pub stop_timeout_secs: u64,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ServiceReadiness {
    /// `host:port` that accepts TCP connections once the service is ready.
    pub tcp: String,
    #[serde(default = "default_readiness_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_readiness_interval_ms")]
    pub interval_ms: u64,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StopSignal {
    #[default]
    Term,
    Int,
    Quit,
}

impl StopSignal {
    pub fn number(self) -> libc::c_int {
        match self {
            Self::Term => libc::SIGTERM,
            Self::Int => libc::SIGINT,
            Self::Quit => libc::SIGQUIT,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ControlConfig {
    pub socket: PathBuf,
    #[serde(default = "default_socket_mode")]
    pub socket_mode: u32,
    #[serde(default)]
    pub allowed_groups: Vec<String>,
    #[serde(default)]
    pub allowed_users: Vec<String>,
}

#[derive(Debug, Deserialize)]
pub struct RuntimeConfig {
    pub command: Vec<String>,
    pub working_directory: Option<PathBuf>,
    #[serde(default)]
    pub environment: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub autostart: bool,
    #[serde(default = "default_stop_timeout_secs")]
    pub stop_timeout_secs: u64,
    pub readiness: Option<ReadinessConfig>,
    #[serde(default)]
    pub health: RuntimeHealthConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct RuntimeHealthConfig {
    pub interval_secs: u64,
    pub timeout_secs: u64,
    pub failure_threshold: u32,
}

impl Default for RuntimeHealthConfig {
    fn default() -> Self {
        Self {
            interval_secs: 15,
            timeout_secs: 5,
            failure_threshold: 3,
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct ReadinessConfig {
    pub url: String,
    #[serde(default = "default_readiness_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default = "default_readiness_interval_ms")]
    pub interval_ms: u64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct RecoveryConfig {
    pub initial_delay_ms: u64,
    pub max_delay_secs: u64,
    pub max_attempts: u32,
    pub stable_after_secs: u64,
}

impl Default for RecoveryConfig {
    fn default() -> Self {
        Self {
            initial_delay_ms: 1000,
            max_delay_secs: 60,
            max_attempts: 5,
            stable_after_secs: 300,
        }
    }
}

impl RecoveryConfig {
    /// Delay before recovery attempt `failures` (1-based): doubles from the
    /// initial delay up to the maximum.
    pub fn backoff(&self, failures: u32) -> Duration {
        let exponent = failures.saturating_sub(1).min(32);
        let delay = self.initial_delay_ms.saturating_mul(1u64 << exponent);
        Duration::from_millis(delay).min(Duration::from_secs(self.max_delay_secs))
    }
}

#[derive(Debug, Deserialize)]
pub struct LogsConfig {
    pub directory: PathBuf,
    #[serde(default = "default_log_max_bytes")]
    pub max_bytes: u64,
    #[serde(default = "default_log_max_files")]
    pub max_files: u32,
}

#[derive(Debug, Deserialize)]
#[serde(default)]
pub struct IncidentsConfig {
    pub keep: usize,
}

impl Default for IncidentsConfig {
    fn default() -> Self {
        Self { keep: 10 }
    }
}

#[derive(Debug, Deserialize)]
pub struct StateConfig {
    pub directory: PathBuf,
}

#[derive(Debug)]
pub struct ConfigError(String);

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

impl Config {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|error| {
            ConfigError(format!("cannot read config {}: {error}", path.display()))
        })?;
        let config: Self = toml::from_str(&text)
            .map_err(|error| ConfigError(format!("invalid config {}: {error}", path.display())))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), ConfigError> {
        if self.runtime.command.first().is_none_or(String::is_empty) {
            return Err(ConfigError(
                "runtime.command must name an executable".to_owned(),
            ));
        }
        if let Some(readiness) = &self.runtime.readiness {
            crate::readiness::HttpTarget::parse(&readiness.url)
                .map_err(|error| ConfigError(format!("runtime.readiness.url: {error}")))?;
            if readiness.interval_ms == 0 {
                return Err(ConfigError(
                    "runtime.readiness.interval_ms must be positive".to_owned(),
                ));
            }
        }
        let health = &self.runtime.health;
        if health.interval_secs == 0 || health.timeout_secs == 0 || health.failure_threshold == 0 {
            return Err(ConfigError(
                "runtime.health interval_secs, timeout_secs and failure_threshold must be positive"
                    .to_owned(),
            ));
        }
        let mut names = std::collections::BTreeSet::new();
        for service in &self.services {
            let valid_name = !service.name.is_empty()
                && service
                    .name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
            if !valid_name || !names.insert(service.name.as_str()) {
                return Err(ConfigError(format!(
                    "services: names must be unique and use letters, digits, '-' or '_' ({:?})",
                    service.name
                )));
            }
            let empty = |argv: &[String]| argv.first().is_none_or(String::is_empty);
            if empty(&service.command) || service.prepare.as_deref().is_some_and(empty) {
                return Err(ConfigError(format!(
                    "services.{}: command and prepare must name an executable",
                    service.name
                )));
            }
            if service
                .readiness
                .as_ref()
                .is_some_and(|r| r.interval_ms == 0)
            {
                return Err(ConfigError(format!(
                    "services.{}.readiness.interval_ms must be positive",
                    service.name
                )));
            }
        }
        if self.recovery.max_attempts == 0 {
            return Err(ConfigError(
                "recovery.max_attempts must be positive".to_owned(),
            ));
        }
        if let Some(packages) = &self.packages {
            if packages.local_bundle_directory.is_some() && packages.catalog_url.is_some() {
                return Err(ConfigError(
                    "configure either a local bundle or an online catalog, not both".into(),
                ));
            }
            if packages.local_bundle_directory.is_none() && packages.trusted_keys.is_empty() {
                return Err(ConfigError(
                    "packages.trusted_keys must list at least one catalog signing key".to_owned(),
                ));
            }
            packages
                .trusted_keys()
                .map_err(|error| ConfigError(format!("packages.trusted_keys: {error}")))?;
            packages
                .validate_local_import_sources()
                .map_err(|error| ConfigError(format!("packages.local_import_sources: {error}")))?;
        }
        if self.logs.max_bytes == 0 || self.logs.max_files == 0 {
            return Err(ConfigError(
                "logs.max_bytes and logs.max_files must be positive".to_owned(),
            ));
        }
        Ok(())
    }
}

fn default_true() -> bool {
    true
}

fn default_socket_mode() -> u32 {
    0o600
}

fn default_stop_timeout_secs() -> u64 {
    20
}

fn default_readiness_timeout_secs() -> u64 {
    60
}

fn default_readiness_interval_ms() -> u64 {
    250
}

fn default_log_max_bytes() -> u64 {
    10 * 1024 * 1024
}

fn default_log_max_files() -> u32 {
    5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_packages_need_no_signing_key_and_cannot_fall_back_to_an_online_catalog() {
        let mut config: Config = toml::from_str(
            r#"
            [control]
            socket = "/tmp/local-test.sock"
            [runtime]
            command = ["/usr/bin/false"]
            [logs]
            directory = "/tmp/local-test-logs"
            [state]
            directory = "/tmp/local-test-state"
            [packages]
            local_bundle_directory = "/tmp/local-test-build"
            components_directory = "/tmp/local-test-components"
        "#,
        )
        .unwrap();
        assert!(config.validate().is_ok());
        config.packages.as_mut().unwrap().catalog_url = Some("https://example.test/catalog".into());
        assert!(config.validate().is_err());
        config.packages.as_mut().unwrap().local_bundle_directory = None;
        assert!(config.validate().is_err());
    }

    #[test]
    fn runtime_health_defaults_and_rejects_zero_limits() {
        let config: RuntimeConfig = toml::from_str(
            r#"
            command = ["/usr/bin/false"]
        "#,
        )
        .unwrap();
        assert_eq!(config.health.interval_secs, 15);
        assert_eq!(config.health.timeout_secs, 5);
        assert_eq!(config.health.failure_threshold, 3);

        let mut config: Config = toml::from_str(
            r#"
            [control]
            socket = "/tmp/local-test.sock"
            [runtime]
            command = ["/usr/bin/false"]
            [runtime.health]
            failure_threshold = 0
            [logs]
            directory = "/tmp/local-test-logs"
            [state]
            directory = "/tmp/local-test-state"
        "#,
        )
        .unwrap();
        assert!(config.validate().is_err());
        config.runtime.health.failure_threshold = 1;
        assert!(config.validate().is_ok());
    }
}
