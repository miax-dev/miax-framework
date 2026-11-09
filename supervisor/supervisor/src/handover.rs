//! Hand-over to `miax-launcher` for supervisor self-update.
//!
//! When the supervisor runs under the launcher (`MIAX_LAUNCHER=1`), it can
//! request a switch to another installed supervisor version: it writes
//! `supervisor-switch.json` into the state directory, shuts down gracefully
//! and exits with [`HANDOVER_EXIT_CODE`]. The launcher validates the request,
//! starts the new version and restores the previous one if the new version
//! does not report healthy in time. The launcher passes a notice about a
//! rejected or rolled-back switch back through `MIAX_LAUNCHER_NOTICE`.

use crate::state::{StateStore, write_atomic};
use miax_supervisor_protocol::{
    CommandParams, ControlCommand, ControlError, ControlResponse, OperationSnapshot, StatusReport,
};
use miax_supervisor_server::RuntimeController;
use serde::Serialize;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use uuid::Uuid;

pub const HANDOVER_EXIT_CODE: u8 = 75;
pub const SWITCH_REQUEST_FILE: &str = "supervisor-switch.json";
pub const ENV_LAUNCHER: &str = "MIAX_LAUNCHER";
pub const ENV_NOTICE: &str = "MIAX_LAUNCHER_NOTICE";
pub const ENV_FAILED_VERSIONS: &str = "MIAX_LAUNCHER_FAILED_VERSIONS";

/// Contents of `supervisor-switch.json`, read by the launcher.
#[derive(Clone, Debug, Serialize)]
pub struct SwitchRequest {
    pub version: String,
    /// Executable inside `<launcher versions_directory>/<version>/`.
    pub path: PathBuf,
    /// Optional lowercase hex SHA-256 of the executable, for example from the
    /// package inventory.
    pub sha256: Option<String>,
    /// Allow a version the launcher recorded as failed (explicit user retry).
    pub retry_failed: bool,
    pub requested_at: String,
}

impl SwitchRequest {
    pub fn new(version: &str, path: &Path) -> Self {
        Self {
            version: version.to_owned(),
            path: path.to_path_buf(),
            sha256: None,
            retry_failed: false,
            requested_at: crate::time::now_rfc3339(),
        }
    }
}

pub struct Handover {
    state: StateStore,
    terminate: Arc<AtomicBool>,
    requested: AtomicBool,
    launched_by_launcher: bool,
    notice: Option<String>,
    failed_versions: Vec<String>,
}

impl Handover {
    /// Read the launcher environment. `terminate` is the flag that ends the
    /// supervisor's serve loop.
    pub fn from_environment(state: StateStore, terminate: Arc<AtomicBool>) -> Self {
        let notice = std::env::var(ENV_NOTICE)
            .ok()
            .filter(|notice| !notice.trim().is_empty());
        let failed_versions = std::env::var(ENV_FAILED_VERSIONS)
            .map(|versions| {
                versions
                    .split(',')
                    .map(str::trim)
                    .filter(|version| !version.is_empty())
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            state,
            terminate,
            requested: AtomicBool::new(false),
            launched_by_launcher: std::env::var(ENV_LAUNCHER).is_ok_and(|value| value == "1"),
            notice,
            failed_versions,
        }
    }

    pub fn launched_by_launcher(&self) -> bool {
        self.launched_by_launcher
    }

    /// Notice from the launcher about the last rejected or rolled-back switch.
    pub fn launcher_notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }

    /// Versions the launcher will not switch to unless `retry_failed` is set;
    /// automatic updates should skip them.
    pub fn failed_versions(&self) -> &[String] {
        &self.failed_versions
    }

    pub fn switch_requested(&self) -> bool {
        self.requested.load(Ordering::SeqCst)
    }

    pub fn request_supervisor_switch(&self, version: &str, path: &Path) -> io::Result<()> {
        self.request_supervisor_switch_with(&SwitchRequest::new(version, path))
    }

    /// Write the switch request and start a graceful shutdown that ends with
    /// [`HANDOVER_EXIT_CODE`]. Fails when no launcher started this supervisor,
    /// because nothing would then start the new version.
    pub fn request_supervisor_switch_with(&self, request: &SwitchRequest) -> io::Result<()> {
        if !self.launched_by_launcher {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "the supervisor was not started by miax-launcher; it cannot switch versions itself",
            ));
        }
        let mut bytes = serde_json::to_vec_pretty(request).map_err(io::Error::other)?;
        bytes.push(b'\n');
        write_atomic(&self.state.path(SWITCH_REQUEST_FILE), &bytes)?;
        self.requested.store(true, Ordering::SeqCst);
        self.terminate.store(true, Ordering::SeqCst);
        Ok(())
    }
}

/// Adds the launcher view to `status`: `launched_by_launcher` and, when the
/// supervisor has no other message, the launcher notice.
pub struct LauncherAwareController {
    inner: Arc<dyn RuntimeController>,
    handover: Arc<Handover>,
}

impl LauncherAwareController {
    pub fn new(inner: Arc<dyn RuntimeController>, handover: Arc<Handover>) -> Self {
        Self { inner, handover }
    }
}

impl RuntimeController for LauncherAwareController {
    fn status(&self) -> Result<StatusReport, ControlError> {
        let mut report = self.inner.status()?;
        report.supervisor.launched_by_launcher = self.handover.launched_by_launcher();
        if report.supervisor.message.is_none() {
            report.supervisor.message = self.handover.launcher_notice().map(str::to_owned);
        }
        Ok(report)
    }

    fn respond(
        &self,
        command: ControlCommand,
        params: &CommandParams,
    ) -> Result<ControlResponse, ControlError> {
        match command {
            ControlCommand::Status => self.status().map(ControlResponse::from),
            _ => self.inner.respond(command, params),
        }
    }

    fn start_operation(
        &self,
        command: ControlCommand,
        params: CommandParams,
    ) -> Result<Uuid, ControlError> {
        self.inner.start_operation(command, params)
    }

    fn get_operation(&self, operation_id: Uuid) -> Result<OperationSnapshot, ControlError> {
        self.inner.get_operation(operation_id)
    }
}
