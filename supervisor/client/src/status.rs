use serde::Deserialize;
use serde_json::Value;

/// Result of the `status` command.
///
/// The raw JSON is kept because the status shape is still growing; use
/// [`Status::view`] for a typed, tolerant reading of the known fields.
#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    raw: Value,
}

impl Status {
    pub(crate) fn new(raw: Value) -> Self {
        Self { raw }
    }

    pub fn raw(&self) -> &Value {
        &self.raw
    }

    pub fn into_raw(self) -> Value {
        self.raw
    }

    /// Typed view of the runtime and supervisor layers. Missing or unknown
    /// fields are ignored; if the payload cannot be read at all, the view is
    /// empty and [`Status::raw`] remains available.
    pub fn view(&self) -> StatusView {
        serde_json::from_value(self.raw.clone()).unwrap_or_default()
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct StatusView {
    pub runtime: Option<RuntimeStatusView>,
    pub supervisor: Option<SupervisorStatusView>,
    /// Present when the supervisor manages packages.
    pub packages: Option<PackagesStatusView>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PackagesStatusView {
    /// Updates found by the last check; `None` before the first check.
    pub updates_available: Option<u64>,
    /// RFC 3339 timestamp of the last completed update check.
    pub last_check_at: Option<String>,
    /// Error of the last check (`{"code":...,"message":...}`).
    pub last_error: Option<Value>,
    /// Package operation currently running.
    pub busy: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct RuntimeStatusView {
    /// `stopped`, `starting`, `running`, `stopping`, or `failed`.
    pub state: Option<String>,
    /// Process ID; also read from the protocol 1.0 `process_id` field.
    #[serde(alias = "process_id")]
    pub pid: Option<u32>,
    /// RFC 3339 timestamp of the last state change.
    pub since: Option<String>,
    /// Details of the last exit, when the runtime has exited.
    pub exit: Option<Value>,
    /// Protocol 1.0 exit code field.
    pub last_exit_code: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct SupervisorStatusView {
    /// `running`, `paused`, `stopped`, `disabled`, `recovering`, or
    /// `needs_repair`.
    pub lifecycle: Option<String>,
    pub version: Option<String>,
    pub recovery: Option<RecoveryView>,
    pub message: Option<String>,
    /// Started by `miax-launcher`; can switch supervisor versions.
    pub launched_by_launcher: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct RecoveryView {
    pub attempt: Option<u64>,
    /// RFC 3339 timestamp of the next recovery attempt.
    pub next_attempt_at: Option<String>,
}
