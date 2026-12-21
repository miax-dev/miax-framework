use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fmt;
use uuid::Uuid;

pub const PROTOCOL_VERSION: ProtocolVersion = ProtocolVersion { major: 1, minor: 0 };

#[derive(Debug)]
pub enum FrameError {
    InvalidFraming,
    InvalidJson(serde_json::Error),
}

impl fmt::Display for FrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFraming => {
                formatter.write_str("expected exactly one LF-terminated JSON frame")
            }
            Self::InvalidJson(error) => write!(formatter, "invalid JSON frame: {error}"),
        }
    }
}

impl std::error::Error for FrameError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidFraming => None,
            Self::InvalidJson(error) => Some(error),
        }
    }
}

pub fn encode_frame<T: Serialize>(message: &T) -> Result<Vec<u8>, serde_json::Error> {
    let mut frame = serde_json::to_vec(message)?;
    frame.push(b'\n');
    Ok(frame)
}

pub fn decode_frame<T: DeserializeOwned>(frame: &[u8]) -> Result<T, FrameError> {
    let Some(payload) = frame.strip_suffix(b"\n") else {
        return Err(FrameError::InvalidFraming);
    };
    if payload.contains(&b'\n') {
        return Err(FrameError::InvalidFraming);
    }

    let payload = payload.strip_suffix(b"\r").unwrap_or(payload);
    serde_json::from_slice(payload).map_err(FrameError::InvalidJson)
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ProtocolVersion {
    pub major: u16,
    pub minor: u16,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ProtocolVersionRange {
    pub major: u16,
    pub minimum_minor: u16,
    pub maximum_minor: u16,
}

impl ProtocolVersionRange {
    pub const fn supports(self, version: ProtocolVersion) -> bool {
        self.major == version.major
            && self.minimum_minor <= version.minor
            && version.minor <= self.maximum_minor
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientMessage {
    Hello {
        supported_versions: ProtocolVersionRange,
    },
    Request {
        request_id: Uuid,
        command: ControlCommand,
        /// Command parameters; see [`CommandParams`]. Commands without
        /// parameters ignore this field.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        params: Option<serde_json::Value>,
    },
    GetOperation {
        request_id: Uuid,
        operation_id: Uuid,
    },
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMessage {
    HelloAccepted {
        selected_version: ProtocolVersion,
    },
    RequestAccepted {
        request_id: Uuid,
        operation_id: Uuid,
    },
    Response {
        request_id: Uuid,
        response: ControlResponse,
    },
    Operation {
        request_id: Uuid,
        operation: OperationSnapshot,
    },
    OperationProgress {
        operation_id: Uuid,
        sequence: u64,
        state: OperationState,
        percentage: Option<ProgressPercentage>,
        message: Option<String>,
    },
    OperationFinished {
        operation_id: Uuid,
        result: OperationResult,
    },
    Error {
        request_id: Option<Uuid>,
        error: ControlError,
    },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlCommand {
    Status,
    Start,
    Stop,
    Restart,
    /// Clear the persisted disabled flag so the runtime may run again.
    Enable,
    /// Stop the runtime and keep it stopped across supervisor restarts and reboots.
    Disable,
    /// Clear `needs_repair`, reset the consecutive-failure count and retry the start.
    Repair,
    /// Installed and detected packages; answered immediately.
    ListPackages,
    /// Fetch and verify the catalog and report available updates; answered
    /// immediately.
    CheckUpdates,
    /// Install packages (and their dependencies); long-running operation.
    Install,
    /// Install from a separately configured local import; never falls back.
    InstallLocalImport,
    /// Update installed packages; long-running operation.
    Update,
    /// Remove one installed package; long-running operation.
    Remove,
    /// Switch one package back to its previous version; long-running operation.
    Rollback,
    /// Ask an install/update operation to stop at a safe boundary.
    CancelOperation,
}

impl ControlCommand {
    /// True when the command is accepted as a long-running operation; false
    /// when the supervisor answers it with a direct response.
    pub const fn is_operation(self) -> bool {
        !matches!(
            self,
            Self::Status | Self::ListPackages | Self::CheckUpdates | Self::CancelOperation
        )
    }

    pub const fn is_package_command(self) -> bool {
        matches!(
            self,
            Self::ListPackages
                | Self::CheckUpdates
                | Self::Install
                | Self::InstallLocalImport
                | Self::Update
                | Self::Remove
                | Self::Rollback
                | Self::CancelOperation
        )
    }
}

/// One package requested by `install`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PackageSpec {
    pub id: String,
    /// Semantic-version requirement such as `"1.4.2"`, `"=1.4.2"` or `">=1.4"`;
    /// newest compatible version when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct CheckUpdatesParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct InstallParams {
    pub packages: Vec<PackageSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
}

/// A separate command ensures older supervisors cannot ignore the selected source.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InstallLocalImportParams {
    pub source: String,
    /// SHA-256 of the exact bundle manifest the caller selected.
    pub bundle_sha256: String,
    pub packages: Vec<PackageSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
    /// A caller-selected ID allows an accepted operation to be queried even
    /// if the acceptance response is lost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<Uuid>,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct UpdateParams {
    /// Package ids to update; every installed package when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packages: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel: Option<String>,
}

/// Parameters of `remove` and `rollback`.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PackageIdParams {
    pub id: String,
}

/// Typed parameters of a request, validated against its command.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommandParams {
    None,
    CheckUpdates(CheckUpdatesParams),
    Install(InstallParams),
    InstallLocalImport(InstallLocalImportParams),
    Update(UpdateParams),
    Remove(PackageIdParams),
    Rollback(PackageIdParams),
    CancelOperation(PackageIdParams),
}

impl CommandParams {
    /// Parse the request `params` for `command`. Commands without parameters
    /// ignore them; missing or malformed required parameters are an
    /// `invalid_request` error.
    pub fn parse(
        command: ControlCommand,
        params: Option<&serde_json::Value>,
    ) -> Result<Self, ControlError> {
        fn typed<T: DeserializeOwned>(
            command: ControlCommand,
            params: Option<&serde_json::Value>,
            default: Option<T>,
        ) -> Result<T, ControlError> {
            match params {
                None | Some(serde_json::Value::Null) => default.ok_or_else(|| ControlError {
                    code: ControlErrorCode::InvalidRequest,
                    message: format!("{} requires params", command.name()),
                }),
                Some(value) => T::deserialize(value).map_err(|error| ControlError {
                    code: ControlErrorCode::InvalidRequest,
                    message: format!("invalid {} params: {error}", command.name()),
                }),
            }
        }
        Ok(match command {
            ControlCommand::CheckUpdates => {
                Self::CheckUpdates(typed(command, params, Some(CheckUpdatesParams::default()))?)
            }
            ControlCommand::Install => {
                let params: InstallParams = typed(command, params, None)?;
                if params.packages.is_empty() {
                    return Err(ControlError {
                        code: ControlErrorCode::InvalidRequest,
                        message: "install requires at least one package".to_owned(),
                    });
                }
                Self::Install(params)
            }
            ControlCommand::InstallLocalImport => {
                let params: InstallLocalImportParams = typed(command, params, None)?;
                let digest = params.bundle_sha256.as_bytes();
                if params.source.trim().is_empty()
                    || params.packages.is_empty()
                    || params.operation_id.is_some_and(|id| id.is_nil())
                    || digest.len() != 64
                    || !digest
                        .iter()
                        .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
                {
                    return Err(ControlError {
                        code: ControlErrorCode::InvalidRequest,
                        message: "install_local_import requires a source, a bundle SHA-256, at least one package and a non-nil operation ID when supplied".to_owned(),
                    });
                }
                Self::InstallLocalImport(params)
            }
            ControlCommand::Update => {
                Self::Update(typed(command, params, Some(UpdateParams::default()))?)
            }
            ControlCommand::Remove => Self::Remove(typed(command, params, None)?),
            ControlCommand::Rollback => Self::Rollback(typed(command, params, None)?),
            ControlCommand::CancelOperation => Self::CancelOperation(typed(command, params, None)?),
            _ => Self::None,
        })
    }
}

impl ControlCommand {
    /// Wire name of the command.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Status => "status",
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Restart => "restart",
            Self::Enable => "enable",
            Self::Disable => "disable",
            Self::Repair => "repair",
            Self::ListPackages => "list_packages",
            Self::CheckUpdates => "check_updates",
            Self::Install => "install",
            Self::InstallLocalImport => "install_local_import",
            Self::Update => "update",
            Self::Remove => "remove",
            Self::Rollback => "rollback",
            Self::CancelOperation => "cancel_operation",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlResponse {
    OperationCancelRequested {
        operation_id: Uuid,
    },
    Status {
        runtime: RuntimeSnapshot,
        supervisor: SupervisorSnapshot,
        /// Package summary; absent when package management is not configured.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        packages: Option<PackagesStatus>,
    },
    /// Answer to `list_packages`.
    Packages {
        packages: Vec<PackageSummary>,
        /// The last accepted catalog, if any; `list_packages` never fetches.
        catalog: Option<CatalogSummary>,
    },
    /// Answer to `check_updates`.
    Updates {
        channel: String,
        catalog_sequence: u64,
        /// RFC 3339 UTC time of the check.
        checked_at: String,
        updates: Vec<PackageUpdate>,
        /// Total bytes to download to apply every update.
        download_bytes: u64,
    },
}

/// The supervisor's status layers: the runtime process, the supervisor's
/// lifecycle policy for it and, when configured, package management.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct StatusReport {
    pub runtime: RuntimeSnapshot,
    pub supervisor: SupervisorSnapshot,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packages: Option<PackagesStatus>,
}

impl From<StatusReport> for ControlResponse {
    fn from(report: StatusReport) -> Self {
        Self::Status {
            runtime: report.runtime,
            supervisor: report.supervisor,
            packages: report.packages,
        }
    }
}

/// Package-management summary in `status`.
#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
pub struct PackagesStatus {
    /// Updates found by the last check; `null` before the first check.
    pub updates_available: Option<u32>,
    /// RFC 3339 UTC time of the last completed check.
    pub last_check_at: Option<String>,
    /// Error of the last check, cleared by a successful one.
    pub last_error: Option<ControlError>,
    /// Package operation currently running, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub busy: Option<Uuid>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageState {
    /// Known to the catalog but not installed.
    Absent,
    Installed,
    /// Installed but unusable with this supervisor or target.
    Incompatible,
    /// Installed files are missing or changed.
    Damaged,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PackageSummary {
    pub id: String,
    pub name: Option<String>,
    /// `runtime`, `module`, `plugin`, `model`, `resource` or `supervisor`.
    pub kind: Option<String>,
    /// `mandatory`, `essential` or `optional`.
    pub selection: Option<String>,
    pub state: PackageState,
    pub installed_version: Option<String>,
    pub previous_version: Option<String>,
    pub installed_at: Option<String>,
    /// Why the package is incompatible or damaged.
    pub reason: Option<String>,
    /// Newest version offered on the configured channel by the cached catalog.
    pub available_version: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CatalogSummary {
    pub sequence: u64,
    pub channel: String,
    pub expires_at: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PackageUpdate {
    pub id: String,
    pub name: String,
    pub kind: String,
    /// `install`, `update`, `downgrade` or `reinstall`.
    pub action: String,
    pub from_version: Option<String>,
    pub version: String,
    pub download_bytes: u64,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeState {
    Stopped,
    Starting,
    Running,
    Stopping,
    Failed,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RuntimeSnapshot {
    pub state: RuntimeState,
    pub pid: Option<u32>,
    /// RFC 3339 UTC time at which the process entered its current state.
    pub since: Option<String>,
    /// The most recent process exit, if the runtime has exited.
    pub exit: Option<RuntimeExit>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RuntimeExit {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    /// True when the supervisor asked the process to stop; false for a crash.
    pub requested: bool,
    pub at: String,
}

/// Supervisor lifecycle policy, distinct from the runtime process state.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisorLifecycle {
    /// The runtime should run; it is starting or running.
    Running,
    /// A client stopped the runtime; it stays stopped until started again but
    /// is not persisted across supervisor restarts.
    Paused,
    /// The runtime is not running and no client has asked for it, such as
    /// with autostart off or during supervisor shutdown.
    Stopped,
    /// Persistently disabled; `start` is rejected until `enable`.
    Disabled,
    /// The runtime failed and the supervisor is waiting to restart it.
    Recovering,
    /// Consecutive failures reached the limit; automatic recovery has stopped
    /// until `repair` or `start`.
    NeedsRepair,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct SupervisorSnapshot {
    pub lifecycle: SupervisorLifecycle,
    pub version: String,
    pub recovery: Option<RecoveryStatus>,
    pub message: Option<String>,
    /// The supervisor was started by `miax-launcher`, so it can switch to
    /// another installed supervisor version.
    #[serde(default)]
    pub launched_by_launcher: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct RecoveryStatus {
    /// Consecutive failed attempts since the runtime last became stable.
    pub attempt: u32,
    pub next_attempt_at: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationState {
    Accepted,
    Running,
    Succeeded,
    Failed,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct OperationSnapshot {
    pub operation_id: Uuid,
    pub state: OperationState,
    pub sequence: u64,
    pub percentage: Option<ProgressPercentage>,
    pub message: Option<String>,
    pub result: Option<OperationResult>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(into = "u8")]
pub struct ProgressPercentage(u8);

impl ProgressPercentage {
    pub const fn get(self) -> u8 {
        self.0
    }
}

impl TryFrom<u8> for ProgressPercentage {
    type Error = &'static str;

    fn try_from(value: u8) -> Result<Self, Self::Error> {
        if value <= 100 {
            Ok(Self(value))
        } else {
            Err("progress percentage must be between 0 and 100")
        }
    }
}

impl From<ProgressPercentage> for u8 {
    fn from(value: ProgressPercentage) -> Self {
        value.0
    }
}

impl<'de> Deserialize<'de> for ProgressPercentage {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = u8::deserialize(deserializer)?;
        Self::try_from(value).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum OperationResult {
    Succeeded {
        runtime: Option<RuntimeSnapshot>,
        /// Packages changed by a package operation.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        packages: Option<Vec<PackageSummary>>,
    },
    Failed {
        error: ControlError,
    },
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct ControlError {
    pub code: ControlErrorCode,
    pub message: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlErrorCode {
    ProtocolMismatch,
    InvalidRequest,
    UnsupportedCommand,
    OperationNotFound,
    RequestIdConflict,
    RuntimeUnavailable,
    RuntimeDisabled,
    InternalError,
    /// The catalog could not be fetched.
    CatalogUnavailable,
    /// The catalog failed signature, structure, expiry or rollback checks.
    CatalogInvalid,
    /// The package id is unknown, or not installed for `remove`/`rollback`.
    PackageNotFound,
    /// No consistent set of versions exists, or the change is refused because
    /// other packages or the supervisor depend on the package.
    DependencyConflict,
    /// Another package operation is running, or the runtime is being updated.
    PackageBusy,
    /// The supervisor has no `[packages]` configuration.
    PackagesNotConfigured,
    /// Download, verification, unpacking or activation failed; installed
    /// packages are unchanged or restored.
    PackageOperationFailed,
    OperationCancelled,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_v1_exchange_round_trips_through_the_wire_codec() {
        let fixture = include_str!("../../../docs/contracts/fixtures/supervisor-control-v1.jsonl");
        for frame in fixture.split_inclusive('\n') {
            let expected: serde_json::Value = serde_json::from_str(frame).unwrap();
            let encoded = match expected["type"].as_str().unwrap() {
                "hello" | "request" | "get_operation" => {
                    encode_frame(&decode_frame::<ClientMessage>(frame.as_bytes()).unwrap())
                }
                _ => encode_frame(&decode_frame::<ServerMessage>(frame.as_bytes()).unwrap()),
            }
            .unwrap();
            assert_eq!(encoded.last(), Some(&b'\n'));
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&encoded).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn selects_only_a_supported_protocol_version() {
        let supported_versions = ProtocolVersionRange {
            major: 1,
            minimum_minor: 0,
            maximum_minor: 2,
        };

        assert!(supported_versions.supports(PROTOCOL_VERSION));
        assert!(!supported_versions.supports(ProtocolVersion { major: 2, minor: 0 }));
        assert!(!supported_versions.supports(ProtocolVersion { major: 1, minor: 3 }));
    }

    #[test]
    fn serializes_messages_as_stable_json_shapes() {
        let message = ClientMessage::Request {
            request_id: Uuid::nil(),
            command: ControlCommand::Start,
            params: None,
        };

        let encoded = serde_json::to_value(message).expect("message serializes");
        assert_eq!(
            encoded,
            serde_json::json!({
                "type": "request",
                "request_id": "00000000-0000-0000-0000-000000000000",
                "command": "start"
            })
        );
    }

    #[test]
    fn local_import_is_a_distinct_command_with_a_required_source() {
        let operation_id = Uuid::from_u128(1);
        let params = serde_json::json!({
            "source": "speech-upstream",
            "bundle_sha256": "a".repeat(64),
            "packages": [{"id": "speech-upstream-model"}],
            "operation_id": operation_id,
        });
        let parsed = CommandParams::parse(ControlCommand::InstallLocalImport, Some(&params))
            .expect("valid import request");
        assert!(matches!(
            parsed,
            CommandParams::InstallLocalImport(InstallLocalImportParams { source, operation_id: Some(id), .. })
                if source == "speech-upstream" && id == operation_id
        ));
        assert_eq!(
            serde_json::to_value(ControlCommand::InstallLocalImport).unwrap(),
            "install_local_import"
        );
        assert!(
            CommandParams::parse(
                ControlCommand::InstallLocalImport,
                Some(&serde_json::json!({"packages": [{"id": "model"}]})),
            )
            .is_err()
        );
        for id in ["not-a-uuid", "00000000-0000-0000-0000-000000000000"] {
            let mut invalid = params.clone();
            invalid["operation_id"] = serde_json::json!(id);
            assert!(
                CommandParams::parse(ControlCommand::InstallLocalImport, Some(&invalid)).is_err()
            );
        }
    }

    #[test]
    fn round_trips_progress_and_operation_results() {
        let message = ServerMessage::OperationProgress {
            operation_id: Uuid::nil(),
            sequence: 3,
            state: OperationState::Running,
            percentage: Some(ProgressPercentage::try_from(50).expect("valid percentage")),
            message: Some("Starting runtime".to_owned()),
        };

        let encoded = encode_frame(&message).expect("message serializes");
        let decoded: ServerMessage = decode_frame(&encoded).expect("message deserializes");

        assert_eq!(decoded, message);
    }

    #[test]
    fn rejects_invalid_progress_percentages() {
        let mut frame = br#"{"type":"operation_progress","operation_id":"00000000-0000-0000-0000-000000000000","sequence":1,"state":"running","percentage":101,"message":null}"#.to_vec();
        frame.push(b'\n');
        assert!(matches!(
            decode_frame::<ServerMessage>(&frame),
            Err(FrameError::InvalidJson(_))
        ));
    }

    #[test]
    fn rejects_unterminated_or_multiple_frames() {
        assert!(matches!(
            decode_frame::<ServerMessage>(
                br#"{"type":"hello_accepted","selected_version":{"major":1,"minor":0}}"#
            ),
            Err(FrameError::InvalidFraming)
        ));
        assert!(matches!(
            decode_frame::<ServerMessage>(b"{}\n{}\n"),
            Err(FrameError::InvalidFraming)
        ));
    }
}
