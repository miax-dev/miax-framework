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
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlResponse {
    Status {
        runtime: RuntimeSnapshot,
        supervisor: SupervisorSnapshot,
    },
}

/// Both status layers: the runtime process and the supervisor's lifecycle
/// policy for it.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct StatusReport {
    pub runtime: RuntimeSnapshot,
    pub supervisor: SupervisorSnapshot,
}

impl From<StatusReport> for ControlResponse {
    fn from(report: StatusReport) -> Self {
        Self::Status {
            runtime: report.runtime,
            supervisor: report.supervisor,
        }
    }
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
    Succeeded { runtime: Option<RuntimeSnapshot> },
    Failed { error: ControlError },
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
}

#[cfg(test)]
mod tests {
    use super::*;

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
