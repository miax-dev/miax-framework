use miax_supervisor_protocol::ControlErrorCode;
use serde::Deserialize;
use std::fmt;
use std::io;
use std::path::PathBuf;

/// Error returned by the supervisor itself, either for a request or as the
/// failed result of an operation.
///
/// The code is kept as a string so codes added by newer supervisors (for
/// example `runtime_disabled`) are preserved even when this client does not
/// know them.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct RemoteError {
    pub code: String,
    #[serde(default)]
    pub message: String,
}

impl RemoteError {
    /// The code as a protocol-crate enum, when it is one this client knows.
    pub fn known_code(&self) -> Option<ControlErrorCode> {
        serde_json::from_value(serde_json::Value::String(self.code.clone())).ok()
    }

    pub fn is(&self, code: &str) -> bool {
        self.code == code
    }
}

impl fmt::Display for RemoteError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            write!(formatter, "supervisor error `{}`", self.code)
        } else {
            write!(formatter, "{} ({})", self.message, self.code)
        }
    }
}

impl std::error::Error for RemoteError {}

/// Errors surfaced by [`crate::SupervisorClient`], grouped so command-line
/// tools can present a friendly message for each case.
#[derive(Debug)]
pub enum ClientError {
    /// The socket does not exist or nothing is listening on it.
    NotRunning {
        socket_path: PathBuf,
        source: io::Error,
    },
    /// The socket cannot be opened by this user, or the supervisor closed the
    /// connection before accepting `hello` (its peer-authorization policy
    /// rejects unauthorized identities that way).
    PermissionDenied {
        socket_path: PathBuf,
        detail: String,
    },
    /// The supervisor and this client share no protocol version.
    ProtocolIncompatible {
        detail: String,
    },
    /// The supervisor rejected the request with a stable error code.
    Remote(RemoteError),
    /// Connecting or waiting for a reply took longer than configured.
    Timeout {
        socket_path: PathBuf,
        during: &'static str,
    },
    /// The connection dropped and could not be re-established within the
    /// configured reconnect attempts.
    ConnectionLost {
        socket_path: PathBuf,
        source: io::Error,
    },
    /// The supervisor sent a message this client cannot interpret.
    InvalidResponse(String),
    Io(io::Error),
}

impl ClientError {
    /// True for failures that may succeed after reconnecting, such as a
    /// supervisor restart or a dropped connection.
    pub fn is_transient(&self) -> bool {
        matches!(
            self,
            Self::NotRunning { .. } | Self::Timeout { .. } | Self::ConnectionLost { .. }
        )
    }

    pub fn remote(&self) -> Option<&RemoteError> {
        match self {
            Self::Remote(error) => Some(error),
            _ => None,
        }
    }
}

impl fmt::Display for ClientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotRunning { socket_path, .. } => write!(
                formatter,
                "the supervisor is not running (no control socket at {})",
                socket_path.display()
            ),
            Self::PermissionDenied {
                socket_path,
                detail,
            } => write!(
                formatter,
                "permission denied for supervisor control socket {}: {detail}",
                socket_path.display()
            ),
            Self::ProtocolIncompatible { detail } => write!(
                formatter,
                "this client is not compatible with the running supervisor: {detail}"
            ),
            Self::Remote(error) => error.fmt(formatter),
            Self::Timeout {
                socket_path,
                during,
            } => write!(
                formatter,
                "timed out while {during} (supervisor socket {})",
                socket_path.display()
            ),
            Self::ConnectionLost {
                socket_path,
                source,
            } => write!(
                formatter,
                "lost the connection to the supervisor at {}: {source}",
                socket_path.display()
            ),
            Self::InvalidResponse(detail) => {
                write!(
                    formatter,
                    "unexpected message from the supervisor: {detail}"
                )
            }
            Self::Io(error) => write!(formatter, "supervisor control I/O error: {error}"),
        }
    }
}

impl std::error::Error for ClientError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::NotRunning { source, .. } | Self::ConnectionLost { source, .. } => Some(source),
            Self::Remote(error) => Some(error),
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<RemoteError> for ClientError {
    fn from(error: RemoteError) -> Self {
        Self::Remote(error)
    }
}
