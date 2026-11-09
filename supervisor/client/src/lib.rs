//! Async control client for the MIAX supervisor's Unix-domain socket.
//!
//! The client speaks the protocol in `docs/supervisor-protocol.md`: it sends
//! `hello`, negotiates a version, then exchanges request/response frames.
//! Commands are addressed by name, so commands added to newer supervisors work
//! through [`SupervisorClient::request`] without client changes.
//!
//! ```no_run
//! use miax_supervisor_client::{ClientError, SupervisorClient};
//!
//! # async fn example() -> Result<(), ClientError> {
//! let mut client = SupervisorClient::connect("/path/to/supervisor.sock").await?;
//!
//! let status = client.status().await?;
//! if let Some(runtime) = status.view().runtime {
//!     println!("runtime: {:?}", runtime.state);
//! }
//!
//! let result = client
//!     .start()
//!     .await?
//!     .wait_with_progress(|progress| {
//!         println!("{}", progress.message.as_deref().unwrap_or(&progress.state));
//!     })
//!     .await?
//!     .into_result()?;
//! println!("started: {result}");
//! # Ok(())
//! # }
//! ```
//!
//! Errors are grouped in [`ClientError`] (supervisor not running, permission
//! denied, protocol incompatibility, remote error code, timeout, connection
//! lost) so callers can present a clear message. Requests are retried after a
//! dropped connection with the same request ID, which the supervisor treats as
//! the same request; accepted operations are resumed with `get_operation`.

#![cfg(unix)]

mod error;
mod operation;
mod status;

pub use error::{ClientError, RemoteError};
pub use miax_supervisor_protocol::{PackageSpec, ProtocolVersion};
pub use operation::{
    Operation, OperationEvent, OperationProgress, OperationResult, OperationStatus,
};
pub use status::{
    PackagesStatusView, RecoveryView, RuntimeStatusView, Status, StatusView, SupervisorStatusView,
};

use miax_supervisor_protocol::{
    ClientMessage, PROTOCOL_VERSION, ProtocolVersionRange, decode_frame, encode_frame,
};
use operation::PushedEvent;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::collections::{HashMap, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use uuid::Uuid;

const MAX_FRAME_LENGTH: u64 = 64 * 1024;

/// Protocol versions this client can speak.
pub const SUPPORTED_VERSIONS: ProtocolVersionRange = ProtocolVersionRange {
    major: PROTOCOL_VERSION.major,
    minimum_minor: 0,
    maximum_minor: PROTOCOL_VERSION.minor,
};

/// Command names defined by the protocol contract. Any other name can be sent
/// with [`SupervisorClient::request`].
pub mod commands {
    pub const STATUS: &str = "status";
    pub const START: &str = "start";
    pub const STOP: &str = "stop";
    pub const RESTART: &str = "restart";
    pub const ENABLE: &str = "enable";
    pub const DISABLE: &str = "disable";
    pub const REPAIR: &str = "repair";
    pub const LIST_PACKAGES: &str = "list_packages";
    pub const CHECK_UPDATES: &str = "check_updates";
    pub const INSTALL: &str = "install";
    pub const UPDATE: &str = "update";
    pub const REMOVE: &str = "remove";
    pub const ROLLBACK: &str = "rollback";
    pub const CANCEL_OPERATION: &str = "cancel_operation";
}

#[derive(Clone, Debug)]
pub struct ClientOptions {
    /// Limit for opening the socket and completing `hello`.
    pub connect_timeout: Duration,
    /// Limit for each reply after a request is sent.
    pub request_timeout: Duration,
    /// Interval between `get_operation` polls while an operation runs.
    pub poll_interval: Duration,
    /// Reconnect attempts after a dropped connection, per request.
    pub reconnect_attempts: u32,
    pub reconnect_initial_delay: Duration,
    pub reconnect_max_delay: Duration,
}

impl Default for ClientOptions {
    fn default() -> Self {
        Self {
            connect_timeout: Duration::from_secs(5),
            request_timeout: Duration::from_secs(30),
            poll_interval: Duration::from_millis(250),
            reconnect_attempts: 32,
            reconnect_initial_delay: Duration::from_millis(200),
            reconnect_max_delay: Duration::from_secs(5),
        }
    }
}

/// Reply to a command: an immediate response or an accepted operation.
pub enum Reply<'c> {
    Response(Value),
    Operation(Operation<'c>),
}

pub struct SupervisorClient {
    socket_path: PathBuf,
    options: ClientOptions,
    connection: Option<Connection>,
    pushed: HashMap<Uuid, VecDeque<PushedEvent>>,
}

impl SupervisorClient {
    /// Connects with default options. Fails immediately (without retrying)
    /// when the supervisor is not running.
    pub async fn connect(socket_path: impl AsRef<Path>) -> Result<Self, ClientError> {
        Self::connect_with(socket_path, ClientOptions::default()).await
    }

    pub async fn connect_with(
        socket_path: impl AsRef<Path>,
        options: ClientOptions,
    ) -> Result<Self, ClientError> {
        let mut client = Self {
            socket_path: socket_path.as_ref().to_path_buf(),
            options,
            connection: None,
            pushed: HashMap::new(),
        };
        client.connection = Some(Connection::open(&client.socket_path, &client.options).await?);
        Ok(client)
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn options(&self) -> &ClientOptions {
        &self.options
    }

    /// Version selected for the current connection, if connected.
    pub fn protocol_version(&self) -> Option<ProtocolVersion> {
        self.connection
            .as_ref()
            .map(|connection| connection.version)
    }

    pub async fn status(&mut self) -> Result<Status, ClientError> {
        match self.request(commands::STATUS, None).await? {
            Reply::Response(response) => Ok(Status::new(response)),
            Reply::Operation(_) => Err(ClientError::InvalidResponse(
                "status returned an operation".to_owned(),
            )),
        }
    }

    pub async fn start(&mut self) -> Result<Operation<'_>, ClientError> {
        self.operation_command(commands::START, None).await
    }

    pub async fn stop(&mut self) -> Result<Operation<'_>, ClientError> {
        self.operation_command(commands::STOP, None).await
    }

    pub async fn restart(&mut self) -> Result<Operation<'_>, ClientError> {
        self.operation_command(commands::RESTART, None).await
    }

    pub async fn enable(&mut self) -> Result<Reply<'_>, ClientError> {
        self.request(commands::ENABLE, None).await
    }

    pub async fn disable(&mut self) -> Result<Reply<'_>, ClientError> {
        self.request(commands::DISABLE, None).await
    }

    pub async fn repair(&mut self) -> Result<Reply<'_>, ClientError> {
        self.request(commands::REPAIR, None).await
    }

    /// Installed and detected packages: the raw `packages` response
    /// (`{"kind":"packages","packages":[...],"catalog":...}`).
    pub async fn list_packages(&mut self) -> Result<Value, ClientError> {
        self.response_command(commands::LIST_PACKAGES, None).await
    }

    /// Fetches and verifies the catalog and returns the raw `updates` response
    /// (`{"kind":"updates","channel":...,"updates":[...],...}`). `channel`
    /// overrides the configured channel.
    pub async fn check_updates(&mut self, channel: Option<&str>) -> Result<Value, ClientError> {
        let params = channel.map(|channel| serde_json::json!({ "channel": channel }));
        self.response_command(commands::CHECK_UPDATES, params).await
    }

    /// Installs packages and their dependencies.
    pub async fn install(
        &mut self,
        packages: Vec<PackageSpec>,
        channel: Option<&str>,
    ) -> Result<Operation<'_>, ClientError> {
        let mut params = serde_json::json!({ "packages": packages });
        if let Some(channel) = channel {
            params["channel"] = Value::from(channel);
        }
        self.operation_command(commands::INSTALL, Some(params))
            .await
    }

    /// Updates the given installed packages, or every installed package when
    /// `packages` is `None`.
    pub async fn update(
        &mut self,
        packages: Option<Vec<String>>,
        channel: Option<&str>,
    ) -> Result<Operation<'_>, ClientError> {
        let mut params = Map::new();
        if let Some(packages) = packages {
            params.insert("packages".to_owned(), Value::from(packages));
        }
        if let Some(channel) = channel {
            params.insert("channel".to_owned(), Value::from(channel));
        }
        self.operation_command(commands::UPDATE, Some(Value::Object(params)))
            .await
    }

    pub async fn remove(&mut self, id: &str) -> Result<Operation<'_>, ClientError> {
        self.operation_command(commands::REMOVE, Some(serde_json::json!({ "id": id })))
            .await
    }

    /// Switches a package back to its previous installed version.
    pub async fn rollback(&mut self, id: &str) -> Result<Operation<'_>, ClientError> {
        self.operation_command(commands::ROLLBACK, Some(serde_json::json!({ "id": id })))
            .await
    }

    pub async fn cancel_operation(&mut self, id: Uuid) -> Result<Value, ClientError> {
        self.response_command(
            commands::CANCEL_OPERATION,
            Some(serde_json::json!({"id": id})),
        )
        .await
    }

    async fn response_command(
        &mut self,
        command: &str,
        params: Option<Value>,
    ) -> Result<Value, ClientError> {
        match self.request(command, params).await? {
            Reply::Response(response) => Ok(response),
            Reply::Operation(_) => Err(ClientError::InvalidResponse(format!(
                "{command} returned an operation"
            ))),
        }
    }

    /// Sends any command with a fresh request ID. `params`, when given, is sent
    /// as the request's `params` member.
    pub async fn request(
        &mut self,
        command: &str,
        params: Option<Value>,
    ) -> Result<Reply<'_>, ClientError> {
        self.request_with_id(Uuid::new_v4(), command, params).await
    }

    /// Sends a command with a caller-chosen request ID. Re-sending the same ID
    /// and command refers to the same request on the supervisor, so a caller
    /// may retry safely after an error.
    pub async fn request_with_id(
        &mut self,
        request_id: Uuid,
        command: &str,
        params: Option<Value>,
    ) -> Result<Reply<'_>, ClientError> {
        match self.send_request(request_id, command, params).await? {
            Incoming::Response { response, .. } => Ok(Reply::Response(response)),
            Incoming::RequestAccepted { operation_id, .. } => Ok(Reply::Operation(Operation::new(
                self,
                operation_id,
                Some(request_id),
            ))),
            Incoming::Error { error, .. } => Err(ClientError::Remote(error)),
            other => Err(unexpected(&other)),
        }
    }

    /// Returns the current state of an operation, reconnecting if needed.
    pub async fn get_operation(
        &mut self,
        operation_id: Uuid,
    ) -> Result<OperationStatus, ClientError> {
        let request_id = Uuid::new_v4();
        let message = ClientMessage::GetOperation {
            request_id,
            operation_id,
        };
        let message = serde_json::to_value(message)
            .map_err(|error| ClientError::Io(io::Error::other(error)))?;
        match self.exchange(&message, request_id).await? {
            Incoming::Operation { operation, .. } => Ok(operation),
            Incoming::Error { error, .. } => Err(ClientError::Remote(error)),
            other => Err(unexpected(&other)),
        }
    }

    /// Handle for an operation accepted earlier, for example by another
    /// process or before this client restarted.
    pub fn resume_operation(&mut self, operation_id: Uuid) -> Operation<'_> {
        Operation::new(self, operation_id, None)
    }

    /// Sends a command expected to be long-running; an immediate response is
    /// returned as an already finished operation.
    async fn operation_command(
        &mut self,
        command: &str,
        params: Option<Value>,
    ) -> Result<Operation<'_>, ClientError> {
        let request_id = Uuid::new_v4();
        match self.send_request(request_id, command, params).await? {
            Incoming::RequestAccepted { operation_id, .. } => {
                Ok(Operation::new(self, operation_id, Some(request_id)))
            }
            Incoming::Response { response, .. } => Ok(Operation::completed(
                self,
                request_id,
                OperationResult::Succeeded(response),
            )),
            Incoming::Error { error, .. } => Err(ClientError::Remote(error)),
            other => Err(unexpected(&other)),
        }
    }

    async fn send_request(
        &mut self,
        request_id: Uuid,
        command: &str,
        params: Option<Value>,
    ) -> Result<Incoming, ClientError> {
        let mut message = Map::new();
        message.insert("type".to_owned(), Value::from("request"));
        message.insert("request_id".to_owned(), Value::from(request_id.to_string()));
        message.insert("command".to_owned(), Value::from(command));
        if let Some(params) = params
            && !params.is_null()
        {
            message.insert("params".to_owned(), params);
        }
        self.exchange(&Value::Object(message), request_id).await
    }

    pub(crate) fn take_pushed(&mut self, operation_id: Uuid) -> Vec<PushedEvent> {
        self.pushed
            .remove(&operation_id)
            .map(Vec::from)
            .unwrap_or_default()
    }

    /// Waits up to `wait` for an event pushed for `operation_id`. Without a
    /// connection, or when it fails, this just waits; the next request
    /// reconnects.
    pub(crate) async fn wait_pushed(&mut self, operation_id: Uuid, wait: Duration) {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            if self
                .pushed
                .get(&operation_id)
                .is_some_and(|events| !events.is_empty())
            {
                return;
            }
            let Some(connection) = self.connection.as_mut() else {
                tokio::time::sleep_until(deadline).await;
                return;
            };
            match tokio::time::timeout_at(deadline, connection.read()).await {
                Err(_) => return,
                Ok(Ok(Incoming::Error {
                    request_id: None, ..
                })) => self.connection = None,
                Ok(Ok(incoming)) => {
                    if stash_pushed(incoming, &mut self.pushed).is_err() {
                        self.connection = None;
                    }
                }
                Ok(Err(_)) => self.connection = None,
            }
        }
    }

    /// Sends a request and waits for its reply, reconnecting with backoff and
    /// re-sending the same frame (and request ID) after transient failures.
    async fn exchange(
        &mut self,
        message: &Value,
        request_id: Uuid,
    ) -> Result<Incoming, ClientError> {
        let frame =
            encode_frame(message).map_err(|error| ClientError::Io(io::Error::other(error)))?;
        let mut attempt = 0;
        loop {
            let result = match self.connection.as_mut() {
                Some(connection) => {
                    connection
                        .round_trip(
                            &frame,
                            request_id,
                            &self.socket_path,
                            self.options.request_timeout,
                            &mut self.pushed,
                        )
                        .await
                }
                None => match Connection::open(&self.socket_path, &self.options).await {
                    Ok(connection) => {
                        self.connection = Some(connection);
                        continue;
                    }
                    Err(error) => Err(error),
                },
            };

            match result {
                Ok(Incoming::Error {
                    request_id: None,
                    error,
                }) => {
                    // Connection-level errors are followed by the server closing the socket.
                    self.connection = None;
                    return Err(ClientError::Remote(error));
                }
                Ok(incoming) => return Ok(incoming),
                Err(error) if error.is_transient() && attempt < self.options.reconnect_attempts => {
                    self.connection = None;
                    attempt += 1;
                    tokio::time::sleep(self.backoff(attempt)).await;
                }
                Err(error) => {
                    if error.is_transient() || matches!(error, ClientError::InvalidResponse(_)) {
                        self.connection = None;
                    }
                    return Err(error);
                }
            }
        }
    }

    fn backoff(&self, attempt: u32) -> Duration {
        let factor = 1u32 << attempt.saturating_sub(1).min(16);
        self.options
            .reconnect_initial_delay
            .saturating_mul(factor)
            .min(self.options.reconnect_max_delay)
    }
}

struct Connection {
    reader: BufReader<OwnedReadHalf>,
    writer: OwnedWriteHalf,
    version: ProtocolVersion,
    partial: Vec<u8>,
}

impl Connection {
    async fn open(socket_path: &Path, options: &ClientOptions) -> Result<Self, ClientError> {
        let timeout = |during| ClientError::Timeout {
            socket_path: socket_path.to_path_buf(),
            during,
        };
        let stream =
            tokio::time::timeout(options.connect_timeout, UnixStream::connect(socket_path))
                .await
                .map_err(|_| timeout("connecting to the supervisor"))?
                .map_err(|error| connect_error(socket_path, error))?;
        let (reader, writer) = stream.into_split();
        let mut connection = Self {
            reader: BufReader::new(reader),
            writer,
            version: PROTOCOL_VERSION,
            partial: Vec::new(),
        };

        tokio::time::timeout(options.connect_timeout, connection.hello(socket_path))
            .await
            .map_err(|_| timeout("negotiating the control protocol"))??;
        Ok(connection)
    }

    async fn hello(&mut self, socket_path: &Path) -> Result<(), ClientError> {
        let hello = encode_frame(&ClientMessage::Hello {
            supported_versions: SUPPORTED_VERSIONS,
        })
        .map_err(|error| ClientError::Io(io::Error::other(error)))?;
        let rejected = |detail: String| ClientError::PermissionDenied {
            socket_path: socket_path.to_path_buf(),
            detail,
        };

        if let Err(error) = self.writer.write_all(&hello).await {
            return Err(match error.kind() {
                io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset => rejected(
                    "the supervisor closed the connection; this user may not be authorized"
                        .to_owned(),
                ),
                _ => ClientError::Io(error),
            });
        }

        let incoming = match self.read().await {
            Ok(incoming) => incoming,
            Err(ReadError::Closed(_)) => {
                return Err(rejected(
                    "the supervisor closed the connection before accepting it; this user may not be authorized"
                        .to_owned(),
                ));
            }
            Err(ReadError::Invalid(detail)) => return Err(ClientError::InvalidResponse(detail)),
        };

        match incoming {
            Incoming::HelloAccepted { selected_version } => {
                if !SUPPORTED_VERSIONS.supports(selected_version) {
                    return Err(ClientError::ProtocolIncompatible {
                        detail: format!(
                            "supervisor selected protocol {}.{}, but this client supports {}.{}-{}.{}",
                            selected_version.major,
                            selected_version.minor,
                            SUPPORTED_VERSIONS.major,
                            SUPPORTED_VERSIONS.minimum_minor,
                            SUPPORTED_VERSIONS.major,
                            SUPPORTED_VERSIONS.maximum_minor,
                        ),
                    });
                }
                self.version = selected_version;
                Ok(())
            }
            Incoming::Error { error, .. } if error.is("protocol_mismatch") => {
                Err(ClientError::ProtocolIncompatible {
                    detail: format!(
                        "{} (this client supports protocol {}.{}-{}.{})",
                        error.message,
                        SUPPORTED_VERSIONS.major,
                        SUPPORTED_VERSIONS.minimum_minor,
                        SUPPORTED_VERSIONS.major,
                        SUPPORTED_VERSIONS.maximum_minor,
                    ),
                })
            }
            Incoming::Error { error, .. } => Err(ClientError::Remote(error)),
            other => Err(unexpected(&other)),
        }
    }

    async fn round_trip(
        &mut self,
        frame: &[u8],
        request_id: Uuid,
        socket_path: &Path,
        timeout: Duration,
        pushed: &mut HashMap<Uuid, VecDeque<PushedEvent>>,
    ) -> Result<Incoming, ClientError> {
        let lost = |source: io::Error| ClientError::ConnectionLost {
            socket_path: socket_path.to_path_buf(),
            source,
        };
        self.writer.write_all(frame).await.map_err(lost)?;

        let wait = async {
            loop {
                let incoming = match self.read().await {
                    Ok(incoming) => incoming,
                    Err(ReadError::Closed(source)) => return Err(lost(source)),
                    Err(ReadError::Invalid(detail)) => {
                        return Err(ClientError::InvalidResponse(detail));
                    }
                };
                if incoming.request_id() == Some(request_id)
                    || matches!(
                        incoming,
                        Incoming::Error {
                            request_id: None,
                            ..
                        }
                    )
                {
                    return Ok(incoming);
                }
                stash_pushed(incoming, pushed)?;
            }
        };

        tokio::time::timeout(timeout, wait)
            .await
            .map_err(|_| ClientError::Timeout {
                socket_path: socket_path.to_path_buf(),
                during: "waiting for the supervisor to reply",
            })?
    }

    /// Reads one frame. Cancel-safe: a partially read frame is kept in
    /// `partial` and completed by the next call.
    async fn read(&mut self) -> Result<Incoming, ReadError> {
        let limit = MAX_FRAME_LENGTH.saturating_sub(self.partial.len() as u64);
        let read = (&mut self.reader)
            .take(limit)
            .read_until(b'\n', &mut self.partial)
            .await;
        let frame = std::mem::take(&mut self.partial);
        read.map_err(ReadError::Closed)?;
        let length = frame.len();
        if length == 0 {
            return Err(ReadError::Closed(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the supervisor closed the connection",
            )));
        }
        if frame.last() != Some(&b'\n') {
            if length as u64 >= MAX_FRAME_LENGTH {
                return Err(ReadError::Invalid(
                    "frame exceeds the size limit".to_owned(),
                ));
            }
            return Err(ReadError::Closed(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the supervisor closed the connection mid-frame",
            )));
        }

        decode_frame::<Wire>(&frame)
            .map(Incoming::from)
            .map_err(|error| ReadError::Invalid(error.to_string()))
    }
}

/// Keeps pushed operation events for the matching [`Operation`] handle; other
/// unsolicited frames are ignored.
fn stash_pushed(
    incoming: Incoming,
    pushed: &mut HashMap<Uuid, VecDeque<PushedEvent>>,
) -> Result<(), ClientError> {
    match incoming {
        Incoming::Progress {
            operation_id,
            progress,
        } => pushed
            .entry(operation_id)
            .or_default()
            .push_back(PushedEvent::Progress(progress)),
        Incoming::Finished {
            operation_id,
            result,
        } => {
            let result = OperationResult::from_wire(result)?;
            pushed
                .entry(operation_id)
                .or_default()
                .push_back(PushedEvent::Finished(result));
        }
        _ => {}
    }
    Ok(())
}

enum ReadError {
    Closed(io::Error),
    Invalid(String),
}

fn connect_error(socket_path: &Path, error: io::Error) -> ClientError {
    match error.kind() {
        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused => ClientError::NotRunning {
            socket_path: socket_path.to_path_buf(),
            source: error,
        },
        io::ErrorKind::PermissionDenied => ClientError::PermissionDenied {
            socket_path: socket_path.to_path_buf(),
            detail: error.to_string(),
        },
        _ => ClientError::Io(error),
    }
}

fn unexpected(incoming: &Incoming) -> ClientError {
    ClientError::InvalidResponse(format!("unexpected {} message", incoming.kind()))
}

/// Server messages decoded tolerantly: payloads whose shape may grow are kept
/// as JSON and unknown message types are ignored.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Wire {
    HelloAccepted {
        selected_version: ProtocolVersion,
    },
    RequestAccepted {
        request_id: Uuid,
        operation_id: Uuid,
    },
    Response {
        request_id: Uuid,
        response: Value,
    },
    Operation {
        request_id: Uuid,
        operation: OperationStatus,
    },
    OperationProgress {
        operation_id: Uuid,
        sequence: u64,
        state: String,
        #[serde(default)]
        percentage: Option<u8>,
        #[serde(default)]
        message: Option<String>,
    },
    OperationFinished {
        operation_id: Uuid,
        result: Value,
    },
    Error {
        #[serde(default)]
        request_id: Option<Uuid>,
        error: RemoteError,
    },
    #[serde(other)]
    Unknown,
}

enum Incoming {
    HelloAccepted {
        selected_version: ProtocolVersion,
    },
    RequestAccepted {
        request_id: Uuid,
        operation_id: Uuid,
    },
    Response {
        request_id: Uuid,
        response: Value,
    },
    Operation {
        request_id: Uuid,
        operation: OperationStatus,
    },
    Progress {
        operation_id: Uuid,
        progress: OperationProgress,
    },
    Finished {
        operation_id: Uuid,
        result: Value,
    },
    Error {
        request_id: Option<Uuid>,
        error: RemoteError,
    },
    Unknown,
}

impl Incoming {
    fn request_id(&self) -> Option<Uuid> {
        match self {
            Self::RequestAccepted { request_id, .. }
            | Self::Response { request_id, .. }
            | Self::Operation { request_id, .. } => Some(*request_id),
            Self::Error { request_id, .. } => *request_id,
            _ => None,
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::HelloAccepted { .. } => "hello_accepted",
            Self::RequestAccepted { .. } => "request_accepted",
            Self::Response { .. } => "response",
            Self::Operation { .. } => "operation",
            Self::Progress { .. } => "operation_progress",
            Self::Finished { .. } => "operation_finished",
            Self::Error { .. } => "error",
            Self::Unknown => "unknown",
        }
    }
}

impl From<Wire> for Incoming {
    fn from(wire: Wire) -> Self {
        match wire {
            Wire::HelloAccepted { selected_version } => Self::HelloAccepted { selected_version },
            Wire::RequestAccepted {
                request_id,
                operation_id,
            } => Self::RequestAccepted {
                request_id,
                operation_id,
            },
            Wire::Response {
                request_id,
                response,
            } => Self::Response {
                request_id,
                response,
            },
            Wire::Operation {
                request_id,
                operation,
            } => Self::Operation {
                request_id,
                operation,
            },
            Wire::OperationProgress {
                operation_id,
                sequence,
                state,
                percentage,
                message,
            } => Self::Progress {
                operation_id,
                progress: OperationProgress {
                    sequence,
                    state,
                    percentage,
                    message,
                },
            },
            Wire::OperationFinished {
                operation_id,
                result,
            } => Self::Finished {
                operation_id,
                result,
            },
            Wire::Error { request_id, error } => Self::Error { request_id, error },
            Wire::Unknown => Self::Unknown,
        }
    }
}
