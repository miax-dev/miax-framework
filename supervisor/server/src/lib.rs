#![cfg(unix)]

use miax_supervisor_protocol::{
    ClientMessage, CommandParams, ControlCommand, ControlError, ControlErrorCode, ControlResponse,
    OperationSnapshot, PROTOCOL_VERSION, ServerMessage, StatusReport, decode_frame, encode_frame,
};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};
use uuid::Uuid;

const MAX_FRAME_LENGTH: usize = 64 * 1024;
const READ_POLL_INTERVAL: Duration = Duration::from_millis(25);
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(20);
/// How long a frame write may wait for a slow client before the connection is
/// dropped.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PeerCredentials {
    pub user_id: u32,
    pub group_id: u32,
}

pub trait RuntimeController: Send + Sync + 'static {
    fn status(&self) -> Result<StatusReport, ControlError>;

    /// Answer a command that is not an operation (see
    /// [`ControlCommand::is_operation`]). The default answers `status` and
    /// rejects the others as unsupported.
    fn respond(
        &self,
        command: ControlCommand,
        _params: &CommandParams,
    ) -> Result<ControlResponse, ControlError> {
        match command {
            ControlCommand::Status => self.status().map(ControlResponse::from),
            _ => Err(ControlError {
                code: ControlErrorCode::UnsupportedCommand,
                message: format!("{} is not supported by this supervisor", command.name()),
            }),
        }
    }

    /// Accept the operation independently of the client connection and return
    /// its stable ID so it can continue after that connection closes.
    fn start_operation(
        &self,
        command: ControlCommand,
        params: CommandParams,
    ) -> Result<Uuid, ControlError>;

    fn get_operation(&self, operation_id: Uuid) -> Result<OperationSnapshot, ControlError>;
}

#[derive(Clone)]
struct RequestRecord {
    command: ControlCommand,
    params: Option<serde_json::Value>,
    operation_id: Option<Uuid>,
}

impl RequestRecord {
    fn matches(&self, command: ControlCommand, params: &Option<serde_json::Value>) -> bool {
        self.command == command && normalized(&self.params) == normalized(params)
    }
}

fn normalized(params: &Option<serde_json::Value>) -> Option<&serde_json::Value> {
    params.as_ref().filter(|value| !value.is_null())
}

/// Operations started on one connection whose progress is pushed to it, with
/// the last sequence sent.
type Watched = HashMap<Uuid, u64>;

pub struct UnixControlServer {
    listener: UnixListener,
    socket_path: PathBuf,
    socket_identity: (u64, u64),
    _instance_lock: File,
    socket_mode: u32,
    controller: Arc<dyn RuntimeController>,
    authorize_peer: Arc<dyn Fn(PeerCredentials) -> bool + Send + Sync>,
}

impl UnixControlServer {
    pub fn bind(
        socket_path: impl AsRef<Path>,
        socket_mode: u32,
        controller: Arc<dyn RuntimeController>,
        authorize_peer: impl Fn(PeerCredentials) -> bool + Send + Sync + 'static,
    ) -> io::Result<Self> {
        let socket_path = socket_path.as_ref().to_path_buf();
        let lock_path = path_with_suffix(&socket_path, ".lock");
        let instance_lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(lock_path)?;
        instance_lock.set_permissions(fs::Permissions::from_mode(0o600))?;
        lock_instance(&instance_lock)?;
        remove_stale_socket(&socket_path)?;

        let listener = UnixListener::bind(&socket_path)?;
        fs::set_permissions(
            &socket_path,
            fs::Permissions::from_mode(socket_mode & 0o777),
        )?;
        listener.set_nonblocking(true)?;
        let metadata = fs::symlink_metadata(&socket_path)?;

        Ok(Self {
            listener,
            socket_path,
            socket_identity: (metadata.dev(), metadata.ino()),
            _instance_lock: instance_lock,
            socket_mode,
            controller,
            authorize_peer: Arc::new(authorize_peer),
        })
    }

    pub fn socket_mode(&self) -> u32 {
        self.socket_mode & 0o777
    }

    pub fn run(self, shutdown: mpsc::Receiver<()>) -> io::Result<()> {
        let stopping = Arc::new(AtomicBool::new(false));
        let requests = Arc::new(Mutex::new(HashMap::<Uuid, RequestRecord>::new()));
        let mut connections = Vec::new();

        loop {
            match shutdown.try_recv() {
                Ok(()) | Err(mpsc::TryRecvError::Disconnected) => break,
                Err(mpsc::TryRecvError::Empty) => {}
            }

            match self.listener.accept() {
                Ok((stream, _)) => {
                    let controller = Arc::clone(&self.controller);
                    let authorize_peer = Arc::clone(&self.authorize_peer);
                    let requests = Arc::clone(&requests);
                    let stopping = Arc::clone(&stopping);
                    stream.set_nonblocking(true)?;

                    connections.push(thread::spawn(move || {
                        if let Err(error) =
                            serve_connection(stream, controller, authorize_peer, requests, stopping)
                        {
                            eprintln!("supervisor control connection ended: {error}");
                        }
                    }));
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(ACCEPT_POLL_INTERVAL);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => {
                    stopping.store(true, Ordering::SeqCst);
                    join_connections(connections)?;
                    return Err(error);
                }
            }
        }

        stopping.store(true, Ordering::SeqCst);
        join_connections(connections)
    }
}

impl Drop for UnixControlServer {
    fn drop(&mut self) {
        if let Ok(metadata) = fs::symlink_metadata(&self.socket_path)
            && metadata.file_type().is_socket()
            && (metadata.dev(), metadata.ino()) == self.socket_identity
            && let Err(error) = fs::remove_file(&self.socket_path)
        {
            eprintln!("could not remove supervisor control socket: {error}");
        }
    }
}

fn join_connections(connections: Vec<thread::JoinHandle<()>>) -> io::Result<()> {
    for connection in connections {
        connection
            .join()
            .map_err(|_| io::Error::other("control connection thread panicked"))?;
    }
    Ok(())
}

fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("control"));
    name.push(suffix);
    path.with_file_name(name)
}

fn lock_instance(file: &File) -> io::Result<()> {
    // The lock file is deliberately retained after shutdown; unlinking it could
    // let another process lock a different inode while a waiter still holds it.
    let result = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if result == 0 {
        return Ok(());
    }

    let error = io::Error::last_os_error();
    if error.kind() == io::ErrorKind::WouldBlock {
        Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            "another supervisor owns the control-server lock",
        ))
    } else {
        Err(error)
    }
}

fn remove_stale_socket(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => match UnixStream::connect(path) {
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "a supervisor is already listening on this socket",
            )),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                ) =>
            {
                fs::remove_file(path)
            }
            Err(error) => Err(error),
        },
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "the control socket path exists and is not a Unix socket",
        )),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn serve_connection(
    mut stream: UnixStream,
    controller: Arc<dyn RuntimeController>,
    authorize_peer: Arc<dyn Fn(PeerCredentials) -> bool + Send + Sync>,
    requests: Arc<Mutex<HashMap<Uuid, RequestRecord>>>,
    stopping: Arc<AtomicBool>,
) -> io::Result<()> {
    let peer = peer_credentials(&stream)?;
    if !authorize_peer(peer) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "control client is not authorized",
        ));
    }

    let mut input = Vec::new();
    let hello = loop {
        if stopping.load(Ordering::SeqCst) {
            return Ok(());
        }
        match read_frame(&mut stream, &mut input)? {
            FrameRead::Frame(frame) => break frame,
            FrameRead::Pending => thread::sleep(READ_POLL_INTERVAL),
            FrameRead::Eof => return Ok(()),
        }
    };

    let message = match decode_frame::<ClientMessage>(&hello) {
        Ok(message) => message,
        Err(_) => {
            send_error(
                &mut stream,
                None,
                ControlErrorCode::InvalidRequest,
                "invalid hello frame",
            )?;
            return Ok(());
        }
    };
    let ClientMessage::Hello { supported_versions } = message else {
        send_error(
            &mut stream,
            None,
            ControlErrorCode::InvalidRequest,
            "the first message must be hello",
        )?;
        return Ok(());
    };

    if !supported_versions.supports(PROTOCOL_VERSION) {
        send_error(
            &mut stream,
            None,
            ControlErrorCode::ProtocolMismatch,
            "no compatible control protocol version",
        )?;
        return Ok(());
    }

    send_message(
        &mut stream,
        &ServerMessage::HelloAccepted {
            selected_version: PROTOCOL_VERSION,
        },
    )?;

    let mut watched = Watched::new();
    while !stopping.load(Ordering::SeqCst) {
        match read_frame(&mut stream, &mut input)? {
            FrameRead::Frame(frame) => {
                let message = match decode_frame::<ClientMessage>(&frame) {
                    Ok(message) => message,
                    Err(_) => {
                        send_error(
                            &mut stream,
                            None,
                            ControlErrorCode::InvalidRequest,
                            "invalid control request frame",
                        )?;
                        return Ok(());
                    }
                };
                if !handle_message(&mut stream, message, &controller, &requests, &mut watched)? {
                    return Ok(());
                }
                push_progress(&mut stream, &controller, &mut watched)?;
            }
            FrameRead::Pending => {
                push_progress(&mut stream, &controller, &mut watched)?;
                thread::sleep(READ_POLL_INTERVAL);
            }
            FrameRead::Eof => return Ok(()),
        }
    }

    Ok(())
}

/// Push `operation_progress` for new snapshots of watched operations and
/// `operation_finished` once they complete. Clients may still poll with
/// `get_operation`, for example after reconnecting.
fn push_progress(
    stream: &mut UnixStream,
    controller: &Arc<dyn RuntimeController>,
    watched: &mut Watched,
) -> io::Result<()> {
    if watched.is_empty() {
        return Ok(());
    }
    let mut done = Vec::new();
    for (operation_id, sent) in watched.iter_mut() {
        let snapshot = match controller.get_operation(*operation_id) {
            Ok(snapshot) => snapshot,
            Err(_) => {
                done.push(*operation_id);
                continue;
            }
        };
        if let Some(result) = snapshot.result {
            send_message(
                stream,
                &ServerMessage::OperationFinished {
                    operation_id: *operation_id,
                    result,
                },
            )?;
            done.push(*operation_id);
        } else if snapshot.sequence > *sent {
            *sent = snapshot.sequence;
            send_message(
                stream,
                &ServerMessage::OperationProgress {
                    operation_id: *operation_id,
                    sequence: snapshot.sequence,
                    state: snapshot.state,
                    percentage: snapshot.percentage,
                    message: snapshot.message,
                },
            )?;
        }
    }
    for operation_id in done {
        watched.remove(&operation_id);
    }
    Ok(())
}

enum FrameRead {
    Frame(Vec<u8>),
    Pending,
    Eof,
}

fn read_frame(stream: &mut UnixStream, buffered: &mut Vec<u8>) -> io::Result<FrameRead> {
    if let Some(newline) = buffered.iter().position(|byte| *byte == b'\n') {
        let frame_length = newline + 1;
        if frame_length > MAX_FRAME_LENGTH {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "control frame exceeds the configured size limit",
            ));
        }
        return Ok(FrameRead::Frame(buffered.drain(..frame_length).collect()));
    }
    if buffered.len() >= MAX_FRAME_LENGTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "control frame exceeds the configured size limit",
        ));
    }

    let mut chunk = [0; 4096];
    match stream.read(&mut chunk) {
        Ok(0) if buffered.is_empty() => Ok(FrameRead::Eof),
        Ok(0) => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "control client closed before terminating its frame",
        )),
        Ok(length) => {
            buffered.extend_from_slice(&chunk[..length]);
            read_frame(stream, buffered)
        }
        Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(FrameRead::Pending),
        Err(error) if error.kind() == io::ErrorKind::Interrupted => read_frame(stream, buffered),
        Err(error) => Err(error),
    }
}

fn handle_message(
    stream: &mut UnixStream,
    message: ClientMessage,
    controller: &Arc<dyn RuntimeController>,
    requests: &Arc<Mutex<HashMap<Uuid, RequestRecord>>>,
    watched: &mut Watched,
) -> io::Result<bool> {
    let keep_open = match message {
        ClientMessage::Hello { .. } => {
            send_error(
                stream,
                None,
                ControlErrorCode::InvalidRequest,
                "hello may only be sent once per connection",
            )?;
            false
        }
        ClientMessage::Request {
            request_id,
            command,
            params,
        } => {
            let parsed = match CommandParams::parse(command, params.as_ref()) {
                Ok(parsed) => parsed,
                Err(error) => {
                    send_message(
                        stream,
                        &ServerMessage::Error {
                            request_id: Some(request_id),
                            error,
                        },
                    )?;
                    return Ok(true);
                }
            };
            if command.is_operation() {
                handle_operation_request(
                    stream, request_id, command, params, parsed, controller, requests, watched,
                )?;
            } else {
                handle_direct_request(
                    stream, request_id, command, params, parsed, controller, requests,
                )?;
            }
            true
        }
        ClientMessage::GetOperation {
            request_id,
            operation_id,
        } => {
            match controller.get_operation(operation_id) {
                Ok(operation) => send_message(
                    stream,
                    &ServerMessage::Operation {
                        request_id,
                        operation,
                    },
                )?,
                Err(error) => send_message(
                    stream,
                    &ServerMessage::Error {
                        request_id: Some(request_id),
                        error,
                    },
                )?,
            }
            true
        }
    };
    Ok(keep_open)
}

fn request_id_conflict() -> ControlError {
    ControlError {
        code: ControlErrorCode::RequestIdConflict,
        message: "request ID was already used for a different command or parameters".to_owned(),
    }
}

fn handle_direct_request(
    stream: &mut UnixStream,
    request_id: Uuid,
    command: ControlCommand,
    params: Option<serde_json::Value>,
    parsed: CommandParams,
    controller: &Arc<dyn RuntimeController>,
    requests: &Arc<Mutex<HashMap<Uuid, RequestRecord>>>,
) -> io::Result<()> {
    let mut registry = requests
        .lock()
        .map_err(|_| io::Error::other("control request registry is unavailable"))?;
    let conflict = match registry.get(&request_id) {
        Some(record) => !record.matches(command, &params),
        None => {
            registry.insert(
                request_id,
                RequestRecord {
                    command,
                    params,
                    operation_id: None,
                },
            );
            false
        }
    };
    drop(registry);

    let response = if conflict {
        Err(request_id_conflict())
    } else {
        controller.respond(command, &parsed)
    };
    match response {
        Ok(response) => send_message(
            stream,
            &ServerMessage::Response {
                request_id,
                response,
            },
        ),
        Err(error) => send_message(
            stream,
            &ServerMessage::Error {
                request_id: Some(request_id),
                error,
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_operation_request(
    stream: &mut UnixStream,
    request_id: Uuid,
    command: ControlCommand,
    params: Option<serde_json::Value>,
    parsed: CommandParams,
    controller: &Arc<dyn RuntimeController>,
    requests: &Arc<Mutex<HashMap<Uuid, RequestRecord>>>,
    watched: &mut Watched,
) -> io::Result<()> {
    let mut registry = requests
        .lock()
        .map_err(|_| io::Error::other("control request registry is unavailable"))?;
    let operation_id = match registry.get(&request_id) {
        Some(record) if record.matches(command, &params) => {
            record.operation_id.ok_or_else(|| ControlError {
                code: ControlErrorCode::InternalError,
                message: "accepted operation is missing its operation ID".to_owned(),
            })
        }
        Some(_) => Err(request_id_conflict()),
        None => match controller.start_operation(command, parsed) {
            Ok(operation_id) => {
                registry.insert(
                    request_id,
                    RequestRecord {
                        command,
                        params,
                        operation_id: Some(operation_id),
                    },
                );
                Ok(operation_id)
            }
            Err(error) => Err(error),
        },
    };
    drop(registry);

    match operation_id {
        Ok(operation_id) => {
            send_message(
                stream,
                &ServerMessage::RequestAccepted {
                    request_id,
                    operation_id,
                },
            )?;
            watched.entry(operation_id).or_insert(0);
            Ok(())
        }
        Err(error) => send_message(
            stream,
            &ServerMessage::Error {
                request_id: Some(request_id),
                error,
            },
        ),
    }
}

fn send_error(
    stream: &mut UnixStream,
    request_id: Option<Uuid>,
    code: ControlErrorCode,
    message: &str,
) -> io::Result<()> {
    send_message(
        stream,
        &ServerMessage::Error {
            request_id,
            error: ControlError {
                code,
                message: message.to_owned(),
            },
        },
    )
}

fn send_message(stream: &mut UnixStream, message: &ServerMessage) -> io::Result<()> {
    let frame = encode_frame(message).map_err(io::Error::other)?;
    // The stream is nonblocking, so a full socket buffer yields WouldBlock.
    let deadline = Instant::now() + WRITE_TIMEOUT;
    let mut written = 0;
    while written < frame.len() {
        match stream.write(&frame[written..]) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(length) => written += length,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "control client is not reading its frames",
                    ));
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

fn peer_credentials(stream: &UnixStream) -> io::Result<PeerCredentials> {
    let fd = stream.as_raw_fd();
    #[cfg(target_os = "macos")]
    {
        let mut user_id = 0;
        let mut group_id = 0;
        let result = unsafe { libc::getpeereid(fd, &mut user_id, &mut group_id) };
        if result == 0 {
            return Ok(PeerCredentials { user_id, group_id });
        }
    }

    #[cfg(target_os = "linux")]
    {
        let mut credentials: libc::ucred = unsafe { std::mem::zeroed() };
        let mut length = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        let result = unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                (&mut credentials as *mut libc::ucred).cast(),
                &mut length,
            )
        };
        if result == 0 {
            return Ok(PeerCredentials {
                user_id: credentials.uid,
                group_id: credentials.gid,
            });
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    return Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "peer credential lookup is not implemented for this platform",
    ));

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Err(io::Error::last_os_error())
}

#[cfg(test)]
mod tests {
    use super::*;
    use miax_supervisor_protocol::{
        OperationResult, OperationState, ProgressPercentage, ProtocolVersionRange, RuntimeSnapshot,
        RuntimeState, SupervisorLifecycle, SupervisorSnapshot,
    };
    use std::io::{BufRead, BufReader};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestController {
        starts: AtomicUsize,
        operation_id: Uuid,
    }

    impl RuntimeController for TestController {
        fn status(&self) -> Result<StatusReport, ControlError> {
            Ok(test_status())
        }

        fn start_operation(
            &self,
            _command: ControlCommand,
            _params: CommandParams,
        ) -> Result<Uuid, ControlError> {
            self.starts.fetch_add(1, Ordering::SeqCst);
            Ok(self.operation_id)
        }

        fn get_operation(&self, operation_id: Uuid) -> Result<OperationSnapshot, ControlError> {
            Ok(OperationSnapshot {
                operation_id,
                state: OperationState::Succeeded,
                sequence: 2,
                percentage: Some(ProgressPercentage::try_from(100).expect("valid progress")),
                message: Some("Runtime is running".to_owned()),
                result: Some(OperationResult::Succeeded {
                    runtime: Some(self.status()?.runtime),
                    packages: None,
                }),
            })
        }
    }

    fn test_status() -> StatusReport {
        StatusReport {
            runtime: RuntimeSnapshot {
                state: RuntimeState::Running,
                pid: Some(456),
                since: None,
                exit: None,
            },
            supervisor: SupervisorSnapshot {
                lifecycle: SupervisorLifecycle::Running,
                version: "0.0.0".to_owned(),
                recovery: None,
                message: None,
                launched_by_launcher: false,
            },
            packages: None,
        }
    }

    fn start_server(
        authorize_peer: impl Fn(PeerCredentials) -> bool + Send + Sync + 'static,
    ) -> (
        PathBuf,
        Arc<TestController>,
        mpsc::Sender<()>,
        thread::JoinHandle<io::Result<()>>,
    ) {
        let path = std::env::temp_dir().join(format!("miax-control-{}.sock", Uuid::new_v4()));
        let controller = Arc::new(TestController {
            starts: AtomicUsize::new(0),
            operation_id: Uuid::new_v4(),
        });
        let server = UnixControlServer::bind(
            &path,
            0o600,
            Arc::clone(&controller) as Arc<dyn RuntimeController>,
            authorize_peer,
        )
        .expect("server binds");
        let (shutdown_tx, shutdown_rx) = mpsc::channel();
        let thread = thread::spawn(move || server.run(shutdown_rx));
        (path, controller, shutdown_tx, thread)
    }

    fn connect(path: &Path) -> (UnixStream, BufReader<UnixStream>) {
        let stream = UnixStream::connect(path).expect("connect to control server");
        let reader = BufReader::new(stream.try_clone().expect("clone stream"));
        (stream, reader)
    }

    fn send(stream: &mut UnixStream, message: &ClientMessage) {
        stream
            .write_all(&encode_frame(message).expect("encode frame"))
            .expect("send frame");
    }

    /// Next frame that is not a pushed operation event.
    fn receive(reader: &mut BufReader<UnixStream>) -> ServerMessage {
        loop {
            let mut frame = Vec::new();
            reader.read_until(b'\n', &mut frame).expect("read response");
            let message = decode_frame(&frame).expect("decode response");
            if !matches!(
                message,
                ServerMessage::OperationProgress { .. } | ServerMessage::OperationFinished { .. }
            ) {
                return message;
            }
        }
    }

    fn hello(stream: &mut UnixStream, reader: &mut BufReader<UnixStream>) {
        send(
            stream,
            &ClientMessage::Hello {
                supported_versions: ProtocolVersionRange {
                    major: 1,
                    minimum_minor: 0,
                    maximum_minor: 0,
                },
            },
        );
        assert_eq!(
            receive(reader),
            ServerMessage::HelloAccepted {
                selected_version: PROTOCOL_VERSION,
            }
        );
    }

    fn stop_server(
        path: &Path,
        shutdown: mpsc::Sender<()>,
        server_thread: thread::JoinHandle<io::Result<()>>,
    ) {
        shutdown.send(()).expect("send shutdown");
        server_thread
            .join()
            .expect("join server")
            .expect("server exits");
        let lock_path = path_with_suffix(path, ".lock");
        fs::remove_file(lock_path).expect("remove test lock");
    }

    #[test]
    fn checks_peer_identity_and_sets_socket_mode() {
        let (path, _controller, shutdown, server_thread) =
            start_server(|peer| peer.user_id == unsafe { libc::geteuid() });
        let socket_mode = fs::metadata(&path)
            .expect("socket metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(socket_mode, 0o600);
        let (mut stream, mut reader) = connect(&path);
        hello(&mut stream, &mut reader);
        drop(stream);
        stop_server(&path, shutdown, server_thread);
    }

    #[test]
    fn negotiates_protocol_and_answers_status() {
        let (path, _controller, shutdown, server_thread) = start_server(|_| true);
        let (mut stream, mut reader) = connect(&path);
        hello(&mut stream, &mut reader);

        let request_id = Uuid::new_v4();
        send(
            &mut stream,
            &ClientMessage::Request {
                request_id,
                command: ControlCommand::Status,
                params: None,
            },
        );
        assert_eq!(
            receive(&mut reader),
            ServerMessage::Response {
                request_id,
                response: test_status().into(),
            }
        );
        send(
            &mut stream,
            &ClientMessage::Request {
                request_id,
                command: ControlCommand::Start,
                params: None,
            },
        );
        assert!(matches!(
            receive(&mut reader),
            ServerMessage::Error {
                error: ControlError {
                    code: ControlErrorCode::RequestIdConflict,
                    ..
                },
                ..
            }
        ));
        drop(stream);
        stop_server(&path, shutdown, server_thread);
    }

    #[test]
    fn repeats_same_request_id_idempotently_and_rejects_conflicts() {
        let (path, controller, shutdown, server_thread) = start_server(|_| true);
        let request_id = Uuid::new_v4();
        let request = ClientMessage::Request {
            request_id,
            command: ControlCommand::Start,
            params: None,
        };
        let (mut stream, mut reader) = connect(&path);
        hello(&mut stream, &mut reader);
        send(&mut stream, &request);
        let accepted = receive(&mut reader);
        assert_eq!(
            accepted,
            ServerMessage::RequestAccepted {
                request_id,
                operation_id: controller.operation_id,
            }
        );
        drop(stream);

        let (mut stream, mut reader) = connect(&path);
        hello(&mut stream, &mut reader);
        send(&mut stream, &request);
        assert_eq!(receive(&mut reader), accepted);
        assert_eq!(controller.starts.load(Ordering::SeqCst), 1);

        let operation_request_id = Uuid::new_v4();
        send(
            &mut stream,
            &ClientMessage::GetOperation {
                request_id: operation_request_id,
                operation_id: controller.operation_id,
            },
        );
        assert!(matches!(
            receive(&mut reader),
            ServerMessage::Operation {
                request_id,
                operation: OperationSnapshot {
                    state: OperationState::Succeeded,
                    ..
                }
            } if request_id == operation_request_id
        ));

        send(
            &mut stream,
            &ClientMessage::Request {
                request_id,
                command: ControlCommand::Stop,
                params: None,
            },
        );
        assert!(matches!(
            receive(&mut reader),
            ServerMessage::Error {
                error: ControlError {
                    code: ControlErrorCode::RequestIdConflict,
                    ..
                },
                ..
            }
        ));
        drop(stream);
        stop_server(&path, shutdown, server_thread);
    }

    #[test]
    fn rejects_unauthorized_peer_credentials() {
        let (path, _controller, shutdown, server_thread) = start_server(|_| false);
        let (_stream, mut reader) = connect(&path);
        let mut frame = Vec::new();
        assert_eq!(
            reader
                .read_until(b'\n', &mut frame)
                .expect("read closed socket"),
            0
        );
        assert!(frame.is_empty());
        stop_server(&path, shutdown, server_thread);
    }

    #[test]
    fn allows_only_one_server_for_a_socket_path() {
        let path = std::env::temp_dir().join(format!("miax-lock-{}.sock", Uuid::new_v4()));
        let controller = Arc::new(TestController {
            starts: AtomicUsize::new(0),
            operation_id: Uuid::new_v4(),
        });
        let first = UnixControlServer::bind(
            &path,
            0o600,
            Arc::clone(&controller) as Arc<dyn RuntimeController>,
            |_| true,
        )
        .expect("first server binds");
        let second = UnixControlServer::bind(
            &path,
            0o600,
            Arc::clone(&controller) as Arc<dyn RuntimeController>,
            |_| true,
        );
        assert!(matches!(
            second,
            Err(error) if error.kind() == io::ErrorKind::AddrInUse
        ));
        drop(first);

        let replacement = UnixControlServer::bind(
            &path,
            0o600,
            controller as Arc<dyn RuntimeController>,
            |_| true,
        )
        .expect("server can bind after the first exits");
        drop(replacement);
        fs::remove_file(path_with_suffix(&path, ".lock")).expect("remove test lock");
    }

    #[test]
    fn rejects_incompatible_protocol_versions() {
        let (path, _controller, shutdown, server_thread) = start_server(|_| true);
        let (mut stream, mut reader) = connect(&path);
        send(
            &mut stream,
            &ClientMessage::Hello {
                supported_versions: ProtocolVersionRange {
                    major: 2,
                    minimum_minor: 0,
                    maximum_minor: 0,
                },
            },
        );
        assert!(matches!(
            receive(&mut reader),
            ServerMessage::Error {
                error: ControlError {
                    code: ControlErrorCode::ProtocolMismatch,
                    ..
                },
                ..
            }
        ));
        drop(stream);
        stop_server(&path, shutdown, server_thread);
    }
}
