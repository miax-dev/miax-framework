use crate::{ClientError, RemoteError, SupervisorClient};
use serde::Deserialize;
use serde_json::Value;
use std::collections::VecDeque;
use uuid::Uuid;

/// Current state of an accepted operation, as returned by `get_operation`.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct OperationStatus {
    pub operation_id: Uuid,
    /// `accepted`, `running`, `succeeded`, or `failed`.
    pub state: String,
    #[serde(default)]
    pub sequence: u64,
    #[serde(default)]
    pub percentage: Option<u8>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub result: Option<Value>,
}

impl OperationStatus {
    /// The final result when the operation has finished.
    pub fn final_result(&self) -> Result<Option<OperationResult>, ClientError> {
        match &self.result {
            Some(result) => OperationResult::from_wire(result.clone()).map(Some),
            None => match self.state.as_str() {
                "succeeded" => Ok(Some(OperationResult::Succeeded(Value::Null))),
                "failed" => Ok(Some(OperationResult::Failed(RemoteError {
                    code: "internal_error".to_owned(),
                    message: self
                        .message
                        .clone()
                        .unwrap_or_else(|| "operation failed".to_owned()),
                }))),
                _ => Ok(None),
            },
        }
    }

    fn progress(&self) -> OperationProgress {
        OperationProgress {
            sequence: self.sequence,
            state: self.state.clone(),
            percentage: self.percentage,
            message: self.message.clone(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
pub struct OperationProgress {
    pub sequence: u64,
    pub state: String,
    #[serde(default)]
    pub percentage: Option<u8>,
    #[serde(default)]
    pub message: Option<String>,
}

/// Final outcome of an operation.
#[derive(Clone, Debug, PartialEq)]
pub enum OperationResult {
    /// The full result object, for example
    /// `{"outcome":"succeeded","runtime":{...}}`.
    Succeeded(Value),
    Failed(RemoteError),
}

impl OperationResult {
    pub(crate) fn from_wire(result: Value) -> Result<Self, ClientError> {
        match result.get("outcome").and_then(Value::as_str) {
            Some("succeeded") => Ok(Self::Succeeded(result)),
            Some("failed") => {
                let error = result.get("error").cloned().ok_or_else(|| {
                    ClientError::InvalidResponse("failed operation has no error".to_owned())
                })?;
                serde_json::from_value(error)
                    .map(Self::Failed)
                    .map_err(|error| {
                        ClientError::InvalidResponse(format!("invalid operation error: {error}"))
                    })
            }
            other => Err(ClientError::InvalidResponse(format!(
                "unknown operation outcome {other:?}"
            ))),
        }
    }

    /// Converts a failed outcome into [`ClientError::Remote`].
    pub fn into_result(self) -> Result<Value, ClientError> {
        match self {
            Self::Succeeded(value) => Ok(value),
            Self::Failed(error) => Err(ClientError::Remote(error)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum OperationEvent {
    Progress(OperationProgress),
    Finished(OperationResult),
}

/// Events pushed by a supervisor for an operation, kept until the matching
/// [`Operation`] handle reads them.
#[derive(Debug)]
pub(crate) enum PushedEvent {
    Progress(OperationProgress),
    Finished(OperationResult),
}

/// Handle to a long-running operation.
///
/// Yields progress in increasing sequence order, then the final result. Events
/// pushed by the supervisor are used when present; otherwise the handle polls
/// `get_operation`. If the connection drops, the client reconnects with
/// backoff and resumes with `get_operation`; the command is never re-issued.
pub struct Operation<'c> {
    client: &'c mut SupervisorClient,
    operation_id: Uuid,
    request_id: Option<Uuid>,
    last_sequence: u64,
    pending: VecDeque<OperationEvent>,
    done: bool,
}

impl<'c> Operation<'c> {
    pub(crate) fn new(
        client: &'c mut SupervisorClient,
        operation_id: Uuid,
        request_id: Option<Uuid>,
    ) -> Self {
        Self {
            client,
            operation_id,
            request_id,
            last_sequence: 0,
            pending: VecDeque::new(),
            done: false,
        }
    }

    pub(crate) fn completed(
        client: &'c mut SupervisorClient,
        request_id: Uuid,
        result: OperationResult,
    ) -> Self {
        let mut operation = Self::new(client, Uuid::nil(), Some(request_id));
        operation
            .pending
            .push_back(OperationEvent::Finished(result));
        operation
    }

    /// Operation ID to persist for resuming with
    /// [`SupervisorClient::resume_operation`]. Nil when the supervisor
    /// answered the command immediately.
    pub fn id(&self) -> Uuid {
        self.operation_id
    }

    /// Request ID of the command that created the operation, when known.
    pub fn request_id(&self) -> Option<Uuid> {
        self.request_id
    }

    /// Next progress event or the final result; `None` after the final result
    /// or an error has been returned.
    pub async fn next_event(&mut self) -> Option<Result<OperationEvent, ClientError>> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                if matches!(event, OperationEvent::Finished(_)) {
                    self.pending.clear();
                    self.done = true;
                }
                return Some(Ok(event));
            }
            if self.done {
                return None;
            }

            for event in self.client.take_pushed(self.operation_id) {
                match event {
                    PushedEvent::Progress(progress) => self.queue_progress(progress),
                    PushedEvent::Finished(result) => {
                        self.pending.push_back(OperationEvent::Finished(result));
                    }
                }
            }
            if !self.pending.is_empty() {
                continue;
            }

            let status = match self.client.get_operation(self.operation_id).await {
                Ok(status) => status,
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            };
            self.queue_progress(status.progress());
            match status.final_result() {
                Ok(Some(result)) => self.pending.push_back(OperationEvent::Finished(result)),
                Ok(None) => {
                    if self.pending.is_empty() {
                        let interval = self.client.options().poll_interval;
                        self.client.wait_pushed(self.operation_id, interval).await;
                    }
                }
                Err(error) => {
                    self.done = true;
                    return Some(Err(error));
                }
            }
        }
    }

    /// Waits for the final result, discarding progress.
    pub async fn wait(self) -> Result<OperationResult, ClientError> {
        self.wait_with_progress(|_| {}).await
    }

    /// Waits for the final result, reporting each progress event in order.
    pub async fn wait_with_progress(
        mut self,
        mut on_progress: impl FnMut(&OperationProgress),
    ) -> Result<OperationResult, ClientError> {
        while let Some(event) = self.next_event().await {
            match event? {
                OperationEvent::Progress(progress) => on_progress(&progress),
                OperationEvent::Finished(result) => return Ok(result),
            }
        }
        Err(ClientError::InvalidResponse(
            "operation ended without a result".to_owned(),
        ))
    }

    fn queue_progress(&mut self, progress: OperationProgress) {
        if progress.sequence > self.last_sequence {
            self.last_sequence = progress.sequence;
            self.pending.push_back(OperationEvent::Progress(progress));
        }
    }
}
