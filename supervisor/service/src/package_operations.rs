//! Bounded package operation receipts survive supervisor replacement.
use crate::state::write_atomic;
use miax_supervisor_protocol::{
    ControlCommand, ControlError, ControlErrorCode, OperationResult, OperationSnapshot,
    OperationState, ProgressPercentage,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::PathBuf;
use uuid::Uuid;

const RETAINED_OPERATIONS: usize = 128;

#[derive(Clone, Deserialize, Serialize)]
pub struct Receipt {
    pub snapshot: OperationSnapshot,
    pub started_at: String,
    #[serde(default)]
    pub updated_at: Option<String>,
    #[serde(default)]
    pub command: Option<ControlCommand>,
    /// Only set once package files and the hand-over intent are durably recorded.
    pub supervisor_version: Option<String>,
}

pub struct OperationStore {
    path: PathBuf,
    pub receipts: HashMap<Uuid, Receipt>,
}

impl OperationStore {
    pub fn load(path: PathBuf) -> io::Result<Self> {
        let receipts: HashMap<Uuid, Receipt> = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(io::Error::other)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => HashMap::new(),
            Err(error) => return Err(error),
        };
        if receipts
            .iter()
            .any(|(id, receipt)| *id != receipt.snapshot.operation_id)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "operation receipt ID mismatch",
            ));
        }
        Ok(Self { path, receipts })
    }

    pub fn persist(
        &mut self,
        snapshot: OperationSnapshot,
        supervisor_version: Option<String>,
        command: Option<ControlCommand>,
    ) -> io::Result<()> {
        let id = snapshot.operation_id;
        let started_at = self
            .receipts
            .get(&id)
            .map(|receipt| receipt.started_at.clone())
            .unwrap_or_else(crate::time::now_rfc3339);
        let previous = self.receipts.insert(
            id,
            Receipt {
                snapshot,
                started_at,
                updated_at: Some(crate::time::now_rfc3339()),
                command: command
                    .or_else(|| self.receipts.get(&id).and_then(|receipt| receipt.command)),
                supervisor_version,
            },
        );
        if let Err(error) = self.save() {
            match previous {
                Some(receipt) => {
                    self.receipts.insert(id, receipt);
                }
                None => {
                    self.receipts.remove(&id);
                }
            }
            return Err(error);
        }
        Ok(())
    }

    /// Package-file recovery runs first; interrupted requests must never be
    /// re-issued automatically or inferred successful from installed versions.
    pub fn recover(&mut self, running_supervisor: &str) -> io::Result<()> {
        let running = semver::Version::parse(running_supervisor).map_err(io::Error::other)?;
        for receipt in self.receipts.values_mut() {
            if matches!(
                receipt.snapshot.state,
                OperationState::Succeeded | OperationState::Failed
            ) {
                continue;
            }
            receipt.snapshot.sequence += 1;
            receipt.updated_at = Some(crate::time::now_rfc3339());
            if receipt
                .supervisor_version
                .as_deref()
                .is_some_and(|expected| {
                    semver::Version::parse(expected).is_ok_and(|expected| {
                        crate::runtime::same_supervisor_build(&expected, &running)
                    })
                })
            {
                receipt.snapshot.state = OperationState::Succeeded;
                receipt.snapshot.percentage = ProgressPercentage::try_from(100).ok();
                receipt.snapshot.message = Some(format!(
                    "Supervisor {running_supervisor} is responding after the update"
                ));
                if let Some(OperationResult::Succeeded { runtime, .. }) =
                    &mut receipt.snapshot.result
                {
                    *runtime = None;
                }
            } else {
                receipt.snapshot.state = OperationState::Failed;
                let message = if let Some(expected) = &receipt.supervisor_version {
                    format!(
                        "Supervisor {expected} did not activate; {running_supervisor} is running. The launcher recovered the service. Inspect installed packages before retrying."
                    )
                } else {
                    "The supervisor stopped before this operation completed. Interrupted package changes were recovered; inspect installed packages before retrying.".to_owned()
                };
                receipt.snapshot.message = Some(message.clone());
                receipt.snapshot.result = Some(OperationResult::Failed {
                    error: ControlError {
                        code: ControlErrorCode::PackageOperationFailed,
                        message,
                    },
                });
            }
        }
        self.save()
    }

    fn save(&mut self) -> io::Result<()> {
        let mut retained = self.receipts.clone();
        if retained.len() > RETAINED_OPERATIONS {
            let mut completed: Vec<_> = retained
                .iter()
                .filter(|(_, receipt)| {
                    matches!(
                        receipt.snapshot.state,
                        OperationState::Succeeded | OperationState::Failed
                    )
                })
                .map(|(id, receipt)| (*id, receipt.started_at.clone()))
                .collect();
            completed.sort_by(|left, right| left.1.cmp(&right.1));
            let remove = retained.len() - RETAINED_OPERATIONS;
            for (id, _) in completed.into_iter().take(remove) {
                retained.remove(&id);
            }
        }
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)?;
        }
        let bytes = serde_json::to_vec_pretty(&retained).map_err(io::Error::other)?;
        write_atomic(&self.path, &bytes)?;
        if let Some(parent) = self.path.parent() {
            fs::File::open(parent)?.sync_all()?;
        }
        self.receipts = retained;
        Ok(())
    }
}
