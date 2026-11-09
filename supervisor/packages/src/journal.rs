//! Append-only operation journal (JSON lines) used to recover or roll back
//! operations interrupted by a crash or power loss.

use crate::error::{PackageError, Result};
use crate::util::write_atomic;
use semver::Version;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    Install,
    Rollback,
    Remove,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalPhase {
    /// Work started; only the staging directory may exist.
    Begin,
    /// Unpacked and verified in staging; placing the version directory may
    /// be in progress. `current` is unchanged.
    Staged,
    /// `current` points to the new version (or was removed); the inventory
    /// may not reflect it yet.
    Activated,
    /// The operation completed and the inventory was updated.
    Committed,
    /// The operation was undone.
    RolledBack,
}

impl JournalPhase {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Committed | Self::RolledBack)
    }
}

/// Every record carries the full operation description so the last record
/// of an operation is enough to recover it.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct JournalRecord {
    pub operation_id: Uuid,
    #[serde(with = "time::serde::rfc3339")]
    pub at: OffsetDateTime,
    pub kind: OperationKind,
    pub package: String,
    pub phase: JournalPhase,
    #[serde(default)]
    pub from_version: Option<Version>,
    #[serde(default)]
    pub to_version: Option<Version>,
    #[serde(default)]
    pub staging_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

impl JournalRecord {
    pub fn with_phase(&self, phase: JournalPhase) -> Self {
        let mut record = self.clone();
        record.phase = phase;
        record.at = OffsetDateTime::now_utc();
        record.message = None;
        record
    }
}

#[derive(Clone, Debug)]
pub struct Journal {
    path: PathBuf,
}

impl Journal {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Append one record and flush it to stable storage.
    pub fn append(&self, record: &JournalRecord) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|error| PackageError::io(parent, error))?;
        }
        let mut line = serde_json::to_vec(record)
            .map_err(|error| PackageError::json("journal record", error))?;
        line.push(b'\n');
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
            .map_err(|error| PackageError::io(&self.path, error))?;
        file.write_all(&line)
            .and_then(|()| file.sync_all())
            .map_err(|error| PackageError::io(&self.path, error))
    }

    /// Read all records, skipping a torn final line.
    pub fn records(&self) -> Result<Vec<JournalRecord>> {
        let text = match fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(PackageError::io(&self.path, error)),
        };
        Ok(text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .filter_map(|line| serde_json::from_str(line).ok())
            .collect())
    }

    /// Latest record of each operation that did not reach a terminal phase,
    /// in the order the operations started.
    pub fn pending(&self) -> Result<Vec<JournalRecord>> {
        let mut latest: Vec<JournalRecord> = Vec::new();
        for record in self.records()? {
            match latest
                .iter_mut()
                .find(|existing| existing.operation_id == record.operation_id)
            {
                Some(existing) => *existing = record,
                None => latest.push(record),
            }
        }
        latest.retain(|record| !record.phase.is_terminal());
        Ok(latest)
    }

    /// Drop history when no operation is pending.
    pub fn compact(&self) -> Result<()> {
        if self.pending()?.is_empty() && self.path.exists() {
            write_atomic(&self.path, b"")?;
        }
        Ok(())
    }
}
