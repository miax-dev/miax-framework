//! Staged installation, atomic activation, rollback and crash recovery.
//!
//! Layout under the components directory:
//!
//! ```text
//! <components>/<id>/<version>/      unpacked package plus .miax-manifest.json
//! <components>/<id>/current         relative symlink to <version>
//! <components>/.staging/<op-id>/    artifact, root/ (unpacked) and replaced/
//! ```
//!
//! The staging area lives in the components directory so every move is a
//! same-filesystem `rename(2)`. All methods block; async callers run them on a
//! blocking thread.

use crate::archive::{self, ManifestEntry};
use crate::catalog::{Artifact, PackageEntry, PackageKind, PackageVersion, Selection};
use crate::error::{PackageError, Result};
use crate::inventory::{
    CURRENT_LINK, INSTALL_MANIFEST_FILE, InstallManifest, InstalledPackage, Inventory,
};
use crate::journal::{Journal, JournalPhase, JournalRecord, OperationKind};
use crate::util::{
    create_dir_all, exists_no_follow, remove_dir_if_exists, sync_dir, write_json_atomic,
};
use semver::Version;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use time::OffsetDateTime;
use uuid::Uuid;

pub const STAGING_DIRECTORY: &str = ".staging";
const ARTIFACT_FILE: &str = "artifact";
const ROOT_DIRECTORY: &str = "root";
const REPLACED_DIRECTORY: &str = "replaced";
pub const INSTALL_MANIFEST_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct Installer {
    components_directory: PathBuf,
    inventory_path: PathBuf,
    journal: Journal,
    target: String,
    max_unpacked_bytes: u64,
}

#[derive(Clone, Debug)]
struct InstallOperation {
    record: JournalRecord,
    package: PackageEntry,
    version: PackageVersion,
    artifact: Artifact,
    selection: Selection,
}

/// Install begun: the staging directory exists; download the artifact to
/// [`PendingInstall::artifact_path`] and pass it to [`Installer::stage`].
#[derive(Clone, Debug)]
pub struct PendingInstall(InstallOperation);

/// Unpacked, verified and placed at `<id>/<version>`; `current` unchanged.
#[derive(Clone, Debug)]
pub struct StagedInstall(InstallOperation);

/// `current` switched to the new version; commit or roll back.
#[derive(Clone, Debug)]
pub struct ActivatedInstall(InstallOperation);

macro_rules! operation_accessors {
    ($type:ty) => {
        impl $type {
            pub fn operation_id(&self) -> Uuid {
                self.0.record.operation_id
            }
            pub fn package_id(&self) -> &str {
                &self.0.package.id
            }
            pub fn version(&self) -> &Version {
                &self.0.version.version
            }
            pub fn from_version(&self) -> Option<&Version> {
                self.0.record.from_version.as_ref()
            }
            pub fn kind(&self) -> PackageKind {
                self.0.package.kind
            }
        }
    };
}
operation_accessors!(PendingInstall);
operation_accessors!(StagedInstall);
operation_accessors!(ActivatedInstall);

impl PendingInstall {
    pub fn artifact_path(&self) -> PathBuf {
        staging_dir(&self.0.record).join(ARTIFACT_FILE)
    }

    pub fn artifact(&self) -> &Artifact {
        &self.0.artifact
    }
}

impl StagedInstall {
    /// Directory the version was installed into.
    pub fn version_directory(&self, installer: &Installer) -> PathBuf {
        installer.version_dir(&self.0.package.id, &self.0.version.version)
    }
}

impl Installer {
    pub fn new(
        components_directory: impl Into<PathBuf>,
        state_directory: impl AsRef<Path>,
        target: impl Into<String>,
        max_unpacked_bytes: u64,
    ) -> Self {
        let state = state_directory.as_ref();
        Self {
            components_directory: components_directory.into(),
            inventory_path: state.join("inventory.json"),
            journal: Journal::new(state.join("journal.jsonl")),
            target: target.into(),
            max_unpacked_bytes,
        }
    }

    pub fn components_directory(&self) -> &Path {
        &self.components_directory
    }

    pub fn target(&self) -> &str {
        &self.target
    }

    pub fn journal(&self) -> &Journal {
        &self.journal
    }

    pub fn inventory(&self) -> Result<Inventory> {
        Inventory::load(&self.inventory_path)
    }

    fn store_inventory(&self, inventory: &Inventory) -> Result<()> {
        inventory.store(&self.inventory_path)
    }

    fn package_dir(&self, id: &str) -> PathBuf {
        self.components_directory.join(id)
    }

    pub fn version_dir(&self, id: &str, version: &Version) -> PathBuf {
        self.package_dir(id).join(version.to_string())
    }

    fn new_record(
        &self,
        kind: OperationKind,
        package: &str,
        from_version: Option<Version>,
        to_version: Option<Version>,
    ) -> JournalRecord {
        let operation_id = Uuid::new_v4();
        JournalRecord {
            operation_id,
            at: OffsetDateTime::now_utc(),
            kind,
            package: package.to_owned(),
            phase: JournalPhase::Begin,
            from_version,
            to_version,
            staging_dir: Some(
                self.components_directory
                    .join(STAGING_DIRECTORY)
                    .join(operation_id.to_string()),
            ),
            message: None,
        }
    }

    /// Journal the start of an install and create its staging directory.
    pub fn begin_install(
        &self,
        package: &PackageEntry,
        version: &PackageVersion,
        selection: Selection,
    ) -> Result<PendingInstall> {
        let artifact = version
            .artifacts
            .get(&self.target)
            .cloned()
            .ok_or_else(|| PackageError::UnsupportedTarget {
                package: package.id.clone(),
                version: version.version.to_string(),
                target: self.target.clone(),
            })?;
        let from_version = self
            .inventory()?
            .get(&package.id)
            .map(|installed| installed.version.clone());
        let record = self.new_record(
            OperationKind::Install,
            &package.id,
            from_version,
            Some(version.version.clone()),
        );
        self.journal.append(&record)?;
        create_dir_all(&staging_dir(&record))?;
        Ok(PendingInstall(InstallOperation {
            record,
            package: package.clone(),
            version: version.clone(),
            artifact,
            selection,
        }))
    }

    /// Unpack the verified artifact, write the install manifest and place
    /// the version directory. On failure the operation is rolled back.
    pub fn stage(&self, pending: PendingInstall) -> Result<StagedInstall> {
        let operation = pending.0;
        match self.stage_inner(&operation) {
            Ok(record) => Ok(StagedInstall(InstallOperation {
                record,
                ..operation
            })),
            Err(error) => {
                let _ = self.undo(&self.latest_record(&operation.record));
                Err(error)
            }
        }
    }

    /// The most advanced journal record of an operation, so undo knows how
    /// far it got.
    fn latest_record(&self, record: &JournalRecord) -> JournalRecord {
        self.journal
            .records()
            .ok()
            .and_then(|records| {
                records
                    .into_iter()
                    .rev()
                    .find(|candidate| candidate.operation_id == record.operation_id)
            })
            .unwrap_or_else(|| record.clone())
    }

    fn stage_inner(&self, operation: &InstallOperation) -> Result<JournalRecord> {
        let staging = staging_dir(&operation.record);
        let root = staging.join(ROOT_DIRECTORY);
        remove_dir_if_exists(&root)?;
        create_dir_all(&root)?;
        let artifact = &operation.artifact;
        let executable_entry = matches!(
            operation.package.kind,
            PackageKind::Runtime | PackageKind::Supervisor
        );
        let max_bytes = artifact
            .unpacked_size
            .map_or(self.max_unpacked_bytes, |size| {
                size.min(self.max_unpacked_bytes)
            });
        let files = archive::extract(
            artifact.format,
            &staging.join(ARTIFACT_FILE),
            &root,
            artifact.entry.as_deref(),
            executable_entry,
            max_bytes,
        )?;
        if let Some(entry) = &artifact.entry {
            let entry = &entry
                .trim_start_matches("./")
                .trim_end_matches('/')
                .to_owned();
            let found = files.iter().any(|file| {
                matches!(file, ManifestEntry::File { path, .. } | ManifestEntry::Symlink { path, .. } if path == entry)
            });
            if !found {
                return Err(PackageError::Verification(format!(
                    "entry {entry} is not in the artifact"
                )));
            }
            if executable_entry
                && files.iter().any(|file| {
                    matches!(file, ManifestEntry::File { path, executable: false, .. } if path == entry)
                })
            {
                return Err(PackageError::Verification(format!(
                    "entry {entry} is not executable"
                )));
            }
        }
        for content in &operation.version.contents {
            if !exists_no_follow(&root.join(&content.path)) {
                return Err(PackageError::Verification(format!(
                    "{} ({}) is not in the artifact",
                    content.name, content.path
                )));
            }
        }
        let manifest = InstallManifest {
            schema_version: INSTALL_MANIFEST_SCHEMA_VERSION,
            id: operation.package.id.clone(),
            version: operation.version.version.clone(),
            target: self.target.clone(),
            artifact_sha256: artifact.sha256.clone(),
            name: operation.package.name.clone(),
            kind: operation.package.kind,
            entry: artifact.entry.clone(),
            min_supervisor_version: operation.version.min_supervisor_version.clone(),
            dependencies: operation.version.dependencies.clone(),
            contents: operation.version.contents.clone(),
            files,
        };
        write_json_atomic(&root.join(INSTALL_MANIFEST_FILE), &manifest)?;
        let _ = fs::remove_file(staging.join(ARTIFACT_FILE));

        let record = operation.record.with_phase(JournalPhase::Staged);
        self.journal.append(&record)?;
        let package_dir = self.package_dir(&operation.package.id);
        create_dir_all(&package_dir)?;
        let version_dir = self.version_dir(&operation.package.id, &operation.version.version);
        if exists_no_follow(&version_dir) {
            rename(&version_dir, &staging.join(REPLACED_DIRECTORY))?;
        }
        rename(&root, &version_dir)?;
        sync_dir(&package_dir)?;
        Ok(record)
    }

    /// Atomically point `current` at the staged version.
    pub fn activate(&self, staged: StagedInstall) -> Result<ActivatedInstall> {
        let operation = staged.0;
        let result = switch_current(
            &self.package_dir(&operation.package.id),
            Some(&operation.version.version),
        )
        .and_then(|()| {
            let record = operation.record.with_phase(JournalPhase::Activated);
            self.journal.append(&record).map(|()| record)
        });
        match result {
            Ok(record) => Ok(ActivatedInstall(InstallOperation {
                record,
                ..operation
            })),
            Err(error) => {
                let _ = self.undo(&operation.record);
                Err(error)
            }
        }
    }

    /// Record the activated version in the inventory, journal the commit and
    /// prune versions other than the current and previous one.
    pub fn commit(&self, activated: ActivatedInstall) -> Result<InstalledPackage> {
        let operation = activated.0;
        let id = &operation.package.id;
        let version = &operation.version.version;
        let version_dir = self.version_dir(id, version);
        let manifest = InstallManifest::load(&version_dir)?;
        let mut inventory = self.inventory()?;
        let previous_version = match inventory.get(id) {
            Some(existing) if &existing.version == version => existing.previous_version.clone(),
            Some(existing) => Some(existing.version.clone()),
            None => None,
        };
        let installed = manifest.to_installed(
            version_dir,
            operation.selection,
            previous_version,
            OffsetDateTime::now_utc(),
        );
        inventory.packages.insert(id.clone(), installed.clone());
        self.store_inventory(&inventory)?;
        self.journal
            .append(&operation.record.with_phase(JournalPhase::Committed))?;
        let _ = remove_dir_if_exists(&staging_dir(&operation.record));
        self.prune(&installed);
        Ok(installed)
    }

    /// Undo a staged or activated install, e.g. after a failed health check.
    pub fn abort_staged(&self, staged: StagedInstall) -> Result<()> {
        self.undo(&staged.0.record)
    }

    pub fn abort_activated(&self, activated: ActivatedInstall) -> Result<()> {
        self.undo(&activated.0.record)
    }

    pub fn abort_pending(&self, pending: PendingInstall) -> Result<()> {
        self.undo(&pending.0.record)
    }

    /// Validate a requested rollback without mutating files or the journal.
    pub fn validate_rollback(&self, id: &str) -> Result<()> {
        self.rollback_target(id, true).map(|_| ())
    }

    fn rollback_target(&self, id: &str, check_dependencies: bool) -> Result<(Version, Version)> {
        let inventory = self.inventory()?;
        let installed = inventory
            .get(id)
            .ok_or_else(|| PackageError::NotInstalled(id.to_owned()))?;
        let previous = installed
            .previous_version
            .clone()
            .ok_or_else(|| PackageError::NoRollbackTarget(id.to_owned()))?;
        let previous_dir = self.version_dir(id, &previous);
        let manifest = match InstallManifest::load(&previous_dir) {
            Err(PackageError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
                return Err(PackageError::NoRollbackTarget(id.to_owned()));
            }
            result => result?,
        };
        if manifest.schema_version != INSTALL_MANIFEST_SCHEMA_VERSION
            || manifest.id != id
            || manifest.version != previous
            || manifest.target != self.target
            || manifest.kind != installed.kind
        {
            return Err(PackageError::Verification(format!(
                "rollback manifest for {id} {previous} does not match the installed package and target"
            )));
        }
        if !check_dependencies {
            return Ok((installed.version.clone(), previous));
        }
        // Validate the projected graph before journaling or changing current.
        // Recovery/undo restores a recorded transaction and intentionally does
        // not use this user-requested rollback path.
        for dependency in &manifest.dependencies {
            let version = if dependency.id == id {
                Some(&previous)
            } else {
                inventory
                    .get(&dependency.id)
                    .map(|package| &package.version)
            };
            if !version.is_some_and(|version| dependency.version.matches(version)) {
                return Err(PackageError::Resolution(format!(
                    "cannot roll back {id} to {previous}: requires {} {}, found {}",
                    dependency.id,
                    dependency.version,
                    version.map_or_else(|| "not installed".to_owned(), ToString::to_string)
                )));
            }
        }
        for dependent in inventory
            .packages
            .values()
            .filter(|package| package.id != id)
        {
            for dependency in dependent
                .dependencies
                .iter()
                .filter(|dependency| dependency.id == id)
            {
                if !dependency.version.matches(&previous) {
                    return Err(PackageError::Resolution(format!(
                        "cannot roll back {id} to {previous}: installed {} {} requires {id} {}",
                        dependent.id, dependent.version, dependency.version
                    )));
                }
            }
        }
        Ok((installed.version.clone(), previous))
    }

    /// Switch `current` back to the validated previous version kept on disk.
    pub fn rollback(&self, id: &str) -> Result<InstalledPackage> {
        self.rollback_previous(id, true)
    }

    /// Restore the previous version after failed activation, not a user request.
    /// Recovery must not be blocked by a partially changed dependency graph.
    pub fn recover_previous(&self, id: &str) -> Result<InstalledPackage> {
        self.rollback_previous(id, false)
    }

    fn rollback_previous(&self, id: &str, check_dependencies: bool) -> Result<InstalledPackage> {
        let (current, previous) = self.rollback_target(id, check_dependencies)?;
        let record = self.new_record(OperationKind::Rollback, id, Some(current), Some(previous));
        self.journal.append(&record)?;
        if let Err(error) = switch_current(&self.package_dir(id), record.to_version.as_ref()) {
            let _ = self.undo(&record);
            return Err(error);
        }
        let record = record.with_phase(JournalPhase::Activated);
        self.journal.append(&record)?;
        self.finish_rollback(&record)
    }

    fn finish_rollback(&self, record: &JournalRecord) -> Result<InstalledPackage> {
        let id = &record.package;
        let to = record
            .to_version
            .clone()
            .ok_or_else(|| PackageError::NoRollbackTarget(id.clone()))?;
        let version_dir = self.version_dir(id, &to);
        let manifest = InstallManifest::load(&version_dir)?;
        let mut inventory = self.inventory()?;
        let selection = inventory
            .get(id)
            .map_or(Selection::Optional, |installed| installed.selection);
        let installed = manifest.to_installed(
            version_dir,
            selection,
            record.from_version.clone(),
            OffsetDateTime::now_utc(),
        );
        inventory.packages.insert(id.clone(), installed.clone());
        self.store_inventory(&inventory)?;
        self.journal
            .append(&record.with_phase(JournalPhase::Committed))?;
        Ok(installed)
    }

    /// Remove a package. The caller decides whether removal is allowed
    /// (selection policy); installed dependents always block removal.
    pub fn remove(&self, id: &str) -> Result<()> {
        let inventory = self.inventory()?;
        let installed = inventory
            .get(id)
            .ok_or_else(|| PackageError::NotInstalled(id.to_owned()))?;
        if let Some(dependent) = inventory.packages.values().find(|other| {
            other.id != id
                && other
                    .dependencies
                    .iter()
                    .any(|dependency| dependency.id == id)
        }) {
            return Err(PackageError::RemovalRefused {
                package: id.to_owned(),
                reason: format!("{} depends on it", dependent.id),
            });
        }
        let record = self.new_record(
            OperationKind::Remove,
            id,
            Some(installed.version.clone()),
            None,
        );
        self.journal.append(&record)?;
        switch_current(&self.package_dir(id), None)?;
        let record = record.with_phase(JournalPhase::Activated);
        self.journal.append(&record)?;
        self.finish_remove(&record)
    }

    fn finish_remove(&self, record: &JournalRecord) -> Result<()> {
        let mut inventory = self.inventory()?;
        inventory.packages.remove(&record.package);
        self.store_inventory(&inventory)?;
        self.journal
            .append(&record.with_phase(JournalPhase::Committed))?;
        let _ = remove_dir_if_exists(&self.package_dir(&record.package));
        Ok(())
    }

    /// Recover operations left unfinished by an interruption. Uncommitted
    /// installs are rolled back; rollbacks and removals that already switched
    /// `current` are completed. Leftover staging directories are removed.
    pub fn recover_interrupted(&self) -> Result<Vec<(JournalRecord, JournalPhase)>> {
        let mut outcomes = Vec::new();
        for record in self.journal.pending()? {
            let outcome = match (record.kind, record.phase) {
                (OperationKind::Rollback, JournalPhase::Activated) => self
                    .finish_rollback(&record)
                    .map(|_| JournalPhase::Committed)
                    .or_else(|_| self.undo(&record).map(|()| JournalPhase::RolledBack)),
                (OperationKind::Remove, JournalPhase::Activated) => self
                    .finish_remove(&record)
                    .map(|()| JournalPhase::Committed),
                _ => self.undo(&record).map(|()| JournalPhase::RolledBack),
            }?;
            outcomes.push((record, outcome));
        }
        let staging = self.components_directory.join(STAGING_DIRECTORY);
        if let Ok(entries) = fs::read_dir(&staging) {
            for entry in entries.flatten() {
                let _ = remove_dir_if_exists(&entry.path());
            }
        }
        self.journal.compact()?;
        Ok(outcomes)
    }

    /// Restore the state before `record`'s operation and journal the rollback.
    fn undo(&self, record: &JournalRecord) -> Result<()> {
        let id = &record.package;
        let package_dir = self.package_dir(id);
        match record.kind {
            OperationKind::Install => {
                if record.phase != JournalPhase::Begin
                    && let (Some(staging), Some(to)) = (&record.staging_dir, &record.to_version)
                {
                    let root = staging.join(ROOT_DIRECTORY);
                    let replaced = staging.join(REPLACED_DIRECTORY);
                    let version_dir = self.version_dir(id, to);
                    if !exists_no_follow(&root) {
                        remove_dir_if_exists(&version_dir)?;
                    }
                    if exists_no_follow(&replaced) {
                        remove_dir_if_exists(&version_dir)?;
                        rename(&replaced, &version_dir)?;
                    }
                }
                self.restore_current(&package_dir, record.from_version.as_ref())?;
            }
            OperationKind::Rollback | OperationKind::Remove => {
                self.restore_current(&package_dir, record.from_version.as_ref())?;
            }
        }
        if let Some(staging) = &record.staging_dir {
            remove_dir_if_exists(staging)?;
        }
        self.journal
            .append(&record.with_phase(JournalPhase::RolledBack))
    }

    fn restore_current(&self, package_dir: &Path, version: Option<&Version>) -> Result<()> {
        match version {
            Some(version) if package_dir.join(version.to_string()).is_dir() => {
                switch_current(package_dir, Some(version))
            }
            Some(_) => Ok(()),
            None => {
                switch_current(package_dir, None)?;
                if fs::read_dir(package_dir).is_ok_and(|mut entries| entries.next().is_none()) {
                    let _ = fs::remove_dir(package_dir);
                }
                Ok(())
            }
        }
    }

    /// Delete version directories other than the current and previous one.
    fn prune(&self, installed: &InstalledPackage) {
        let keep: Vec<String> = std::iter::once(installed.version.to_string())
            .chain(installed.previous_version.iter().map(Version::to_string))
            .collect();
        let Ok(entries) = fs::read_dir(self.package_dir(&installed.id)) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name == CURRENT_LINK || name.starts_with('.') || keep.contains(&name) {
                continue;
            }
            if Version::parse(&name).is_ok() {
                let _ = remove_dir_if_exists(&entry.path());
            }
        }
    }
}

fn staging_dir(record: &JournalRecord) -> PathBuf {
    record
        .staging_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from(STAGING_DIRECTORY).join(record.operation_id.to_string()))
}

fn rename(from: &Path, to: &Path) -> Result<()> {
    fs::rename(from, to).map_err(|error| PackageError::io(to, error))
}

/// Atomically replace `<package_dir>/current` with a relative link to
/// `version`, or remove it when `version` is `None`.
fn switch_current(package_dir: &Path, version: Option<&Version>) -> Result<()> {
    let link = package_dir.join(CURRENT_LINK);
    match version {
        Some(version) => {
            let temporary = package_dir.join(format!(".{CURRENT_LINK}.tmp-{}", Uuid::new_v4()));
            std::os::unix::fs::symlink(version.to_string(), &temporary)
                .map_err(|error| PackageError::io(&temporary, error))?;
            if let Err(error) = fs::rename(&temporary, &link) {
                let _ = fs::remove_file(&temporary);
                return Err(PackageError::io(&link, error));
            }
        }
        None => match fs::remove_file(&link) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(PackageError::io(&link, error)),
        },
    }
    if package_dir.exists() {
        sync_dir(package_dir)?;
    }
    Ok(())
}

#[cfg(test)]
mod rollback_tests {
    use super::*;
    use crate::catalog::Dependency;

    struct Fixture {
        root: PathBuf,
        installer: Installer,
        manifest: InstallManifest,
        inventory: Inventory,
    }

    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!("miax-rollback-{}", Uuid::new_v4()));
            let installer = Installer::new(
                root.join("components"),
                root.join("state"),
                "macos-arm64",
                1024,
            );
            let manifest = InstallManifest {
                schema_version: INSTALL_MANIFEST_SCHEMA_VERSION,
                id: "resource".into(),
                version: Version::new(1, 0, 0),
                target: "macos-arm64".into(),
                artifact_sha256: "0".repeat(64),
                name: "Resource".into(),
                kind: PackageKind::Resource,
                entry: None,
                min_supervisor_version: None,
                dependencies: Vec::new(),
                contents: Vec::new(),
                files: Vec::new(),
            };
            let mut installed = manifest.to_installed(
                installer.version_dir("resource", &Version::new(2, 0, 0)),
                Selection::Optional,
                Some(manifest.version.clone()),
                OffsetDateTime::now_utc(),
            );
            installed.version = Version::new(2, 0, 0);
            let mut inventory = Inventory::default();
            inventory.packages.insert(installed.id.clone(), installed);
            let fixture = Self {
                root,
                installer,
                manifest,
                inventory,
            };
            fixture.save();
            switch_current(
                &fixture.installer.package_dir("resource"),
                Some(&Version::new(2, 0, 0)),
            )
            .unwrap();
            fixture
        }

        fn save(&self) {
            let directory = self
                .installer
                .version_dir("resource", &self.manifest.version);
            fs::create_dir_all(&directory).unwrap();
            write_json_atomic(&directory.join(INSTALL_MANIFEST_FILE), &self.manifest).unwrap();
            self.installer.store_inventory(&self.inventory).unwrap();
        }

        fn assert_refused(&self) {
            let before = fs::read(&self.installer.inventory_path).unwrap();
            assert!(matches!(
                self.installer.rollback("resource"),
                Err(PackageError::Resolution(_))
            ));
            assert_eq!(fs::read(&self.installer.inventory_path).unwrap(), before);
            assert_eq!(
                fs::read_link(self.installer.package_dir("resource").join(CURRENT_LINK)).unwrap(),
                Path::new("2.0.0")
            );
            assert!(!self.root.join("state/journal.jsonl").exists());
        }

        fn add_package(&mut self, id: &str, version: Version, dependencies: Vec<Dependency>) {
            let mut package = self.inventory.get("resource").unwrap().clone();
            package.id = id.into();
            package.version = version;
            package.dependencies = dependencies;
            self.inventory.packages.insert(id.into(), package);
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.root).unwrap();
        }
    }

    fn dependency(id: &str, requirement: &str) -> Dependency {
        Dependency {
            id: id.into(),
            version: requirement.parse().unwrap(),
        }
    }

    #[test]
    fn rollback_refuses_missing_or_incompatible_candidate_dependencies_without_mutation() {
        let mut fixture = Fixture::new();
        fixture.manifest.dependencies = vec![dependency("engine", "^1")];
        fixture.save();
        fixture.assert_refused();
        fixture.add_package("engine", Version::new(2, 0, 0), Vec::new());
        fixture.save();
        fixture.assert_refused();
    }

    #[test]
    fn rollback_refuses_breaking_installed_dependents_without_mutation() {
        let mut fixture = Fixture::new();
        fixture.add_package(
            "consumer",
            Version::new(1, 0, 0),
            vec![dependency("resource", "^2")],
        );
        fixture.save();
        fixture.assert_refused();
    }

    #[test]
    fn rollback_accepts_compatible_graph_and_uses_restored_metadata() {
        let mut fixture = Fixture::new();
        fixture.manifest.dependencies =
            vec![dependency("engine", "^1"), dependency("resource", "^1")];
        fixture.add_package("engine", Version::new(1, 5, 0), Vec::new());
        fixture.add_package(
            "consumer",
            Version::new(1, 0, 0),
            vec![dependency("resource", ">=1, <3")],
        );
        fixture.save();
        let installed = fixture.installer.rollback("resource").unwrap();
        assert_eq!(installed.version, Version::new(1, 0, 0));
        assert_eq!(installed.previous_version, Some(Version::new(2, 0, 0)));
        assert_eq!(installed.dependencies.len(), 2);
        assert_eq!(
            fs::read_link(fixture.installer.package_dir("resource").join(CURRENT_LINK)).unwrap(),
            Path::new("1.0.0")
        );
    }

    #[test]
    fn rollback_rejects_mismatched_manifest_before_mutating() {
        let mut fixture = Fixture::new();
        fixture.manifest.id = "different".into();
        fixture.save();
        assert!(matches!(
            fixture.installer.rollback("resource"),
            Err(PackageError::Verification(_))
        ));
        assert!(!fixture.root.join("state/journal.jsonl").exists());
    }

    #[test]
    fn failed_activation_recovery_is_not_blocked_by_partial_dependency_graph() {
        let mut fixture = Fixture::new();
        fixture.add_package(
            "consumer",
            Version::new(1, 0, 0),
            vec![dependency("resource", "^2")],
        );
        fixture.save();
        fixture.assert_refused();
        let recovered = fixture.installer.recover_previous("resource").unwrap();
        assert_eq!(recovered.version, Version::new(1, 0, 0));
    }
}
