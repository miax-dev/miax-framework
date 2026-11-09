//! Installed-package inventory and component state detection.

use crate::archive::ManifestEntry;
use crate::catalog::{Catalog, ContentEntry, Dependency, PackageKind, Selection};
use crate::error::{PackageError, Result};
use crate::util::{sha256_file, write_json_atomic};
use semver::Version;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use time::OffsetDateTime;

pub const INVENTORY_SCHEMA_VERSION: u32 = 1;
pub const INSTALL_MANIFEST_FILE: &str = ".miax-manifest.json";
pub const CURRENT_LINK: &str = "current";

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InstalledPackage {
    pub id: String,
    pub name: String,
    pub kind: PackageKind,
    pub version: Version,
    /// Version kept on disk for [`crate::PackageManager::rollback`].
    #[serde(default)]
    pub previous_version: Option<Version>,
    /// Version directory, `<components>/<id>/<version>`.
    pub path: PathBuf,
    #[serde(with = "time::serde::rfc3339")]
    pub installed_at: OffsetDateTime,
    pub selection: Selection,
    pub target: String,
    #[serde(default)]
    pub entry: Option<String>,
    #[serde(default)]
    pub min_supervisor_version: Option<Version>,
    #[serde(default)]
    pub dependencies: Vec<Dependency>,
    #[serde(default)]
    pub contents: Vec<ContentEntry>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Inventory {
    pub schema_version: u32,
    pub packages: BTreeMap<String, InstalledPackage>,
}

impl Default for Inventory {
    fn default() -> Self {
        Self {
            schema_version: INVENTORY_SCHEMA_VERSION,
            packages: BTreeMap::new(),
        }
    }
}

impl Inventory {
    pub fn load(path: &Path) -> Result<Self> {
        match fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map_err(|error| PackageError::json(path.display().to_string(), error)),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(PackageError::io(path, error)),
        }
    }

    pub fn store(&self, path: &Path) -> Result<()> {
        write_json_atomic(path, self)
    }

    pub fn get(&self, id: &str) -> Option<&InstalledPackage> {
        self.packages.get(id)
    }
}

/// Written as `<version dir>/.miax-manifest.json` after unpacking.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct InstallManifest {
    pub schema_version: u32,
    pub id: String,
    pub version: Version,
    pub target: String,
    pub artifact_sha256: String,
    pub name: String,
    pub kind: PackageKind,
    #[serde(default)]
    pub entry: Option<String>,
    #[serde(default)]
    pub min_supervisor_version: Option<Version>,
    #[serde(default)]
    pub dependencies: Vec<Dependency>,
    #[serde(default)]
    pub contents: Vec<ContentEntry>,
    pub files: Vec<ManifestEntry>,
}

impl InstallManifest {
    pub fn to_installed(
        &self,
        path: PathBuf,
        selection: Selection,
        previous_version: Option<Version>,
        installed_at: OffsetDateTime,
    ) -> InstalledPackage {
        InstalledPackage {
            id: self.id.clone(),
            name: self.name.clone(),
            kind: self.kind,
            version: self.version.clone(),
            previous_version,
            path,
            installed_at,
            selection,
            target: self.target.clone(),
            entry: self.entry.clone(),
            min_supervisor_version: self.min_supervisor_version.clone(),
            dependencies: self.dependencies.clone(),
            contents: self.contents.clone(),
        }
    }

    pub fn load(version_dir: &Path) -> Result<Self> {
        let path = version_dir.join(INSTALL_MANIFEST_FILE);
        let bytes = fs::read(&path).map_err(|error| PackageError::io(&path, error))?;
        serde_json::from_slice(&bytes)
            .map_err(|error| PackageError::json(path.display().to_string(), error))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentState {
    Absent,
    Installed,
    /// Present and intact but unusable here: wrong target, too old a
    /// supervisor or unmet dependencies.
    Incompatible,
    /// Missing files, entry or manifest, or content mismatch.
    Damaged,
}

#[derive(Clone, Debug, Serialize)]
pub struct ComponentStatus {
    pub id: String,
    pub state: ComponentState,
    pub installed_version: Option<Version>,
    pub selection: Option<Selection>,
    pub reason: Option<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DetectionDepth {
    /// Existence, sizes, link targets and entry permissions.
    Quick,
    /// Quick checks plus SHA-256 of every file.
    Full,
}

/// Classify every package that is in the inventory or the catalog.
pub fn detect(
    components_directory: &Path,
    inventory: &Inventory,
    catalog: Option<&Catalog>,
    supervisor_version: &Version,
    target: &str,
    depth: DetectionDepth,
) -> Vec<ComponentStatus> {
    let mut ids: Vec<String> = inventory.packages.keys().cloned().collect();
    if let Some(catalog) = catalog {
        for package in &catalog.packages {
            if !ids.contains(&package.id) {
                ids.push(package.id.clone());
            }
        }
    }
    ids.sort();
    ids.into_iter()
        .map(|id| {
            let selection = catalog
                .and_then(|catalog| catalog.package(&id))
                .map(|package| package.selection)
                .or_else(|| inventory.get(&id).map(|installed| installed.selection));
            match inventory.get(&id) {
                None => {
                    let untracked = components_directory.join(&id).join(CURRENT_LINK);
                    ComponentStatus {
                        reason: fs::symlink_metadata(&untracked)
                            .is_ok()
                            .then(|| "untracked installation present".to_owned()),
                        id,
                        state: ComponentState::Absent,
                        installed_version: None,
                        selection,
                    }
                }
                Some(installed) => {
                    let (state, reason) = classify(
                        components_directory,
                        installed,
                        inventory,
                        supervisor_version,
                        target,
                        depth,
                    );
                    ComponentStatus {
                        id,
                        state,
                        installed_version: Some(installed.version.clone()),
                        selection,
                        reason,
                    }
                }
            }
        })
        .collect()
}

/// Check one installed package.
pub fn classify(
    components_directory: &Path,
    installed: &InstalledPackage,
    inventory: &Inventory,
    supervisor_version: &Version,
    target: &str,
    depth: DetectionDepth,
) -> (ComponentState, Option<String>) {
    if let Err(reason) = check_integrity(components_directory, installed, depth) {
        return (ComponentState::Damaged, Some(reason));
    }
    if installed.target != target {
        return (
            ComponentState::Incompatible,
            Some(format!(
                "built for {}, running on {target}",
                installed.target
            )),
        );
    }
    if let Some(minimum) = &installed.min_supervisor_version
        && supervisor_version < minimum
    {
        return (
            ComponentState::Incompatible,
            Some(format!("requires supervisor {minimum} or newer")),
        );
    }
    for dependency in &installed.dependencies {
        match inventory.get(&dependency.id) {
            Some(other) if dependency.version.matches(&other.version) => {}
            Some(other) => {
                return (
                    ComponentState::Incompatible,
                    Some(format!(
                        "requires {} {}, found {}",
                        dependency.id, dependency.version, other.version
                    )),
                );
            }
            None => {
                return (
                    ComponentState::Incompatible,
                    Some(format!("requires {} {}", dependency.id, dependency.version)),
                );
            }
        }
    }
    (ComponentState::Installed, None)
}

pub(crate) fn check_integrity(
    components_directory: &Path,
    installed: &InstalledPackage,
    depth: DetectionDepth,
) -> std::result::Result<(), String> {
    let package_dir = components_directory.join(&installed.id);
    let version_name = installed.version.to_string();
    match fs::read_link(package_dir.join(CURRENT_LINK)) {
        Ok(link) if link == Path::new(&version_name) => {}
        Ok(link) => return Err(format!("current points to {}", link.display())),
        Err(_) => return Err("current link is missing".into()),
    }
    let version_dir = package_dir.join(&version_name);
    let manifest = InstallManifest::load(&version_dir)
        .map_err(|_| "install manifest is missing or unreadable".to_owned())?;
    if manifest.id != installed.id || manifest.version != installed.version {
        return Err("install manifest does not match the inventory".into());
    }
    verify_files(&version_dir, &manifest, depth)?;
    if let Some(entry) = &installed.entry {
        let path = version_dir.join(entry);
        let metadata = fs::metadata(&path).map_err(|_| format!("entry {entry} is missing"))?;
        let executable = manifest.files.iter().any(|file| {
            matches!(file, ManifestEntry::File { path, executable: true, .. } if path == entry)
        });
        if executable && metadata.permissions().mode() & 0o111 == 0 {
            return Err(format!("entry {entry} is not executable"));
        }
    }
    for content in &installed.contents {
        if fs::symlink_metadata(version_dir.join(&content.path)).is_err() {
            return Err(format!("{} {} is missing", content.name, content.path));
        }
    }
    Ok(())
}

pub(crate) fn verify_files(
    root: &Path,
    manifest: &InstallManifest,
    depth: DetectionDepth,
) -> std::result::Result<(), String> {
    for file in &manifest.files {
        match file {
            ManifestEntry::File {
                path, size, sha256, ..
            } => {
                let full = root.join(path);
                let metadata =
                    fs::symlink_metadata(&full).map_err(|_| format!("{path} is missing"))?;
                if !metadata.is_file() || metadata.len() != *size {
                    return Err(format!("{path} was modified"));
                }
                if depth == DetectionDepth::Full {
                    let (_, digest) =
                        sha256_file(&full).map_err(|_| format!("{path} is unreadable"))?;
                    if &digest != sha256 {
                        return Err(format!("{path} checksum mismatch"));
                    }
                }
            }
            ManifestEntry::Symlink { path, target } => match fs::read_link(root.join(path)) {
                Ok(actual) if actual == Path::new(target) => {}
                _ => return Err(format!("{path} link was modified")),
            },
        }
    }
    Ok(())
}
