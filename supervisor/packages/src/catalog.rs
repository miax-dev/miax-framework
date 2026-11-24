//! Catalog body types and structural validation.

use crate::error::{PackageError, Result};
use crate::util::is_sha256_hex;
use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};
use time::OffsetDateTime;

pub const CATALOG_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub schema_version: u32,
    #[serde(with = "time::serde::rfc3339")]
    pub generated_at: OffsetDateTime,
    /// Monotonic publication number; clients reject lower values than the
    /// last accepted catalog.
    pub sequence: u64,
    #[serde(
        default,
        with = "time::serde::rfc3339::option",
        skip_serializing_if = "Option::is_none"
    )]
    pub expires_at: Option<OffsetDateTime>,
    pub channels: BTreeMap<String, ChannelInfo>,
    pub packages: Vec<PackageEntry>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ChannelInfo {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackageEntry {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub kind: PackageKind,
    pub selection: Selection,
    pub versions: Vec<PackageVersion>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PackageKind {
    Runtime,
    Module,
    Plugin,
    Model,
    Resource,
    Supervisor,
}

/// How the application treats the package when composing an installation.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Selection {
    /// Always installed; cannot be removed.
    Mandatory,
    /// Installed by default; the user may remove it.
    Essential,
    /// Installed only when requested.
    Optional,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PackageVersion {
    pub version: Version,
    /// Channels that offer this version.
    pub channels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_supervisor_version: Option<Version>,
    #[serde(
        default,
        with = "time::serde::rfc3339::option",
        skip_serializing_if = "Option::is_none"
    )]
    pub released_at: Option<OffsetDateTime>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dependencies: Vec<Dependency>,
    /// Artifacts keyed by target, e.g. `macos-arm64`, `macos-x86_64`.
    pub artifacts: BTreeMap<String, Artifact>,
    /// What the package provides. A package may mix modules, plugins, models
    /// and resources.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contents: Vec<ContentEntry>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Dependency {
    pub id: String,
    pub version: VersionReq,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Artifact {
    pub url: String,
    pub sha256: String,
    pub size: u64,
    pub format: ArchiveFormat,
    /// Executable or main file relative to the package root, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry: Option<String>,
    /// Upper bound for extracted bytes; defaults to the downloader limit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unpacked_size: Option<u64>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub enum ArchiveFormat {
    #[serde(rename = "tar.gz")]
    TarGz,
    #[serde(rename = "zip")]
    Zip,
    /// A single file installed under the name given by `entry`.
    #[serde(rename = "file")]
    File,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ContentEntry {
    pub kind: ContentKind,
    pub name: String,
    /// Path relative to the package root.
    pub path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContentKind {
    Runtime,
    Module,
    Plugin,
    Model,
    Resource,
    Executable,
}

impl Catalog {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let catalog: Self =
            serde_json::from_slice(bytes).map_err(|error| PackageError::json("catalog", error))?;
        catalog.validate()?;
        Ok(catalog)
    }

    pub fn package(&self, id: &str) -> Option<&PackageEntry> {
        self.packages.iter().find(|package| package.id == id)
    }

    /// Check the structural rules that do not depend on the client.
    pub fn validate(&self) -> Result<()> {
        self.validate_source(false)
    }

    pub(crate) fn validate_local(&self) -> Result<()> {
        self.validate_source(true)
    }

    fn validate_source(&self, local: bool) -> Result<()> {
        let invalid = |message: String| Err(PackageError::InvalidCatalog(message));
        if self.schema_version != CATALOG_SCHEMA_VERSION {
            return invalid(format!(
                "unsupported schema_version {} (expected {CATALOG_SCHEMA_VERSION})",
                self.schema_version
            ));
        }
        if self
            .expires_at
            .is_some_and(|expires| expires <= self.generated_at)
        {
            return invalid("expires_at must be later than generated_at".into());
        }
        if self.channels.is_empty() {
            return invalid("at least one channel is required".into());
        }
        for channel in self.channels.keys() {
            if !is_identifier(channel) {
                return invalid(format!("invalid channel name {channel:?}"));
            }
        }
        let ids: BTreeSet<&str> = self
            .packages
            .iter()
            .map(|package| package.id.as_str())
            .collect();
        if ids.len() != self.packages.len() {
            return invalid("package ids must be unique".into());
        }
        for package in &self.packages {
            package.validate(self, &ids, local)?;
        }
        Ok(())
    }
}

impl PackageEntry {
    fn validate(&self, catalog: &Catalog, ids: &BTreeSet<&str>, local: bool) -> Result<()> {
        let id = &self.id;
        let invalid =
            |message: String| Err(PackageError::InvalidCatalog(format!("{id}: {message}")));
        if !is_identifier(id) {
            return invalid("invalid package id".into());
        }
        if self.versions.is_empty() {
            return invalid("no versions".into());
        }
        let versions: BTreeSet<&Version> =
            self.versions.iter().map(|entry| &entry.version).collect();
        if versions.len() != self.versions.len() {
            return invalid("versions must be unique".into());
        }
        for version in &self.versions {
            let label = &version.version;
            if version.channels.is_empty() {
                return invalid(format!("{label}: no channels"));
            }
            for channel in &version.channels {
                if !catalog.channels.contains_key(channel) {
                    return invalid(format!("{label}: unknown channel {channel:?}"));
                }
            }
            for dependency in &version.dependencies {
                if dependency.id == *id {
                    return invalid(format!("{label}: depends on itself"));
                }
                if !ids.contains(dependency.id.as_str()) {
                    return invalid(format!("{label}: unknown dependency {:?}", dependency.id));
                }
            }
            if version.artifacts.is_empty() {
                return invalid(format!("{label}: no artifacts"));
            }
            for (target, artifact) in &version.artifacts {
                if !is_identifier(target) {
                    return invalid(format!("{label}: invalid target {target:?}"));
                }
                if local && !crate::local::is_bundle_path(&artifact.url) {
                    return invalid(format!("{label}/{target}: unsafe local artifact path"));
                }
                if !local && !artifact.url.starts_with("https://") {
                    return invalid(format!("{label}/{target}: url must use https"));
                }
                if !is_sha256_hex(&artifact.sha256) {
                    return invalid(format!(
                        "{label}/{target}: sha256 must be 64 lowercase hex digits"
                    ));
                }
                if let Some(entry) = &artifact.entry
                    && !is_safe_relative_path(entry)
                {
                    return invalid(format!("{label}/{target}: unsafe entry path {entry:?}"));
                }
                if artifact.format == ArchiveFormat::File && artifact.entry.is_none() {
                    return invalid(format!("{label}/{target}: format \"file\" requires entry"));
                }
            }
            for content in &version.contents {
                if !is_safe_relative_path(&content.path) {
                    return invalid(format!("{label}: unsafe content path {:?}", content.path));
                }
            }
        }
        Ok(())
    }

    /// Versions offered on `channel`, newest first.
    pub fn versions_in_channel<'a>(
        &'a self,
        channel: &str,
    ) -> impl Iterator<Item = &'a PackageVersion> + use<'a> {
        let mut versions: Vec<&PackageVersion> = self
            .versions
            .iter()
            .filter(|version| version.channels.iter().any(|name| name == channel))
            .collect();
        versions.sort_by(|left, right| right.version.cmp(&left.version));
        versions.into_iter()
    }

    pub fn version(&self, version: &Version) -> Option<&PackageVersion> {
        self.versions.iter().find(|entry| &entry.version == version)
    }
}

impl PackageVersion {
    pub fn supports_supervisor(&self, supervisor: &Version) -> bool {
        self.min_supervisor_version
            .as_ref()
            .is_none_or(|minimum| supervisor >= minimum)
    }
}

pub(crate) fn is_identifier(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && text
            .bytes()
            .next()
            .is_some_and(|first| first.is_ascii_lowercase() || first.is_ascii_digit())
        && text.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
}

/// A non-empty relative path made only of normal components.
pub(crate) fn is_safe_relative_path(text: &str) -> bool {
    let path = Path::new(text);
    !text.is_empty()
        && !text.contains('\0')
        && path
            .components()
            .all(|component| matches!(component, Component::Normal(_) | Component::CurDir))
        && path
            .components()
            .any(|component| matches!(component, Component::Normal(_)))
}
