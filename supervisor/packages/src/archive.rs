//! Safe extraction of package artifacts.
//!
//! Every entry path must be relative and made of normal components. Symbolic
//! links must be relative and resolve inside the extraction root, entries are
//! never written through a previously extracted link, hard links and special
//! files are rejected, set-id bits are dropped, and the total number of
//! written bytes is capped.

use crate::catalog::ArchiveFormat;
use crate::error::{PackageError, Result};
use crate::util::{create_dir_all, hex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Component, Path, PathBuf};

/// One installed file, recorded in the installation manifest.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ManifestEntry {
    File {
        path: String,
        size: u64,
        sha256: String,
        executable: bool,
    },
    Symlink {
        path: String,
        target: String,
    },
}

impl ManifestEntry {
    pub fn path(&self) -> &str {
        match self {
            Self::File { path, .. } | Self::Symlink { path, .. } => path,
        }
    }
}

/// Unpack `archive` into the existing, empty `root`.
///
/// For [`ArchiveFormat::File`] the artifact is copied to `entry`; it is made
/// executable when `executable_entry` is set.
pub fn extract(
    format: ArchiveFormat,
    archive: &Path,
    root: &Path,
    entry: Option<&str>,
    executable_entry: bool,
    max_bytes: u64,
) -> Result<Vec<ManifestEntry>> {
    let executable_path = match entry {
        Some(entry) if executable_entry => normalize(Path::new(entry))?,
        _ => None,
    };
    let mut extractor = Extractor {
        root: root.to_path_buf(),
        remaining: max_bytes,
        entries: Vec::new(),
        executable_path,
    };
    let file = File::open(archive).map_err(|error| PackageError::io(archive, error))?;
    match format {
        ArchiveFormat::TarGz => extractor.tar_gz(file)?,
        ArchiveFormat::Zip => extractor.zip(file)?,
        ArchiveFormat::File => {
            let entry = entry.ok_or_else(|| {
                PackageError::Archive("format \"file\" requires an entry path".into())
            })?;
            let relative =
                normalize(Path::new(entry))?.ok_or_else(|| unsafe_entry(entry, "empty path"))?;
            let mode = if executable_entry { 0o755 } else { 0o644 };
            extractor.write_file(&relative, mode, file)?;
        }
    }
    extractor.verify_symlinks()?;
    Ok(extractor.entries)
}

struct Extractor {
    root: PathBuf,
    remaining: u64,
    entries: Vec<ManifestEntry>,
    /// Entry made executable regardless of the archive's mode bits.
    executable_path: Option<PathBuf>,
}

impl Extractor {
    fn tar_gz(&mut self, file: File) -> Result<()> {
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(file));
        let entries = archive
            .entries()
            .map_err(|error| PackageError::Archive(error.to_string()))?;
        for entry in entries {
            let mut entry = entry.map_err(|error| PackageError::Archive(error.to_string()))?;
            let raw_path = entry
                .path()
                .map_err(|error| PackageError::Archive(error.to_string()))?
                .into_owned();
            let display = raw_path.display().to_string();
            let entry_type = entry.header().entry_type();
            if entry_type.is_pax_global_extensions()
                || entry_type.is_pax_local_extensions()
                || entry_type.is_gnu_longname()
                || entry_type.is_gnu_longlink()
            {
                continue;
            }
            let Some(relative) = normalize(&raw_path)? else {
                continue;
            };
            if entry_type.is_dir() {
                self.create_dir(&relative)?;
            } else if entry_type.is_file() || entry_type.is_contiguous() {
                let mode = entry
                    .header()
                    .mode()
                    .map_err(|error| PackageError::Archive(error.to_string()))?;
                self.write_file(&relative, mode, &mut entry)?;
            } else if entry_type.is_symlink() {
                let target = entry
                    .link_name()
                    .map_err(|error| PackageError::Archive(error.to_string()))?
                    .ok_or_else(|| unsafe_entry(&display, "symlink without target"))?
                    .into_owned();
                self.create_symlink(&relative, &target)?;
            } else if entry_type.is_hard_link() {
                return Err(unsafe_entry(&display, "hard links are not supported"));
            } else {
                return Err(unsafe_entry(&display, "special files are not supported"));
            }
        }
        Ok(())
    }

    fn zip(&mut self, file: File) -> Result<()> {
        let mut archive =
            zip::ZipArchive::new(file).map_err(|error| PackageError::Archive(error.to_string()))?;
        for index in 0..archive.len() {
            let mut entry = archive
                .by_index(index)
                .map_err(|error| PackageError::Archive(error.to_string()))?;
            let name = entry.name().to_owned();
            let Some(relative) = normalize(Path::new(&name))? else {
                continue;
            };
            let mode = entry.unix_mode().unwrap_or(0o644);
            if entry.is_dir() {
                self.create_dir(&relative)?;
            } else if mode & 0o170000 == 0o120000 {
                if entry.size() > 4096 {
                    return Err(unsafe_entry(&name, "symlink target too long"));
                }
                let mut target = String::new();
                entry
                    .read_to_string(&mut target)
                    .map_err(|error| PackageError::Archive(error.to_string()))?;
                self.create_symlink(&relative, Path::new(&target))?;
            } else if mode & 0o170000 == 0 || mode & 0o170000 == 0o100000 {
                self.write_file(&relative, mode, &mut entry)?;
            } else {
                return Err(unsafe_entry(&name, "special files are not supported"));
            }
        }
        Ok(())
    }

    /// Create the parent directories of `relative`, refusing to traverse
    /// symbolic links extracted earlier.
    fn prepare_parent(&self, relative: &Path) -> Result<()> {
        let mut current = self.root.clone();
        if let Some(parent) = relative.parent() {
            for component in parent.components() {
                current.push(component);
                match fs::symlink_metadata(&current) {
                    Ok(metadata) if metadata.file_type().is_symlink() => {
                        return Err(unsafe_entry(
                            &relative.display().to_string(),
                            "path traverses a symbolic link",
                        ));
                    }
                    Ok(metadata) if metadata.is_dir() => {}
                    Ok(_) => {
                        return Err(unsafe_entry(
                            &relative.display().to_string(),
                            "parent is not a directory",
                        ));
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        fs::create_dir(&current)
                            .map_err(|error| PackageError::io(&current, error))?;
                    }
                    Err(error) => return Err(PackageError::io(&current, error)),
                }
            }
        }
        Ok(())
    }

    fn create_dir(&mut self, relative: &Path) -> Result<()> {
        self.prepare_parent(relative)?;
        let path = self.root.join(relative);
        match fs::symlink_metadata(&path) {
            Ok(metadata) if metadata.is_dir() => Ok(()),
            Ok(_) => Err(unsafe_entry(
                &relative.display().to_string(),
                "duplicate entry",
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => create_dir_all(&path),
            Err(error) => Err(PackageError::io(&path, error)),
        }
    }

    fn write_file(&mut self, relative: &Path, mode: u32, mut reader: impl Read) -> Result<()> {
        self.prepare_parent(relative)?;
        let path = self.root.join(relative);
        let executable =
            mode & 0o111 != 0 || self.executable_path.as_deref() == Some(relative);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(if executable { 0o755 } else { 0o644 })
            .open(&path)
            .map_err(|error| {
                if error.kind() == io::ErrorKind::AlreadyExists {
                    unsafe_entry(&relative.display().to_string(), "duplicate entry")
                } else {
                    PackageError::io(&path, error)
                }
            })?;
        let mut hasher = Sha256::new();
        let mut buffer = vec![0u8; 64 * 1024];
        let mut size = 0u64;
        loop {
            let read = reader
                .read(&mut buffer)
                .map_err(|error| PackageError::Archive(error.to_string()))?;
            if read == 0 {
                break;
            }
            if read as u64 > self.remaining {
                return Err(PackageError::Archive(
                    "unpacked content exceeds the size limit".into(),
                ));
            }
            self.remaining -= read as u64;
            size += read as u64;
            hasher.update(&buffer[..read]);
            file.write_all(&buffer[..read])
                .map_err(|error| PackageError::io(&path, error))?;
        }
        file.sync_all()
            .map_err(|error| PackageError::io(&path, error))?;
        self.entries.push(ManifestEntry::File {
            path: path_string(relative),
            size,
            sha256: hex(&hasher.finalize()),
            executable,
        });
        Ok(())
    }

    fn create_symlink(&mut self, relative: &Path, target: &Path) -> Result<()> {
        let display = relative.display().to_string();
        validate_link_target(relative, target).map_err(|reason| unsafe_entry(&display, reason))?;
        self.prepare_parent(relative)?;
        let path = self.root.join(relative);
        std::os::unix::fs::symlink(target, &path).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                unsafe_entry(&display, "duplicate entry")
            } else {
                PackageError::io(&path, error)
            }
        })?;
        self.entries.push(ManifestEntry::Symlink {
            path: path_string(relative),
            target: path_string(target),
        });
        Ok(())
    }
}

impl Extractor {
    /// Links are checked lexically on creation; chains of links can still
    /// resolve outside the root, so resolve each one after extraction.
    fn verify_symlinks(&self) -> Result<()> {
        let root =
            fs::canonicalize(&self.root).map_err(|error| PackageError::io(&self.root, error))?;
        for entry in &self.entries {
            if let ManifestEntry::Symlink { path, .. } = entry {
                let resolved = fs::canonicalize(self.root.join(path))
                    .map_err(|_| unsafe_entry(path, "symlink target does not exist"))?;
                if !resolved.starts_with(&root) {
                    return Err(unsafe_entry(path, "symlink resolves outside the package"));
                }
            }
        }
        Ok(())
    }
}

/// Normalise an archive path. Returns `None` for the root entry itself.
fn normalize(path: &Path) -> Result<Option<PathBuf>> {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Normal(part) => normalized.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(unsafe_entry(
                    &path.display().to_string(),
                    "parent directory reference",
                ));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(unsafe_entry(&path.display().to_string(), "absolute path"));
            }
        }
    }
    Ok((!normalized.as_os_str().is_empty()).then_some(normalized))
}

/// Check lexically that `target`, relative to the link's directory, stays
/// inside the extraction root.
fn validate_link_target(link: &Path, target: &Path) -> std::result::Result<(), &'static str> {
    if target.as_os_str().is_empty() {
        return Err("empty symlink target");
    }
    let mut depth: usize = link
        .parent()
        .map(|parent| parent.components().count())
        .unwrap_or(0);
    for component in target.components() {
        match component {
            Component::Normal(_) => depth += 1,
            Component::CurDir => {}
            Component::ParentDir => {
                depth = depth
                    .checked_sub(1)
                    .ok_or("symlink target escapes the package")?;
            }
            Component::RootDir | Component::Prefix(_) => return Err("absolute symlink target"),
        }
    }
    Ok(())
}

fn path_string(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn unsafe_entry(entry: &str, reason: &str) -> PackageError {
    PackageError::UnsafeArchive {
        entry: entry.to_owned(),
        reason: reason.to_owned(),
    }
}
