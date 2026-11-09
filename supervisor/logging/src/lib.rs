//! File rotation without runtime, package or supervisor dependencies.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

pub struct RotatingFile {
    path: PathBuf,
    max_bytes: u64,
    max_files: u32,
    file: File,
    size: u64,
}

impl RotatingFile {
    /// `max_files` includes the active file. Callers must serialize writes.
    pub fn open(path: PathBuf, max_bytes: u64, max_files: u32) -> io::Result<Self> {
        let max_bytes = max_bytes.max(1);
        let mut file = open_file(&path)?;
        let mut size = file.metadata()?.len();
        if size > max_bytes {
            // Adopt a legacy unbounded file without retaining an oversized
            // rotated copy. Copy its newest suffix forward in bounded chunks.
            let start = size - max_bytes;
            let mut offset = 0;
            let mut buffer = [0; 8192];
            while offset < max_bytes {
                let count = (max_bytes - offset).min(buffer.len() as u64) as usize;
                let count = file.read_at(&mut buffer[..count], start + offset)?;
                if count == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "log changed while bounding its legacy contents",
                    ));
                }
                file.write_all_at(&buffer[..count], offset)?;
                offset += count as u64;
            }
            file.set_len(max_bytes)?;
            size = max_bytes;
        }
        file.seek(SeekFrom::End(0))?;
        Ok(Self {
            path,
            max_bytes,
            max_files: max_files.max(1),
            file,
            size,
        })
    }

    pub fn write_record(&mut self, record: &[u8]) -> io::Result<()> {
        // Retain the newest data, even for an oversized unterminated record.
        let limit = usize::try_from(self.max_bytes).unwrap_or(usize::MAX);
        let record = &record[record.len().saturating_sub(limit)..];
        if self.size > 0 && record.len() as u64 > self.max_bytes - self.size {
            self.rotate()?;
        }
        self.file.write_all(record)?;
        self.size += record.len() as u64;
        Ok(())
    }

    fn rotate(&mut self) -> io::Result<()> {
        self.file.flush()?;
        if self.max_files > 1 {
            match fs::remove_file(rotated_path(&self.path, self.max_files - 1)) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
            for index in (1..self.max_files - 1).rev() {
                let from = rotated_path(&self.path, index);
                match fs::rename(&from, rotated_path(&self.path, index + 1)) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error),
                }
            }
            fs::rename(&self.path, rotated_path(&self.path, 1))?;
            self.file = open_file(&self.path)?;
        } else {
            self.file.set_len(0)?;
            self.file.seek(SeekFrom::Start(0))?;
        }
        self.size = 0;
        Ok(())
    }
}

pub fn rotated_path(path: &Path, index: u32) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{index}"));
    PathBuf::from(name)
}

fn open_file(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .mode(0o640)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "log is not a regular file",
        ));
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn bounds_legacy_files_rotations_and_unterminated_records() {
        for keep in [1, 3] {
            let root = std::env::temp_dir().join(format!(
                "miax-rotation-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&root).unwrap();
            let path = root.join("launcher.log");
            fs::write(&path, b"old-data-newest").unwrap();
            let mut log = RotatingFile::open(path.clone(), 6, keep).unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"newest");
            for _ in 0..10 {
                log.write_record(b"123456").unwrap();
            }
            log.write_record(b"oversized-tail").unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"d-tail");
            let files: Vec<_> = fs::read_dir(&root).unwrap().collect();
            assert_eq!(files.len(), keep as usize);
            assert!(
                files
                    .iter()
                    .all(|entry| entry.as_ref().unwrap().metadata().unwrap().len() <= 6)
            );
            drop(log);
            fs::remove_dir_all(root).unwrap();
        }
    }
}
