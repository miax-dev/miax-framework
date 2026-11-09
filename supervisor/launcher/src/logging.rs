//! Launcher records and captured supervisor output share one bounded sink.

use crate::config::LogsConfig;
use miax_supervisor_logging::RotatingFile;
use std::ffi::CString;
use std::fs::DirBuilder;
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::DirBuilderExt;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Duration;

static SINK: OnceLock<Arc<Sink>> = OnceLock::new();

struct Sink {
    file: Mutex<RotatingFile>,
    error: Mutex<Option<String>>,
}

impl Sink {
    fn write(&self, bytes: &[u8]) -> io::Result<()> {
        let result = self
            .file
            .lock()
            .map_err(|_| io::Error::other("log lock poisoned"))
            .and_then(|mut file| file.write_record(bytes));
        if let Err(error) = &result {
            self.failed(error.to_string());
        }
        result
    }

    fn failed(&self, message: String) {
        system_error(&format!("miax-launcher logging failed: {message}"));
        match self.error.lock() {
            Ok(mut error) => {
                if error.is_none() {
                    *error = Some(message);
                }
            }
            Err(_) => system_error("miax-launcher log error lock poisoned"),
        }
    }
}

pub fn configure(config: &LogsConfig) -> io::Result<()> {
    DirBuilder::new()
        .recursive(true)
        .mode(0o750)
        .create(&config.directory)?;
    let sink = Arc::new(Sink {
        file: Mutex::new(RotatingFile::open(
            config.directory.join("launcher.log"),
            config.max_bytes,
            config.max_files,
        )?),
        error: Mutex::new(None),
    });
    SINK.set(sink)
        .map_err(|_| io::Error::other("launcher logging already initialized"))
}

pub fn configured() -> bool {
    SINK.get().is_some()
}

pub fn error() -> Option<String> {
    SINK.get().and_then(|sink| match sink.error.lock() {
        Ok(error) => error.clone(),
        Err(_) => Some("log error lock poisoned".to_owned()),
    })
}

pub fn record(message: &str) {
    let line = format!("{} miax-launcher: {message}\n", crate::utc_timestamp());
    if let Some(sink) = SINK.get() {
        // Sink records failures for the launcher loop and reports via syslog,
        // never recursively into the failed file.
        let _ = sink.write(line.as_bytes());
    } else {
        eprint!("{line}");
        system_error(line.trim_end());
    }
}

pub fn system_error(message: &str) {
    let message = CString::new(message.replace('\0', "?")).expect("NULs replaced");
    unsafe {
        libc::syslog(libc::LOG_ERR, c"%s".as_ptr(), message.as_ptr());
    }
}

pub struct Capture {
    sink: Arc<Sink>,
    stopping: Arc<AtomicBool>,
    workers: Vec<JoinHandle<io::Result<()>>>,
}

impl Capture {
    pub fn start(child: &mut Child) -> io::Result<Self> {
        let sink = Arc::clone(
            SINK.get()
                .ok_or_else(|| io::Error::other("logging not configured"))?,
        );
        Self::with_sink(child, sink)
    }

    fn with_sink(child: &mut Child, sink: Arc<Sink>) -> io::Result<Self> {
        let mut capture = Self {
            sink,
            stopping: Arc::new(AtomicBool::new(false)),
            workers: Vec::new(),
        };
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| io::Error::other("supervisor stdout not piped"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| io::Error::other("supervisor stderr not piped"))?;
        capture.spawn(stdout)?;
        capture.spawn(stderr)?;
        Ok(capture)
    }

    fn spawn(&mut self, stream: impl Read + AsRawFd + Send + 'static) -> io::Result<()> {
        let flags = unsafe { libc::fcntl(stream.as_raw_fd(), libc::F_GETFL) };
        if flags < 0
            || unsafe { libc::fcntl(stream.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK) }
                < 0
        {
            return Err(io::Error::last_os_error());
        }
        let sink = Arc::clone(&self.sink);
        let stopping = Arc::clone(&self.stopping);
        self.workers.push(
            thread::Builder::new()
                .name("supervisor-output".into())
                .spawn(move || {
                    let result = pump(stream, &sink, &stopping);
                    if let Err(error) = &result {
                        sink.failed(error.to_string());
                    }
                    result
                })?,
        );
        Ok(())
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::SeqCst);
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                self.sink.failed("supervisor output thread panicked".into());
            }
        }
    }
}

fn pump(mut stream: impl Read, sink: &Sink, stopping: &AtomicBool) -> io::Result<()> {
    let mut buffer = [0; 8192];
    let mut final_bytes = 0;
    loop {
        let finishing = stopping.load(Ordering::SeqCst);
        // A descendant retaining a pipe must not hold up supervisor handover.
        if finishing && final_bytes >= 1024 * 1024 {
            return Err(io::Error::other(
                "supervisor output did not drain within 1 MiB after exit",
            ));
        }
        match stream.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(count) => {
                sink.write(&buffer[..count])?;
                if finishing {
                    final_bytes += count;
                }
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                if finishing {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::{Command, Stdio};

    #[test]
    fn captures_both_streams_and_bounds_flood_output() {
        let root =
            std::env::temp_dir().join(format!("miax-launcher-output-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let path = root.join("launcher.log");
        let sink = Arc::new(Sink {
            file: Mutex::new(RotatingFile::open(path.clone(), 128, 3).unwrap()),
            error: Mutex::new(None),
        });
        let run = |script: &str| {
            let mut child = Command::new("/bin/sh")
                .args(["-c", script])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let capture = Capture::with_sink(&mut child, Arc::clone(&sink)).unwrap();
            assert!(child.wait().unwrap().success());
            drop(capture);
            assert!(sink.error.lock().unwrap().is_none());
        };
        run("printf 'stdout-marker\\n'; printf 'stderr-marker\\n' >&2");
        let contents = fs::read_to_string(&path).unwrap();
        assert!(contents.contains("stdout-marker") && contents.contains("stderr-marker"));
        run("printf '%100000sstdout-end\\n' x; printf '%100000sstderr-end\\n' y >&2");
        let files: Vec<_> = fs::read_dir(&root).unwrap().collect();
        assert_eq!(files.len(), 3);
        assert!(
            files
                .iter()
                .all(|entry| entry.as_ref().unwrap().metadata().unwrap().len() <= 128)
        );
        drop(sink);
        fs::remove_dir_all(root).unwrap();
    }
}
