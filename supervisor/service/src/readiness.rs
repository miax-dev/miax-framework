//! Minimal HTTP/1.1 GET readiness probe for a local runtime endpoint.

use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct HttpTarget {
    host: String,
    port: u16,
    path: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn probe_timeout_covers_the_entire_status_line() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            for byte in b"HTTP/1.1 200 OK\r\n" {
                if stream.write_all(&[*byte]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        let target = HttpTarget::parse(&format!("http://{address}/health/ready")).unwrap();
        let started = Instant::now();
        assert!(target.check(Duration::from_millis(250)).is_err());
        assert!(started.elapsed() < Duration::from_millis(500));
        server.join().unwrap();
    }
}

impl HttpTarget {
    /// Accepts `http://host[:port][/path]`; HTTPS is intentionally unsupported
    /// because the runtime listens on loopback.
    pub fn parse(url: &str) -> Result<Self, String> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| "only http:// URLs are supported".to_owned())?;
        let (authority, path) = match rest.find('/') {
            Some(index) => (&rest[..index], &rest[index..]),
            None => (rest, "/"),
        };
        if authority.is_empty() || authority.contains('@') {
            return Err("URL must name a host without credentials".to_owned());
        }
        let parse_port = |port: &str| {
            port.parse::<u16>()
                .map_err(|_| "invalid port in URL".to_owned())
        };
        let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            let (host, rest) = bracketed
                .split_once(']')
                .ok_or_else(|| "unterminated IPv6 address in URL".to_owned())?;
            match rest.strip_prefix(':') {
                Some(port) => (host, parse_port(port)?),
                None if rest.is_empty() => (host, 80),
                None => return Err("invalid authority in URL".to_owned()),
            }
        } else {
            match authority.rsplit_once(':') {
                Some((host, port)) => (host, parse_port(port)?),
                None => (authority, 80),
            }
        };
        if host.is_empty() {
            return Err("URL must name a host".to_owned());
        }
        Ok(Self {
            host: host.to_owned(),
            port,
            path: path.to_owned(),
        })
    }

    /// True only for an HTTP 200 response within `timeout`.
    pub fn is_ready(&self, timeout: Duration) -> bool {
        self.probe(timeout).unwrap_or(false)
    }

    /// Return a reason when the endpoint is unreachable or is not ready.
    pub fn check(&self, timeout: Duration) -> Result<(), String> {
        match self.probe(timeout) {
            Ok(true) => Ok(()),
            Ok(false) => Err("readiness endpoint did not return HTTP 200".to_owned()),
            Err(error) => Err(format!("readiness probe failed: {error}")),
        }
    }

    fn probe(&self, timeout: Duration) -> std::io::Result<bool> {
        let deadline = Instant::now() + timeout;
        let address = (self.host.as_str(), self.port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| std::io::Error::other("readiness host did not resolve"))?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "readiness probe timed out",
            ));
        }
        let mut stream = TcpStream::connect_timeout(&address, remaining)?;
        stream.set_write_timeout(Some(remaining))?;
        let host_header = if self.host.contains(':') {
            format!("[{}]:{}", self.host, self.port)
        } else {
            format!("{}:{}", self.host, self.port)
        };
        let request = format!(
            "GET {} HTTP/1.1\r\nHost: {host_header}\r\nUser-Agent: miax-supervisor\r\nAccept: */*\r\nConnection: close\r\n\r\n",
            self.path
        );
        stream.write_all(request.as_bytes())?;

        let mut status_line = Vec::new();
        let mut byte = [0u8; 1];
        while status_line.len() < 256 {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    "readiness probe timed out",
                ));
            }
            stream.set_read_timeout(Some(remaining))?;
            if stream.read(&mut byte)? == 0 {
                break;
            }
            if byte[0] == b'\n' {
                break;
            }
            status_line.push(byte[0]);
        }
        let status_line = String::from_utf8_lossy(&status_line);
        let mut parts = status_line.split_whitespace();
        let version_ok = parts.next().is_some_and(|part| part.starts_with("HTTP/1."));
        Ok(version_ok && parts.next() == Some("200"))
    }
}
