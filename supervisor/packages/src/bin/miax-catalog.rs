//! Developer tool for catalog signing keys and signed catalogs.
//!
//! ```text
//! miax-catalog keygen [--out-dir DIR] [--name NAME] [--key-id ID]
//! miax-catalog sign <catalog.json> --key <NAME.secret.json> [--out <signed.json>]
//! miax-catalog verify <signed.json> --public-key <NAME.public.json> [--allow-expired]
//! miax-catalog fetch <https-url> --public-key <NAME.public.json> --out <signed.json> [--allow-expired]
//! ```

use ed25519_dalek::SigningKey;
use miax_supervisor_packages::trust::{
    KeyFile, SignedCatalog, TrustedKeys, derive_key_id, sign_catalog,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

const USAGE: &str = "usage:
  miax-catalog keygen [--out-dir DIR] [--name NAME] [--key-id ID]
  miax-catalog sign <catalog.json> --key <secret key file> [--out <signed.json>]
  miax-catalog verify <signed.json> --public-key <public key file> [--allow-expired]
  miax-catalog fetch <https-url> --public-key <public key file> --out <signed.json> [--allow-expired]";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("miax-catalog: {message}");
            ExitCode::FAILURE
        }
    }
}

struct Arguments {
    positional: Vec<String>,
    options: Vec<(String, Option<String>)>,
}

impl Arguments {
    fn parse(raw: &[String], flags: &[&str], valued: &[&str]) -> Result<Self, String> {
        let mut positional = Vec::new();
        let mut options = Vec::new();
        let mut iter = raw.iter();
        while let Some(argument) = iter.next() {
            if flags.contains(&argument.as_str()) {
                options.push((argument.clone(), None));
            } else if valued.contains(&argument.as_str()) {
                let value = iter
                    .next()
                    .ok_or_else(|| format!("{argument} needs a value"))?;
                options.push((argument.clone(), Some(value.clone())));
            } else if argument.starts_with("--") {
                return Err(format!("unknown option {argument}\n{USAGE}"));
            } else {
                positional.push(argument.clone());
            }
        }
        Ok(Self {
            positional,
            options,
        })
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.options
            .iter()
            .rev()
            .find(|(option, _)| option == name)
            .and_then(|(_, value)| value.as_deref())
    }

    fn flag(&self, name: &str) -> bool {
        self.options.iter().any(|(option, _)| option == name)
    }

    fn single_positional(&self, what: &str) -> Result<&str, String> {
        match self.positional.as_slice() {
            [one] => Ok(one),
            _ => Err(format!("expected exactly one {what}\n{USAGE}")),
        }
    }
}

fn run(arguments: &[String]) -> Result<(), String> {
    let Some((command, rest)) = arguments.split_first() else {
        return Err(USAGE.into());
    };
    match command.as_str() {
        "keygen" => keygen(&Arguments::parse(
            rest,
            &[],
            &["--out-dir", "--name", "--key-id"],
        )?),
        "sign" => sign(&Arguments::parse(rest, &[], &["--key", "--out"])?),
        "verify" => verify(&Arguments::parse(
            rest,
            &["--allow-expired"],
            &["--public-key"],
        )?),
        "fetch" => fetch(&Arguments::parse(
            rest,
            &["--allow-expired"],
            &["--public-key", "--out"],
        )?),
        "help" | "--help" | "-h" => {
            println!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command {other}\n{USAGE}")),
    }
}

fn keygen(arguments: &Arguments) -> Result<(), String> {
    if !arguments.positional.is_empty() {
        return Err(USAGE.into());
    }
    let directory = PathBuf::from(arguments.value("--out-dir").unwrap_or("."));
    let name = arguments.value("--name").unwrap_or("catalog-signing");
    let key = SigningKey::generate(&mut rand_core::OsRng);
    let key_id = arguments
        .value("--key-id")
        .map(str::to_owned)
        .unwrap_or_else(|| derive_key_id(&key.verifying_key()));
    let secret_path = directory.join(format!("{name}.secret.json"));
    let public_path = directory.join(format!("{name}.public.json"));
    write_new(&secret_path, &KeyFile::secret(&key_id, &key), 0o600)?;
    write_new(
        &public_path,
        &KeyFile::public(&key_id, &key.verifying_key()),
        0o644,
    )?;
    let public = KeyFile::public(&key_id, &key.verifying_key());
    println!("key_id: {key_id}");
    println!("public_key: {}", public.public_key.unwrap_or_default());
    println!(
        "secret key: {} (keep private; never commit)",
        secret_path.display()
    );
    println!("public key: {}", public_path.display());
    Ok(())
}

fn sign(arguments: &Arguments) -> Result<(), String> {
    let catalog_path = arguments.single_positional("catalog file")?;
    let key_path = arguments.value("--key").ok_or("--key is required")?;
    let key_file = KeyFile::read(Path::new(key_path)).map_err(|error| error.to_string())?;
    let key = key_file.signing_key().map_err(|error| error.to_string())?;
    let catalog = fs::read_to_string(catalog_path)
        .map_err(|error| format!("cannot read {catalog_path}: {error}"))?;
    let signed =
        sign_catalog(&catalog, &key_file.key_id, &key).map_err(|error| error.to_string())?;
    let mut output = serde_json::to_vec_pretty(&signed).map_err(|error| error.to_string())?;
    output.push(b'\n');
    match arguments.value("--out") {
        Some(path) => {
            fs::write(path, &output).map_err(|error| format!("cannot write {path}: {error}"))
        }
        None => std::io::stdout()
            .write_all(&output)
            .map_err(|error| error.to_string()),
    }
}

fn verify(arguments: &Arguments) -> Result<(), String> {
    let signed_path = arguments.single_positional("signed catalog file")?;
    let bytes =
        fs::read(signed_path).map_err(|error| format!("cannot read {signed_path}: {error}"))?;
    verify_document(arguments, &bytes)
}

fn fetch(arguments: &Arguments) -> Result<(), String> {
    let url = arguments.single_positional("catalog URL")?;
    let out = arguments.value("--out").ok_or("--out is required")?;
    let downloader = miax_supervisor_packages::Downloader::new(
        miax_supervisor_packages::DownloadLimits::default(),
        "miax-catalog",
    )
    .map_err(|error| error.to_string())?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|error| error.to_string())?;
    let bytes = runtime
        .block_on(downloader.fetch_catalog(url))
        .map_err(|error| error.to_string())?;
    verify_document(arguments, &bytes)?;
    fs::write(out, bytes).map_err(|error| format!("cannot write {out}: {error}"))
}

fn verify_document(arguments: &Arguments, bytes: &[u8]) -> Result<(), String> {
    let key_path = arguments
        .value("--public-key")
        .ok_or("--public-key is required")?;
    let key_file = KeyFile::read(Path::new(key_path)).map_err(|error| error.to_string())?;
    let public = key_file
        .verifying_key()
        .map_err(|error| error.to_string())?;
    let mut keys = TrustedKeys::new();
    keys.add_base64(&key_file.key_id, &base64_public(&public))
        .map_err(|error| error.to_string())?;
    let envelope = SignedCatalog::parse(bytes).map_err(|error| error.to_string())?;
    let catalog = if arguments.flag("--allow-expired") {
        envelope
            .verify_signature(&keys)
            .and_then(|()| miax_supervisor_packages::Catalog::parse(envelope.catalog.as_bytes()))
    } else {
        envelope
            .verify(&keys, OffsetDateTime::now_utc(), None)
            .map(|verified| verified.catalog)
    }
    .map_err(|error| error.to_string())?;
    let packages: usize = catalog.packages.len();
    let versions: usize = catalog
        .packages
        .iter()
        .map(|package| package.versions.len())
        .sum();
    println!("valid signature by key {}", envelope.key_id);
    println!("sequence: {}", catalog.sequence);
    println!(
        "generated_at: {}",
        catalog.generated_at.format(&Rfc3339).unwrap_or_default()
    );
    println!(
        "expires_at: {}",
        catalog
            .expires_at
            .map(|date| date.format(&Rfc3339).unwrap_or_default())
            .unwrap_or_else(|| "none (online publication check)".to_owned())
    );
    println!(
        "channels: {}",
        catalog
            .channels
            .keys()
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("packages: {packages} ({versions} versions)");
    Ok(())
}

fn base64_public(key: &ed25519_dalek::VerifyingKey) -> String {
    KeyFile::public("", key).public_key.unwrap_or_default()
}

fn write_new(path: &Path, value: &KeyFile, mode: u32) -> Result<(), String> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(path)
        .map_err(|error| format!("cannot create {}: {error}", path.display()))?;
    file.write_all(&bytes)
        .map_err(|error| format!("cannot write {}: {error}", path.display()))
}
