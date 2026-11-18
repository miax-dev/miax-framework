use miax_supervisor::handover::HANDOVER_EXIT_CODE;
use miax_supervisor::runtime::SUPERVISOR_VERSION;
use miax_supervisor::service::{Exit, run};
use miax_supervisor_protocol::PROTOCOL_VERSION;
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.as_slice() {
        [flag] if flag == "--version" || flag == "-V" => {
            println!(
                "miax-supervisor {SUPERVISOR_VERSION} (control protocol {}.{})",
                PROTOCOL_VERSION.major, PROTOCOL_VERSION.minor
            );
            ExitCode::SUCCESS
        }
        [flag, path] if flag == "--config" => match run(Path::new(path)) {
            Ok(Exit::Stopped) => ExitCode::SUCCESS,
            Ok(Exit::HandOver) => ExitCode::from(HANDOVER_EXIT_CODE),
            Err(message) => {
                eprintln!("miax-supervisor: {message}");
                ExitCode::FAILURE
            }
        },
        _ => {
            eprintln!("usage: miax-supervisor --config <path> | --version");
            ExitCode::from(2)
        }
    }
}
