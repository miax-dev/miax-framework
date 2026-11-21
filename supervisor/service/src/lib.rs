#![cfg(unix)]
//! Optional MIAX supervisor: runs one application-configured runtime process,
//! recovers it after crashes, keeps bounded logs and incident bundles, and
//! serves the control protocol over a Unix-domain socket.

pub mod auth;
pub mod config;
pub mod control;
pub mod handover;
pub mod incident;
pub mod logging;
mod package_operations;
pub mod packages;
pub mod readiness;
pub mod runtime;
pub mod service;
pub mod state;
pub mod time;
