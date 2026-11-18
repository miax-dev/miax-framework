//! The supervisor's [`RuntimeController`]: runtime commands go to the
//! [`ManagedRuntime`], package commands to the optional [`PackageService`].

use crate::packages::PackageService;
use crate::runtime::ManagedRuntime;
use miax_supervisor_protocol::{
    CommandParams, ControlCommand, ControlError, ControlErrorCode, ControlResponse,
    OperationSnapshot, StatusReport,
};
use miax_supervisor_server::RuntimeController;
use std::sync::Arc;
use uuid::Uuid;

pub struct Controller {
    runtime: Arc<dyn ManagedRuntime>,
    packages: Option<Arc<PackageService>>,
}

impl Controller {
    pub fn new(runtime: Arc<dyn ManagedRuntime>, packages: Option<Arc<PackageService>>) -> Self {
        Self { runtime, packages }
    }

    fn packages(&self) -> Result<&PackageService, ControlError> {
        self.packages.as_deref().ok_or_else(|| ControlError {
            code: ControlErrorCode::PackagesNotConfigured,
            message: "package management is not configured for this supervisor".to_owned(),
        })
    }
}

impl RuntimeController for Controller {
    fn status(&self) -> Result<StatusReport, ControlError> {
        let mut report = self.runtime.status()?;
        report.packages = self.packages.as_ref().map(|packages| packages.status());
        Ok(report)
    }

    fn respond(
        &self,
        command: ControlCommand,
        params: &CommandParams,
    ) -> Result<ControlResponse, ControlError> {
        match command {
            ControlCommand::Status => self.status().map(ControlResponse::from),
            ControlCommand::ListPackages
            | ControlCommand::CheckUpdates
            | ControlCommand::CancelOperation => self.packages()?.respond(command, params),
            _ => Err(ControlError {
                code: ControlErrorCode::UnsupportedCommand,
                message: format!("{} is an operation", command.name()),
            }),
        }
    }

    fn start_operation(
        &self,
        command: ControlCommand,
        params: CommandParams,
    ) -> Result<Uuid, ControlError> {
        if command.is_package_command() {
            self.packages()?.start_operation(command, params)
        } else {
            self.runtime.start_operation(command, params)
        }
    }

    fn get_operation(&self, operation_id: Uuid) -> Result<OperationSnapshot, ControlError> {
        match self.runtime.get_operation(operation_id) {
            Err(failure) if failure.code == ControlErrorCode::OperationNotFound => self
                .packages
                .as_ref()
                .and_then(|packages| packages.get_operation(operation_id))
                .ok_or(failure),
            other => other,
        }
    }
}
