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
            if let CommandParams::InstallLocalImport(import) = &params
                && let Some(id) = import.operation_id
            {
                match self.runtime.get_operation(id) {
                    Ok(_) => {
                        return Err(ControlError {
                            code: ControlErrorCode::InvalidRequest,
                            message: "operation ID is already in use".to_owned(),
                        });
                    }
                    Err(error) if error.code == ControlErrorCode::OperationNotFound => {}
                    Err(error) => return Err(error),
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use miax_supervisor_protocol::{InstallLocalImportParams, OperationState, PackageSpec};

    struct ExistingRuntimeOperation(Uuid);

    impl RuntimeController for ExistingRuntimeOperation {
        fn status(&self) -> Result<StatusReport, ControlError> {
            unreachable!()
        }

        fn start_operation(
            &self,
            _command: ControlCommand,
            _params: CommandParams,
        ) -> Result<Uuid, ControlError> {
            unreachable!()
        }

        fn get_operation(&self, id: Uuid) -> Result<OperationSnapshot, ControlError> {
            assert_eq!(id, self.0);
            Ok(OperationSnapshot {
                operation_id: id,
                state: OperationState::Succeeded,
                sequence: 0,
                percentage: None,
                message: None,
                result: None,
            })
        }
    }

    impl ManagedRuntime for ExistingRuntimeOperation {
        fn shutdown(&self) {}
        fn suspend(&self) -> Result<(), ControlError> {
            unreachable!()
        }
        fn resume(&self, _trial: bool) -> Result<(), ControlError> {
            unreachable!()
        }
    }

    #[test]
    fn local_import_cannot_reuse_a_runtime_operation_id() {
        let id = Uuid::new_v4();
        let controller = Controller::new(Arc::new(ExistingRuntimeOperation(id)), None);
        let result = controller.start_operation(
            ControlCommand::InstallLocalImport,
            CommandParams::InstallLocalImport(InstallLocalImportParams {
                source: "source".to_owned(),
                bundle_sha256: "a".repeat(64),
                packages: vec![PackageSpec {
                    id: "model".to_owned(),
                    version: None,
                }],
                channel: None,
                operation_id: Some(id),
            }),
        );
        assert_eq!(result.unwrap_err().code, ControlErrorCode::InvalidRequest);
    }
}
