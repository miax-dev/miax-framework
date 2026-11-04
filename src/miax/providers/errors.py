"""Safe execution failures identified by transport-independent error codes."""


class ProviderError(Exception):
    """An execution failure carrying a safe, caller-facing message.

    New callers supply a code and message. The optional status argument and
    status property retain the old ModelError contract for existing consumers;
    HTTP mappings live outside the provider and conversation implementations.
    """

    def __init__(self, code: str, message: str, status: int | None = None):
        super().__init__(message)
        self.code = code
        self._legacy_status = status

    @property
    def status(self) -> int:
        # Compatibility access does not load FastAPI or any optional dependency.
        from ..http_status import error_status
        return error_status(self)
