"""Safe execution failures identified by transport-independent error codes."""


class ProviderError(Exception):
    """An execution failure carrying a safe, caller-facing message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
