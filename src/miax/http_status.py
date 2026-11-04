"""HTTP status mapping for execution errors; no HTTP framework dependency."""

from .providers.errors import ProviderError

_STATUS_BY_CODE = {
    "connection_not_available": 409,
    "model_not_available": 409,
    "model_not_supported": 409,
    "provider_timeout": 504,
    "provider_unavailable": 503,
    "provider_busy": 503,
    "provider_auth": 401,
    "provider_limit": 429,
}


def error_status(error: ProviderError) -> int:
    """Honor explicitly supplied legacy statuses, otherwise map the error code."""
    return error._legacy_status if error._legacy_status is not None else _STATUS_BY_CODE.get(error.code, 502)
