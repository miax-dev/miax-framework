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
    "selection_unavailable": 409,
    "capability_unknown": 409,
    "capability_unsupported": 409,
    "setting_unknown": 409,
    "setting_unsupported": 409,
    "setting_fixed": 409,
    "invalid_setting": 422,
    "engine_closed": 503,
}


def error_status(error: ProviderError) -> int:
    """Map a provider failure to its HTTP response status."""
    return _STATUS_BY_CODE.get(error.code, 502)
