"""Process-local component identities.

Identities name modules, requests, and later daemons or subscribers. They are
not product or user identity. Issuance dies with the process.
"""

from .registry import Identity, IdentityError, IdentityRegistry, Issuance, TypeRegistration, validate_type_id

__all__ = [
    'Identity', 'IdentityError', 'IdentityRegistry', 'Issuance', 'TypeRegistration', 'validate_type_id',
]
