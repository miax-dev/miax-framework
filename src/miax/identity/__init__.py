"""Component identities.

Identities name modules, requests, event subscriptions, and later daemons.
They are not product or user identity. A path saves issuance; without one it
dies with the process.
"""

from .registry import Identity, IdentityError, IdentityRegistry, Issuance, Relation, TypeRegistration, validate_type_id

__all__ = [
    'Identity', 'IdentityError', 'IdentityRegistry', 'Issuance', 'Relation', 'TypeRegistration', 'validate_type_id',
]
