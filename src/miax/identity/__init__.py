"""Component identities.

``Identity`` names modules, requests, tool calls, event subscriptions and later
daemons. It is a value: create one with ``Identity.new()`` or ``Identity(name)``.
``IdentityRegistry`` is an optional tracker for identities that must be
recorded, saved or linked. Neither is product or user identity.
"""

from .registry import IdentityError, IdentityRegistry, Record, Relation, validate_type_id
from .value import Identity

__all__ = ['Identity', 'IdentityError', 'IdentityRegistry', 'Record', 'Relation', 'validate_type_id']
