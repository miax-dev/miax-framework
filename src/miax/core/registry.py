"""Contract registry: providers register implementations; consumers subscribe."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
import re

log = logging.getLogger(__name__)

_CONTRACT = re.compile(r'^[a-z][a-z0-9_.-]*/[1-9][0-9]*$')


class CoreError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def validate_contract(contract: str) -> str:
    """Contracts are versioned string IDs such as ``miax.tools/1``."""
    if not isinstance(contract, str) or not _CONTRACT.match(contract):
        raise CoreError('invalid_contract', f'Invalid contract ID: {contract!r}.')
    return contract


@dataclass(frozen=True, eq=False)
class Registration:
    contract: str
    implementation: object
    owner: str


@dataclass(frozen=True, eq=False)
class Subscription:
    contract: str
    owner: str
    added: Callable[[Registration], None]
    removed: Callable[[Registration], None] | None


class ContractRegistry:
    """Independent of specific contract types; any module may introduce new IDs."""

    def __init__(self):
        self._registrations: list[Registration] = []
        self._subscriptions: list[Subscription] = []

    def provide(self, contract: str, implementation: object, *, owner: str) -> Registration:
        registration = Registration(validate_contract(contract), implementation, owner)
        self._registrations.append(registration)
        for subscription in self._matching(contract):
            self._notify(subscription.added, registration)
        return registration

    def withdraw(self, registration: Registration):
        if registration not in self._registrations:
            return
        self._registrations.remove(registration)
        for subscription in self._matching(registration.contract):
            if subscription.removed is not None:
                self._notify(subscription.removed, registration)

    def subscribe(self, contract: str, added: Callable[[Registration], None],
                  removed: Callable[[Registration], None] | None = None, *, owner: str) -> Subscription:
        """Subscribe and replay providers that registered before this consumer arrived."""
        subscription = Subscription(validate_contract(contract), owner, added, removed)
        self._subscriptions.append(subscription)
        for registration in self.registrations(contract):
            self._notify(added, registration)
        return subscription

    def unsubscribe(self, subscription: Subscription):
        if subscription in self._subscriptions:
            self._subscriptions.remove(subscription)

    def registrations(self, contract: str) -> tuple[Registration, ...]:
        return tuple(item for item in self._registrations if item.contract == contract)

    def providers(self, contract: str) -> tuple[object, ...]:
        return tuple(item.implementation for item in self.registrations(contract))

    def first(self, contract: str) -> object | None:
        found = self.registrations(contract)
        return found[0].implementation if found else None

    def owned(self, owner: str) -> tuple[tuple[Registration, ...], tuple[Subscription, ...]]:
        return (tuple(item for item in self._registrations if item.owner == owner),
                tuple(item for item in self._subscriptions if item.owner == owner))

    def _matching(self, contract: str) -> tuple[Subscription, ...]:
        return tuple(item for item in self._subscriptions if item.contract == contract)

    @staticmethod
    def _notify(callback, registration: Registration):
        # One faulty consumer must not prevent other consumers or the provider.
        try:
            callback(registration)
        except Exception:  # noqa: BLE001
            log.exception('Contract subscriber failed for %s', registration.contract,
                          extra={'event': 'contract.subscriber_failed',
                                 'attributes': {'contract': registration.contract}})
