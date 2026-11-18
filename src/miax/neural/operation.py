"""Shared selection and settings evidence for concrete inference operations."""

from dataclasses import replace
from collections.abc import Mapping

from miax.neural.providers.contracts import ModelConnection
from miax.neural.providers.capabilities import AppliedSetting, Capabilities, InferenceReceipt, ProviderReceipt, SettingValue
from miax.neural.catalog.catalog import ResolvedModel


def selection_receipt(selected: ResolvedModel) -> InferenceReceipt:
    return InferenceReceipt(
        selected.connection.id, selected.connection.kind, selected.offering.provider_model,
        selected.offering.id, selected.model.id, selected.variant.id,
        requested_reference=selected.reference.id, allowed_providers=selected.reference.providers,
        selection_notes=tuple(f'{item.connection_id}: {item.criterion}: {item.reason}'
                              for item in selected.rejections),
        requirements=tuple(selected.reference.requirements.items()))


def initial_receipt(connection: ModelConnection, model: str, selection: InferenceReceipt | None,
                    settings: Mapping[str, SettingValue]) -> InferenceReceipt:
    receipt = selection or InferenceReceipt(connection.id, connection.kind, model)
    if (receipt.connection_id, receipt.provider_kind, receipt.requested_model) != (connection.id, connection.kind, model):
        raise ValueError('Inference selection evidence does not match the captured target.')
    return replace(receipt, provider=ProviderReceipt(settings=tuple(
        AppliedSetting(name, value, None) for name, value in settings.items())))


def checked_settings(capabilities: Capabilities, operation: str, settings: Mapping[str, SettingValue],
                     receipt: InferenceReceipt) -> tuple[dict[str, SettingValue], InferenceReceipt]:
    capabilities.check(operation, settings)
    fixed = {name: AppliedSetting(name, value, None, value, 'fixed')
             for name, value in settings.items() if capabilities.settings[name].state == 'fixed'}
    evidence = tuple(fixed.get(item.name, item) for item in receipt.provider.settings)
    return ({name: value for name, value in settings.items()
             if capabilities.settings[name].state == 'configurable'},
            replace(receipt, provider=replace(receipt.provider, settings=evidence)))


def reported_receipt(receipt: InferenceReceipt, provider: ProviderReceipt) -> InferenceReceipt:
    settings = {item.name: item for item in receipt.provider.settings}
    settings.update({item.name: replace(item, requested=settings[item.name].requested)
                     if item.name in settings else item for item in provider.settings})
    return replace(receipt, provider=replace(provider, settings=tuple(settings.values())))
