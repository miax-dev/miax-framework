"""Native Gemini REST transport, with caller-owned clients and credentials."""

from collections.abc import Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
import json
from types import MappingProxyType
from urllib.parse import quote
from uuid import uuid4

import httpx

from ..messages import Message, ToolCall, ToolSpec
from ..models import ModelInfo
from .errors import ProviderError
from .http import check_status, sse_data
from .inference import (
    AppliedSetting, Capabilities, ProviderModel, ProviderReceipt, SettingCapability,
    SettingValue, Usage, optional_text, token_count, validate_text_settings,
)
from .wire import tool_call
from .vectors import embedding_vectors, vector_settings

_SETTINGS = {
    'temperature': 'temperature', 'top_p': 'topP', 'top_k': 'topK',
    'max_output_tokens': 'maxOutputTokens', 'stop': 'stopSequences',
    'seed': 'seed', 'frequency_penalty': 'frequencyPenalty', 'presence_penalty': 'presencePenalty',
}


@dataclass(frozen=True)
class GeminiProvider:
    client: httpx.AsyncClient
    api_key: str = field(repr=False)
    models: tuple[str, ...] = ()
    base_url: str = 'https://generativelanguage.googleapis.com/v1beta'
    model_capabilities: Mapping[str, Capabilities] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, 'model_capabilities', MappingProxyType(dict(self.model_capabilities)))
        object.__setattr__(self, 'models', tuple(self._name(name) for name in self.models))

    @staticmethod
    def _name(model: str) -> str:
        name = model.removeprefix('models/')
        if not name or '/' in name or any(character in name for character in '?&#:'):
            raise ProviderError('invalid_model', 'A Gemini model ID must name one model resource.')
        return name

    @property
    def _headers(self) -> dict[str, str]:
        return {'x-goog-api-key': self.api_key}

    async def _request(self, path: str, *, payload: dict | None = None, params: dict | None = None) -> dict:
        try:
            response = await self.client.request(
                'GET' if payload is None else 'POST', self.base_url.rstrip('/') + path,
                headers=self._headers, json=payload, params=params, timeout=5 if payload is None else 120,
                follow_redirects=False)
            check_status(response)
            body = response.json()
            if not isinstance(body, dict) or body.get('error'):
                raise ValueError()
            return body
        except httpx.TimeoutException:
            raise ProviderError('provider_timeout', 'Gemini did not respond before the deadline.') from None
        except httpx.HTTPError:
            raise ProviderError('provider_unavailable', 'The connection to Gemini was interrupted.') from None
        except ValueError:
            raise ProviderError('invalid_response', 'Gemini returned an unexpected response.') from None

    def _capabilities(self, name: str, body: dict) -> Capabilities:
        if name in self.model_capabilities:
            return self.model_capabilities[name]
        methods = body.get('supportedGenerationMethods')
        if not isinstance(methods, list):
            raise ProviderError('invalid_response', 'Gemini returned invalid model capabilities.')
        settings = {}
        for setting, parameter in _SETTINGS.items():
            state = 'unknown'
            if setting in {'max_output_tokens', 'stop', 'seed', 'frequency_penalty', 'presence_penalty'}:
                state = 'configurable'
            elif parameter in body:
                state = 'configurable'
            elif setting == 'top_k':
                state = 'unsupported'
            settings[setting] = SettingCapability(state)
        return Capabilities(
            operations={'text.generate': 'supported' if 'generateContent' in methods else 'unsupported',
                        'text.embed': 'supported' if 'embedContent' in methods or 'batchEmbedContents' in methods else 'unsupported'},
            features={'streaming': 'supported' if 'generateContent' in methods else 'unsupported', 'tools': 'unknown'},
            settings={**settings, 'dimensions': SettingCapability('configurable')})

    async def discover(self) -> Sequence[ProviderModel]:
        found, token, seen = {}, None, set()
        while True:
            body = await self._request('/models', params={'pageToken': token} if token else None)
            entries = body.get('models')
            if not isinstance(entries, list):
                raise ProviderError('invalid_response', 'Gemini returned an unexpected model list.')
            for entry in entries:
                if not isinstance(entry, dict) or not isinstance(entry.get('name'), str):
                    raise ProviderError('invalid_response', 'Gemini returned an unexpected model list.')
                name = self._name(entry['name'])
                if name not in self.models:
                    continue
                capabilities = self._capabilities(name, entry)
                found[name] = ProviderModel(name, capabilities, aliases=(entry['name'],))
            token = body.get('nextPageToken')
            if not token:
                break
            if not isinstance(token, str) or token in seen:
                raise ProviderError('invalid_response', 'Gemini returned invalid model pagination.')
            seen.add(token)
        return [found[name] for name in self.models if name in found]

    async def list_models(self) -> Sequence[ModelInfo]:
        return [ModelInfo(model.id) for model in await self.discover()
                if model.capabilities.operations.get('text.generate') == 'supported']

    async def capabilities(self, model: str) -> Capabilities:
        name = self._name(model)
        if name not in self.models:
            raise ProviderError('model_not_available', 'This model is not enabled for this connection.')
        body = await self._request('/models/' + quote(name, safe=''))
        return self._capabilities(name, body)

    async def embed(self, inputs: Sequence[str], *, model: str, settings: Mapping[str, SettingValue]):
        name = self._name(model)
        if name not in self.models:
            raise ProviderError('model_not_available', 'This model is not enabled for this connection.')
        vector_settings(settings, 'text.embed')
        dimensions = {'outputDimensionality': settings['dimensions']} if 'dimensions' in settings else {}
        body = await self._request('/models/' + quote(name, safe='') + ':batchEmbedContents', payload={
            'requests': [{'model': 'models/' + name, 'content': {'parts': [{'text': text}]}, **dimensions}
                         for text in inputs]})
        yield self._receipt(body, ProviderReceipt(provider='google', settings=tuple(
            AppliedSetting(key, value, value) for key, value in settings.items())))
        for vector in embedding_vectors(body.get('embeddings'), len(inputs), indexed=False, key='values'):
            yield vector

    def _payload(self, messages: Sequence[Message], tools: Sequence[ToolSpec],
                 settings: Mapping[str, SettingValue]) -> dict:
        validate_text_settings(settings)
        contents, system, calls = [], [], {}
        for message in messages:
            if message.role == 'system':
                system.append({'text': message.content})
                continue
            parts = []
            if message.role == 'tool':
                call = calls.get(message.tool_call_id)
                if call is None:
                    raise ProviderError('invalid_input', 'A tool response has no matching Gemini function call.')
                result = {'name': call.name, 'response': {'result': message.content}}
                if 'gemini_call_id' in call.provider_data:
                    result['id'] = call.provider_data['gemini_call_id']
                parts.append({'functionResponse': result})
            else:
                if message.content:
                    parts.append({'text': message.content})
                for call in message.tool_calls:
                    calls[call.id] = call
                    function = {'name': call.name, 'args': dict(call.arguments)}
                    if 'gemini_call_id' in call.provider_data:
                        function['id'] = call.provider_data['gemini_call_id']
                    part = {'functionCall': function}
                    if 'gemini_thought_signature' in call.provider_data:
                        part['thoughtSignature'] = call.provider_data['gemini_thought_signature']
                    parts.append(part)
            if parts:
                role = 'model' if message.role == 'assistant' else 'user'
                if contents and contents[-1]['role'] == role:
                    contents[-1]['parts'].extend(parts)
                else:
                    contents.append({'role': role, 'parts': parts})
        payload = {'contents': contents}
        if system:
            payload['systemInstruction'] = {'parts': system}
        if settings:
            payload['generationConfig'] = {
                _SETTINGS[name]: list(value) if isinstance(value, tuple) else value for name, value in settings.items()}
        if tools:
            payload['tools'] = [{'functionDeclarations': [
                {'name': tool.name, 'description': tool.description, 'parametersJsonSchema': dict(tool.parameters)}
                for tool in tools]}]
        return payload

    @staticmethod
    def _receipt(body: dict, previous: ProviderReceipt) -> ProviderReceipt:
        metadata = body.get('usageMetadata')
        usage = previous.usage
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ProviderError('invalid_response', 'Gemini returned invalid usage accounting.')
            usage = Usage(token_count(metadata.get('promptTokenCount')), token_count(metadata.get('candidatesTokenCount')),
                          token_count(metadata.get('totalTokenCount')), token_count(metadata.get('cachedContentTokenCount')),
                          token_count(metadata.get('thoughtsTokenCount')))
        return replace(previous, model=optional_text(body, 'modelVersion') or previous.model, provider='google',
                       request_id=optional_text(body, 'responseId') or previous.request_id, usage=usage)

    @staticmethod
    def _parts(body: dict, tools: Sequence[ToolSpec], prefix: str, offset: int):
        try:
            feedback = body.get('promptFeedback') or {}
            if feedback.get('blockReason'):
                raise ProviderError('response_blocked', 'Gemini blocked the request.')
            candidates = body.get('candidates') or []
            if not isinstance(candidates, list) or len(candidates) > 1:
                raise ValueError()
            if not candidates:
                return (), None
            candidate = candidates[0]
            if candidate.get('index', 0) != 0:
                raise ValueError()
            content = candidate.get('content') or {}
            if content.get('role', 'model') != 'model':
                raise ValueError()
            parts = content.get('parts') or []
            if not isinstance(parts, list):
                raise ValueError()
            events = []
            for part in parts:
                if not isinstance(part, dict):
                    raise ValueError()
                if part.get('thought'):
                    continue
                if 'text' in part:
                    if not isinstance(part['text'], str):
                        raise ValueError()
                    events.append(part['text'])
                elif 'functionCall' in part and tools:
                    function = part['functionCall']
                    identifier = optional_text(function, 'id')
                    call = tool_call(identifier, function['name'], function.get('args', {}), offset + len(events))
                    data = {}
                    if identifier:
                        data['gemini_call_id'] = identifier
                    if 'thoughtSignature' in part:
                        if not isinstance(part['thoughtSignature'], str):
                            raise ValueError()
                        data['gemini_thought_signature'] = part['thoughtSignature']
                    events.append(replace(call, id=identifier or f'{prefix}_{offset + len(events)}',
                                          provider_data=data))
                else:
                    raise ValueError()
            reason = candidate.get('finishReason')
            if reason is not None and not isinstance(reason, str):
                raise ValueError()
            return tuple(events), reason
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ProviderError('invalid_response', 'Gemini returned an unexpected generation response.') from None

    async def generate(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = (),
                       settings: Mapping[str, SettingValue], stream: bool = True):
        name = self._name(model)
        if name not in self.models:
            raise ProviderError('model_not_available', 'This model is not enabled for this connection.')
        payload = self._payload(messages, tools, settings)
        receipt = ProviderReceipt(provider='google', settings=tuple(
            AppliedSetting(key, value, value) for key, value in settings.items()))
        path = self.base_url.rstrip('/') + '/models/' + quote(name, safe='')
        if not stream:
            body = await self._request('/models/' + quote(name, safe='') + ':generateContent', payload=payload)
            receipt = self._receipt(body, receipt)
            yield receipt
            events, reason = self._parts(body, tools, receipt.request_id or uuid4().hex, 0)
            yield replace(receipt, finish_reason=reason)
            for event in events:
                yield event
            if reason != 'STOP':
                raise ProviderError('response_incomplete', 'Gemini did not confirm a complete response.')
            return
        try:
            async with self.client.stream('POST', path + ':streamGenerateContent', params={'alt': 'sse'},
                                          headers=self._headers, json=payload, timeout=120, follow_redirects=False) as response:
                check_status(response)
                finished, offset, prefix = False, 0, uuid4().hex
                async for data in sse_data(response):
                    try:
                        body = json.loads(data)
                        if not isinstance(body, dict) or body.get('error'):
                            raise ValueError()
                    except ValueError:
                        raise ProviderError('invalid_response', 'Gemini returned an invalid streaming response.') from None
                    receipt = self._receipt(body, receipt)
                    yield receipt
                    events, reason = self._parts(body, tools, prefix, offset)
                    if finished and events:
                        raise ProviderError('invalid_response', 'Gemini returned content after completion.')
                    for event in events:
                        yield event
                    offset += len(events)
                    if reason is not None:
                        receipt = replace(receipt, finish_reason=reason)
                        yield receipt
                        if reason != 'STOP':
                            raise ProviderError('response_incomplete', 'Gemini stopped before completing its response.')
                        finished = True
                if not finished:
                    raise ProviderError('response_interrupted', 'Gemini ended without confirming completion.')
        except httpx.TimeoutException:
            raise ProviderError('provider_timeout', 'Gemini did not respond before the deadline.') from None
        except httpx.HTTPError:
            raise ProviderError('provider_unavailable', 'The connection to Gemini was interrupted.') from None

    async def complete_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()) -> Message:
        capabilities = await self.capabilities(model)
        capabilities.check('text.generate', {}, features=('tools',) if tools else ())
        text, calls = '', []
        async with aclosing(self.generate(messages, model=model, tools=tools, settings={}, stream=False)) as events:
            async for event in events:
                if isinstance(event, str):
                    text += event
                elif isinstance(event, ToolCall):
                    calls.append(event)
        return Message('assistant', text, tool_calls=tuple(calls))

    async def stream_turn(self, messages: Sequence[Message], *, model: str, tools: Sequence[ToolSpec] = ()):
        capabilities = await self.capabilities(model)
        capabilities.check('text.generate', {}, features=('streaming',) + (('tools',) if tools else ()))
        async with aclosing(self.generate(messages, model=model, tools=tools, settings={})) as events:
            async for event in events:
                if not isinstance(event, ProviderReceipt):
                    yield event

    async def complete(self, messages: Sequence[Message], *, model: str) -> str:
        return (await self.complete_turn(messages, model=model)).content

    async def stream(self, messages: Sequence[Message], *, model: str):
        async with aclosing(self.stream_turn(messages, model=model)) as events:
            async for event in events:
                yield event
