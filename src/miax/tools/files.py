"""File tools for agents: read, list, write, edit and delete."""

from pathlib import Path
import shutil

from .boundary import Boundary, confirmation
from .engine import NativeTools, ToolHints, ToolResult

MAX_READ = 12000
MAX_ENTRIES = 400
_CONFIRMED = {'type': 'boolean', 'description': 'Set to true only after the user confirmed this action.'}


def _decode(data: bytes) -> str | None:
    if b'\0' in data[:8192]:
        return None
    try:
        return data.decode('utf-8')
    except UnicodeDecodeError:
        return data.decode('utf-8', errors='replace')


def file_tools(boundary: Boundary, *, id: str = 'miax.tools.files') -> NativeTools:
    tools = NativeTools(id)

    def denied(reason: str) -> ToolResult:
        return ToolResult(confirmation(reason), code='denied')

    @tools.tool('read_file', 'Read a text file. Long files are returned in pages; use offset to continue.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path'], 'properties': {
                    'path': {'type': 'string', 'description': 'Absolute path, or relative to the workspace.'},
                    'offset': {'type': 'integer', 'minimum': 0, 'description': 'Character offset to start from.'},
                    'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_READ}}},
                hints=ToolHints(read_only=True, idempotent=True))
    def read_file(path: str, offset: int = 0, limit: int = MAX_READ):
        target = boundary.resolve(path)
        if not target.is_file():
            return ToolResult(f'{target} is not a file.', True)
        text = _decode(target.read_bytes())
        if text is None:
            return ToolResult(f'{target} is binary ({target.stat().st_size} bytes); it cannot be read as text.', True)
        page = text[offset:offset + limit]
        following = offset + len(page)
        return {'path': str(target), 'content': page, 'total_chars': len(text),
                'next_offset': following if following < len(text) else None}

    @tools.tool('list_directory', 'List a directory. Depth above 1 lists nested entries.',
                {'type': 'object', 'additionalProperties': False, 'properties': {
                    'path': {'type': 'string', 'description': 'Defaults to the workspace.'},
                    'depth': {'type': 'integer', 'minimum': 1, 'maximum': 5}}},
                hints=ToolHints(read_only=True, idempotent=True))
    def list_directory(path: str | None = None, depth: int = 1):
        root = boundary.resolve(path) if path else boundary.default
        if not root.is_dir():
            return ToolResult(f'{root} is not a directory.', True)
        entries: list[str] = []
        truncated = False

        def walk(directory: Path, level: int):
            nonlocal truncated
            try:
                children = sorted(directory.iterdir(), key=lambda item: item.name)
            except OSError as error:
                entries.append(f'{directory.relative_to(root)}/ (unreadable: {error.strerror})')
                return
            for child in children:
                if len(entries) >= MAX_ENTRIES:
                    truncated = True
                    return
                directory_entry = child.is_dir() and not child.is_symlink()
                entries.append(str(child.relative_to(root)) + ('/' if directory_entry else ''))
                if directory_entry and level < depth:
                    walk(child, level + 1)

        walk(root, 1)
        return {'path': str(root), 'entries': entries, 'truncated': truncated,
                'workspace_roots': [str(item) for item in boundary.roots]}

    @tools.tool('write_file', 'Create or replace a text file, creating parent directories as needed.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path', 'content'], 'properties': {
                    'path': {'type': 'string'}, 'content': {'type': 'string'}, 'confirmed': _CONFIRMED}})
    def write_file(path: str, content: str, confirmed: bool = False):
        target = boundary.resolve(path)
        if not confirmed and (reason := boundary.check_change(target)):
            return denied(reason)
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content, encoding='utf-8')
        return {'path': str(target), 'action': 'replaced' if existed else 'created', 'chars': len(content)}

    @tools.tool('edit_file', 'Replace one exact, unique piece of text in a file.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path', 'old_text', 'new_text'],
                 'properties': {'path': {'type': 'string'}, 'old_text': {'type': 'string'},
                                'new_text': {'type': 'string'}, 'confirmed': _CONFIRMED}})
    def edit_file(path: str, old_text: str, new_text: str, confirmed: bool = False):
        target = boundary.resolve(path)
        if not confirmed and (reason := boundary.check_change(target)):
            return denied(reason)
        if not target.is_file():
            return ToolResult(f'{target} is not a file.', True)
        text = target.read_text(encoding='utf-8')
        count = text.count(old_text) if old_text else 0
        if count != 1:
            return ToolResult(f'old_text must match exactly once; it matched {count} times.', True)
        target.write_text(text.replace(old_text, new_text, 1), encoding='utf-8')
        return {'path': str(target), 'action': 'edited'}

    @tools.tool('delete_path', 'Delete a file, or a directory and everything in it.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path'], 'properties': {
                    'path': {'type': 'string'}, 'confirmed': _CONFIRMED}},
                hints=ToolHints(destructive=True))
    def delete_path(path: str, confirmed: bool = False):
        target = boundary.resolve(path)
        if target in boundary.roots:
            return ToolResult('A workspace root cannot be deleted.', True)
        if not confirmed and (reason := boundary.check_change(target)):
            return denied(reason)
        if not target.exists() and not target.is_symlink():
            return ToolResult(f'{target} does not exist.', True)
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()
        return {'path': str(target), 'action': 'deleted'}

    return tools
