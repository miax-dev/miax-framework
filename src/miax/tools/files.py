"""File tools for agents: read, list, write, edit and delete."""

from pathlib import Path
import shutil

from .boundary import Access, Check, FolderTrust
from .engine import NativeTools, ToolHints, ToolResult
from .ownership import OwnershipError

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


def _blocked(check: Check | None, confirmed: bool = False) -> ToolResult | None:
    if check is None or (confirmed and check.code == 'confirm'):
        return None
    return ToolResult(check.message, code='denied')


def file_tools(boundary: FolderTrust, *, id: str = 'miax.tools.files') -> NativeTools:
    tools = NativeTools(id, guidance=(
        'Folder access and ownership are different. Names and folder suffixes never establish ownership. '
        'Only the host-selected workspace and valid managed worktrees are owned. Other folders need the '
        "user's read/full/blocked decision; record only the decision actually given. Never use blocked paths. "
        'Ask for confirmation when a tool requires it; do not invent consent. Use create_worktree to record '
        'new worktree/branch ownership and push_owned_branch for its initial publication. Use ordinary project '
        'branch names, not special agent prefixes. Do not edit ownership records or claim existing branches.'
    ))

    @tools.tool('read_file', 'Read a text file. Long files are returned in pages; use offset to continue.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path'], 'properties': {
                    'path': {'type': 'string', 'description': 'Absolute path, or relative to the workspace.'},
                    'offset': {'type': 'integer', 'minimum': 0, 'description': 'Character offset to start from.'},
                    'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_READ}}},
                hints=ToolHints(read_only=True, idempotent=True))
    def read_file(path: str, offset: int = 0, limit: int = MAX_READ):
        target = boundary.resolve(path)
        if denial := _blocked(boundary.check_read(target)):
            return denial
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
        if denial := _blocked(boundary.check_read(root)):
            return denial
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
                'workspace': str(boundary.default)}

    @tools.tool('write_file', 'Create or replace a text file, creating parent directories as needed.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path', 'content'], 'properties': {
                    'path': {'type': 'string'}, 'content': {'type': 'string'}, 'confirmed': _CONFIRMED}})
    def write_file(path: str, content: str, confirmed: bool = False):
        target = boundary.resolve(path)
        if denial := _blocked(boundary.check_change(target), confirmed):
            return denial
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
        if denial := _blocked(boundary.check_change(target), confirmed):
            return denial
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
        if target == boundary.default:
            return ToolResult('The workspace itself cannot be deleted.', True)
        if denial := _blocked(boundary.check_delete(target), confirmed):
            return denial
        if not target.exists() and not target.is_symlink():
            return ToolResult(f'{target} does not exist.', True)
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()
        return {'path': str(target), 'action': 'deleted'}

    @tools.tool('list_folder_trust', 'List the folders the user trusted (read or full) or blocked. Your workspace '
                'and still-valid managed worktrees are trusted; names alone grant no access.',
                {'type': 'object', 'additionalProperties': False, 'properties': {}},
                hints=ToolHints(read_only=True, idempotent=True))
    def list_folder_trust():
        return {'workspace': str(boundary.default),
                'owned_worktrees': [record['worktree'] for record in boundary.ownership.records
                                    if boundary.ownership.owns(Path(record['worktree']))],
                'rules': boundary.rules()}

    @tools.tool('create_worktree', 'Create a new worktree and a new normally named branch, recording ownership. '
                'Existing branches cannot be claimed by this operation.', {
                    'type': 'object', 'additionalProperties': False,
                    'required': ['repository', 'path', 'branch', 'start'],
                    'properties': {key: {'type': 'string'} for key in ('repository', 'path', 'branch', 'start')},
                })
    def create_worktree(repository: str, path: str, branch: str, start: str):
        source, target = boundary.resolve(repository), boundary.resolve(path)
        for location in (source, target):
            if denial := _blocked(boundary.check_change(location)):
                return denial
        try:
            return boundary.ownership.create_worktree(source, target, branch, start)
        except OwnershipError as error:
            return ToolResult(str(error), code='failed')

    @tools.tool('push_owned_branch', 'Publish a managed branch under its same name to one configured remote. '
                'First publication requires the remote branch to be absent. Later publication uses an exact '
                'lease; a changed remote or branch is refused.', {
                    'type': 'object', 'additionalProperties': False,
                    'required': ['repository', 'branch', 'remote'],
                    'properties': {key: {'type': 'string'} for key in ('repository', 'branch', 'remote')},
                })
    def push_owned_branch(repository: str, branch: str, remote: str):
        source = boundary.resolve(repository)
        if denial := _blocked(boundary.check_change(source)):
            return denial
        try:
            return boundary.ownership.push(source, branch, remote)
        except OwnershipError as error:
            return ToolResult(str(error), code='failed')

    @tools.tool('set_folder_trust', 'Record the user\'s decision about a folder. Subfolders inherit it; a more '
                'specific rule overrides it. Use only for a decision the user actually made, never on your own.',
                {'type': 'object', 'additionalProperties': False, 'required': ['path', 'access'], 'properties': {
                    'path': {'type': 'string'},
                    'access': {'type': 'string', 'enum': ['read', 'full', 'blocked', 'unset'],
                               'description': 'read: read-only. full: read, change and run commands. '
                                              'unset: remove the rule so the agent asks again.'},
                    'confirmed': {'type': 'boolean', 'description': 'Set to true only when the user stated this '
                                                                    'decision for this folder.'}}})
    def set_folder_trust(path: str, access: str, confirmed: bool = False):
        if not confirmed:
            return ToolResult('Confirmation needed: this changes the folder trust rules. Ask the user what access '
                              f'they want for {boundary.resolve(path)}, then call this tool again with their answer '
                              'and confirmed set to true.', code='denied')
        target = boundary.set(path, None if access == 'unset' else Access(access))
        return {'path': str(target), 'access': access}

    return tools
