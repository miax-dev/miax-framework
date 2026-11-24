"""Runtime tools an agent uses to manage other agents, the work board and schedules."""

from dataclasses import asdict
from typing import TYPE_CHECKING

from miax.tools import ScopedTools

from .board import WORK_STATUSES

if TYPE_CHECKING:
    from .runtime import AgentNode, AgentRuntime


def _node(node: 'AgentNode') -> dict:
    info = node.info
    return {'id': info.id, 'name': info.name, 'profile': info.profile_id, 'status': info.status,
            'paused_for': info.paused_for, 'context_id': info.context_id,
            'children': [_node(child) for child in node.children]}


def _item(item) -> dict:
    data = asdict(item)
    data['created_at'], data['updated_at'] = item.created_at.isoformat(), item.updated_at.isoformat()
    return data


def _string(description: str) -> dict:
    return {'type': 'string', 'description': description}


def _includes_caller(runtime: 'AgentRuntime', target: str, caller, subtree: bool) -> bool:
    if caller.id == target:
        return True
    while subtree and caller.parent_id:
        if caller.parent_id == target:
            return True
        caller = runtime.agent(caller.parent_id)
    return False


def runtime_tools(runtime: 'AgentRuntime') -> ScopedTools:
    tools = ScopedTools('miax.agents')

    @tools.tool('list_profiles', 'List agent profiles that can be started.')
    def list_profiles(scope):
        return {'profiles': [{'id': profile.id, 'name': profile.name, 'description': profile.description}
                             for profile in runtime.profiles.profiles() if not profile.id.startswith('adhoc:')],
                'external_agents': [{'id': adapter.id, 'name': adapter.name, 'description': adapter.description}
                                    for adapter in runtime.adapters.values()]}

    @tools.tool('start_agent', 'Start a sub-agent for a task. Use a profile, or give a name and instructions to '
                'define a new kind of agent. Its reports arrive as events.', {
                    'type': 'object', 'properties': {
                        'task': _string('What the agent should do.'),
                        'profile': _string('Profile id from list_profiles.'),
                        'name': _string('Name for a newly defined agent.'),
                        'instructions': _string('Instructions for a newly defined agent.'),
                        'title': _string('Short title for the work context.'),
                        'context_id': _string('Existing context to continue, if any.')},
                    'required': ['task']})
    async def start_agent(scope, task, profile=None, name=None, instructions=None, title=None, context_id=None):
        caller = scope['agent']
        if profile is None:
            if not (name and instructions):
                return 'Give a profile, or both a name and instructions.'
            profile = runtime.profiles.ad_hoc(name, instructions, base=caller.profile)
        agent = await runtime.start(profile, task=task, parent_id=caller.id, title=title, context_id=context_id)
        return {'agent_id': agent.id, 'context_id': agent.context_id, 'status': agent.status}

    @tools.tool('start_external_agent', 'Hand a task to an external agent product such as a coding agent. '
                'list_profiles shows the available ones. Progress is mirrored and its result is reported to you.', {
                    'type': 'object', 'properties': {
                        'agent': _string('External agent id.'), 'task': _string('Complete task description.'),
                        'title': _string('Short title.'), 'cwd': _string('Working directory, if the agent allows.')},
                    'required': ['agent', 'task']})
    async def start_external_agent(scope, agent, task, title=None, cwd=None):
        external = await runtime.start_external(agent, task, parent_id=scope['agent_id'], title=title, cwd=cwd)
        return {'agent_id': external.id, 'context_id': external.context_id, 'item_id': external.work_item_id}

    @tools.tool('message_agent', 'Send a message to another running agent.', {
        'type': 'object', 'properties': {'agent_id': _string('Recipient.'), 'content': _string('Message.')},
        'required': ['agent_id', 'content']})
    def message_agent(scope, agent_id, content):
        runtime.send(agent_id, content, sender=scope['agent_id'], role='event')
        return 'Sent.'

    @tools.tool('report', 'Report interim progress to the agent that started you. Final answers are reported '
                'automatically.', {'type': 'object', 'properties': {'content': _string('Progress report.')},
                                   'required': ['content']})
    def report(scope, content):
        parent = scope['agent'].parent_id
        if not parent:
            return 'You have no parent agent.'
        runtime.send(parent, content, sender=scope['agent_id'], role='event', data={'kind': 'progress'})
        return 'Reported.'

    @tools.tool('stop_agent', 'Stop an agent and, by default, every agent it started.', {
        'type': 'object', 'properties': {'agent_id': _string('Agent to stop.'),
                                         'subtree': {'type': 'boolean', 'default': True}},
        'required': ['agent_id']})
    async def stop_agent(scope, agent_id, subtree=True):
        if scope.get('agent_turn') and _includes_caller(runtime, agent_id, scope['agent'], subtree):
            scope['agent']._after_current_tool(
                lambda: runtime.stop(agent_id, subtree=subtree, reason=f'stopped by {scope["agent_id"]}'))
            return 'Stop requested.'
        await runtime.stop(agent_id, subtree=subtree, reason=f'stopped by {scope["agent_id"]}')
        return 'Stopped.'

    @tools.tool('resume_agent', 'Answer a paused agent that reached an advisory limit.', {
        'type': 'object', 'properties': {'agent_id': _string('Paused agent.'),
                                         'proceed': {'type': 'boolean', 'description': 'False stops the turn.'}},
        'required': ['agent_id', 'proceed']})
    def resume_agent(scope, agent_id, proceed):
        return 'Answered.' if runtime.resume(agent_id, proceed) else 'That agent is not waiting for a decision.'

    @tools.tool('replace_agent', 'Continue an agent\'s work and context with another profile, for example a newer '
                'version.', {'type': 'object', 'properties': {'agent_id': _string('Agent to replace.'),
                                                              'profile': _string('New profile id.')},
                             'required': ['agent_id', 'profile']})
    async def replace_agent(scope, agent_id, profile):
        if scope.get('agent_turn') and agent_id == scope['agent_id']:
            selected = runtime.profiles.get(profile)
            scope['agent']._after_current_tool(lambda: runtime.replace(agent_id, selected))
            return {'status': 'replacement_requested'}
        agent = await runtime.replace(agent_id, profile)
        return {'agent_id': agent.id, 'context_id': agent.context_id}

    @tools.tool('list_agents', 'Show the running agent tree.', {
        'type': 'object', 'properties': {'include_stopped': {'type': 'boolean', 'default': False}}})
    def list_agents(scope, include_stopped=False):
        return [_node(node) for node in runtime.tree(include_stopped=include_stopped)]

    @tools.tool('create_work_item', 'Add an item to the shared work board.', {
        'type': 'object', 'properties': {
            'title': _string('Title.'), 'description': _string('Details.'),
            'owner': _string('Agent responsible, if any.'), 'parent_id': _string('Parent work item, if any.')},
        'required': ['title']})
    async def create_work_item(scope, title, description='', owner=None, parent_id=None):
        return _item(await runtime.create_work(title, created_by=scope['agent_id'], description=description,
                                               owner=owner, parent_id=parent_id, context_id=scope['context_id']))

    @tools.tool('update_work_item', 'Update a work item\'s status, owner or result, or add a note.', {
        'type': 'object', 'properties': {
            'item_id': _string('Work item.'), 'status': {'type': 'string', 'enum': list(WORK_STATUSES)},
            'owner': _string('New owner.'), 'result': _string('Outcome.'), 'note': _string('Progress note.')},
        'required': ['item_id']})
    async def update_work_item(scope, item_id, note=None, **changes):
        return _item(await runtime.update_work(item_id, by=scope['agent_id'], note=note,
                                               **{key: value for key, value in changes.items() if value is not None}))

    @tools.tool('list_work_items', 'List work board items.', {
        'type': 'object', 'properties': {
            'status': {'type': 'array', 'items': {'type': 'string', 'enum': list(WORK_STATUSES)}},
            'owner': _string('Only items owned by this agent.')}})
    async def list_work_items(scope, status=None, owner=None):
        return [_item(item) for item in await runtime.board.items(status=status, owner=owner)]

    @tools.tool('schedule_message', 'Deliver a message to an agent (default yourself) later, once or repeatedly.', {
        'type': 'object', 'properties': {
            'content': _string('Message to deliver.'), 'agent_id': _string('Recipient; defaults to you.'),
            'delay_seconds': {'type': 'number', 'minimum': 0},
            'every_seconds': {'type': 'number', 'exclusiveMinimum': 0}},
        'required': ['content']})
    def schedule_message(scope, content, agent_id=None, delay_seconds=0, every_seconds=None):
        item = runtime.schedule(agent_id or scope['agent_id'], content, delay=delay_seconds, every=every_seconds)
        return {'schedule_id': item.id, 'next_at': item.next_at.isoformat()}

    @tools.tool('cancel_schedule', 'Cancel a scheduled message.', {
        'type': 'object', 'properties': {'schedule_id': _string('Schedule.')}, 'required': ['schedule_id']})
    def cancel_schedule(scope, schedule_id):
        return 'Cancelled.' if runtime.cancel_schedule(schedule_id) else 'No such schedule.'

    return tools
