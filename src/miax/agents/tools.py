"""Tools Roscoe uses to delegate work to agents."""

from typing import TYPE_CHECKING

from miax.tools import ScopedTools, ToolHints

from .delegation import AgentError, ModelNeeds, describe, describe_all

if TYPE_CHECKING:
    from .delegation import Agents

GUIDANCE = '''You can delegate work to agents (list_agents shows which are available here).
Delegate only when a task needs an agent's abilities, such as substantial coding in a
project folder, or would take long. Give a complete, self-contained instruction: the
agent sees nothing of this conversation. A delegation runs on its own; its result is
reported back to this conversation when it finishes, so do not wait or poll for it.
Use message_delegation to steer one, stop_delegation to stop it, and read_delegation
to look at what it has done.'''


def _string(description: str) -> dict:
    return {'type': 'string', 'description': description}


def agent_tools(agents: 'Agents') -> ScopedTools:
    tools = ScopedTools('miax.agents', guidance=GUIDANCE)

    @tools.tool('list_agents', 'List the agents available for delegation on this device.',
                hints=ToolHints(read_only=True))
    def list_agents(scope):
        return {'agents': [{'id': info.id, 'name': info.name, 'description': info.description,
                            'supports_model_selection': info.supports_model_selection,
                            'supports_model_requirements': info.supports_model_requirements}
                           for info in agents.available()]}

    @tools.tool('delegate', 'Give an agent a task to work on by itself. Its result is reported back later.', {
        'type': 'object', 'properties': {
            'agent': _string('Agent id from list_agents.'),
            'instruction': _string('Complete, self-contained instruction.'),
            'title': _string('Short title for the work.'),
            'cwd': _string('Project folder to work in, for agents that accept one.'),
            'model': _string('Optional exact model name for an agent that supports selecting one.'),
            'task_area': _string('Optional kind of work, such as coding, for an agent that chooses its model by '
                                 'need. Do not combine with model.'),
            'minimum_strength': {'type': 'number', 'minimum': 0, 'maximum': 1,
                                 'description': 'Optional lowest acceptable model quality from 0 to 1, for an agent '
                                                'that chooses its model by need.'}},
        'required': ['agent', 'instruction']}, hints=ToolHints(open_world=True))
    def delegate(scope, agent, instruction, title=None, cwd=None, model=None, task_area=None, minimum_strength=None):
        needs = (ModelNeeds(task_area, minimum_strength)
                 if task_area is not None or minimum_strength is not None else None)
        record = agents.delegate(agent, instruction, title=title, cwd=cwd, parent_task=scope.get('task_id'),
                                 conversation=scope.get('conversation_id'), model=model, needs=needs)
        return describe(record)

    @tools.tool('list_delegations', 'List work delegated from this conversation, or everywhere with all=true.', {
        'type': 'object', 'properties': {'all': {'type': 'boolean'}}}, hints=ToolHints(read_only=True))
    def list_delegations(scope, all=False):
        conversation = None if all else scope.get('conversation_id')
        return {'delegations': describe_all(agents.delegations(conversation=conversation))}

    @tools.tool('read_delegation', "Read the latest entries of a delegation's transcript.", {
        'type': 'object', 'properties': {'delegation': _string('Delegation id.'),
                                         'last': {'type': 'integer', 'minimum': 1, 'maximum': 100}},
        'required': ['delegation']}, hints=ToolHints(read_only=True))
    def read_delegation(scope, delegation, last=20):
        return {**describe(agents.delegation(delegation)),
                'transcript': [{'role': entry.role, 'text': entry.text}
                               for entry in agents.transcript(delegation, last=last)]}

    @tools.tool('message_delegation', 'Send more instructions to a delegation; a finished one continues its work.', {
        'type': 'object', 'properties': {'delegation': _string('Delegation id.'), 'message': _string('Message.')},
        'required': ['delegation', 'message']})
    def message_delegation(scope, delegation, message):
        return describe(agents.send(delegation, message))

    @tools.tool('stop_delegation', 'Stop a running delegation.', {
        'type': 'object', 'properties': {'delegation': _string('Delegation id.')}, 'required': ['delegation']},
        hints=ToolHints(destructive=True))
    async def stop_delegation(scope, delegation):
        return describe(await agents.stop(delegation))

    return tools


__all__ = ['AgentError', 'GUIDANCE', 'agent_tools']
