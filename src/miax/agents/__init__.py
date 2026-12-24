"""Delegated agents: workers Roscoe can hand work to, each instruction running as a task.

External coding agents are driven through command-line adapters; helpers are
internal agents that run the tool loop with their own instructions.
"""

from .adapters import (
    Agent, AgentOutput, CommandAgent, claude_code, codex, copilot_cli, openhands, parse_claude_code, parse_codex,
    parse_copilot, parse_openhands,
)
from .delegation import (
    AGENTS, AgentError, AgentInfo, Agents, Delegation, DelegationListener, ModelNeeds, TranscriptEntry,
)
from .helper import Helper
from .module import AgentsModule
from .tools import agent_tools

__all__ = [
    'AGENTS', 'Agent', 'AgentError', 'AgentInfo', 'AgentOutput', 'Agents', 'AgentsModule', 'CommandAgent',
    'Delegation', 'DelegationListener', 'Helper', 'ModelNeeds', 'TranscriptEntry', 'agent_tools', 'claude_code', 'codex',
    'copilot_cli', 'openhands', 'parse_claude_code', 'parse_codex', 'parse_copilot', 'parse_openhands',
]
