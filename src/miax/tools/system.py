"""Native system tools any MIAX assistant can offer."""

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from miax.tools.engine import NativeTools, ToolHints, ToolResult


def system_tools() -> NativeTools:
    tools = NativeTools('miax.tools.system')

    @tools.tool('get_current_time', 'Get the current local date, time and time zone, or the time in a named IANA time zone.',
                {'type': 'object', 'additionalProperties': False, 'properties': {'timezone': {
                    'type': 'string', 'description': 'Optional IANA time zone, for example Europe/London.'}}},
                hints=ToolHints(read_only=True))
    def get_current_time(timezone: str | None = None):
        if timezone:
            try:
                now = datetime.now(ZoneInfo(timezone))
            except (ZoneInfoNotFoundError, ValueError):
                return ToolResult(f'Unknown time zone: {timezone}.', True)
        else:
            now = datetime.now().astimezone()
        return {'iso': now.isoformat(timespec='seconds'), 'date': now.strftime('%A, %d %B %Y'),
                'time': now.strftime('%H:%M'), 'timezone': timezone or now.tzname()}

    return tools
