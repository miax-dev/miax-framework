"""Small async client for the supervisor's language-neutral control protocol.

Each exchange owns its connection. Accepted operations outlive that connection;
poll their stable ID rather than reissuing a command after a transport failure.
"""

import asyncio
import json
from pathlib import Path
from uuid import uuid4


class SupervisorError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class SupervisorClient:
    def __init__(self, socket: Path, *, timeout: float = 30):
        self.socket = socket
        self.timeout = timeout

    async def request(self, command: str, params: dict | None = None) -> dict:
        return await self._exchange({
            "type": "request", "request_id": str(uuid4()), "command": command,
            **({"params": params} if params is not None else {}),
        })

    async def operation(self, operation_id: str) -> dict:
        return await self._exchange({
            "type": "get_operation", "request_id": str(uuid4()), "operation_id": operation_id,
        })

    async def _exchange(self, request: dict) -> dict:
        writer = None
        try:
            async with asyncio.timeout(self.timeout):
                reader, writer = await asyncio.open_unix_connection(self.socket, limit=65536)

                async def send(value: dict):
                    writer.write(json.dumps(value, separators=(",", ":")).encode() + b"\n")
                    await writer.drain()

                async def receive() -> dict:
                    try:
                        frame = await reader.readline()
                        if not frame:
                            raise SupervisorError("connection_lost", "The supervisor closed the connection.")
                        value = json.loads(frame)
                        if not isinstance(value, dict):
                            raise ValueError("Expected a JSON object")
                    except (ValueError, UnicodeError) as error:
                        raise SupervisorError("invalid_response", "The supervisor sent an invalid response.") from error
                    if value.get("type") == "error":
                        error = value.get("error", {})
                        if not isinstance(error, dict):
                            raise SupervisorError("invalid_response", "The supervisor sent an invalid error.")
                        raise SupervisorError(error.get("code", "supervisor_error"),
                                              error.get("message", "The supervisor rejected the request."))
                    return value

                await send({"type": "hello", "supported_versions": {
                    "major": 1, "minimum_minor": 0, "maximum_minor": 0,
                }})
                hello = await receive()
                if hello.get("type") != "hello_accepted" or hello.get("selected_version") != {"major": 1, "minor": 0}:
                    raise SupervisorError("incompatible_protocol", "The supervisor control protocol is incompatible.")
                await send(request)
                while True:
                    reply = await receive()
                    if reply.get("type") in {"operation_progress", "operation_finished"}:
                        continue
                    if reply.get("request_id") != request["request_id"]:
                        raise SupervisorError("invalid_response", "The supervisor response ID did not match.")
                    if reply.get("type") not in {"request_accepted", "response", "operation"}:
                        raise SupervisorError("invalid_response", "Unexpected supervisor response.")
                    return reply
        except TimeoutError as error:
            raise SupervisorError("supervisor_timeout", "The supervisor did not respond in time.") from error
        except OSError as error:
            raise SupervisorError("supervisor_unavailable", f"Cannot connect to the supervisor: {error}") from error
        finally:
            if writer:
                writer.close()
                try:
                    await writer.wait_closed()
                except ConnectionError:
                    pass
