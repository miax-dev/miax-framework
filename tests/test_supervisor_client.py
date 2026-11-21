import asyncio
import json
from pathlib import Path
import shutil
import unittest
from uuid import uuid4

from miax.supervisor.client import SupervisorClient, SupervisorError


class SupervisorClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.root = Path("build/supervisor-python") / uuid4().hex[:8]
        self.root.mkdir(parents=True)
        self.socket = self.root / "control.sock"
        self.requests = []
        self.reply = None
        self.server = await asyncio.start_unix_server(self.handle, self.socket)

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        shutil.rmtree(self.root)

    async def handle(self, reader, writer):
        try:
            hello = json.loads(await reader.readline())
            self.requests.append(hello)
            writer.write(b'{"type":"hello_accepted","selected_version":{"major":1,"minor":0}}\n')
            await writer.drain()
            request = json.loads(await reader.readline())
            self.requests.append(request)
            if self.reply is None:
                reply = {"type": "response", "request_id": request["request_id"],
                         "response": {"kind": "packages", "packages": []}}
            else:
                reply = {**self.reply, "request_id": request["request_id"]}
            writer.write(b'{"type":"operation_progress","operation_id":"ignored","state":"running"}\n')
            writer.write(json.dumps(reply).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_negotiates_and_returns_matching_response(self):
        result = await SupervisorClient(self.socket).request("list_packages")
        self.assertEqual(result["response"]["packages"], [])
        self.assertEqual(self.requests[0]["type"], "hello")
        self.assertEqual(self.requests[1]["command"], "list_packages")

    async def test_operations_are_polled_by_id_without_reissuing_install(self):
        operation = str(uuid4())
        self.reply = {"type": "operation", "operation": {"operation_id": operation, "state": "running"}}
        result = await SupervisorClient(self.socket).operation(operation)
        self.assertEqual(result["operation"]["operation_id"], operation)
        self.assertEqual(self.requests[1]["type"], "get_operation")
        self.assertNotIn("command", self.requests[1])

    async def test_remote_errors_keep_their_code(self):
        self.reply = {"type": "error", "error": {"code": "package_busy", "message": "Busy"}}
        with self.assertRaises(SupervisorError) as caught:
            await SupervisorClient(self.socket).request("install", {"packages": [{"id": "example"}]})
        self.assertEqual(caught.exception.code, "package_busy")
        self.assertEqual(str(caught.exception), "Busy")

    async def test_unavailable_socket_is_explicit(self):
        with self.assertRaises(SupervisorError) as caught:
            await SupervisorClient(self.root / "missing.sock").request("status")
        self.assertEqual(caught.exception.code, "supervisor_unavailable")
