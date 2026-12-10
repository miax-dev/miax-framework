import asyncio
from pathlib import Path
import subprocess
import tempfile
import unittest

import httpx

from miax.tools import Access, FolderTrust, file_tools
from miax.web import DuckDuckGoSearch, FallbackSearch, SearchError

DDG_PAGE = """
<div class="result results_links result--ad"><a class="result__a" href="https://ads.example/x">Ad</a></div>
<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage&rut=1">Example <b>page</b></a>
<a class="result__snippet">A useful snippet.</a></div>
"""


class FolderTrustTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name).resolve()
        self.home, self.projects = base / "home", base / "projects"
        self.trust = FolderTrust(self.home, store=base / "trust.json")

    def tearDown(self):
        self.directory.cleanup()

    def code(self, check):
        return check.code if check else None

    def test_folders_start_untrusted_and_rules_inherit_with_specific_overrides(self):
        app, private = self.projects / "app", self.projects / "private"
        self.assertEqual(self.code(self.trust.check_read(app / "a.py")), "untrusted")
        self.trust.set(self.projects, Access.READ)
        self.trust.set(private, Access.BLOCKED)
        self.assertIsNone(self.trust.check_read(app / "a.py"))
        self.assertEqual(self.code(self.trust.check_change(app / "a.py")), "untrusted")
        self.assertEqual(self.code(self.trust.check_read(private / "x")), "blocked")
        self.trust.set(app, Access.FULL)
        self.assertIsNone(self.trust.check_change(app / "a.py"))
        self.assertEqual(FolderTrust(self.home, store=self.trust.store).rules(), self.trust.rules())

    def test_owned_folders_are_free_and_foreign_deletes_need_confirmation(self):
        worktree = self.projects / "app.agent-worktrees" / "task"
        roscoe_worktree = self.projects / "app.roscoe-worktrees" / "task"
        roscoe_trust = FolderTrust(self.home, store=self.trust.store, worktree_suffix=".roscoe-worktrees",
                                   branch_prefix="roscoe/")
        self.assertTrue(self.trust.owned(worktree))
        self.assertFalse(self.trust.owned(roscoe_worktree))
        self.assertTrue(roscoe_trust.owned(roscoe_worktree))
        self.assertFalse(roscoe_trust.owned(worktree))
        self.assertIsNone(self.trust.check_delete(self.home / "build"))
        self.assertIsNone(self.trust.check_command("rm -rf build", worktree))
        self.assertIsNone(roscoe_trust.check_command("rm -rf build", roscoe_worktree))
        self.trust.set(self.projects, Access.FULL)
        self.assertEqual(self.code(self.trust.check_delete(self.projects / "notes.txt")), "confirm")
        self.assertEqual(self.code(self.trust.check_command("make && rm notes.txt", self.projects)), "confirm")

    def test_commands_needing_confirmation(self):
        free = ["make build", "git push -u origin agent/speech", "gh pr create --fill", "git merge develop"]
        guarded = ["sudo make install", "git push origin develop", "git push --tags", "gh pr merge 12",
                   "git branch -D develop", "git branch -D roscoe/speech", "dd if=x of=/dev/disk2"]
        for command in free:
            self.assertIsNone(self.trust.check_command(command, self.home), command)
        for command in guarded:
            self.assertEqual(self.code(self.trust.check_command(command, self.home)), "confirm", command)
        roscoe_trust = FolderTrust(self.home, worktree_suffix=".roscoe-worktrees", branch_prefix="roscoe/")
        self.assertIsNone(roscoe_trust.check_command("git push -u origin roscoe/speech", self.home))
        self.assertIsNone(roscoe_trust.check_command("git branch -D roscoe/speech", self.home))

    def test_changes_to_protected_paths_and_guarded_commands_need_confirmation(self):
        code = self.projects / "app" / "src" / "agent"
        code.mkdir(parents=True)
        subprocess.run(["git", "init", "-q"], cwd=self.projects / "app", check=True)
        trust = FolderTrust(self.home, store=self.trust.store, protected={code: "it changes running code"},
                            command_guard=lambda words, cwd: "it restarts the agent" if words[:2] == ["agent", "restart"]
                            else None)
        self.assertIsNone(self.code(trust.check_change(self.home / "x")))
        trust.set(self.trust.store.parent, Access.FULL)
        self.assertEqual(self.code(trust.check_change(self.trust.store)), "confirm")
        app = self.projects / "app"
        self.assertIsNone(trust.check_read(code / "main.py"))
        self.assertIsNone(trust.check_change(app / "README"))
        self.assertIsNone(trust.check_command("make test", app))
        for change in (trust.check_change(code / "main.py"), trust.check_delete(code),
                       trust.check_command("cp patch.py src/agent/main.py", app),
                       trust.check_command("make", code), trust.check_command("git pull", app),
                       trust.check_command(f"git -C {app} checkout develop", self.home),
                       trust.check_command("agent restart", self.home)):
            self.assertEqual(self.code(change), "confirm")


class FileToolTests(unittest.TestCase):
    def test_trust_rules_change_only_with_confirmation(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            trust = FolderTrust(base / "home", store=base / "trust.json")
            tools = file_tools(trust)
            arguments = {"path": str(base / "projects"), "access": "full"}
            refused = asyncio.run(tools.invoke("set_folder_trust", arguments))
            self.assertEqual(refused.code, "denied")
            self.assertEqual(trust.rules(), {})
            asyncio.run(tools.invoke("set_folder_trust", {**arguments, "confirmed": True}))
            self.assertEqual(trust.rules(), {str(base / "projects"): "full"})


class SearchTests(unittest.TestCase):
    def test_duckduckgo_parses_organic_results_and_decodes_redirects(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=DDG_PAGE))

        async def run():
            async with httpx.AsyncClient(transport=transport) as client:
                return await DuckDuckGoSearch(client).search("example", limit=5)

        results = asyncio.run(run())
        self.assertEqual([(hit.url, hit.title, hit.snippet) for hit in results.hits],
                         [("https://example.org/page", "Example page", "A useful snippet.")])

    def test_duckduckgo_rate_limit_falls_through(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(202, text="anomaly"))

        async def run():
            async with httpx.AsyncClient(transport=transport) as client:
                return await FallbackSearch([DuckDuckGoSearch(client)]).search("x", limit=3)

        with self.assertRaises(SearchError):
            asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
