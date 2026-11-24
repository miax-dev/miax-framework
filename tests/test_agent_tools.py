import asyncio
from pathlib import Path
import tempfile
import unittest

import httpx

from miax.tools import Boundary
from miax.web import DuckDuckGoSearch, FallbackSearch, SearchError

DDG_PAGE = """
<div class="result results_links result--ad"><a class="result__a" href="https://ads.example/x">Ad</a></div>
<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fpage&rut=1">Example <b>page</b></a>
<a class="result__snippet">A useful snippet.</a></div>
"""


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name).resolve()
        self.boundary = Boundary([self.root])

    def tearDown(self):
        self.directory.cleanup()

    def test_changes_inside_roots_are_free_and_outside_need_confirmation(self):
        self.assertIsNone(self.boundary.check_change(self.root / "a.txt"))
        self.assertIsNotNone(self.boundary.check_change(Path("/etc/hosts")))

    def test_commands_needing_confirmation(self):
        free = ["make build", f"rm -rf {self.root}/build", "rm -rf build", "git commit -m x"]
        guarded = ["sudo make install", "git push origin main", "rm -rf /usr/local/x",
                   "echo ok && rm ~/notes.txt", "dd if=x of=/dev/disk2"]
        for command in free:
            self.assertIsNone(self.boundary.check_command(command, self.root), command)
        for command in guarded:
            self.assertIsNotNone(self.boundary.check_command(command, self.root), command)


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
