import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app.routes import agent as agent_routes


class RunLookup:
    def __init__(self, run_id):
        self.run_id = run_id

    async def find_one(self, query, projection=None):
        return {"_id": self.run_id} if query.get("_id") == self.run_id else None


class EvidenceScreenshotRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_cited_web_screenshot_is_returned_from_run_scoped_storage(self):
        run_id = "a" * 32
        with tempfile.TemporaryDirectory() as temporary:
            upload_root = Path(temporary)
            screenshot = upload_root / "agent-runs" / run_id / "web-page-2.png"
            screenshot.parent.mkdir(parents=True)
            screenshot.write_bytes(b"png bytes")
            fake_db = SimpleNamespace(agent_runs=RunLookup(run_id))
            with patch.object(agent_routes, "db", fake_db), \
                    patch.object(agent_routes.settings, "upload_root", upload_root):
                response = await agent_routes.get_evidence_screenshot(run_id, 2)

        self.assertEqual(Path(response.path).name, "web-page-2.png")
        self.assertEqual(response.media_type, "image/png")

    async def test_invalid_page_number_is_not_served(self):
        with self.assertRaises(HTTPException) as error:
            await agent_routes.get_evidence_screenshot("a" * 32, 9)
        self.assertEqual(error.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
