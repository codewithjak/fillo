import shutil
import unittest
from unittest.mock import patch

from app.agent.browser_actions import apply_field_values, submit_approved_form
from app.agent.schemas import (
    FormInspection, FormLocator, FormOption, InspectedFormField,
    InspectedSubmitControl,
)
from app.schema.index import AgentDraftField
from app.agent.url_reader import FetchedResource, _FORM_CONTROL_INSPECTION_SCRIPT


class BrowserDraftTests(unittest.IsolatedAsyncioTestCase):
    async def _browser(self, playwright):
        executable = shutil.which("google-chrome") or shutil.which("chromium")
        if not executable:
            self.skipTest("No local Chromium-compatible browser is installed")
        try:
            return await playwright.chromium.launch(headless=True, executable_path=executable)
        except Exception as exc:
            self.skipTest(f"Local browser cannot launch in this runtime: {type(exc).__name__}")

    async def test_native_controls_are_filled_without_submitting(self):
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")

        inspection = FormInspection(status="completed", fields=[
            InspectedFormField(
                field_id="name", label="Name", tag="input", type="text",
                locators=[FormLocator(strategy="id", value="name", unique=True)],
            ),
            InspectedFormField(
                field_id="country", label="Country", tag="select", type="select-one",
                options=[FormOption(label="Canada", value="ca"), FormOption(label="US", value="us")],
                locators=[FormLocator(strategy="id", value="country", unique=True)],
            ),
            InspectedFormField(
                field_id="choice", label="Choice", tag="input", type="checkbox",
                options=[FormOption(label="Choice", value="yes")],
                locators=[FormLocator(strategy="id", value="choice", unique=True)],
            ),
        ])
        draft_fields = [
            AgentDraftField(field_id="name", field_name="Name", value="Ada Lovelace", origin="user"),
            AgentDraftField(field_id="country", field_name="Country", value="United States", form_value="us", origin="proposal"),
            AgentDraftField(field_id="choice", field_name="Choice", value="yes", form_value="yes", origin="user"),
        ]

        async with async_playwright() as playwright:
            browser = await self._browser(playwright)
            try:
                page = await browser.new_page()
                await page.set_content(
                    '<form onsubmit="window.didSubmit = true"><input id="name" type="text">'
                    '<select id="country"><option value="ca">Canada</option>'
                    '<option value="us">US</option></select><label for="choice">Choice</label>'
                    '<input id="choice" type="checkbox" value="yes"><button type="submit">Save</button></form>'
                )
                errors = await apply_field_values(page, inspection, draft_fields)

                self.assertEqual(errors, [])
                self.assertEqual(await page.locator("#name").input_value(), "Ada Lovelace")
                self.assertEqual(await page.locator("#country").input_value(), "us")
                self.assertTrue(await page.locator("#choice").is_checked())
                self.assertFalse(await page.evaluate("Boolean(window.didSubmit)"))
            finally:
                await browser.close()

    async def test_inspector_returns_controls_and_submit_action_metadata(self):
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")
        async with async_playwright() as playwright:
            browser = await self._browser(playwright)
            try:
                page = await browser.new_page()
                await page.set_content(
                    '<form action="/create" method="post"><label for="name">Name</label>'
                    '<input id="name" name="name" required><button id="save" type="submit">Create record</button></form>'
                )
                inspected = await page.evaluate(
                    _FORM_CONTROL_INSPECTION_SCRIPT,
                    {"max_controls": 200, "max_options": 100},
                )

                self.assertEqual(inspected["fields"][0]["label"], "Name")
                self.assertEqual(len(inspected["submit_controls"]), 1)
                submit = inspected["submit_controls"][0]
                self.assertEqual(submit["label"], "Create record")
                self.assertEqual(submit["method"], "POST")
                self.assertTrue(any(item["strategy"] == "id" and item["unique"] for item in submit["locators"]))
            finally:
                await browser.close()

    async def test_approved_native_submission_uses_only_the_mocked_form_request(self):
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self.skipTest("Playwright is not installed")

        inspection = FormInspection(
            status="completed",
            fields=[InspectedFormField(
                field_id="name", label="Name", tag="input", type="text",
                locators=[FormLocator(strategy="id", value="name", unique=True)],
            )],
            submit_controls=[InspectedSubmitControl(
                field_id="submit-save", label="Save", form_index=0,
                method="POST", action="https://example.test/form",
                locators=[FormLocator(strategy="id", value="save", unique=True)],
            )],
        )
        fields = [AgentDraftField(
            field_id="name", field_name="Name", value="Ada Lovelace", origin="user"
        )]
        fetched = FetchedResource(
            body=(
                b'<html><body><form action="/form" method="post">'
                b'<input id="name" name="name"><button id="save" type="submit">Save</button>'
                b'</form></body></html>'
            ),
            content_type="text/html",
            final_url="https://example.test/form",
        )
        forwarded = []

        def fake_forward(method, url, **kwargs):
            forwarded.append((method, url, kwargs.get("body")))
            return 200, {"content-type": "text/html"}, b"<html><body>Application received</body></html>"

        with patch("app.agent.browser_actions.fetch_public_url", return_value=fetched), \
                patch("app.agent.browser_actions.forward_public_request", side_effect=fake_forward):
            async with async_playwright() as playwright:
                browser = await self._browser(playwright)
                try:
                    outcome = await submit_approved_form(
                        "https://example.test/form", inspection, fields, "submit-save"
                    )
                finally:
                    await browser.close()

        self.assertEqual(outcome["status"], "submitted")
        self.assertEqual(forwarded[0][0], "POST")
        self.assertEqual(forwarded[0][1], "https://example.test/form")
        self.assertEqual(len(forwarded), 1)


if __name__ == "__main__":
    unittest.main()
