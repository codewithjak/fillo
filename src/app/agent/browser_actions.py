"""Controlled browser actions for creating a non-submitted form draft."""

import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

from app.agent.schemas import FormInspection
from app.agent.url_reader import (
    MAX_WEB_PAGE_BYTES,
    MAX_WEB_PAGE_REQUESTS,
    FetchedResource,
    _add_base_url,
    fetch_public_url,
    forward_public_request,
)
from app.schema.index import AgentDraftField


async def apply_field_values(
    page,
    inspection: FormInspection,
    fields: list[AgentDraftField],
    *,
    clear_unproposed: bool = False,
) -> list[str]:
    """Fill exact unique locators and verify the rendered values without submitting."""
    targets = {field.field_id: field for field in inspection.fields}
    errors: list[str] = []
    selected_ids = {field.field_id for field in fields}
    if clear_unproposed:
        errors.extend(await _clear_unproposed_fields(page, inspection, selected_ids))
    for draft in fields:
        target = targets.get(draft.field_id)
        if target is None:
            errors.append(f"The field {draft.field_id} is no longer in the inspected form.")
            continue
        locator = _unique_locator(page, target)
        if locator is None:
            errors.append(f"No unique browser locator still matches {_name(target)}.")
            continue
        try:
            count = await locator.count()
            if count != 1:
                errors.append(f"The browser locator for {_name(target)} is no longer unique.")
                continue
            actual = await locator.evaluate(
                "el => ({tag: el.tagName.toLowerCase(), type: (el.type || el.getAttribute('role') || '').toLowerCase()})"
            )
            if actual["tag"] != target.tag.lower():
                errors.append(f"The control for {_name(target)} changed since inspection.")
                continue
            if target.tag.lower() == "input" and actual["type"] != target.type.lower():
                errors.append(f"The input type for {_name(target)} changed since inspection.")
                continue
            if target.type.lower() in {"select-one", "combobox"}:
                if draft.form_value is None:
                    errors.append(f"No validated option is available for {_name(target)}.")
                    continue
                if target.tag.lower() != "select":
                    errors.append(f"Custom combobox controls cannot be filled safely: {_name(target)}.")
                    continue
                await locator.select_option(value=draft.form_value)
            elif target.type.lower() == "select-multiple":
                await locator.select_option(value=draft.form_values)
            elif target.type.lower() in {"radio", "checkbox"}:
                selected = draft.form_value
                if selected is None:
                    errors.append(f"No validated option is available for {_name(target)}.")
                    continue
                current_value = await locator.get_attribute("value")
                current_value = current_value if current_value is not None else "on"
                if current_value != selected:
                    errors.append(f"The selected option for {_name(target)} changed since inspection.")
                    continue
                await locator.check()
            elif target.type.lower() in {"listbox"}:
                errors.append(f"Custom listbox controls cannot be filled safely: {_name(target)}.")
            else:
                await locator.fill(draft.value)

            if target.type.lower() not in {"radio", "checkbox"}:
                if target.type.lower() == "select-multiple":
                    actual_values = await locator.evaluate(
                        "el => Array.from(el.selectedOptions).map(option => option.value)"
                    )
                    if actual_values != draft.form_values:
                        errors.append(f"The selected values for {_name(target)} could not be verified.")
                else:
                    if target.tag.lower() in {"input", "textarea", "select"}:
                        actual_value = await locator.input_value()
                    else:
                        actual_value = await locator.inner_text()
                    expected_value = draft.form_value if target.type.lower() == "select-one" else draft.value
                    if actual_value != expected_value:
                        errors.append(f"The browser did not retain the proposed value for {_name(target)}.")
            if target.constraints.get("pattern") and await locator.evaluate(
                "element => element.validity && element.validity.patternMismatch"
            ):
                errors.append(f"The value for {_name(target)} does not satisfy the browser pattern constraint.")
        except Exception as exc:
            errors.append(f"Could not fill {_name(target)}: {type(exc).__name__}.")
    return errors


async def render_non_submitted_draft(
    url: str,
    inspection: FormInspection,
    fields: list[AgentDraftField],
    screenshot_path: Path,
) -> None:
    """Render a public page through the SSRF-safe fetcher, fill it, and save a screenshot.

    All browser requests are re-fetched through Fillo's public URL validator. The
    draft context blocks non-GET methods and further navigations, so this function
    cannot submit a form.
    """
    fetched = await asyncio.to_thread(fetch_public_url, url)
    request_state = {"count": 1, "bytes": len(fetched.body), "initial_pending": True}
    semaphore = asyncio.Semaphore(4)
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is required to create a browser draft") from exc

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            context = await browser.new_context(
                viewport={"width": 1365, "height": 900},
                device_scale_factor=1,
                service_workers="block",
            )

            async def route_request(route) -> None:
                request = route.request
                if urlsplit(request.url).scheme.lower() not in {"http", "https"}:
                    await route.abort("blockedbyclient")
                    return
                if request_state["count"] >= MAX_WEB_PAGE_REQUESTS:
                    await route.abort("blockedbyclient")
                    return
                request_state["count"] += 1
                if request.method not in {"GET", "HEAD"}:
                    await route.abort("blockedbyclient")
                    return
                initial_url = fetched.final_url.split("#", 1)[0]
                request_url = request.url.split("#", 1)[0]
                if request.is_navigation_request() and request_url != initial_url:
                    await route.abort("blockedbyclient")
                    return
                if request_state["initial_pending"] and request.is_navigation_request() and request_url == initial_url:
                    request_state["initial_pending"] = False
                    resource = fetched
                    body = _add_base_url(resource.body, fetched.final_url)
                    content_type = "text/html; charset=utf-8"
                else:
                    try:
                        async with semaphore:
                            resource = await asyncio.to_thread(
                                fetch_public_url,
                                request.url,
                                max_download_bytes=8 * 1024 * 1024,
                            )
                    except Exception:
                        await route.abort("blockedbyclient")
                        return
                    request_state["bytes"] += len(resource.body)
                    if request_state["bytes"] > MAX_WEB_PAGE_BYTES:
                        await route.abort("blockedbyclient")
                        return
                    body = resource.body
                    content_type = resource.content_type
                await route.fulfill(
                    status=200,
                    body=b"" if request.method == "HEAD" else body,
                    headers={"content-type": content_type},
                )

            await context.route("**/*", route_request)

            async def block_socket(websocket) -> None:
                await websocket.close(code=1008, reason="WebSockets are disabled during draft creation")

            await context.route_web_socket("**/*", block_socket)
            page = await context.new_page()
            await page.goto(fetched.final_url, wait_until="domcontentloaded", timeout=20_000)
            await page.wait_for_timeout(1000)
            errors = await apply_field_values(page, inspection, fields, clear_unproposed=True)
            if errors:
                raise ValueError("; ".join(errors))
            screenshot_path.parent.mkdir(parents=True, exist_ok=True)
            await page.screenshot(path=str(screenshot_path), type="png", full_page=False)
        finally:
            await browser.close()


async def submit_approved_form(
    url: str,
    inspection: FormInspection,
    fields: list[AgentDraftField],
    submit_control_id: str | None = None,
) -> dict[str, str]:
    """Submit one explicitly approved, simple same-origin HTML form safely.

    Forms with multiple forms, multiple submit buttons, cross-origin actions,
    or scripted XHR submissions are not executed by this generic adapter.
    """
    fetched = await asyncio.to_thread(fetch_public_url, url)
    initial_origin = _origin(fetched.final_url)
    request_state = {
        "count": 1,
        "bytes": len(fetched.body),
        "initial_pending": True,
        "click_started": False,
        "submission_attempted": False,
        "redirects": 0,
        "http_status": 0,
    }
    action_state: dict[str, str] = {}
    semaphore = asyncio.Semaphore(4)
    try:
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise RuntimeError("Playwright is required to execute an approved form") from exc

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True)
        try:
            context = await browser.new_context(
                viewport={"width": 1365, "height": 900},
                device_scale_factor=1,
                service_workers="block",
            )

            async def route_request(route) -> None:
                request = route.request
                if urlsplit(request.url).scheme.lower() not in {"http", "https"}:
                    await route.abort("blockedbyclient")
                    return
                if request_state["count"] >= MAX_WEB_PAGE_REQUESTS:
                    await route.abort("blockedbyclient")
                    return
                request_state["count"] += 1
                initial_url = fetched.final_url.split("#", 1)[0]
                request_url = request.url.split("#", 1)[0]
                if request_state["initial_pending"] and request.is_navigation_request() and request_url == initial_url:
                    request_state["initial_pending"] = False
                    await route.fulfill(
                        status=200,
                        body=_add_base_url(fetched.body, fetched.final_url),
                        headers={"content-type": "text/html; charset=utf-8"},
                    )
                    return

                if request.method not in {"GET", "HEAD", "POST"}:
                    await route.abort("blockedbyclient")
                    return
                if request.is_navigation_request() and not request_state["click_started"]:
                    await route.abort("blockedbyclient")
                    return
                if request.method == "POST" or (
                    request.is_navigation_request() and request_state["click_started"]
                ):
                    if not request_state["click_started"] or not request.is_navigation_request():
                        await route.abort("blockedbyclient")
                        return
                    if request_state["submission_attempted"]:
                        if request.method != "GET" or _origin(request.url) != initial_origin or request_state["redirects"] >= 4:
                            await route.abort("blockedbyclient")
                            return
                        request_state["redirects"] += 1
                    else:
                        if not _matches_approved_action(
                            request.url, request.method, action_state, initial_origin
                        ):
                            await route.abort("blockedbyclient")
                            return
                        request_state["submission_attempted"] = True
                    try:
                        status_code, headers, body = await asyncio.to_thread(
                            forward_public_request,
                            request.method,
                            request.url,
                            headers=await request.all_headers(),
                            body=request.post_data_buffer,
                        )
                    except Exception:
                        await route.abort("failed")
                        return
                    request_state["http_status"] = status_code
                    request_state["bytes"] += len(body)
                    if request_state["bytes"] > MAX_WEB_PAGE_BYTES:
                        await route.abort("blockedbyclient")
                        return
                    await route.fulfill(status=status_code, headers=headers, body=body)
                    return

                if request.method not in {"GET", "HEAD"}:
                    await route.abort("blockedbyclient")
                    return
                try:
                    async with semaphore:
                        resource = await asyncio.to_thread(
                            fetch_public_url,
                            request.url,
                            max_download_bytes=8 * 1024 * 1024,
                        )
                except Exception:
                    await route.abort("blockedbyclient")
                    return
                request_state["bytes"] += len(resource.body)
                if request_state["bytes"] > MAX_WEB_PAGE_BYTES:
                    await route.abort("blockedbyclient")
                    return
                await route.fulfill(
                    status=200,
                    body=b"" if request.method == "HEAD" else resource.body,
                    headers={"content-type": resource.content_type},
                )

            await context.route("**/*", route_request)

            async def block_socket(websocket) -> None:
                await websocket.close(code=1008, reason="WebSockets are disabled during approved execution")

            await context.route_web_socket("**/*", block_socket)
            page = await context.new_page()
            await page.goto(fetched.final_url, wait_until="domcontentloaded", timeout=20_000)
            await page.wait_for_timeout(1000)
            fill_errors = await apply_field_values(page, inspection, fields, clear_unproposed=True)
            if fill_errors:
                raise ValueError("The approved values no longer match the inspected form")

            submit_control = next(
                (
                    item for item in inspection.submit_controls
                    if item.field_id == submit_control_id and not item.disabled
                ),
                None,
            )
            if submit_control is None or submit_control.form_index < 0:
                raise ValueError("No approved native submit button is available")
            forms = page.locator("form")
            if submit_control.form_index >= await forms.count():
                raise ValueError("The inspected form no longer exists")
            form = forms.nth(submit_control.form_index)
            current_action = await form.evaluate(
                "form => ({action: form.action, method: (form.method || 'get').toUpperCase()})"
            )
            if current_action["action"] != submit_control.action or current_action["method"] != submit_control.method:
                raise ValueError("The form submission target changed since review")
            action_state.update(current_action)
            if action_state["method"] not in {"GET", "POST"}:
                raise ValueError("This form uses an unsupported submission method")
            if _origin(action_state["action"]) != initial_origin:
                raise ValueError("Cross-origin form submission requires a destination-specific connector")
            submitter = _unique_locator(page, submit_control)
            if submitter is None or await submitter.count() != 1:
                raise ValueError("The approved submit button is no longer uniquely locatable")
            belongs_to_form = await submitter.evaluate(
                "(element, form) => element.form === form",
                await form.element_handle(),
            )
            if not belongs_to_form:
                raise ValueError("The approved submit button is no longer associated with the inspected form")
            if not await submitter.is_visible() or not await submitter.is_enabled():
                raise ValueError("The form submit button is not visible and enabled")

            request_state["click_started"] = True
            try:
                await submitter.click(timeout=10_000)
                await page.wait_for_timeout(500)
            except Exception as exc:
                if request_state["submission_attempted"]:
                    return {
                        "status": "unconfirmed",
                        "confirmation": (
                            "The approved destination request may have been processed, but Fillo "
                            f"could not confirm the result ({type(exc).__name__}). Do not retry automatically."
                        ),
                    }
                raise
            status_code = request_state["http_status"]
            if not request_state["submission_attempted"]:
                raise ValueError("The page did not submit through a supported native form request")
            body_text = (await page.locator("body").inner_text())[:5000]
            confirmation = _confirmation_text(body_text, status_code, page.url)
            confirmed = status_code in range(200, 300) and bool(confirmation)
            reference_match = re.search(
                r"(?:confirmation|reference|application|record)\s*(?:number|no\.?|id|#)?\s*[:#-]?\s*([A-Z0-9][A-Z0-9-]{3,})",
                body_text,
                flags=re.IGNORECASE,
            )
            return {
                "status": "submitted" if confirmed else "unconfirmed",
                "confirmation": confirmation or f"HTTP {status_code}; the page did not show a recognizable confirmation.",
                "record_reference": reference_match.group(1) if reference_match else None,
            }
        finally:
            await browser.close()


def _unique_locator(page, field):
    candidates = sorted(
        (locator for locator in field.locators if locator.unique),
        key=lambda locator: {"id": 0, "test_id": 1, "text": 2, "label": 3, "name": 4}[locator.strategy],
    )
    for candidate in candidates:
        if candidate.strategy == "id":
            return page.locator(f"[id={json.dumps(candidate.value)}]")
        if candidate.strategy == "name":
            return page.locator(f"[name={json.dumps(candidate.value)}]")
        if candidate.strategy == "label":
            return page.get_by_label(candidate.value, exact=True)
        if candidate.strategy == "test_id":
            return page.get_by_test_id(candidate.value)
        if candidate.strategy == "text":
            return page.get_by_role("button", name=candidate.value, exact=True)
    return None


async def _clear_unproposed_fields(page, inspection: FormInspection, selected_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for field in inspection.fields:
        if field.field_id in selected_ids or not field.fillable or field.disabled or field.read_only:
            continue
        locator = _unique_locator(page, field)
        if locator is None or await locator.count() != 1:
            errors.append(f"Cannot clear unapproved value from {_name(field)} safely.")
            continue
        try:
            control_type = field.type.lower()
            if control_type in {"checkbox", "radio"}:
                if await locator.is_checked():
                    await locator.uncheck()
            elif control_type == "select-multiple":
                await locator.select_option(value=[])
            elif control_type == "select-one":
                empty = locator.locator('option[value=""]')
                if await empty.count() == 0 and await locator.input_value():
                    errors.append(f"Unapproved default selection cannot be cleared for {_name(field)}.")
                elif await empty.count():
                    await locator.select_option(value="")
            elif field.tag.lower() in {"input", "textarea"} or field.type.lower() in {
                "textbox", "contenteditable", "search", "tel"
            }:
                await locator.fill("")
            else:
                errors.append(f"Cannot safely clear custom control {_name(field)}.")
        except Exception as exc:
            errors.append(f"Could not clear unapproved value from {_name(field)} ({type(exc).__name__}).")
    return errors


def _name(field) -> str:
    return field.label or field.placeholder or field.name or field.field_id


def _origin(url: str) -> tuple[str, str, int]:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.hostname or parts.username or parts.password:
        raise ValueError("The destination must be a public HTTP or HTTPS URL")
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise ValueError("The destination has an invalid port") from exc
    return scheme, parts.hostname.lower(), port


def _matches_approved_action(
    request_url: str,
    method: str,
    action: dict[str, str],
    initial_origin: tuple[str, str, int],
) -> bool:
    try:
        request_parts = urlsplit(request_url)
        action_parts = urlsplit(action["action"])
        return (
            _origin(request_url) == initial_origin
            and _origin(action["action"]) == initial_origin
            and method.upper() == action["method"]
            and request_parts.path == action_parts.path
        )
    except (KeyError, ValueError):
        return False


def _confirmation_text(body_text: str, status_code: int, result_url: str) -> str:
    if status_code not in range(200, 300):
        return f"The destination returned HTTP {status_code} at {result_url}."
    match = re.search(
        r".{0,100}(?:thank\s+you|successfully\s+submitted|submission\s+complete|application\s+received|record\s+created|successfully\s+created|confirmation\s+(?:number|code|id)).{0,250}",
        body_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        return " ".join(match.group(0).split())[:500]
    return ""

