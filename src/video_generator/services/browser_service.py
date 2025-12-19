"""Browser service with Playwright pool management.

Provides browser automation for video generation with two extraction modes:
1. DOM-based extraction (get_page_content) - Raw text and elements
2. A11y-based extraction (get_page_semantics) - Semantic understanding with 80% token reduction
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from playwright.async_api import (
    async_playwright,
    Browser,
    BrowserContext,
    Page,
    Playwright,
)

from video_generator.config import get_settings
from video_generator.services.accessibility_service import (
    accessibility_service,
    PageSemantics,
)

logger = logging.getLogger(__name__)
settings = get_settings()


class BrowserService:
    """Service for managing Playwright browser instances.

    Provides a pool of browser contexts for efficient frame capture.
    """

    def __init__(
        self,
        headless: bool | None = None,
        viewport_width: int | None = None,
        viewport_height: int | None = None,
    ):
        """Initialize browser service.

        Args:
            headless: Run in headless mode (defaults to settings)
            viewport_width: Browser viewport width (defaults to settings)
            viewport_height: Browser viewport height (defaults to settings)
        """
        self.headless = headless if headless is not None else settings.playwright_headless
        self.viewport_width = viewport_width or settings.playwright_viewport_width
        self.viewport_height = viewport_height or settings.playwright_viewport_height
        self.timeout = settings.playwright_timeout

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._lock = asyncio.Lock()

    async def start(self) -> None:
        """Start the browser service."""
        async with self._lock:
            if self._playwright is not None:
                return

            logger.info(f"Starting browser service (headless={self.headless})")

            self._playwright = await async_playwright().start()
            self._browser = await self._playwright.chromium.launch(
                headless=self.headless,
                args=[
                    "--disable-blink-features=AutomationControlled",
                    "--disable-dev-shm-usage",
                    "--no-sandbox",
                ],
            )

            logger.info("Browser service started")

    async def stop(self) -> None:
        """Stop the browser service and cleanup resources."""
        async with self._lock:
            if self._browser:
                await self._browser.close()
                self._browser = None

            if self._playwright:
                await self._playwright.stop()
                self._playwright = None

            logger.info("Browser service stopped")

    @asynccontextmanager
    async def new_context(
        self,
        cookies: list[dict[str, Any]] | None = None,
        user_agent: str | None = None,
    ):
        """Create a new browser context.

        Args:
            cookies: Cookies to inject for authentication
            user_agent: Custom user agent string

        Yields:
            BrowserContext instance
        """
        if not self._browser:
            await self.start()

        context = await self._browser.new_context(
            viewport={
                "width": self.viewport_width,
                "height": self.viewport_height,
            },
            user_agent=user_agent or self._get_default_user_agent(),
            device_scale_factor=1,
            has_touch=False,
            is_mobile=False,
            java_script_enabled=True,
        )

        # Set default timeout
        context.set_default_timeout(self.timeout)

        # Inject cookies if provided
        if cookies:
            await self._inject_cookies(context, cookies)

        try:
            yield context
        finally:
            await context.close()

    @asynccontextmanager
    async def new_page(
        self,
        cookies: list[dict[str, Any]] | None = None,
        user_agent: str | None = None,
    ):
        """Create a new page in a fresh context.

        Args:
            cookies: Cookies to inject
            user_agent: Custom user agent

        Yields:
            Page instance
        """
        async with self.new_context(cookies=cookies, user_agent=user_agent) as context:
            page = await context.new_page()
            try:
                yield page
            finally:
                await page.close()

    async def _inject_cookies(
        self,
        context: BrowserContext,
        cookies: list[dict[str, Any]],
    ) -> None:
        """Inject cookies into browser context.

        Args:
            context: Browser context
            cookies: List of cookie dicts
        """
        # Normalize cookie format for Playwright
        normalized = []
        for cookie in cookies:
            normalized_cookie = {
                "name": cookie["name"],
                "value": cookie["value"],
                "domain": cookie.get("domain", ""),
                "path": cookie.get("path", "/"),
            }

            # Optional fields
            if "secure" in cookie:
                normalized_cookie["secure"] = cookie["secure"]
            if "httpOnly" in cookie:
                normalized_cookie["httpOnly"] = cookie["httpOnly"]
            if "sameSite" in cookie:
                normalized_cookie["sameSite"] = cookie["sameSite"]
            if "expires" in cookie:
                normalized_cookie["expires"] = cookie["expires"]

            normalized.append(normalized_cookie)

        await context.add_cookies(normalized)
        logger.debug(f"Injected {len(normalized)} cookies")

    def _get_default_user_agent(self) -> str:
        """Get default user agent string."""
        return (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )

    async def navigate(
        self,
        page: Page,
        url: str,
        wait_until: str = "domcontentloaded",
        timeout: int | None = None,
    ) -> None:
        """Navigate to a URL and wait for page load.

        Args:
            page: Playwright page
            url: URL to navigate to
            wait_until: Wait condition (load, domcontentloaded, networkidle)
                        Default is 'domcontentloaded' as 'networkidle' is too strict
                        for modern websites with continuous background activity.
            timeout: Navigation timeout in ms (defaults to settings.playwright_timeout)
        """
        logger.debug(f"Navigating to: {url} (wait_until={wait_until})")
        nav_timeout = timeout or settings.playwright_navigation_timeout

        try:
            await page.goto(url, wait_until=wait_until, timeout=nav_timeout)
        except Exception as e:
            # If domcontentloaded also times out, try with just 'commit' (navigation started)
            if "Timeout" in str(e) and wait_until != "commit":
                logger.warning(f"Navigation timeout with {wait_until}, retrying with 'commit'")
                await page.goto(url, wait_until="commit", timeout=nav_timeout)
            else:
                raise

        # Additional wait for visual stability
        await asyncio.sleep(0.5)
        logger.debug(f"Navigation complete: {url}")

    async def take_screenshot(
        self,
        page: Page,
        path: str | None = None,
        full_page: bool = False,
    ) -> bytes:
        """Take a screenshot of the page.

        Args:
            page: Playwright page
            path: Optional file path to save screenshot
            full_page: Capture full scrollable page

        Returns:
            Screenshot as bytes
        """
        screenshot = await page.screenshot(
            path=path,
            full_page=full_page,
            type="png",
        )
        return screenshot

    async def get_page_content(self, page: Page) -> dict[str, Any]:
        """Extract page content for AI analysis.

        Args:
            page: Playwright page

        Returns:
            Dict with page title, URL, text content, and interactive elements
        """
        # Get basic page info
        title = await page.title()
        url = page.url

        # Extract visible text
        text_content = await page.evaluate("""
            () => {
                const walker = document.createTreeWalker(
                    document.body,
                    NodeFilter.SHOW_TEXT,
                    null,
                    false
                );
                let text = '';
                let node;
                while (node = walker.nextNode()) {
                    const parent = node.parentElement;
                    if (parent &&
                        !['SCRIPT', 'STYLE', 'NOSCRIPT'].includes(parent.tagName) &&
                        parent.offsetParent !== null) {
                        const trimmed = node.textContent.trim();
                        if (trimmed) {
                            text += trimmed + ' ';
                        }
                    }
                }
                return text.slice(0, 5000);  // Limit to 5000 chars
            }
        """)

        # Extract interactive elements
        interactive_elements = await page.evaluate("""
            () => {
                const elements = [];
                const selectors = [
                    'button',
                    'a[href]',
                    'input',
                    'select',
                    'textarea',
                    '[role="button"]',
                    '[onclick]',
                    '[data-action]',
                ];

                selectors.forEach(selector => {
                    document.querySelectorAll(selector).forEach(el => {
                        if (el.offsetParent !== null) {  // Visible
                            const rect = el.getBoundingClientRect();
                            if (rect.width > 0 && rect.height > 0) {
                                elements.push({
                                    tag: el.tagName.toLowerCase(),
                                    text: (el.innerText || el.value || el.getAttribute('aria-label') || '').slice(0, 100),
                                    type: el.type || null,
                                    href: el.href || null,
                                    id: el.id || null,
                                    className: el.className || null,
                                    rect: {
                                        x: rect.x,
                                        y: rect.y,
                                        width: rect.width,
                                        height: rect.height,
                                    },
                                });
                            }
                        }
                    });
                });

                return elements.slice(0, 50);  // Limit to 50 elements
            }
        """)

        return {
            "title": title,
            "url": url,
            "text_content": text_content,
            "interactive_elements": interactive_elements,
        }

    async def get_page_semantics(self, page: Page) -> PageSemantics:
        """Extract semantic page information using accessibility tree.

        This method provides structured page understanding with ~80% token
        reduction compared to get_page_content(). It's recommended for
        AI-powered shot planning.

        Benefits:
        - Semantic element identification via accessible names
        - Page type detection (product, cart, checkout, form, etc.)
        - Structure understanding (navigation, main content, forms)
        - Stable selectors using get_by_role() patterns

        Args:
            page: Playwright page

        Returns:
            PageSemantics with structured page information
        """
        return await accessibility_service.analyze_page(page)

    async def get_page_context_for_ai(self, page: Page) -> dict[str, Any]:
        """Get comprehensive page context optimized for AI shot planning.

        Combines semantic analysis with essential DOM information to provide
        the best context for AI-powered video shot planning.

        Args:
            page: Playwright page

        Returns:
            Dict with:
            - semantics: PageSemantics model
            - prompt_context: Pre-formatted string for LLM prompts
            - screenshot_base64: Optional page screenshot for visual context
        """
        semantics = await self.get_page_semantics(page)

        return {
            "semantics": semantics,
            "prompt_context": semantics.to_prompt_context(),
            "page_type": semantics.likely_page_type,
            "form_purpose": semantics.form_purpose,
            "total_elements": semantics.total_interactive_elements,
            "has_navigation": semantics.has_navigation,
            "has_form": semantics.has_form,
            "buttons": [b.model_dump() for b in semantics.buttons[:20]],
            "links": [l.model_dump() for l in semantics.links[:15]],
            "inputs": [i.model_dump() for i in semantics.text_inputs[:10]],
        }

    async def wait_for_stable(self, page: Page, timeout_ms: int = 2000) -> None:
        """Wait for page to become visually stable.

        Args:
            page: Playwright page
            timeout_ms: Maximum time to wait
        """
        try:
            # Try networkidle but with a short timeout - don't block forever
            await page.wait_for_load_state("networkidle", timeout=timeout_ms)
        except Exception:
            # If networkidle times out, that's OK - page might have continuous activity
            pass

        # Additional small wait for animations
        await asyncio.sleep(0.3)


# Global browser service instance
_browser_service: BrowserService | None = None


async def get_browser_service() -> BrowserService:
    """Get or create the global browser service instance."""
    global _browser_service
    if _browser_service is None:
        _browser_service = BrowserService()
        await _browser_service.start()
    return _browser_service


async def shutdown_browser_service() -> None:
    """Shutdown the global browser service."""
    global _browser_service
    if _browser_service:
        await _browser_service.stop()
        _browser_service = None
