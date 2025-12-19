"""Site Analyzer service for deep site understanding.

This service crawls a website and builds a complete SiteModel with:
- All interactive elements with unique IDs and Playwright locators
- Form structures with field mappings
- Navigation paths between pages
- Page type classification

Uses Playwright's accessibility tree for reliable element extraction,
following the same patterns as neatix-ai's AccessibilityService.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import datetime
from typing import Any
from urllib.parse import urljoin, urlparse

from playwright.async_api import Page

from video_generator.config import get_settings
from video_generator.models.site_model import (
    BoundingBox,
    ElementRole,
    FormField,
    NavigationPath,
    PageType,
    SiteElement,
    SiteForm,
    SiteModel,
    SitePage,
)
from video_generator.services.brand_color_extractor import BrandColorExtractor
from video_generator.services.browser_service import BrowserService, get_browser_service
from video_generator.services.cdp_service import CDPService

logger = logging.getLogger(__name__)
settings = get_settings()


# Role mapping from accessibility tree to our ElementRole enum
ARIA_ROLE_MAP = {
    "button": ElementRole.BUTTON,
    "link": ElementRole.LINK,
    "textbox": ElementRole.TEXTBOX,
    "searchbox": ElementRole.SEARCHBOX,
    "combobox": ElementRole.COMBOBOX,
    "checkbox": ElementRole.CHECKBOX,
    "radio": ElementRole.RADIO,
    "switch": ElementRole.SWITCH,
    "slider": ElementRole.SLIDER,
    "tab": ElementRole.TAB,
    "menuitem": ElementRole.MENUITEM,
    "option": ElementRole.OPTION,
}

# Roles to extract as interactive elements
INTERACTIVE_ROLES = {
    "button", "link", "textbox", "searchbox", "combobox",
    "listbox", "checkbox", "radio", "switch", "slider",
    "spinbutton", "menuitem", "tab",
}

# Landmark roles
LANDMARK_ROLES = {
    "navigation", "main", "form", "search",
    "banner", "contentinfo", "complementary", "region",
}

# Roles to skip (noise) - but still recurse into children
SKIP_ROLES = {
    "generic", "none", "presentation", "StaticText",
    "InlineTextBox", "",
}

# Page type detection patterns
PAGE_TYPE_PATTERNS = {
    PageType.HOME: [r"^/$", r"^/home", r"^/index"],
    PageType.LOGIN: [r"/login", r"/signin", r"/sign-in"],
    PageType.SIGNUP: [r"/signup", r"/register", r"/sign-up"],
    PageType.DASHBOARD: [r"/dashboard", r"/admin", r"/app"],
    PageType.SETTINGS: [r"/settings", r"/preferences", r"/account"],
    PageType.CART: [r"/cart", r"/basket"],
    PageType.CHECKOUT: [r"/checkout", r"/payment"],
    PageType.SEARCH: [r"/search", r"\?q=", r"\?query="],
    PageType.PRICING: [r"/pricing", r"/plans"],
}

# Keywords for page type detection from element names
PAGE_TYPE_KEYWORDS = {
    "product": ["add to cart", "buy now", "add to bag", "quantity", "size", "color", "price"],
    "cart": ["cart", "basket", "shopping bag", "remove", "update quantity", "proceed to checkout"],
    "checkout": ["payment", "shipping", "billing", "place order", "complete purchase", "pay now"],
    "login": ["log in", "sign in", "forgot password", "remember me"],
    "signup": ["sign up", "create account", "register", "join", "get started"],
    "pricing": ["pricing", "plans", "subscribe", "monthly", "yearly", "free trial"],
}


class SiteAnalyzer:
    """Service for analyzing websites and building SiteModels.

    Uses Playwright's accessibility tree for reliable element extraction.
    """

    def __init__(
        self,
        browser_service: BrowserService | None = None,
        max_pages: int = 10,
        max_depth: int = 3,
        extract_brand_colors: bool = True,
        use_cdp: bool = True,
    ):
        self._browser_service = browser_service
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.extract_brand_colors = extract_brand_colors
        self.use_cdp = use_cdp
        self._visited_urls: set[str] = set()
        self._element_counter: int = 0
        self._color_extractor = BrandColorExtractor()

    @property
    async def browser_service(self) -> BrowserService:
        if self._browser_service is None:
            self._browser_service = await get_browser_service()
        return self._browser_service

    async def analyze(
        self,
        url: str,
        goal: str,
        cookies: list[dict[str, Any]] | None = None,
    ) -> SiteModel:
        """Analyze a website and build a complete SiteModel."""
        logger.info(f"🔍 Analyzing site: {url} (goal: {goal})")

        # Reset state
        self._visited_urls = set()
        self._element_counter = 0

        # Parse base URL
        parsed = urlparse(url)
        base_url = f"{parsed.scheme}://{parsed.netloc}"

        # Create empty site model
        site_model = SiteModel(base_url=base_url)

        browser = await self.browser_service

        async with browser.new_page(cookies=cookies) as page:
            # Analyze starting page
            await self._analyze_page_recursive(
                page=page,
                url=url,
                base_url=base_url,
                site_model=site_model,
                goal=goal,
                depth=0,
            )

            # Extract brand colors from the first page (still on it or navigate back)
            if self.extract_brand_colors:
                try:
                    # Navigate to starting page if we moved away
                    current_url = page.url
                    if current_url != url:
                        await browser.navigate(page, url)
                        await browser.wait_for_stable(page)

                    # Take screenshot for image analysis fallback
                    screenshot = await page.screenshot()

                    # Extract brand colors
                    brand_colors = await self._color_extractor.extract(page, screenshot)
                    site_model.brand_colors = brand_colors

                    if brand_colors.has_usable_colors():
                        logger.info(
                            f"🎨 Brand colors: primary={brand_colors.primary.hex if brand_colors.primary else 'none'}, "
                            f"confidence={brand_colors.extraction_confidence:.0%}"
                        )
                except Exception as e:
                    logger.warning(f"⚠️ Brand color extraction failed: {e}")

        # Build the element registry
        site_model.build_registry()

        # Build navigation paths
        self._build_navigation_paths(site_model)

        # Detect primary CTA
        self._detect_primary_cta(site_model, goal)

        logger.info(
            f"✅ Site analysis complete: {site_model.total_pages} pages, "
            f"{site_model.total_elements} elements, {site_model.total_forms} forms"
        )

        return site_model

    async def _analyze_page_recursive(
        self,
        page: Page,
        url: str,
        base_url: str,
        site_model: SiteModel,
        goal: str,
        depth: int,
    ) -> None:
        """Recursively analyze pages."""
        if depth > self.max_depth:
            return
        if len(self._visited_urls) >= self.max_pages:
            return

        # Normalize URL
        normalized_url = self._normalize_url(url, base_url)
        if normalized_url in self._visited_urls:
            return

        self._visited_urls.add(normalized_url)
        logger.debug(f"📄 Analyzing page: {normalized_url} (depth={depth})")

        try:
            # Navigate and wait for page to be ready
            browser = await self.browser_service
            await browser.navigate(page, normalized_url)
            await browser.wait_for_stable(page)

            # Extra wait for dynamic content
            await asyncio.sleep(1)

            # Analyze the page
            site_page = await self._analyze_single_page(page, normalized_url, goal)
            site_model.pages.append(site_page)

            logger.info(
                f"📊 Page {normalized_url}: {len(site_page.elements)} elements, "
                f"{len(site_page.forms)} forms"
            )

            # Get navigation links to follow
            nav_links = self._get_navigation_links(site_page, base_url)
            prioritized_links = self._prioritize_links(nav_links, goal)

            # Follow links
            for link_url in prioritized_links[:5]:
                if len(self._visited_urls) >= self.max_pages:
                    break
                await self._analyze_page_recursive(
                    page=page,
                    url=link_url,
                    base_url=base_url,
                    site_model=site_model,
                    goal=goal,
                    depth=depth + 1,
                )

        except Exception as e:
            logger.warning(f"⚠️ Failed to analyze page {normalized_url}: {e}")

    async def _analyze_single_page(
        self,
        page: Page,
        url: str,
        goal: str,
    ) -> SitePage:
        """Analyze a single page using CDP or DOM-based element extraction.

        Priority:
        1. CDP extraction (stable backend_node_id + bounding boxes)
        2. JS DOM extraction (fallback if CDP fails)
        """
        parsed_url = urlparse(url)
        title = await page.title()

        # Extract elements - try CDP first, fall back to JS
        elements: list[SiteElement] = []

        if self.use_cdp:
            try:
                elements = await self._extract_elements_with_cdp(page, url)
                logger.debug(f"CDP: Extracted {len(elements)} elements from {url}")
            except Exception as e:
                logger.warning(f"CDP extraction failed, falling back to JS: {e}")

        if not elements:
            try:
                elements = await self._extract_elements_from_dom(page, url)
                logger.debug(f"JS: Extracted {len(elements)} elements from {url}")
            except Exception as e:
                logger.warning(f"Failed to extract elements: {e}")

        # Detect page type
        page_type = self._detect_page_type(parsed_url.path, title, elements)

        # Detect forms
        forms = self._detect_forms(elements, url)

        # Detect navigation elements
        outgoing_links = [
            el.id for el in elements
            if el.is_navigation and el.navigates_to
        ]

        return SitePage(
            url=url,
            path=parsed_url.path or "/",
            title=title,
            page_type=page_type,
            elements=elements,
            forms=forms,
            outgoing_links=outgoing_links,
            has_navigation=any(el.role == ElementRole.LINK for el in elements),
            has_main_content=True,
            has_footer=False,
            analyzed_at=datetime.utcnow(),
            element_count=len(elements),
        )

    async def _extract_elements_with_cdp(
        self,
        page: Page,
        page_url: str,
    ) -> list[SiteElement]:
        """Extract interactive elements using CDP (Chrome DevTools Protocol).

        This method uses CDP's DOMSnapshot and Accessibility APIs to get:
        - backend_node_id: Unique identifier for each DOM element
        - bounding_box: Element's position and size for coordinate-based clicking
        - landmark_context: Parent landmark role for disambiguation

        This eliminates Playwright strict mode violations by using coordinates
        instead of locator resolution.
        """
        cdp = CDPService(page)
        await cdp.connect()

        try:
            # Parallel extraction of DOM snapshot + accessibility tree
            cdp_elements = await cdp.extract_elements_parallel()

            # Convert CDPElements to SiteElements
            elements: list[SiteElement] = []
            for cdp_el in cdp_elements:
                element = self._convert_cdp_element(cdp_el, page_url)
                if element:
                    elements.append(element)

            logger.debug(
                f"CDP extraction: {len(cdp_elements)} raw elements → "
                f"{len(elements)} SiteElements"
            )

            return elements

        finally:
            await cdp.disconnect()

    def _convert_cdp_element(
        self,
        cdp_el: Any,  # CDPElement from cdp_service
        page_url: str,
    ) -> SiteElement | None:
        """Convert a CDPElement to a SiteElement.

        Populates BOTH legacy fields (for fallback) AND CDP fields (for primary use).
        """
        # Map CDP role to our ElementRole enum
        role_str = cdp_el.role or ""
        element_role = ARIA_ROLE_MAP.get(role_str.lower())

        # Only keep interactive elements
        if not element_role:
            return None

        name = cdp_el.name or ""
        if not name:
            return None

        # Generate unique ID
        element_id = self._generate_element_id(role_str, name)

        # Build fallback Playwright locator string
        escaped_name = self._escape_name(name)
        locator_str = f"get_by_role('{role_str}', name='{escaped_name}')"

        # Build bounding box from CDP bounds (x, y, width, height)
        bounding_box = None
        if cdp_el.bounds:
            x, y, w, h = cdp_el.bounds
            if w > 0 and h > 0:
                bounding_box = BoundingBox(x=x, y=y, width=w, height=h)

        # Determine if this is a navigation link
        is_navigation = role_str.lower() == "link"
        navigates_to = None

        # Try to get href from attributes
        if is_navigation and cdp_el.attributes:
            href = cdp_el.attributes.get("href", "")
            if href and not href.startswith(("javascript:", "#")):
                navigates_to = href

        return SiteElement(
            id=element_id,
            locator=locator_str,
            role=element_role,
            name=name,
            page_url=page_url,
            is_primary=self._is_primary_element(role_str, name),
            is_navigation=is_navigation,
            navigates_to=navigates_to,
            is_visible=True,
            is_disabled=False,
            # CDP-specific fields for stable identification
            backend_node_id=cdp_el.backend_node_id,
            bounding_box=bounding_box,
            frame_id=cdp_el.frame_id,
            landmark_context=cdp_el.landmark_type,
        )

    async def _extract_elements_from_dom(
        self,
        page: Page,
        page_url: str,
    ) -> list[SiteElement]:
        """Extract interactive elements from DOM using JavaScript.

        This replaces the deprecated page.accessibility.snapshot() API.
        Uses robust selectors (role + name) for Playwright locators.
        """
        raw_elements = await page.evaluate("""
            () => {
                const elements = [];
                const seen = new Set();

                // Helper to get accessible name
                function getAccessibleName(el) {
                    return (
                        el.getAttribute('aria-label') ||
                        el.getAttribute('title') ||
                        el.innerText?.trim().slice(0, 100) ||
                        el.value ||
                        el.placeholder ||
                        el.alt ||
                        ''
                    ).trim();
                }

                // Helper to generate unique ID
                function generateId(role, name) {
                    const baseName = name.toLowerCase()
                        .replace(/[^a-z0-9]+/g, '_')
                        .slice(0, 30);
                    const hash = Math.random().toString(36).slice(2, 6);
                    return `${role}_${baseName || 'unnamed'}_${hash}`;
                }

                // Extract buttons
                document.querySelectorAll('button, [role="button"], input[type="submit"], input[type="button"]').forEach((el) => {
                    if (el.offsetParent === null) return;
                    const name = getAccessibleName(el);
                    const key = `button:${name}`;
                    if (seen.has(key) || !name) return;
                    seen.add(key);
                    elements.push({ role: 'button', name, id: generateId('btn', name) });
                });

                // Extract links
                document.querySelectorAll('a[href], [role="link"]').forEach((el) => {
                    if (el.offsetParent === null) return;
                    const name = getAccessibleName(el);
                    const href = el.href || '';
                    const key = `link:${name}:${href}`;
                    if (seen.has(key) || !name) return;
                    seen.add(key);
                    const isNavigation = href && !href.startsWith('javascript:') &&
                        !href.startsWith('#') && href !== window.location.href;
                    elements.push({ role: 'link', name, id: generateId('link', name), href, isNavigation });
                });

                // Extract text inputs
                document.querySelectorAll('input[type="text"], input[type="email"], input[type="password"], input[type="search"], input:not([type]), textarea, [role="textbox"]').forEach((el) => {
                    if (el.offsetParent === null) return;
                    const name = getAccessibleName(el) || el.name || el.id || 'Input';
                    const key = `textbox:${name}`;
                    if (seen.has(key)) return;
                    seen.add(key);
                    elements.push({ role: 'textbox', name, id: generateId('input', name) });
                });

                // Extract dropdowns/selects
                document.querySelectorAll('select, [role="combobox"]').forEach((el) => {
                    if (el.offsetParent === null) return;
                    const name = getAccessibleName(el) || el.name || 'Dropdown';
                    const key = `combobox:${name}`;
                    if (seen.has(key)) return;
                    seen.add(key);
                    elements.push({ role: 'combobox', name, id: generateId('select', name) });
                });

                // Extract checkboxes
                document.querySelectorAll('input[type="checkbox"], [role="checkbox"]').forEach((el) => {
                    if (el.offsetParent === null) return;
                    const name = getAccessibleName(el) || el.name || 'Checkbox';
                    const key = `checkbox:${name}`;
                    if (seen.has(key)) return;
                    seen.add(key);
                    elements.push({ role: 'checkbox', name, id: generateId('checkbox', name) });
                });

                return elements.slice(0, 100);
            }
        """)

        # Convert to SiteElement models
        elements = []
        for raw in raw_elements:
            role_str = raw.get("role", "")
            name = raw.get("name", "")
            element_id = raw.get("id", "")

            element_role = ARIA_ROLE_MAP.get(role_str)
            if not element_role:
                continue

            # Build Playwright locator string
            escaped_name = self._escape_name(name)
            locator_str = f"get_by_role('{role_str}', name='{escaped_name}')"

            element = SiteElement(
                id=element_id,
                locator=locator_str,
                role=element_role,
                name=name,
                page_url=page_url,
                is_navigation=raw.get("isNavigation", False),
                navigates_to=raw.get("href") if raw.get("isNavigation") else None,
            )
            elements.append(element)

        return elements

    async def _extract_elements_from_snapshot(
        self,
        page: Page,
        snapshot: dict[str, Any],
        page_url: str,
    ) -> list[SiteElement]:
        """Extract interactive elements from accessibility tree snapshot."""
        elements: list[SiteElement] = []
        self._extract_elements_recursive(snapshot, elements, page_url)
        return elements

    def _extract_elements_recursive(
        self,
        node: dict[str, Any] | None,
        elements: list[SiteElement],
        page_url: str,
        depth: int = 0,
    ) -> None:
        """Recursively extract elements from a11y tree."""
        if not node:
            return

        role = node.get("role", "") or ""
        name = node.get("name", "") or ""
        disabled = node.get("disabled", False)

        # Skip noise roles but still recurse into children
        if role in SKIP_ROLES:
            for child in node.get("children", []):
                self._extract_elements_recursive(child, elements, page_url, depth)
            return

        # Extract interactive elements
        if role in INTERACTIVE_ROLES and name:
            element = self._create_element(role, name, page_url, disabled)
            if element:
                elements.append(element)

        # Recurse into children
        for child in node.get("children", []):
            self._extract_elements_recursive(child, elements, page_url, depth + 1)

    def _create_element(
        self,
        role: str,
        name: str,
        page_url: str,
        disabled: bool = False,
    ) -> SiteElement | None:
        """Create a SiteElement with unique ID and Playwright locator."""
        element_role = ARIA_ROLE_MAP.get(role)
        if not element_role:
            return None

        # Generate unique ID
        element_id = self._generate_element_id(role, name)

        # Build Playwright locator string
        escaped_name = self._escape_name(name)
        locator_str = f"get_by_role('{role}', name='{escaped_name}')"

        # Check if it's a navigation element
        is_navigation = role == "link"

        return SiteElement(
            id=element_id,
            locator=locator_str,
            role=element_role,
            name=name,
            page_url=page_url,
            is_primary=self._is_primary_element(role, name),
            is_navigation=is_navigation,
            navigates_to=None,  # Would need href extraction
            is_visible=True,
            is_disabled=disabled,
        )

    def _escape_name(self, name: str) -> str:
        """Escape special characters in name for locator string."""
        # Truncate long names
        name = name[:100]
        # Replace newlines and tabs
        name = re.sub(r"[\n\t\r]+", " ", name)
        # Collapse multiple spaces
        name = re.sub(r" +", " ", name)
        # Escape quotes
        name = name.replace("\\", "\\\\").replace("'", "\\'")
        return name.strip()

    def _generate_element_id(self, role: str, name: str) -> str:
        """Generate a unique, readable element ID."""
        role_prefixes = {
            "button": "btn",
            "link": "link",
            "textbox": "input",
            "searchbox": "search",
            "combobox": "combo",
            "checkbox": "chk",
            "radio": "radio",
            "switch": "switch",
            "slider": "slider",
            "tab": "tab",
            "menuitem": "menu",
            "option": "opt",
        }

        prefix = role_prefixes.get(role, role[:3])

        # Sanitize name
        sanitized = re.sub(r"[^a-zA-Z0-9]", "_", name.lower())
        sanitized = re.sub(r"_+", "_", sanitized)[:20].strip("_")

        # Add short hash for uniqueness
        hash_input = f"{role}:{name}:{self._element_counter}"
        short_hash = hashlib.md5(hash_input.encode()).hexdigest()[:4]

        self._element_counter += 1

        return f"{prefix}_{sanitized}_{short_hash}"

    def _is_primary_element(self, role: str, name: str) -> bool:
        """Detect if an element is a primary action (CTA)."""
        if role != "button":
            return False

        primary_patterns = [
            r"submit", r"create", r"add", r"sign up", r"get started",
            r"continue", r"next", r"save", r"confirm", r"ok$",
            r"buy", r"purchase", r"checkout", r"start",
        ]

        name_lower = name.lower()
        return any(re.search(pattern, name_lower) for pattern in primary_patterns)

    def _detect_forms(
        self,
        elements: list[SiteElement],
        page_url: str,
    ) -> list[SiteForm]:
        """Detect and structure forms from page elements."""
        forms = []

        # Find all input elements
        input_elements = [
            el for el in elements
            if el.role in [ElementRole.TEXTBOX, ElementRole.SEARCHBOX, ElementRole.COMBOBOX]
        ]

        # Find potential submit buttons
        submit_buttons = [
            el for el in elements
            if el.role == ElementRole.BUTTON and el.is_primary
        ]

        if not input_elements:
            return forms

        # Group all inputs into one form
        form_id = self._generate_element_id("form", "main")

        fields = []
        for input_el in input_elements:
            field = FormField(
                element_id=input_el.id,
                field_type=self._detect_field_type(input_el.name),
                label=input_el.name,
                is_required=False,
            )
            fields.append(field)
            input_el.form_id = form_id

        # Detect form purpose
        purpose = self._detect_form_purpose([f.label or "" for f in fields])

        form = SiteForm(
            id=form_id,
            page_url=page_url,
            purpose=purpose,
            fields=fields,
            submit_element_id=submit_buttons[0].id if submit_buttons else None,
        )
        forms.append(form)

        return forms

    def _detect_field_type(self, name: str) -> str:
        """Detect form field type from accessible name."""
        name_lower = name.lower()

        if "email" in name_lower:
            return "email"
        elif "password" in name_lower:
            return "password"
        elif "phone" in name_lower or "tel" in name_lower:
            return "tel"
        elif "url" in name_lower or "website" in name_lower:
            return "url"
        elif "number" in name_lower or "amount" in name_lower:
            return "number"
        else:
            return "text"

    def _detect_form_purpose(self, labels: list[str]) -> str | None:
        """Detect form purpose from field labels."""
        labels_str = " ".join(labels).lower()

        if "email" in labels_str and "password" in labels_str:
            if "confirm" in labels_str or "repeat" in labels_str:
                return "signup"
            return "login"
        elif "search" in labels_str:
            return "search"
        elif "email" in labels_str:
            return "contact"
        elif "name" in labels_str:
            return "create"

        return None

    def _detect_page_type(
        self,
        path: str,
        title: str,
        elements: list[SiteElement],
    ) -> PageType:
        """Detect page type from URL path, title, and element names."""
        path_lower = path.lower()
        title_lower = title.lower() if title else ""

        # Check URL patterns first
        for page_type, patterns in PAGE_TYPE_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, path_lower) or re.search(pattern, title_lower):
                    return page_type

        # Check element names for keywords
        all_names = " ".join([el.name.lower() for el in elements])

        for type_name, keywords in PAGE_TYPE_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw.lower() in all_names)
            if matches >= 2:
                # Map string to PageType enum
                type_map = {
                    "product": PageType.DETAIL,
                    "cart": PageType.CART,
                    "checkout": PageType.CHECKOUT,
                    "login": PageType.LOGIN,
                    "signup": PageType.SIGNUP,
                    "pricing": PageType.PRICING,
                }
                return type_map.get(type_name, PageType.UNKNOWN)

        return PageType.UNKNOWN

    def _get_navigation_links(
        self,
        site_page: SitePage,
        base_url: str,
    ) -> list[str]:
        """Get all navigation links from a page."""
        links = []

        for element in site_page.elements:
            if element.is_navigation and element.navigates_to:
                if element.navigates_to.startswith(base_url):
                    links.append(element.navigates_to)
                elif element.navigates_to.startswith("/"):
                    links.append(urljoin(base_url, element.navigates_to))

        return list(set(links))

    def _prioritize_links(self, links: list[str], goal: str) -> list[str]:
        """Prioritize links based on relevance to user's goal."""
        goal_lower = goal.lower()

        def score_link(url: str) -> int:
            path = urlparse(url).path.lower()
            score = 0

            for word in goal_lower.split():
                if word in path:
                    score += 10

            if any(x in path for x in ["/privacy", "/terms", "/cookie", "/legal"]):
                score -= 20

            if any(x in path for x in ["/dashboard", "/app", "/workspace"]):
                score += 5

            return score

        return sorted(links, key=score_link, reverse=True)

    def _normalize_url(self, url: str, base_url: str) -> str:
        """Normalize URL for deduplication."""
        if not url.startswith("http"):
            url = urljoin(base_url, url)

        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"

    def _build_navigation_paths(self, site_model: SiteModel) -> None:
        """Build navigation graph from discovered pages."""
        for page in site_model.pages:
            paths = []

            for element_id in page.outgoing_links:
                element = site_model.get_element(element_id)
                if element and element.navigates_to:
                    path = NavigationPath(
                        from_url=page.url,
                        to_url=element.navigates_to,
                        via_element_id=element_id,
                        is_direct=True,
                    )
                    paths.append(path)

            if paths:
                site_model.navigation_paths[page.url] = paths

    def _detect_primary_cta(self, site_model: SiteModel, goal: str) -> None:
        """Detect the primary CTA element based on goal."""
        goal_lower = goal.lower()
        best_match: tuple[int, str | None] = (0, None)

        for element_id, element in site_model.element_registry.items():
            if element.role != ElementRole.BUTTON:
                continue

            score = 0
            name_lower = element.name.lower()

            for word in goal_lower.split():
                if word in name_lower:
                    score += 10

            if element.is_primary:
                score += 5

            if score > best_match[0]:
                best_match = (score, element_id)

        site_model.primary_cta_element_id = best_match[1]


async def analyze_site(
    url: str,
    goal: str,
    cookies: list[dict[str, Any]] | None = None,
    max_pages: int = 10,
) -> SiteModel:
    """Analyze a website and return a SiteModel."""
    analyzer = SiteAnalyzer(max_pages=max_pages)
    return await analyzer.analyze(url, goal, cookies)
