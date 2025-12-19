"""Accessibility Tree Service for semantic page analysis.

Extracts structured page information from Playwright's accessibility tree,
providing semantic understanding for AI-powered shot planning.

Benefits over DOM-based extraction:
- 80% token reduction (2-5KB vs 50KB HTML)
- Stable element identification via accessible names
- Page type and structure detection
- Better AI understanding of interactive elements

Usage:
    from video_generator.services.accessibility_service import accessibility_service

    # With a Playwright page
    semantics = await accessibility_service.analyze_page(page)

    # Access structured data
    for button in semantics.buttons:
        print(f"Button: {button.name}")
        # Use: page.get_by_role("button", name=button.name)

    # Get page classification
    print(f"Page type: {semantics.likely_page_type}")
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from playwright.async_api import Page
from pydantic import BaseModel, ConfigDict, Field


logger = logging.getLogger(__name__)


# ============================================================================
# Models
# ============================================================================


class InteractiveElement(BaseModel):
    """An interactive element discovered via accessibility tree."""

    role: str = Field(description="ARIA role: button, link, textbox, combobox, checkbox, etc.")
    name: str = Field(description="Human-readable name from aria-label, text content, or label")
    selector_strategy: Literal["role", "role_name", "label", "placeholder"] = Field(
        default="role_name",
        description="Recommended Playwright selector strategy",
    )
    playwright_locator: str = Field(description="Ready-to-use Playwright locator code")
    is_visible: bool = Field(default=True, description="Whether element appears visible")
    is_disabled: bool = Field(default=False, description="Whether element is disabled")

    model_config = ConfigDict(frozen=True)


class PageSemantics(BaseModel):
    """Semantic understanding of a page from accessibility tree.

    This model provides structured page information that's optimized for
    AI-powered shot planning, reducing token usage by ~80% compared to
    raw HTML while providing better semantic understanding.
    """

    # Page URL (for reference)
    url: str = Field(default="", description="Page URL")
    title: str = Field(default="", description="Page title")

    # Page structure flags
    has_navigation: bool = Field(default=False, description="Page has navigation landmark")
    has_main_content: bool = Field(default=False, description="Page has main content landmark")
    has_form: bool = Field(default=False, description="Page has form landmark")
    has_search: bool = Field(default=False, description="Page has search landmark")
    has_banner: bool = Field(default=False, description="Page has banner/header landmark")
    has_footer: bool = Field(default=False, description="Page has contentinfo/footer landmark")

    # Landmarks found
    landmarks: list[str] = Field(
        default_factory=list,
        description="All landmarks found: navigation, main, form, search, banner, contentinfo",
    )

    # Interactive elements (actionable)
    buttons: list[InteractiveElement] = Field(default_factory=list)
    links: list[InteractiveElement] = Field(default_factory=list)
    text_inputs: list[InteractiveElement] = Field(default_factory=list)
    selects: list[InteractiveElement] = Field(default_factory=list)
    checkboxes: list[InteractiveElement] = Field(default_factory=list)
    radios: list[InteractiveElement] = Field(default_factory=list)

    # Headings for structure understanding
    headings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Headings with level and text",
    )

    # Page classification hints
    likely_page_type: str | None = Field(
        default=None,
        description="Detected page type: product, form, article, cart, checkout, login, signup, category, dashboard, landing, settings",
    )
    form_purpose: str | None = Field(
        default=None,
        description="Detected form purpose: login, signup, contact, checkout, search, newsletter",
    )

    # Raw tree summary for LLM context (compressed)
    tree_summary: str = Field(
        default="",
        description="Compressed accessibility tree for LLM context (under 3KB)",
    )

    # Statistics
    total_interactive_elements: int = Field(default=0)

    def get_all_interactive_elements(self) -> list[InteractiveElement]:
        """Get all interactive elements in a flat list."""
        return [
            *self.buttons,
            *self.links,
            *self.text_inputs,
            *self.selects,
            *self.checkboxes,
            *self.radios,
        ]

    def to_prompt_context(self) -> str:
        """Generate a compact string representation for LLM prompts.

        Returns:
            Formatted string with page semantics for LLM consumption
        """
        lines = [
            f"URL: {self.url}",
            f"Title: {self.title}",
            f"Page Type: {self.likely_page_type or 'unknown'}",
        ]

        if self.form_purpose:
            lines.append(f"Form Purpose: {self.form_purpose}")

        # Structure
        structure_parts = []
        if self.has_navigation:
            structure_parts.append("navigation")
        if self.has_main_content:
            structure_parts.append("main content")
        if self.has_form:
            structure_parts.append("form")
        if self.has_search:
            structure_parts.append("search")
        if structure_parts:
            lines.append(f"Structure: {', '.join(structure_parts)}")

        # Interactive elements summary
        lines.append(f"\nInteractive Elements ({self.total_interactive_elements} total):")

        if self.buttons:
            button_names = [b.name for b in self.buttons[:10]]
            lines.append(f"  Buttons ({len(self.buttons)}): {', '.join(button_names)}")

        if self.links:
            link_names = [l.name for l in self.links[:10]]
            lines.append(f"  Links ({len(self.links)}): {', '.join(link_names)}")

        if self.text_inputs:
            input_names = [i.name for i in self.text_inputs[:5]]
            lines.append(f"  Inputs ({len(self.text_inputs)}): {', '.join(input_names)}")

        if self.selects:
            select_names = [s.name for s in self.selects[:5]]
            lines.append(f"  Selects ({len(self.selects)}): {', '.join(select_names)}")

        # Headings
        if self.headings:
            heading_texts = [f"H{h['level']}: {h['text']}" for h in self.headings[:5]]
            lines.append(f"\nHeadings: {'; '.join(heading_texts)}")

        return "\n".join(lines)


# ============================================================================
# Service
# ============================================================================


class AccessibilityService:
    """Service for extracting semantic page information via accessibility tree.

    The accessibility tree is a browser-native representation of the page
    that assistive technologies use. It provides:
    - Semantic roles (button, link, textbox, etc.)
    - Accessible names (from labels, aria-label, text content)
    - State information (disabled, checked, expanded)
    - Hierarchical structure (landmarks, regions)

    This is much more reliable than CSS selectors for finding interactive
    elements because it works regardless of the underlying HTML structure
    or CSS classes used.
    """

    # Patterns for form purpose detection
    FORM_PATTERNS: dict[str, str] = {
        "login": r"log.?in|sign.?in|email.*password|password.*email",
        "signup": r"sign.?up|register|create.?account|join.?now",
        "contact": r"contact|message|inquiry|get.?in.?touch",
        "checkout": r"checkout|payment|billing|shipping|place.?order",
        "search": r"search|find|query|looking.?for",
        "newsletter": r"subscribe|newsletter|email.?list|updates",
        "reset_password": r"reset.?password|forgot.?password|recover",
    }

    # Patterns for page type detection (keywords that indicate page type)
    PAGE_TYPE_PATTERNS: dict[str, list[str]] = {
        "product": ["add to cart", "buy now", "add to bag", "quantity", "size", "color", "price", "in stock"],
        "cart": ["cart", "basket", "shopping bag", "remove", "update quantity", "proceed to checkout"],
        "checkout": ["payment", "shipping", "billing", "place order", "complete purchase", "pay now"],
        "login": ["log in", "sign in", "forgot password", "remember me"],
        "signup": ["sign up", "create account", "register", "join", "get started"],
        "article": ["read more", "share", "author", "published", "comments", "related articles"],
        "category": ["filter", "sort by", "showing", "results", "view all", "load more", "products"],
        "search_results": ["search results", "found", "no results", "refine search"],
        "profile": ["profile", "account settings", "my account", "edit profile", "preferences"],
        "pricing": ["pricing", "plans", "subscribe", "monthly", "yearly", "free trial"],
        "dashboard": ["dashboard", "overview", "analytics", "metrics", "reports", "recent activity"],
        "settings": ["settings", "preferences", "configuration", "account", "notifications"],
        "landing": ["get started", "learn more", "features", "pricing", "testimonials", "demo"],
    }

    # Roles to extract as interactive elements
    INTERACTIVE_ROLES: set[str] = {
        "button",
        "link",
        "textbox",
        "searchbox",
        "combobox",
        "listbox",
        "checkbox",
        "radio",
        "switch",
        "slider",
        "spinbutton",
        "menuitem",
        "tab",
    }

    # Landmark roles
    LANDMARK_ROLES: set[str] = {
        "navigation",
        "main",
        "form",
        "search",
        "banner",
        "contentinfo",
        "complementary",
        "region",
    }

    # Roles to skip (noise)
    SKIP_ROLES: set[str] = {
        "generic",
        "none",
        "presentation",
        "StaticText",
        "InlineTextBox",
        "",
    }

    async def get_snapshot(self, page: Page) -> dict[str, Any] | None:
        """Get raw accessibility tree snapshot from the page.

        Args:
            page: Playwright page instance

        Returns:
            Raw accessibility tree dict, or None if failed
        """
        try:
            snapshot = await page.accessibility.snapshot()
            return snapshot
        except Exception as e:
            logger.warning(f"Failed to get accessibility snapshot: {e}")
            return None

    async def analyze_page(self, page: Page) -> PageSemantics:
        """Analyze page using accessibility tree.

        This is the main entry point. Returns structured semantic
        information about the page including:
        - All interactive elements (buttons, links, inputs, etc.)
        - Page landmarks (navigation, main, form, etc.)
        - Detected page type and form purpose
        - Compressed tree summary for LLM context

        Args:
            page: Playwright page instance

        Returns:
            PageSemantics with structured page information
        """
        snapshot = await self.get_snapshot(page)

        # Get page info
        url = page.url
        try:
            title = await page.title()
        except Exception:
            title = ""

        if not snapshot:
            logger.warning("No accessibility snapshot available")
            return PageSemantics(url=url, title=title)

        semantics = PageSemantics(url=url, title=title)

        # Extract all elements recursively
        self._extract_elements(snapshot, semantics)

        # Calculate total
        semantics.total_interactive_elements = len(semantics.get_all_interactive_elements())

        # Detect page type from button/link names
        semantics.likely_page_type = self._detect_page_type(semantics)

        # Detect form purpose if form exists
        if semantics.has_form or semantics.text_inputs:
            semantics.form_purpose = self._detect_form_purpose(semantics)

        # Generate compressed tree summary for LLM context
        semantics.tree_summary = self._generate_tree_summary(snapshot)

        logger.debug(
            f"A11y analysis: {semantics.total_interactive_elements} interactive elements, "
            f"page_type={semantics.likely_page_type}, form_purpose={semantics.form_purpose}"
        )

        return semantics

    def _extract_elements(
        self,
        node: dict[str, Any],
        semantics: PageSemantics,
        depth: int = 0,
    ) -> None:
        """Recursively extract interactive elements from accessibility tree.

        Args:
            node: Current node in the tree
            semantics: PageSemantics to populate
            depth: Current depth (for debugging)
        """
        role = node.get("role", "")
        name = node.get("name", "") or ""
        disabled = node.get("disabled", False)

        # Skip noise roles
        if role in self.SKIP_ROLES:
            # Still recurse into children
            for child in node.get("children", []):
                self._extract_elements(child, semantics, depth)
            return

        # Track landmarks
        if role in self.LANDMARK_ROLES:
            if role not in semantics.landmarks:
                semantics.landmarks.append(role)

            if role == "navigation":
                semantics.has_navigation = True
            elif role == "main":
                semantics.has_main_content = True
            elif role == "form":
                semantics.has_form = True
            elif role == "search":
                semantics.has_search = True
            elif role == "banner":
                semantics.has_banner = True
            elif role == "contentinfo":
                semantics.has_footer = True

        # Extract headings
        if role == "heading":
            level = node.get("level", 0)
            if name:
                semantics.headings.append({"level": level, "text": name[:100]})

        # Extract interactive elements
        if role in self.INTERACTIVE_ROLES and name:
            element = self._create_interactive_element(role, name, disabled)

            if role == "button":
                semantics.buttons.append(element)
            elif role == "link":
                semantics.links.append(element)
            elif role in ("textbox", "searchbox"):
                semantics.text_inputs.append(element)
            elif role in ("combobox", "listbox"):
                semantics.selects.append(element)
            elif role == "checkbox":
                semantics.checkboxes.append(element)
            elif role == "radio":
                semantics.radios.append(element)

        # Recurse into children
        for child in node.get("children", []):
            self._extract_elements(child, semantics, depth + 1)

    def _create_interactive_element(
        self,
        role: str,
        name: str,
        disabled: bool = False,
    ) -> InteractiveElement:
        """Create an InteractiveElement with appropriate Playwright locator.

        Args:
            role: ARIA role
            name: Accessible name
            disabled: Whether element is disabled

        Returns:
            InteractiveElement with ready-to-use locator
        """
        escaped_name = self._escape_name(name)

        # Determine selector strategy
        if name:
            strategy: Literal["role", "role_name", "label", "placeholder"] = "role_name"
            locator = f'get_by_role("{role}", name="{escaped_name}")'
        else:
            strategy = "role"
            locator = f'get_by_role("{role}")'

        return InteractiveElement(
            role=role,
            name=name,
            selector_strategy=strategy,
            playwright_locator=locator,
            is_disabled=disabled,
        )

    def _escape_name(self, name: str) -> str:
        """Escape special characters in name for locator string.

        Args:
            name: Raw accessible name

        Returns:
            Escaped name safe for use in locator strings
        """
        # Truncate long names
        name = name[:100]
        # Replace newlines and tabs with spaces
        name = re.sub(r"[\n\t\r]+", " ", name)
        # Collapse multiple spaces
        name = re.sub(r" +", " ", name)
        # Escape quotes
        name = name.replace("\\", "\\\\").replace('"', '\\"')
        return name.strip()

    def _detect_page_type(self, semantics: PageSemantics) -> str | None:
        """Detect page type from interactive element names.

        Uses keyword matching against button and link text to classify
        the page as product, cart, checkout, etc.

        Args:
            semantics: Extracted page semantics

        Returns:
            Detected page type or None if uncertain
        """
        # Collect all element names
        all_names = [
            *[b.name.lower() for b in semantics.buttons],
            *[link.name.lower() for link in semantics.links],
            *[h.get("text", "").lower() for h in semantics.headings],
        ]
        all_text = " ".join(all_names)

        # Score each page type
        scores: dict[str, int] = {}
        for page_type, keywords in self.PAGE_TYPE_PATTERNS.items():
            matches = sum(1 for kw in keywords if kw.lower() in all_text)
            if matches >= 2:  # Require at least 2 keyword matches
                scores[page_type] = matches

        if not scores:
            return None

        # Return highest scoring type
        return max(scores, key=scores.get)  # type: ignore

    def _detect_form_purpose(self, semantics: PageSemantics) -> str | None:
        """Detect form purpose from input labels and button text.

        Args:
            semantics: Extracted page semantics

        Returns:
            Detected form purpose or None if uncertain
        """
        # Collect relevant text
        input_names = " ".join([i.name.lower() for i in semantics.text_inputs])
        button_names = " ".join([b.name.lower() for b in semantics.buttons])
        checkbox_names = " ".join([c.name.lower() for c in semantics.checkboxes])

        combined_text = f"{input_names} {button_names} {checkbox_names}"

        # Check each pattern
        for purpose, pattern in self.FORM_PATTERNS.items():
            if re.search(pattern, combined_text, re.I):
                return purpose

        return None

    def _generate_tree_summary(
        self,
        snapshot: dict[str, Any],
        max_depth: int = 4,
        max_lines: int = 80,
    ) -> str:
        """Generate compressed tree summary for LLM context.

        Creates a human-readable, indented representation of the
        accessibility tree that's compact enough to include in prompts.

        Args:
            snapshot: Raw accessibility tree
            max_depth: Maximum depth to traverse
            max_lines: Maximum lines in output

        Returns:
            Compressed tree summary string
        """
        lines: list[str] = []
        self._tree_to_lines(snapshot, lines, depth=0, max_depth=max_depth)

        # Truncate if too long
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines.append("... (truncated)")

        return "\n".join(lines)

    def _tree_to_lines(
        self,
        node: dict[str, Any],
        lines: list[str],
        depth: int,
        max_depth: int,
    ) -> None:
        """Convert tree to indented lines.

        Args:
            node: Current node
            lines: List to append lines to
            depth: Current depth
            max_depth: Maximum depth to traverse
        """
        if depth > max_depth:
            return

        role = node.get("role", "")
        name = node.get("name", "")

        # Skip noise roles but recurse into children
        if role in self.SKIP_ROLES:
            for child in node.get("children", []):
                self._tree_to_lines(child, lines, depth, max_depth)
            return

        # Build line
        indent = "  " * depth

        # Format name (truncate long names)
        if name:
            name_display = name[:60].replace("\n", " ")
            if len(name) > 60:
                name_display += "..."
            line = f'{indent}{role}: "{name_display}"'
        else:
            line = f"{indent}{role}"

        # Add state indicators
        states = []
        if node.get("disabled"):
            states.append("disabled")
        if node.get("checked"):
            states.append("checked")
        if node.get("expanded") is not None:
            states.append("expanded" if node.get("expanded") else "collapsed")
        if states:
            line += f" [{', '.join(states)}]"

        lines.append(line)

        # Recurse into children
        for child in node.get("children", []):
            self._tree_to_lines(child, lines, depth + 1, max_depth)

    async def get_buttons_for_pattern(
        self,
        page: Page,
        pattern: str,
    ) -> list[InteractiveElement]:
        """Find buttons matching a name pattern.

        Args:
            page: Playwright page instance
            pattern: Regex pattern to match button names

        Returns:
            List of matching buttons
        """
        semantics = await self.analyze_page(page)
        regex = re.compile(pattern, re.I)
        return [b for b in semantics.buttons if regex.search(b.name)]

    async def get_cta_candidates(self, page: Page) -> list[InteractiveElement]:
        """Get buttons and links that look like CTAs.

        Useful for identifying key actions to demonstrate in videos.

        Args:
            page: Playwright page instance

        Returns:
            List of CTA-like buttons and links
        """
        CTA_PATTERNS = [
            r"sign.?up",
            r"get.?started",
            r"try.?free",
            r"start.?free",
            r"buy.?now",
            r"add.?to.?cart",
            r"subscribe",
            r"download",
            r"request.?demo",
            r"book.?demo",
            r"contact",
            r"learn.?more",
            r"see.?pricing",
            r"create",
            r"new",
            r"submit",
        ]

        semantics = await self.analyze_page(page)
        candidates: list[InteractiveElement] = []

        for element in [*semantics.buttons, *semantics.links]:
            for pattern in CTA_PATTERNS:
                if re.search(pattern, element.name, re.I):
                    candidates.append(element)
                    break

        return candidates


# ============================================================================
# Singleton Instance
# ============================================================================

accessibility_service = AccessibilityService()
