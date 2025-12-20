"""Site model for deep site understanding.

This module provides data models for representing a complete understanding
of a website's structure, interactive elements, and navigation paths.

The SiteModel is built by the SiteAnalyzer and consumed by the ShotPlanner,
enabling direct element references without natural language parsing.

Architecture:
    SiteAnalyzer → SiteModel → ShotPlannerV2 → Executor
                      ↓
              ElementRegistry (ID → Locator mapping)
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from video_ai.models.brand_colors import BrandColors

# =============================================================================
# Enums
# =============================================================================


class PageType(str, Enum):
    """Classification of page types for intelligent planning."""

    HOME = "home"
    LOGIN = "login"
    SIGNUP = "signup"
    DASHBOARD = "dashboard"
    LIST = "list"  # Product list, user list, etc.
    DETAIL = "detail"  # Product detail, user profile, etc.
    FORM = "form"  # Generic form page
    SETTINGS = "settings"
    CHECKOUT = "checkout"
    CART = "cart"
    SEARCH = "search"
    ARTICLE = "article"
    PRICING = "pricing"
    UNKNOWN = "unknown"


class ElementRole(str, Enum):
    """ARIA roles for interactive elements."""

    BUTTON = "button"
    LINK = "link"
    TEXTBOX = "textbox"
    SEARCHBOX = "searchbox"
    COMBOBOX = "combobox"
    CHECKBOX = "checkbox"
    RADIO = "radio"
    SWITCH = "switch"
    SLIDER = "slider"
    TAB = "tab"
    MENUITEM = "menuitem"
    OPTION = "option"


class ActionType(str, Enum):
    """Types of actions that can be performed on elements."""

    CLICK = "click"
    TYPE = "type"
    SELECT = "select"
    CHECK = "check"
    UNCHECK = "uncheck"
    HOVER = "hover"
    SCROLL = "scroll"
    WAIT = "wait"
    NAVIGATE = "navigate"


# =============================================================================
# CDP Models
# =============================================================================


class BoundingBox(BaseModel):
    """Element bounding box from CDP layout snapshot.

    Used for CDP-based action execution where we click at coordinates
    instead of using Playwright locator resolution.
    """

    x: float = Field(description="Left edge in viewport CSS pixels")
    y: float = Field(description="Top edge in viewport CSS pixels")
    width: float = Field(description="Width in CSS pixels")
    height: float = Field(description="Height in CSS pixels")

    def center(self) -> tuple[float, float]:
        """Get center coordinates for clicking."""
        return (self.x + self.width / 2, self.y + self.height / 2)

    def contains_point(self, px: float, py: float) -> bool:
        """Check if point is inside the bounding box."""
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height


# =============================================================================
# Element Models
# =============================================================================


class SiteElement(BaseModel):
    """An interactive element with a unique ID and ready-to-use locator.

    This is the core building block - each element has:
    - A stable ID for referencing in shot plans
    - A Playwright locator ready for direct execution
    - Metadata for intelligent planning
    """

    # Unique identifier for this element (e.g., "btn_create_project")
    id: str = Field(description="Unique element ID for referencing in shots")

    # Ready-to-use Playwright locator
    locator: str = Field(
        description="Playwright locator string (e.g., get_by_role('button', name='Create'))"
    )

    # Element metadata
    role: ElementRole = Field(description="ARIA role of the element")
    name: str = Field(description="Accessible name of the element")
    page_url: str = Field(description="URL of the page where this element exists")

    # Optional metadata for planning
    is_primary: bool = Field(
        default=False,
        description="Whether this is a primary action (e.g., main CTA)",
    )
    is_navigation: bool = Field(
        default=False,
        description="Whether clicking this navigates to another page",
    )
    navigates_to: str | None = Field(
        default=None,
        description="URL this element navigates to (if is_navigation=True)",
    )
    form_id: str | None = Field(
        default=None,
        description="ID of form this element belongs to (if any)",
    )

    # State
    is_visible: bool = Field(default=True)
    is_disabled: bool = Field(default=False)

    # CDP-native fields for stable element identification
    # These enable direct action execution without locator resolution
    backend_node_id: int | None = Field(
        default=None,
        description="CDP BackendNodeId - unique renderer-local identifier",
    )
    bounding_box: BoundingBox | None = Field(
        default=None,
        description="Element's absolute position and size in viewport",
    )
    frame_id: str | None = Field(
        default=None,
        description="CDP FrameId for cross-origin iframe support",
    )
    landmark_context: str | None = Field(
        default=None,
        description="Parent landmark role: navigation|main|form|banner|contentinfo",
    )

    def __hash__(self):
        return hash(self.id)

    def has_cdp_identity(self) -> bool:
        """Check if this element has CDP-based identification."""
        return self.backend_node_id is not None

    def get_click_coordinates(self) -> tuple[int, int] | None:
        """Get center coordinates for CDP click dispatch."""
        if self.bounding_box:
            cx, cy = self.bounding_box.center()
            return (int(cx), int(cy))
        return None


class FormField(BaseModel):
    """A form field with its associated element and validation info."""

    element_id: str = Field(description="ID of the input element")
    field_type: Literal["text", "email", "password", "number", "tel", "url", "textarea", "select"] = Field(
        default="text"
    )
    label: str | None = Field(default=None, description="Form field label")
    placeholder: str | None = Field(default=None)
    is_required: bool = Field(default=False)
    validation_pattern: str | None = Field(default=None)


class SiteForm(BaseModel):
    """A form with its fields and submit button.

    Forms are important for demo videos - we need to know:
    - What fields to fill
    - What order to fill them
    - How to submit
    """

    id: str = Field(description="Unique form ID (e.g., 'form_create_project')")
    page_url: str = Field(description="URL of the page containing this form")
    purpose: str | None = Field(
        default=None,
        description="Detected purpose: login, signup, contact, create, search",
    )
    fields: list[FormField] = Field(default_factory=list)
    submit_element_id: str | None = Field(
        default=None,
        description="ID of the submit button element",
    )
    cancel_element_id: str | None = Field(
        default=None,
        description="ID of the cancel button element",
    )


# =============================================================================
# Page Models
# =============================================================================


class SitePage(BaseModel):
    """A page in the site with all its interactive elements.

    Each page contains:
    - All interactive elements (buttons, links, inputs)
    - Forms with their structure
    - Navigation options (where can you go from here?)
    """

    url: str = Field(description="Full URL of the page")
    path: str | None = Field(default=None, description="URL path (e.g., '/dashboard')")

    @model_validator(mode="after")
    def derive_path_from_url(self) -> "SitePage":
        """Derive path from URL if not provided."""
        if self.path is None and self.url:
            from urllib.parse import urlparse
            parsed = urlparse(self.url)
            self.path = parsed.path or "/"
        return self
    title: str | None = Field(default=None, description="Page title")
    page_type: PageType = Field(default=PageType.UNKNOWN)

    # All interactive elements on this page
    elements: list[SiteElement] = Field(default_factory=list)

    # Forms on this page
    forms: list[SiteForm] = Field(default_factory=list)

    # Navigation from this page
    outgoing_links: list[str] = Field(
        default_factory=list,
        description="Element IDs that navigate away from this page",
    )

    # Page metadata
    has_navigation: bool = Field(default=False)
    has_main_content: bool = Field(default=False)
    has_footer: bool = Field(default=False)

    # Analysis metadata
    analyzed_at: datetime | None = Field(default=None)
    element_count: int = Field(default=0)

    def get_element(self, element_id: str) -> SiteElement | None:
        """Get element by ID."""
        for el in self.elements:
            if el.id == element_id:
                return el
        return None

    def get_buttons(self) -> list[SiteElement]:
        """Get all button elements."""
        return [el for el in self.elements if el.role == ElementRole.BUTTON]

    def get_links(self) -> list[SiteElement]:
        """Get all link elements."""
        return [el for el in self.elements if el.role == ElementRole.LINK]

    def get_inputs(self) -> list[SiteElement]:
        """Get all input elements."""
        return [el for el in self.elements if el.role == ElementRole.TEXTBOX]


# =============================================================================
# Navigation Models
# =============================================================================


class NavigationPath(BaseModel):
    """A path between two pages.

    Represents how to navigate from one page to another,
    including any required actions (like logging in first).
    """

    from_url: str = Field(description="Starting page URL")
    to_url: str = Field(description="Destination page URL")
    via_element_id: str = Field(description="Element to click to navigate")

    # Prerequisites
    requires_auth: bool = Field(default=False)
    prerequisites: list[str] = Field(
        default_factory=list,
        description="List of page URLs that must be visited first",
    )

    # Metadata
    is_direct: bool = Field(
        default=True,
        description="Whether this is a single-click navigation",
    )
    steps: int = Field(default=1, description="Number of clicks/actions required")


# =============================================================================
# Site Model (Main)
# =============================================================================


class SiteModel(BaseModel):
    """Complete model of a website for video planning.

    This is the main output of the SiteAnalyzer and input to the ShotPlanner.
    It contains:
    - All discovered pages with their elements
    - Element registry for O(1) lookup by ID
    - Navigation graph for path planning
    - Site-wide metadata
    """

    # Basic info
    base_url: str = Field(description="Base URL of the site")
    analyzed_at: datetime = Field(default_factory=datetime.utcnow)

    # Pages discovered
    pages: list[SitePage] = Field(default_factory=list)

    # Quick lookup: element_id → SiteElement
    # Built from pages for O(1) access during execution
    element_registry: dict[str, SiteElement] = Field(default_factory=dict)

    # Navigation graph: from_url → [NavigationPath]
    navigation_paths: dict[str, list[NavigationPath]] = Field(default_factory=dict)

    # Site-wide metadata
    detected_platform: str | None = Field(
        default=None,
        description="Detected platform: shopify, wordpress, react, next, etc.",
    )
    has_authentication: bool = Field(default=False)
    primary_cta_element_id: str | None = Field(
        default=None,
        description="ID of the main call-to-action element",
    )

    # Analysis stats
    total_pages: int = Field(default=0)
    total_elements: int = Field(default=0)
    total_forms: int = Field(default=0)

    # Brand colors extracted from site (for overlay styling)
    brand_colors: BrandColors | None = Field(
        default=None,
        description="Brand colors extracted from the site for overlay styling",
    )

    def get_element(self, element_id: str) -> SiteElement | None:
        """Get element by ID from registry (O(1) lookup)."""
        return self.element_registry.get(element_id)

    def get_locator(self, element_id: str) -> str | None:
        """Get Playwright locator for element ID."""
        element = self.get_element(element_id)
        return element.locator if element else None

    def get_page(self, url: str) -> SitePage | None:
        """Get page by URL."""
        for page in self.pages:
            if page.url == url or page.path == url:
                return page
        return None

    def get_path(self, from_url: str, to_url: str) -> NavigationPath | None:
        """Get navigation path between two pages."""
        paths = self.navigation_paths.get(from_url, [])
        for path in paths:
            if path.to_url == to_url:
                return path
        return None

    def build_registry(self) -> None:
        """Build element registry from pages (call after adding pages)."""
        self.element_registry = {}
        for page in self.pages:
            for element in page.elements:
                self.element_registry[element.id] = element

        self.total_pages = len(self.pages)
        self.total_elements = len(self.element_registry)
        self.total_forms = sum(len(page.forms) for page in self.pages)

    def to_planner_context(self) -> str:
        """Generate compact context string for LLM planner.

        Returns a structured representation of the site for the shot planner,
        including available pages, elements, and navigation paths.
        """
        lines = [
            f"# Site: {self.base_url}",
            f"# Pages: {self.total_pages}, Elements: {self.total_elements}",
            "",
        ]

        for page in self.pages:
            lines.append(f"## Page: {page.path} ({page.page_type.value})")

            # Buttons
            buttons = page.get_buttons()
            if buttons:
                btn_str = ", ".join([f"{b.id}='{b.name}'" for b in buttons[:10]])
                lines.append(f"  Buttons: [{btn_str}]")

            # Links
            links = page.get_links()
            if links:
                link_str = ", ".join([f"{lnk.id}='{lnk.name}'" for lnk in links[:10]])
                lines.append(f"  Links: [{link_str}]")

            # Inputs
            inputs = page.get_inputs()
            if inputs:
                input_str = ", ".join([f"{i.id}='{i.name}'" for i in inputs[:10]])
                lines.append(f"  Inputs: [{input_str}]")

            # Forms
            for form in page.forms:
                field_ids = [f.element_id for f in form.fields]
                lines.append(
                    f"  Form: {form.id} (purpose={form.purpose}, "
                    f"fields=[{', '.join(field_ids)}], submit={form.submit_element_id})"
                )

            lines.append("")

        # Navigation paths
        if self.navigation_paths:
            lines.append("## Navigation Paths:")
            for from_url, paths in self.navigation_paths.items():
                for path in paths:
                    lines.append(f"  {from_url} → {path.to_url} (via {path.via_element_id})")

        return "\n".join(lines)


# =============================================================================
# Shot Plan Models (Element-Based)
# =============================================================================


class PlannedAction(BaseModel):
    """A single action in a shot, referencing elements by ID.

    No natural language - direct element references only.
    """

    type: ActionType
    element_id: str | None = Field(
        default=None,
        description="ID of the element to act on (from SiteModel)",
    )
    value: str | None = Field(
        default=None,
        description="Value for type/select actions, or scroll amount",
    )
    duration_ms: int = Field(default=500, description="Action duration")


class PlannedShot(BaseModel):
    """A shot in the video plan with element-based actions.

    Actions reference elements by ID, not natural language.
    The executor looks up the actual locator from the SiteModel.
    """

    sequence: int = Field(description="Shot sequence number (1-indexed)")
    page_url: str = Field(description="URL of the page for this shot")
    description: str = Field(description="Human description for narration")

    # Actions with element IDs (not natural language!)
    actions: list[PlannedAction] = Field(default_factory=list)

    # Timing
    duration_ms: int = Field(default=3000)
    start_delay_ms: int = Field(default=0)

    # Cinematography hints
    focus_element_id: str | None = Field(
        default=None,
        description="Element to zoom in on",
    )
    highlight_element_ids: list[str] = Field(
        default_factory=list,
        description="Elements to highlight",
    )


class ShotPlan(BaseModel):
    """Complete shot plan with element-based actions."""

    shots: list[PlannedShot] = Field(description="Ordered list of shots")
    total_duration_ms: int = Field(default=0)
    summary: str = Field(description="Brief summary of the video plan")

    # Reference to the site model used for planning
    site_model_id: str | None = Field(
        default=None,
        description="ID of the SiteModel this plan is based on",
    )

    def calculate_duration(self) -> int:
        """Calculate total duration from shots."""
        self.total_duration_ms = sum(s.duration_ms for s in self.shots)
        return self.total_duration_ms
