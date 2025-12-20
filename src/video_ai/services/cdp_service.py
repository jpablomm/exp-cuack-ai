"""CDP Service for native element extraction and action execution.

Uses Chrome DevTools Protocol for:
- DOM tree extraction with backend_node_ids (unique element identifiers)
- Accessibility tree extraction for semantic understanding
- Bounding box retrieval for accurate coordinates
- Input event dispatch for action execution

This enables stable element identification and action execution without
Playwright's locator resolution, avoiding strict mode violations.

Architecture:
    Page → CDPSession → CDPService → (DOMSnapshot, Accessibility, Input)

Usage:
    cdp = CDPService(page)
    await cdp.connect()

    # Extract elements with CDP identity
    elements = await cdp.extract_elements_parallel()

    # Execute actions directly
    await cdp.click_element(backend_node_id)

    await cdp.disconnect()
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from playwright.async_api import CDPSession, Page

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class CDPElement:
    """Raw CDP element data before conversion to SiteElement.

    Contains all data needed to create a SiteElement with CDP identity.
    """

    backend_node_id: int
    node_name: str  # Tag name (lowercase)
    node_type: int  # 1 = Element, 3 = Text, etc.

    # From accessibility tree
    role: str | None = None
    name: str | None = None

    # Bounding box (x, y, width, height)
    bounds: tuple[float, float, float, float] | None = None

    # Context
    frame_id: str | None = None
    parent_backend_node_id: int | None = None
    landmark_type: str | None = None

    # DOM attributes
    attributes: dict[str, str] = field(default_factory=dict)


# =============================================================================
# CDP Service
# =============================================================================


class CDPService:
    """Service for CDP-based DOM extraction and action execution.

    Provides two main capabilities:

    1. Element Extraction:
       - Parallel fetch of DOM snapshot and accessibility tree
       - Merges data to create CDPElements with unique identifiers
       - Includes bounding boxes for coordinate-based actions

    2. Action Execution:
       - Click/hover at coordinates (bypasses locator resolution)
       - Type text via key events
       - Scroll viewport
       - Staleness detection for backend_node_ids
    """

    # Interactive ARIA roles to extract
    INTERACTIVE_ROLES = {
        "button", "link", "textbox", "searchbox", "combobox",
        "listbox", "checkbox", "radio", "switch", "slider",
        "spinbutton", "menuitem", "tab", "option",
    }

    # Landmark roles for context propagation
    LANDMARK_ROLES = {
        "navigation", "main", "banner", "contentinfo",
        "form", "search", "complementary", "region",
    }

    def __init__(self, page: Page):
        """Initialize CDP service.

        Args:
            page: Playwright page to attach CDP session to
        """
        self.page = page
        self._session: CDPSession | None = None
        self._dom_enabled: bool = False
        self._accessibility_enabled: bool = False

    # =========================================================================
    # Connection Management
    # =========================================================================

    async def connect(self) -> None:
        """Establish CDP session with the page.

        Enables DOM and Accessibility domains for element extraction.
        """
        if self._session is not None:
            return  # Already connected

        self._session = await self.page.context.new_cdp_session(self.page)

        # Enable required CDP domains
        await self._session.send("DOM.enable")
        await self._session.send("Accessibility.enable")

        self._dom_enabled = True
        self._accessibility_enabled = True

        logger.debug("CDP session established")

    async def disconnect(self) -> None:
        """Close CDP session.

        Always call this when done to clean up resources.
        """
        if self._session:
            try:
                await self._session.detach()
            except Exception as e:
                logger.warning(f"Error detaching CDP session: {e}")
            finally:
                self._session = None
                self._dom_enabled = False
                self._accessibility_enabled = False

    def _ensure_connected(self) -> None:
        """Raise if not connected."""
        if self._session is None:
            raise RuntimeError("CDP session not connected. Call connect() first.")

    # =========================================================================
    # Element Extraction
    # =========================================================================

    async def capture_snapshot(
        self,
        include_dom_rects: bool = True,
    ) -> dict[str, Any]:
        """Capture DOM snapshot with layout information.

        Uses CDP DOMSnapshot.captureSnapshot for:
        - Full DOM tree with backend_node_ids
        - Layout/bounding box information

        Args:
            include_dom_rects: Whether to include bounding boxes

        Returns:
            Raw snapshot data with documents and strings arrays
        """
        self._ensure_connected()

        snapshot = await self._session.send("DOMSnapshot.captureSnapshot", {
            "computedStyles": [],  # Empty = no styles (faster)
            "includeDOMRects": include_dom_rects,
            "includePaintOrder": False,
        })

        return snapshot

    async def get_accessibility_tree(self) -> dict[str, Any]:
        """Get full accessibility tree for the document.

        Uses CDP Accessibility.getFullAXTree for:
        - Semantic role information
        - Accessible names
        - Landmark structure

        Returns:
            Raw accessibility tree with nodes array
        """
        self._ensure_connected()

        ax_tree = await self._session.send("Accessibility.getFullAXTree")
        return ax_tree

    async def extract_elements_parallel(self) -> list[CDPElement]:
        """Extract all interactive elements using parallel CDP calls.

        Combines:
        1. DOMSnapshot.captureSnapshot - DOM tree + bounding boxes
        2. Accessibility.getFullAXTree - Semantic roles + names + landmarks

        Returns:
            List of CDPElement with full identification data
        """
        self._ensure_connected()

        # Parallel extraction (like browser-use)
        snapshot_task = asyncio.create_task(self.capture_snapshot())
        ax_tree_task = asyncio.create_task(self.get_accessibility_tree())

        snapshot, ax_tree = await asyncio.gather(snapshot_task, ax_tree_task)

        # Merge data from both sources
        elements = self._merge_snapshot_with_accessibility(snapshot, ax_tree)

        logger.info(f"CDP extracted {len(elements)} interactive elements")

        return elements

    def _merge_snapshot_with_accessibility(
        self,
        snapshot: dict[str, Any],
        ax_tree: dict[str, Any],
    ) -> list[CDPElement]:
        """Merge DOM snapshot with accessibility tree.

        Creates CDPElement objects that have both:
        - backend_node_id + bounding_box from snapshot
        - role + name + landmark from accessibility tree
        """
        elements: list[CDPElement] = []

        # Build lookup from backend_node_id to AX node
        ax_by_backend_id = self._build_ax_lookup(ax_tree)

        # Get string table
        strings = snapshot.get("strings", [])

        # Process each document in snapshot
        for doc in snapshot.get("documents", []):
            nodes = doc.get("nodes", {})
            layout = doc.get("layout", {})

            backend_node_ids = nodes.get("backendNodeId", [])
            node_names_indices = nodes.get("nodeName", [])
            node_types = nodes.get("nodeType", [])
            parent_indices = nodes.get("parentIndex", [])

            # Layout data: maps nodeIndex to bounds
            layout_node_indices = layout.get("nodeIndex", [])
            bounds_list = layout.get("bounds", [])

            # Build bounds lookup: node_index -> bounds
            bounds_by_node: dict[int, list[float]] = {}
            for i, node_idx in enumerate(layout_node_indices):
                if i < len(bounds_list):
                    bounds_by_node[node_idx] = bounds_list[i]

            # Extract interactive elements
            for node_idx, backend_id in enumerate(backend_node_ids):
                # Get node name from string table
                node_name_idx = node_names_indices[node_idx] if node_idx < len(node_names_indices) else -1
                node_name = strings[node_name_idx] if 0 <= node_name_idx < len(strings) else ""
                node_name = node_name.lower() if node_name else ""

                # Get node type
                node_type = node_types[node_idx] if node_idx < len(node_types) else 0

                # Skip non-element nodes (text, comment, etc.)
                if node_type != 1:  # 1 = ELEMENT_NODE
                    continue

                # Get accessibility info
                ax_info = ax_by_backend_id.get(backend_id, {})
                role = ax_info.get("role")
                name = ax_info.get("name")
                landmark = ax_info.get("landmark")

                # Skip non-interactive elements
                if not self._is_interactive(role, node_name):
                    continue

                # Skip elements without names (can't be reliably identified)
                if not name:
                    continue

                # Get bounding box
                raw_bounds = bounds_by_node.get(node_idx)
                bounds = None
                if raw_bounds and len(raw_bounds) >= 4:
                    # bounds is [x, y, width, height]
                    bounds = (raw_bounds[0], raw_bounds[1], raw_bounds[2], raw_bounds[3])

                # Skip elements with zero size (not visible)
                if bounds and (bounds[2] <= 0 or bounds[3] <= 0):
                    continue

                # Get parent for context
                parent_idx = parent_indices[node_idx] if node_idx < len(parent_indices) else -1
                parent_backend_id = backend_node_ids[parent_idx] if 0 <= parent_idx < len(backend_node_ids) else None

                element = CDPElement(
                    backend_node_id=backend_id,
                    node_name=node_name,
                    node_type=node_type,
                    role=role,
                    name=name,
                    bounds=bounds,
                    frame_id=None,  # TODO: Handle iframes
                    parent_backend_node_id=parent_backend_id,
                    landmark_type=landmark,
                    attributes={},
                )
                elements.append(element)

        return elements

    def _build_ax_lookup(self, ax_tree: dict[str, Any]) -> dict[int, dict[str, Any]]:
        """Build lookup from backend_node_id to AX node properties."""
        lookup: dict[int, dict[str, Any]] = {}

        # First pass: collect all node info
        nodes = ax_tree.get("nodes", [])
        node_by_id: dict[str, dict[str, Any]] = {}

        for node in nodes:
            node_id = node.get("nodeId")
            if node_id:
                node_by_id[node_id] = node

            backend_id = node.get("backendDOMNodeId")
            if backend_id is None:
                continue

            # Extract role
            role_obj = node.get("role", {})
            role = role_obj.get("value") if isinstance(role_obj, dict) else None

            # Extract name
            name_obj = node.get("name", {})
            name = name_obj.get("value") if isinstance(name_obj, dict) else None

            # Check if this is a landmark
            landmark = None
            if role in self.LANDMARK_ROLES:
                landmark = role

            lookup[backend_id] = {
                "role": role,
                "name": name,
                "landmark": landmark,
                "node_id": node_id,
                "parent_id": node.get("parentId"),
            }

        # Second pass: propagate landmark context to descendants
        self._propagate_landmarks(lookup, node_by_id)

        return lookup

    def _propagate_landmarks(
        self,
        lookup: dict[int, dict[str, Any]],
        node_by_id: dict[str, dict[str, Any]],
    ) -> None:
        """Propagate landmark context from ancestors to descendants.

        Elements inherit the nearest ancestor landmark as their context.
        """
        # Build child -> parent mapping
        parent_map: dict[str, str] = {}
        for node_id, node_info in node_by_id.items():
            parent_id = node_info.get("parentId")
            if parent_id:
                parent_map[node_id] = parent_id

        # For each element, walk up to find nearest landmark ancestor
        for _backend_id, info in lookup.items():
            if info.get("landmark"):
                continue  # Already a landmark, no need to propagate

            node_id = info.get("node_id")
            if not node_id:
                continue

            # Walk up the tree
            current_id = parent_map.get(node_id)
            while current_id:
                parent_node = node_by_id.get(current_id, {})
                parent_role = parent_node.get("role", {})
                if isinstance(parent_role, dict):
                    parent_role = parent_role.get("value")

                if parent_role in self.LANDMARK_ROLES:
                    info["landmark"] = parent_role
                    break

                current_id = parent_map.get(current_id)

    def _is_interactive(self, role: str | None, tag_name: str) -> bool:
        """Check if element is interactive based on role or tag."""
        if role and role in self.INTERACTIVE_ROLES:
            return True

        # Fallback to tag-based detection
        interactive_tags = {
            "button", "a", "input", "select", "textarea",
            "details", "summary", "option",
        }
        return tag_name in interactive_tags

    # =========================================================================
    # Action Execution
    # =========================================================================

    async def click_at_coordinates(
        self,
        x: int,
        y: int,
        button: str = "left",
        click_count: int = 1,
    ) -> None:
        """Dispatch mouse click at coordinates using CDP Input domain.

        Args:
            x: X coordinate in viewport CSS pixels
            y: Y coordinate in viewport CSS pixels
            button: Mouse button ("left", "right", "middle")
            click_count: Number of clicks
        """
        self._ensure_connected()

        # Mouse down
        await self._session.send("Input.dispatchMouseEvent", {
            "type": "mousePressed",
            "x": x,
            "y": y,
            "button": button,
            "clickCount": click_count,
        })

        # Small delay for realism
        await asyncio.sleep(0.05)

        # Mouse up
        await self._session.send("Input.dispatchMouseEvent", {
            "type": "mouseReleased",
            "x": x,
            "y": y,
            "button": button,
            "clickCount": click_count,
        })

    async def click_element(self, backend_node_id: int) -> None:
        """Click element by its backend_node_id.

        Uses DOM.getBoxModel to get element coordinates, then dispatches click.

        Args:
            backend_node_id: CDP backend node ID

        Raises:
            ValueError: If element not found or has no box model
        """
        self._ensure_connected()

        # Scroll element into view first
        try:
            await self._session.send("DOM.scrollIntoViewIfNeeded", {
                "backendNodeId": backend_node_id,
            })
            await asyncio.sleep(0.1)  # Wait for scroll
        except Exception:
            pass  # Not critical if scroll fails

        # Get element box model for coordinates
        try:
            box_model = await self._session.send("DOM.getBoxModel", {
                "backendNodeId": backend_node_id,
            })
        except Exception as e:
            raise ValueError(f"Could not get box model for backend_node_id={backend_node_id}: {e}") from e

        if not box_model or "model" not in box_model:
            raise ValueError(f"No box model returned for backend_node_id={backend_node_id}")

        model = box_model["model"]
        content = model.get("content", [])

        if len(content) < 8:
            raise ValueError(f"Invalid box model content for backend_node_id={backend_node_id}")

        # Content is a quad: [x1, y1, x2, y2, x3, y3, x4, y4]
        # Center is average of all points
        x = sum(content[i] for i in range(0, 8, 2)) / 4
        y = sum(content[i] for i in range(1, 8, 2)) / 4

        logger.debug(f"Clicking element {backend_node_id} at ({x:.0f}, {y:.0f})")

        await self.click_at_coordinates(int(x), int(y))

    async def hover_at_coordinates(self, x: int, y: int) -> None:
        """Move mouse to coordinates for hover effect.

        Args:
            x: X coordinate
            y: Y coordinate
        """
        self._ensure_connected()

        await self._session.send("Input.dispatchMouseEvent", {
            "type": "mouseMoved",
            "x": x,
            "y": y,
        })

    async def type_text(self, text: str, delay_ms: int = 50) -> None:
        """Type text using CDP Input.dispatchKeyEvent.

        Args:
            text: Text to type
            delay_ms: Delay between keystrokes (default 50ms)
        """
        self._ensure_connected()

        for char in text:
            if char == "\n":
                # Enter key
                await self._session.send("Input.dispatchKeyEvent", {
                    "type": "keyDown",
                    "key": "Enter",
                    "code": "Enter",
                    "windowsVirtualKeyCode": 13,
                })
                await asyncio.sleep(0.01)
                await self._session.send("Input.dispatchKeyEvent", {
                    "type": "keyUp",
                    "key": "Enter",
                    "code": "Enter",
                })
            else:
                # Regular character
                await self._session.send("Input.dispatchKeyEvent", {
                    "type": "char",
                    "text": char,
                })

            await asyncio.sleep(delay_ms / 1000)

    async def scroll_page(
        self,
        delta_x: int = 0,
        delta_y: int = 300,
    ) -> None:
        """Scroll page using CDP Input.dispatchMouseEvent with mouseWheel.

        Args:
            delta_x: Horizontal scroll amount
            delta_y: Vertical scroll amount (positive = down)
        """
        self._ensure_connected()

        # Get viewport center for scroll origin
        viewport = self.page.viewport_size
        x = viewport["width"] // 2 if viewport else 500
        y = viewport["height"] // 2 if viewport else 400

        await self._session.send("Input.dispatchMouseEvent", {
            "type": "mouseWheel",
            "x": x,
            "y": y,
            "deltaX": delta_x,
            "deltaY": delta_y,
        })

    # =========================================================================
    # Element Validation
    # =========================================================================

    async def is_element_valid(self, backend_node_id: int) -> bool:
        """Check if backend_node_id is still valid (element exists in DOM).

        Use this before executing actions to detect stale elements.

        Args:
            backend_node_id: CDP backend node ID to validate

        Returns:
            True if element still exists, False if stale
        """
        self._ensure_connected()

        try:
            await self._session.send("DOM.describeNode", {
                "backendNodeId": backend_node_id,
            })
            return True
        except Exception:
            return False

    async def get_element_bounds(
        self,
        backend_node_id: int,
    ) -> tuple[float, float, float, float] | None:
        """Get fresh bounding box for element.

        Use this to get updated coordinates after page changes.

        Args:
            backend_node_id: CDP backend node ID

        Returns:
            Tuple of (x, y, width, height) or None if not found
        """
        self._ensure_connected()

        try:
            box_model = await self._session.send("DOM.getBoxModel", {
                "backendNodeId": backend_node_id,
            })

            if not box_model or "model" not in box_model:
                return None

            model = box_model["model"]
            content = model.get("content", [])

            if len(content) < 8:
                return None

            # Calculate bounding box from quad
            x = min(content[0], content[2], content[4], content[6])
            y = min(content[1], content[3], content[5], content[7])
            max_x = max(content[0], content[2], content[4], content[6])
            max_y = max(content[1], content[3], content[5], content[7])

            return (x, y, max_x - x, max_y - y)

        except Exception as e:
            logger.warning(f"Failed to get bounds for {backend_node_id}: {e}")
            return None

    async def focus_element(self, backend_node_id: int) -> bool:
        """Focus an element by backend_node_id.

        Args:
            backend_node_id: CDP backend node ID

        Returns:
            True if focus succeeded
        """
        self._ensure_connected()

        try:
            # First get node ID from backend node ID
            result = await self._session.send("DOM.pushNodesByBackendIdsToFrontend", {
                "backendNodeIds": [backend_node_id],
            })
            node_ids = result.get("nodeIds", [])

            if not node_ids or node_ids[0] == 0:
                return False

            await self._session.send("DOM.focus", {
                "nodeId": node_ids[0],
            })
            return True

        except Exception as e:
            logger.warning(f"Failed to focus element {backend_node_id}: {e}")
            return False
