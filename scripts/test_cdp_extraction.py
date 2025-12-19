#!/usr/bin/env python3
"""Test script to verify CDP element extraction works correctly.

Usage:
    uv run python scripts/test_cdp_extraction.py [URL]

Example:
    uv run python scripts/test_cdp_extraction.py https://example.com
"""

import asyncio
import sys

from playwright.async_api import async_playwright

# Add src to path
sys.path.insert(0, "src")

from video_generator.services.cdp_service import CDPService


async def test_cdp_extraction(url: str = "https://example.com"):
    """Test CDP extraction on a URL."""
    print(f"\n🔍 Testing CDP extraction on: {url}\n")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1920, "height": 1080})

        print(f"📄 Navigating to {url}...")
        await page.goto(url, wait_until="domcontentloaded")
        await page.wait_for_timeout(1000)  # Wait for dynamic content

        print("🔌 Connecting to CDP...")
        cdp = CDPService(page)
        await cdp.connect()

        try:
            print("📊 Extracting elements via CDP...")
            elements = await cdp.extract_elements_parallel()

            print(f"\n✅ Extracted {len(elements)} elements\n")
            print("=" * 80)

            # Group by role
            by_role: dict[str, list] = {}
            for el in elements:
                role = el.role or "unknown"
                if role not in by_role:
                    by_role[role] = []
                by_role[role].append(el)

            # Print summary by role
            print("\n📋 SUMMARY BY ROLE:")
            for role, els in sorted(by_role.items(), key=lambda x: -len(x[1])):
                print(f"  {role}: {len(els)} elements")

            # Print detailed info for interactive elements
            interactive_roles = {"button", "link", "textbox", "searchbox", "combobox", "checkbox"}
            interactive = [el for el in elements if el.role and el.role.lower() in interactive_roles]

            print(f"\n🎯 INTERACTIVE ELEMENTS ({len(interactive)}):")
            print("-" * 80)

            for el in interactive[:20]:  # Limit to first 20
                name = el.name[:50] if el.name else "(no name)"
                bounds_str = "NO BOUNDS"
                if el.bounds:
                    x, y, w, h = el.bounds
                    bounds_str = f"({int(x)}, {int(y)}) {int(w)}x{int(h)}"

                landmark = el.landmark_type or ""
                landmark_str = f" [{landmark}]" if landmark else ""

                print(f"  • [{el.role}] {name}")
                print(f"    backend_node_id: {el.backend_node_id}")
                print(f"    bounds: {bounds_str}{landmark_str}")
                print()

            # Test clicking an element if we have any with bounds
            clickable = [el for el in interactive if el.bounds and el.role == "link"]
            if clickable:
                test_el = clickable[0]
                print(f"\n🖱️  TEST: Would click '{test_el.name}' at coordinates:")
                x, y, w, h = test_el.bounds
                cx, cy = int(x + w / 2), int(y + h / 2)
                print(f"    Center: ({cx}, {cy})")
                print(f"    backend_node_id: {test_el.backend_node_id}")

            print("\n" + "=" * 80)
            print("✅ CDP extraction test completed successfully!")

        finally:
            await cdp.disconnect()
            await browser.close()


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "https://example.com"
    asyncio.run(test_cdp_extraction(url))
