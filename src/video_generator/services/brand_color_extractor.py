"""Brand color extraction service.

Extracts brand colors from websites using multiple strategies:
1. Meta tags (theme-color, msapplication-TileColor)
2. CSS custom properties (--primary, --accent, etc.)
3. Computed styles from key elements (buttons, links, headers)
4. Image analysis fallback (dominant colors from screenshot)
"""

import io
import logging
import tempfile
from pathlib import Path

from playwright.async_api import Page
from PIL import Image

from video_generator.models.brand_colors import (
    BrandColors,
    ExtractedColor,
    hex_to_rgb,
    rgb_to_hex,
    parse_rgb_string,
    is_interesting_color,
    color_distance,
)

logger = logging.getLogger(__name__)


class BrandColorExtractor:
    """Extracts brand colors from websites using multiple strategies."""

    # CSS variable names to look for (in order of priority)
    CSS_VARIABLE_PATTERNS = [
        "--primary",
        "--primary-color",
        "--brand-color",
        "--accent",
        "--accent-color",
        "--color-primary",
        "--main-color",
        "--theme-color",
        "--brand",
        "--brand-primary",
    ]

    # Minimum color distance to consider colors as distinct
    COLOR_DISTANCE_THRESHOLD = 40

    async def extract(
        self,
        page: Page,
        screenshot: bytes | None = None,
    ) -> BrandColors:
        """Extract brand colors from a Playwright page.

        Args:
            page: Playwright page object (already navigated).
            screenshot: Optional screenshot bytes for image analysis fallback.

        Returns:
            BrandColors with extracted palette.
        """
        extracted: list[ExtractedColor] = []

        # Strategy 1: Meta tags (highest confidence)
        try:
            meta_colors = await self._extract_from_meta(page)
            extracted.extend(meta_colors)
            if meta_colors:
                logger.debug(f"Extracted {len(meta_colors)} colors from meta tags")
        except Exception as e:
            logger.warning(f"Meta tag extraction failed: {e}")

        # Strategy 2: CSS variables (high confidence)
        try:
            css_colors = await self._extract_from_css_variables(page)
            extracted.extend(css_colors)
            if css_colors:
                logger.debug(f"Extracted {len(css_colors)} colors from CSS variables")
        except Exception as e:
            logger.warning(f"CSS variable extraction failed: {e}")

        # Strategy 3: Computed styles (medium confidence)
        try:
            computed_colors = await self._extract_from_computed_styles(page)
            extracted.extend(computed_colors)
            if computed_colors:
                logger.debug(f"Extracted {len(computed_colors)} colors from computed styles")
        except Exception as e:
            logger.warning(f"Computed style extraction failed: {e}")

        # Strategy 4: Image analysis (fallback, lower confidence)
        if screenshot and len(extracted) < 2:
            try:
                image_colors = self._extract_from_image(screenshot)
                extracted.extend(image_colors)
                if image_colors:
                    logger.debug(f"Extracted {len(image_colors)} colors from image analysis")
            except Exception as e:
                logger.warning(f"Image color extraction failed: {e}")

        # Select best colors from all extracted
        brand_colors = self._select_best_colors(extracted)

        if brand_colors.has_usable_colors():
            logger.info(
                f"Brand colors extracted: primary={brand_colors.primary.hex if brand_colors.primary else 'none'}, "
                f"method={brand_colors.extraction_method}, confidence={brand_colors.extraction_confidence:.2f}"
            )
        else:
            logger.info("No usable brand colors extracted, will use defaults")

        return brand_colors

    async def _extract_from_meta(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from meta tags.

        Looks for:
        - <meta name="theme-color" content="#...">
        - <meta name="msapplication-TileColor" content="#...">
        """
        colors = []

        result = await page.evaluate("""
            () => {
                const colors = [];

                // theme-color
                const themeColor = document.querySelector('meta[name="theme-color"]');
                if (themeColor && themeColor.content) {
                    colors.push({ color: themeColor.content, source: 'meta_theme' });
                }

                // msapplication-TileColor
                const tileColor = document.querySelector('meta[name="msapplication-TileColor"]');
                if (tileColor && tileColor.content) {
                    colors.push({ color: tileColor.content, source: 'meta_tile' });
                }

                // apple-mobile-web-app-status-bar-style (sometimes has color)
                const appleStatus = document.querySelector('meta[name="apple-mobile-web-app-status-bar-style"]');
                if (appleStatus && appleStatus.content && appleStatus.content.startsWith('#')) {
                    colors.push({ color: appleStatus.content, source: 'meta_apple' });
                }

                return colors;
            }
        """)

        for item in result:
            color_value = item.get("color", "").strip()
            if color_value and color_value.startswith("#"):
                try:
                    rgb = hex_to_rgb(color_value)
                    colors.append(
                        ExtractedColor(
                            hex=color_value.upper(),
                            rgb=rgb,
                            source=item["source"],
                            confidence=1.0,
                        )
                    )
                except ValueError:
                    pass

        return colors

    async def _extract_from_css_variables(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from CSS custom properties."""
        colors = []

        for var_name in self.CSS_VARIABLE_PATTERNS:
            try:
                value = await page.evaluate(
                    f"""
                    () => {{
                        const style = getComputedStyle(document.documentElement);
                        return style.getPropertyValue('{var_name}').trim();
                    }}
                """
                )

                if value:
                    # Handle hex colors
                    if value.startswith("#"):
                        try:
                            rgb = hex_to_rgb(value)
                            colors.append(
                                ExtractedColor(
                                    hex=value.upper(),
                                    rgb=rgb,
                                    source="css_variable",
                                    confidence=0.95,
                                    css_variable=var_name,
                                )
                            )
                        except ValueError:
                            pass
                    # Handle rgb/rgba colors
                    elif value.startswith("rgb"):
                        rgb = parse_rgb_string(value)
                        if rgb:
                            colors.append(
                                ExtractedColor(
                                    hex=rgb_to_hex(rgb).upper(),
                                    rgb=rgb,
                                    source="css_variable",
                                    confidence=0.95,
                                    css_variable=var_name,
                                )
                            )
            except Exception:
                pass

        return colors

    async def _extract_from_computed_styles(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from computed styles of key elements."""
        result = await page.evaluate("""
            () => {
                const colors = [];

                // Helper to add color if valid
                const addColor = (colorStr, source) => {
                    if (colorStr &&
                        colorStr !== 'rgba(0, 0, 0, 0)' &&
                        colorStr !== 'transparent' &&
                        colorStr !== 'inherit' &&
                        colorStr !== 'initial') {
                        colors.push({ color: colorStr, source: source });
                    }
                };

                // Primary buttons (highest priority for brand color)
                const buttonSelectors = [
                    'button[type="submit"]',
                    '.btn-primary',
                    '[class*="primary-btn"]',
                    '[class*="btn-primary"]',
                    '[class*="button-primary"]',
                    'button.primary',
                    '.cta-button',
                    '[class*="cta"]',
                ];

                for (const selector of buttonSelectors) {
                    const buttons = document.querySelectorAll(selector);
                    for (const btn of buttons) {
                        const style = getComputedStyle(btn);
                        addColor(style.backgroundColor, 'computed_button');
                        // Only take first few to avoid noise
                        if (colors.length >= 3) break;
                    }
                    if (colors.length >= 3) break;
                }

                // Links (often use brand color)
                const links = document.querySelectorAll('a:not([class*="nav"]):not([class*="menu"])');
                if (links.length > 0) {
                    // Sample a few links
                    const sampleLinks = Array.from(links).slice(0, 5);
                    for (const link of sampleLinks) {
                        const style = getComputedStyle(link);
                        if (style.color && style.color !== 'rgb(0, 0, 238)') { // Skip default blue
                            addColor(style.color, 'computed_link');
                        }
                    }
                }

                // Header/nav background
                const headerSelectors = [
                    'header',
                    'nav',
                    '[class*="header"]',
                    '[class*="navbar"]',
                    '[class*="nav-bar"]',
                ];

                for (const selector of headerSelectors) {
                    const el = document.querySelector(selector);
                    if (el) {
                        const style = getComputedStyle(el);
                        addColor(style.backgroundColor, 'computed_header');
                        break;
                    }
                }

                // Logo/brand area
                const logoSelectors = [
                    '[class*="logo"]',
                    '[class*="brand"]',
                    'header img',
                ];

                for (const selector of logoSelectors) {
                    const el = document.querySelector(selector);
                    if (el) {
                        const style = getComputedStyle(el);
                        addColor(style.color, 'computed_logo');
                        addColor(style.backgroundColor, 'computed_logo');
                        break;
                    }
                }

                return colors;
            }
        """)

        colors = []
        for item in result:
            color_str = item.get("color", "")
            source = item.get("source", "computed")

            # Parse rgb/rgba strings
            rgb = parse_rgb_string(color_str)
            if rgb and is_interesting_color(rgb):
                colors.append(
                    ExtractedColor(
                        hex=rgb_to_hex(rgb).upper(),
                        rgb=rgb,
                        source=source,
                        confidence=0.8,
                    )
                )

        return colors

    def _extract_from_image(self, screenshot: bytes) -> list[ExtractedColor]:
        """Extract dominant colors from screenshot using image analysis.

        This is a fallback for sites without meta tags or CSS variables.
        Uses simpler color quantization instead of external libraries.
        """
        try:
            # Try to use colorthief if available
            try:
                from colorthief import ColorThief

                # Save to temp file for ColorThief
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
                    f.write(screenshot)
                    temp_path = f.name

                try:
                    color_thief = ColorThief(temp_path)
                    palette = color_thief.get_palette(color_count=6, quality=10)

                    colors = []
                    for rgb in palette:
                        if is_interesting_color(rgb):
                            colors.append(
                                ExtractedColor(
                                    hex=rgb_to_hex(rgb).upper(),
                                    rgb=rgb,
                                    source="image_dominant",
                                    confidence=0.5,
                                )
                            )

                    return colors[:3]  # Top 3 interesting colors
                finally:
                    Path(temp_path).unlink(missing_ok=True)

            except ImportError:
                # Fallback: Simple color sampling with PIL
                logger.debug("colorthief not available, using simple color sampling")
                return self._extract_from_image_simple(screenshot)

        except Exception as e:
            logger.warning(f"Image color extraction failed: {e}")
            return []

    def _extract_from_image_simple(self, screenshot: bytes) -> list[ExtractedColor]:
        """Simple color extraction using PIL (fallback when colorthief not available)."""
        try:
            image = Image.open(io.BytesIO(screenshot))

            # Resize for faster processing
            image = image.resize((100, 100), Image.Resampling.LANCZOS)

            # Convert to RGB if needed
            if image.mode != "RGB":
                image = image.convert("RGB")

            # Get color histogram
            colors = image.getcolors(maxcolors=10000)
            if not colors:
                return []

            # Sort by frequency
            colors.sort(key=lambda x: x[0], reverse=True)

            # Extract interesting colors
            extracted = []
            for count, rgb in colors[:20]:  # Check top 20
                if is_interesting_color(rgb):
                    # Check if too similar to already extracted
                    is_unique = True
                    for existing in extracted:
                        if color_distance(rgb, existing.rgb) < self.COLOR_DISTANCE_THRESHOLD:
                            is_unique = False
                            break

                    if is_unique:
                        extracted.append(
                            ExtractedColor(
                                hex=rgb_to_hex(rgb).upper(),
                                rgb=rgb,
                                source="image_simple",
                                confidence=0.4,
                            )
                        )

                    if len(extracted) >= 3:
                        break

            return extracted

        except Exception as e:
            logger.warning(f"Simple image extraction failed: {e}")
            return []

    def _select_best_colors(self, extracted: list[ExtractedColor]) -> BrandColors:
        """Select primary and secondary colors from extracted list."""
        if not extracted:
            return BrandColors(extraction_method="none", extraction_confidence=0.0)

        # Sort by confidence (highest first)
        sorted_colors = sorted(extracted, key=lambda c: c.confidence, reverse=True)

        # Deduplicate similar colors
        unique_colors = self._dedupe_similar_colors(sorted_colors)

        # Build result
        brand = BrandColors(
            all_extracted=extracted,
            extraction_method=unique_colors[0].source if unique_colors else "none",
            extraction_confidence=unique_colors[0].confidence if unique_colors else 0.0,
        )

        if len(unique_colors) >= 1:
            brand.primary = unique_colors[0]
        if len(unique_colors) >= 2:
            brand.secondary = unique_colors[1]

        return brand

    def _dedupe_similar_colors(
        self,
        colors: list[ExtractedColor],
    ) -> list[ExtractedColor]:
        """Remove colors that are too similar to each other."""
        unique = []
        for color in colors:
            is_unique = True
            for existing in unique:
                if color_distance(color.rgb, existing.rgb) < self.COLOR_DISTANCE_THRESHOLD:
                    is_unique = False
                    break
            if is_unique:
                unique.append(color)
        return unique
