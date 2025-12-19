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
    ExtractedLogo,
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

        # Extract logo
        try:
            logo = await self._extract_logo(page)
            if logo:
                brand_colors.logo = logo
                logger.info(f"Logo extracted: {logo.source} ({logo.url[:50]}...)")
        except Exception as e:
            logger.warning(f"Logo extraction failed: {e}")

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

    # =========================================================================
    # Logo Extraction
    # =========================================================================

    async def _extract_logo(self, page: Page) -> ExtractedLogo | None:
        """Extract logo from a Playwright page.

        Tries multiple sources in order of preference:
        1. apple-touch-icon (highest quality, designed for hi-res displays)
        2. og:image (social sharing, often includes logo)
        3. favicon (fallback, usually small)
        4. DOM elements (img with logo/brand class)

        Args:
            page: Playwright page object.

        Returns:
            ExtractedLogo or None if not found.
        """
        base_url = page.url

        # Try each source in order of priority
        logo = await self._extract_apple_touch_icon(page, base_url)
        if logo:
            return logo

        logo = await self._extract_og_image(page, base_url)
        if logo:
            return logo

        logo = await self._extract_favicon(page, base_url)
        if logo:
            return logo

        logo = await self._extract_dom_logo(page, base_url)
        if logo:
            return logo

        return None

    async def _extract_apple_touch_icon(
        self, page: Page, base_url: str
    ) -> ExtractedLogo | None:
        """Extract apple-touch-icon.

        This is the highest quality source - specifically designed for
        high-resolution displays (180x180 or larger).
        """
        result = await page.evaluate("""
            () => {
                // Try apple-touch-icon (highest quality)
                const icons = [
                    document.querySelector('link[rel="apple-touch-icon"][sizes="180x180"]'),
                    document.querySelector('link[rel="apple-touch-icon"][sizes="152x152"]'),
                    document.querySelector('link[rel="apple-touch-icon"]'),
                    document.querySelector('link[rel="apple-touch-icon-precomposed"]'),
                ];

                for (const icon of icons) {
                    if (icon && icon.href) {
                        const sizes = icon.getAttribute('sizes');
                        let width = null, height = null;
                        if (sizes) {
                            const parts = sizes.split('x');
                            if (parts.length === 2) {
                                width = parseInt(parts[0]);
                                height = parseInt(parts[1]);
                            }
                        }
                        return {
                            url: icon.href,
                            width: width,
                            height: height,
                        };
                    }
                }
                return null;
            }
        """)

        if result and result.get("url"):
            url = self._resolve_url(result["url"], base_url)
            return ExtractedLogo(
                url=url,
                source="apple_touch_icon",
                width=result.get("width"),
                height=result.get("height"),
                is_svg=url.endswith(".svg"),
                confidence=1.0,  # Highest confidence - purpose-made for icons
            )

        return None

    async def _extract_og_image(self, page: Page, base_url: str) -> ExtractedLogo | None:
        """Extract og:image for social sharing.

        Note: og:image often contains more than just a logo (full banners),
        so confidence is lower.
        """
        result = await page.evaluate("""
            () => {
                const ogImage = document.querySelector('meta[property="og:image"]');
                if (ogImage && ogImage.content) {
                    return { url: ogImage.content };
                }

                // Try Twitter image as fallback
                const twitterImage = document.querySelector('meta[name="twitter:image"]');
                if (twitterImage && twitterImage.content) {
                    return { url: twitterImage.content };
                }

                return null;
            }
        """)

        if result and result.get("url"):
            url = self._resolve_url(result["url"], base_url)
            # Lower confidence because og:image is often a full banner, not just logo
            return ExtractedLogo(
                url=url,
                source="og_image",
                is_svg=url.endswith(".svg"),
                confidence=0.6,
            )

        return None

    async def _extract_favicon(self, page: Page, base_url: str) -> ExtractedLogo | None:
        """Extract favicon as last resort.

        Favicons are typically small (16x16, 32x32), so confidence is lower.
        We prefer SVG favicons when available.
        """
        result = await page.evaluate("""
            () => {
                // Prefer SVG favicon (scalable)
                const svgIcon = document.querySelector('link[rel="icon"][type="image/svg+xml"]');
                if (svgIcon && svgIcon.href) {
                    return { url: svgIcon.href, is_svg: true };
                }

                // Try larger favicons
                const icons = [
                    document.querySelector('link[rel="icon"][sizes="192x192"]'),
                    document.querySelector('link[rel="icon"][sizes="128x128"]'),
                    document.querySelector('link[rel="icon"][sizes="96x96"]'),
                    document.querySelector('link[rel="icon"][sizes="64x64"]'),
                    document.querySelector('link[rel="icon"][sizes="32x32"]'),
                    document.querySelector('link[rel="shortcut icon"]'),
                    document.querySelector('link[rel="icon"]'),
                ];

                for (const icon of icons) {
                    if (icon && icon.href) {
                        const sizes = icon.getAttribute('sizes');
                        let width = null, height = null;
                        if (sizes) {
                            const parts = sizes.split('x');
                            if (parts.length === 2) {
                                width = parseInt(parts[0]);
                                height = parseInt(parts[1]);
                            }
                        }
                        return {
                            url: icon.href,
                            width: width,
                            height: height,
                            is_svg: icon.href.endsWith('.svg'),
                        };
                    }
                }

                return null;
            }
        """)

        if result and result.get("url"):
            url = self._resolve_url(result["url"], base_url)
            is_svg = result.get("is_svg", False) or url.endswith(".svg")
            width = result.get("width")

            # Calculate confidence based on size and format
            confidence = 0.5  # Base confidence for favicon
            if is_svg:
                confidence = 0.85  # SVG scales perfectly
            elif width and width >= 128:
                confidence = 0.7  # Large favicon
            elif width and width >= 64:
                confidence = 0.6

            return ExtractedLogo(
                url=url,
                source="favicon",
                width=width,
                height=result.get("height"),
                is_svg=is_svg,
                confidence=confidence,
            )

        return None

    async def _extract_dom_logo(self, page: Page, base_url: str) -> ExtractedLogo | None:
        """Extract logo from DOM elements.

        Looks for img elements with logo/brand-related classes or in header.
        """
        result = await page.evaluate("""
            () => {
                // Selectors for logo elements (in order of priority)
                const selectors = [
                    'header img[class*="logo"]',
                    'nav img[class*="logo"]',
                    '[class*="logo"] img',
                    '[class*="brand"] img',
                    'header a img',
                    '.navbar img',
                    '[id*="logo"] img',
                    'img[alt*="logo" i]',
                    'img[class*="logo" i]',
                ];

                for (const selector of selectors) {
                    try {
                        const img = document.querySelector(selector);
                        if (img && img.src) {
                            // Skip tiny images or data URIs
                            if (img.src.startsWith('data:')) continue;

                            const rect = img.getBoundingClientRect();
                            // Skip if not visible or too small
                            if (rect.width < 20 || rect.height < 20) continue;

                            return {
                                url: img.src,
                                width: Math.round(rect.width),
                                height: Math.round(rect.height),
                                is_svg: img.src.endsWith('.svg'),
                            };
                        }
                    } catch (e) {
                        // Selector might be invalid
                    }
                }

                // Try SVG elements with logo class
                const svgSelectors = [
                    'header svg[class*="logo"]',
                    '[class*="logo"] svg',
                    'header a svg',
                ];

                for (const selector of svgSelectors) {
                    try {
                        const svg = document.querySelector(selector);
                        if (svg) {
                            // Serialize SVG to data URL
                            const serializer = new XMLSerializer();
                            const svgString = serializer.serializeToString(svg);
                            const encoded = encodeURIComponent(svgString);
                            const dataUrl = 'data:image/svg+xml,' + encoded;

                            const rect = svg.getBoundingClientRect();
                            return {
                                url: dataUrl,
                                width: Math.round(rect.width),
                                height: Math.round(rect.height),
                                is_svg: true,
                            };
                        }
                    } catch (e) {
                        // Serialization might fail
                    }
                }

                return null;
            }
        """)

        if result and result.get("url"):
            url = result["url"]
            # Don't resolve data URLs
            if not url.startswith("data:"):
                url = self._resolve_url(url, base_url)

            return ExtractedLogo(
                url=url,
                source="dom_logo",
                width=result.get("width"),
                height=result.get("height"),
                is_svg=result.get("is_svg", False),
                confidence=0.75,  # Good confidence - found in actual DOM
            )

        return None

    def _resolve_url(self, url: str, base_url: str) -> str:
        """Resolve a potentially relative URL against the base URL.

        Args:
            url: URL to resolve (might be relative).
            base_url: Base URL of the page.

        Returns:
            Absolute URL.
        """
        if url.startswith("http://") or url.startswith("https://"):
            return url
        if url.startswith("//"):
            # Protocol-relative URL
            return "https:" + url
        if url.startswith("/"):
            # Absolute path
            from urllib.parse import urlparse

            parsed = urlparse(base_url)
            return f"{parsed.scheme}://{parsed.netloc}{url}"

        # Relative path
        from urllib.parse import urljoin

        return urljoin(base_url, url)
