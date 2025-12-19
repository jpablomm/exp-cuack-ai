# Brand Color Extraction Implementation Plan

## Overview

Automatically extract brand colors from websites during video generation and apply them to overlays, creating cohesive, branded demo videos without manual configuration.

## Goals

1. Extract brand colors automatically during site analysis
2. Apply colors to all overlay templates (title cards, step labels, etc.)
3. Provide manual override option via API
4. Fall back gracefully when extraction fails

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Video Generation Workflow                    │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      analyze_site node                           │
│  ┌────────────────────────────────────────────────────────────┐ │
│  │              BrandColorExtractor (NEW)                      │ │
│  │                                                             │ │
│  │  1. Meta tags      → <meta name="theme-color">              │ │
│  │  2. CSS variables  → --primary, --accent, --brand-*         │ │
│  │  3. Computed styles→ buttons, links, headers                │ │
│  │  4. Image analysis → dominant colors from screenshot        │ │
│  │                                                             │ │
│  │  Output: BrandColors model                                  │ │
│  └────────────────────────────────────────────────────────────┘ │
│                              │                                   │
│                              ▼                                   │
│                    SiteModel.brand_colors                        │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      apply_overlays node                         │
│                                                                  │
│  if job.config.overlays.use_site_colors:                        │
│      style = build_style_from_brand_colors(site_model)          │
│  else:                                                          │
│      style = default_style (or user override)                   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Models

### BrandColors (New Model)

```python
# models/brand_colors.py

from pydantic import BaseModel, Field

class ExtractedColor(BaseModel):
    """A single extracted color with metadata."""
    hex: str                          # "#3B82F6"
    rgb: tuple[int, int, int]         # (59, 130, 246)
    source: str                       # "meta_theme", "css_variable", "button", "image"
    confidence: float = 1.0           # 0.0-1.0, lower for image extraction
    css_variable: str | None = None   # "--primary-color" if from CSS

class BrandColors(BaseModel):
    """Brand color palette extracted from a website."""

    # Primary colors (high confidence)
    primary: ExtractedColor | None = None       # Main brand color
    secondary: ExtractedColor | None = None     # Secondary accent

    # Semantic colors
    background: ExtractedColor | None = None    # Page background
    text: ExtractedColor | None = None          # Primary text color

    # Raw extraction results
    all_extracted: list[ExtractedColor] = Field(default_factory=list)

    # Metadata
    extraction_method: str = "none"             # "meta", "css", "computed", "image", "hybrid"
    extraction_confidence: float = 0.0          # Overall confidence score

    def get_accent_color(self) -> str:
        """Get best accent color for overlays."""
        if self.primary:
            return self.primary.hex
        if self.secondary:
            return self.secondary.hex
        return "#3B82F6"  # Default blue

    def get_text_color(self) -> str:
        """Get text color (defaults to white for dark overlays)."""
        return "#FFFFFF"

    def get_background_color(self, opacity: float = 0.85) -> str:
        """Get overlay background color."""
        if self.background:
            r, g, b = self.background.rgb
            # Darken for overlay use
            return f"rgba({r//3}, {g//3}, {b//3}, {opacity})"
        return f"rgba(0, 0, 0, {opacity})"
```

### SiteModel Extension

```python
# models/site_model.py (add to existing)

class SiteModel(BaseModel):
    # ... existing fields ...

    # NEW: Brand colors extracted from site
    brand_colors: BrandColors | None = None
```

### API Extension

```python
# api/server.py - OverlayOptions extension

class OverlayOptions(BaseModel):
    # ... existing fields ...

    # NEW: Color extraction options
    use_site_colors: bool = Field(
        default=True,
        description="Auto-extract brand colors from website"
    )
    accent_color: str | None = Field(
        default=None,
        description="Override accent color (e.g., #3B82F6)"
    )
```

---

## Implementation Phases

### Phase 1: Color Extractor Service (Core)

**File:** `services/brand_color_extractor.py`

**Extraction priority (highest to lowest confidence):**

1. **Meta theme color** (confidence: 1.0)
   ```html
   <meta name="theme-color" content="#3B82F6">
   <meta name="msapplication-TileColor" content="#3B82F6">
   ```

2. **CSS custom properties** (confidence: 0.95)
   ```css
   :root {
     --primary: #3B82F6;
     --primary-color: #3B82F6;
     --brand-color: #3B82F6;
     --accent: #10B981;
     --color-primary: #3B82F6;
   }
   ```

3. **Computed styles from key elements** (confidence: 0.8)
   - Primary buttons: `.btn-primary`, `button[type="submit"]`, `[class*="primary"]`
   - Links: `a` color
   - Headers: `h1`, `h2` color
   - Navigation: `nav`, `header` background

4. **Image analysis fallback** (confidence: 0.5)
   - Extract dominant colors from page screenshot
   - Filter out grayscale and near-white/black
   - Use for accent if no other source found

**Service skeleton:**

```python
# services/brand_color_extractor.py

from playwright.async_api import Page
from PIL import Image
from colorthief import ColorThief
import io

class BrandColorExtractor:
    """Extracts brand colors from websites using multiple strategies."""

    async def extract(self, page: Page, screenshot: bytes | None = None) -> BrandColors:
        """Extract brand colors from a Playwright page.

        Args:
            page: Playwright page object (already navigated)
            screenshot: Optional screenshot bytes for image analysis

        Returns:
            BrandColors with extracted palette
        """
        colors = BrandColors()
        extracted = []

        # Strategy 1: Meta tags
        meta_colors = await self._extract_from_meta(page)
        extracted.extend(meta_colors)

        # Strategy 2: CSS variables
        css_colors = await self._extract_from_css_variables(page)
        extracted.extend(css_colors)

        # Strategy 3: Computed styles
        computed_colors = await self._extract_from_computed_styles(page)
        extracted.extend(computed_colors)

        # Strategy 4: Image analysis (fallback)
        if screenshot and len(extracted) < 2:
            image_colors = self._extract_from_image(screenshot)
            extracted.extend(image_colors)

        # Select best colors
        colors = self._select_best_colors(extracted)

        return colors

    async def _extract_from_meta(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from meta tags."""
        colors = []

        # theme-color
        theme_color = await page.evaluate('''
            () => {
                const meta = document.querySelector('meta[name="theme-color"]');
                return meta ? meta.content : null;
            }
        ''')
        if theme_color:
            colors.append(ExtractedColor(
                hex=theme_color,
                rgb=self._hex_to_rgb(theme_color),
                source="meta_theme",
                confidence=1.0
            ))

        # msapplication-TileColor
        tile_color = await page.evaluate('''
            () => {
                const meta = document.querySelector('meta[name="msapplication-TileColor"]');
                return meta ? meta.content : null;
            }
        ''')
        if tile_color:
            colors.append(ExtractedColor(
                hex=tile_color,
                rgb=self._hex_to_rgb(tile_color),
                source="meta_tile",
                confidence=0.95
            ))

        return colors

    async def _extract_from_css_variables(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from CSS custom properties."""
        variable_patterns = [
            '--primary',
            '--primary-color',
            '--brand-color',
            '--accent',
            '--accent-color',
            '--color-primary',
            '--main-color',
            '--theme-color',
        ]

        colors = []

        for var_name in variable_patterns:
            value = await page.evaluate(f'''
                () => {{
                    const style = getComputedStyle(document.documentElement);
                    return style.getPropertyValue('{var_name}').trim();
                }}
            ''')
            if value and value.startswith('#'):
                colors.append(ExtractedColor(
                    hex=value,
                    rgb=self._hex_to_rgb(value),
                    source="css_variable",
                    confidence=0.95,
                    css_variable=var_name
                ))

        return colors

    async def _extract_from_computed_styles(self, page: Page) -> list[ExtractedColor]:
        """Extract colors from computed styles of key elements."""
        # JavaScript to extract colors from buttons, links, etc.
        result = await page.evaluate('''
            () => {
                const colors = [];

                // Primary buttons
                const buttons = document.querySelectorAll(
                    'button[type="submit"], .btn-primary, [class*="primary-btn"], [class*="btn-primary"]'
                );
                buttons.forEach(btn => {
                    const style = getComputedStyle(btn);
                    const bg = style.backgroundColor;
                    if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') {
                        colors.push({ color: bg, source: 'button' });
                    }
                });

                // Links
                const links = document.querySelectorAll('a');
                if (links.length > 0) {
                    const style = getComputedStyle(links[0]);
                    const color = style.color;
                    if (color) {
                        colors.push({ color: color, source: 'link' });
                    }
                }

                // Header/nav background
                const header = document.querySelector('header, nav, [class*="header"], [class*="navbar"]');
                if (header) {
                    const style = getComputedStyle(header);
                    const bg = style.backgroundColor;
                    if (bg && bg !== 'rgba(0, 0, 0, 0)' && bg !== 'transparent') {
                        colors.push({ color: bg, source: 'header' });
                    }
                }

                return colors;
            }
        ''')

        colors = []
        for item in result:
            rgb = self._parse_rgb_string(item['color'])
            if rgb:
                hex_color = self._rgb_to_hex(rgb)
                colors.append(ExtractedColor(
                    hex=hex_color,
                    rgb=rgb,
                    source=f"computed_{item['source']}",
                    confidence=0.8
                ))

        return colors

    def _extract_from_image(self, screenshot: bytes) -> list[ExtractedColor]:
        """Extract dominant colors from screenshot."""
        try:
            image = Image.open(io.BytesIO(screenshot))

            # Save to temp file for ColorThief
            temp_path = "/tmp/color_extract.png"
            image.save(temp_path)

            color_thief = ColorThief(temp_path)
            palette = color_thief.get_palette(color_count=5, quality=10)

            colors = []
            for rgb in palette:
                # Filter out near-white, near-black, and grayscale
                if self._is_interesting_color(rgb):
                    colors.append(ExtractedColor(
                        hex=self._rgb_to_hex(rgb),
                        rgb=rgb,
                        source="image_dominant",
                        confidence=0.5
                    ))

            return colors[:3]  # Top 3 interesting colors

        except Exception as e:
            logger.warning(f"Image color extraction failed: {e}")
            return []

    def _select_best_colors(self, extracted: list[ExtractedColor]) -> BrandColors:
        """Select primary and secondary colors from extracted list."""
        if not extracted:
            return BrandColors(extraction_method="none", extraction_confidence=0.0)

        # Sort by confidence
        sorted_colors = sorted(extracted, key=lambda c: c.confidence, reverse=True)

        # Remove duplicates (similar colors)
        unique_colors = self._dedupe_similar_colors(sorted_colors)

        brand = BrandColors(
            all_extracted=extracted,
            extraction_method=unique_colors[0].source if unique_colors else "none",
            extraction_confidence=unique_colors[0].confidence if unique_colors else 0.0
        )

        if len(unique_colors) >= 1:
            brand.primary = unique_colors[0]
        if len(unique_colors) >= 2:
            brand.secondary = unique_colors[1]

        return brand

    def _is_interesting_color(self, rgb: tuple[int, int, int]) -> bool:
        """Check if color is not grayscale or too close to white/black."""
        r, g, b = rgb

        # Too dark or too light
        brightness = (r + g + b) / 3
        if brightness < 30 or brightness > 240:
            return False

        # Grayscale (R ≈ G ≈ B)
        max_diff = max(abs(r - g), abs(g - b), abs(r - b))
        if max_diff < 20:
            return False

        return True

    def _dedupe_similar_colors(
        self,
        colors: list[ExtractedColor],
        threshold: int = 40
    ) -> list[ExtractedColor]:
        """Remove colors that are too similar."""
        unique = []
        for color in colors:
            is_unique = True
            for existing in unique:
                if self._color_distance(color.rgb, existing.rgb) < threshold:
                    is_unique = False
                    break
            if is_unique:
                unique.append(color)
        return unique

    @staticmethod
    def _color_distance(rgb1: tuple, rgb2: tuple) -> float:
        """Calculate Euclidean distance between two RGB colors."""
        return sum((a - b) ** 2 for a, b in zip(rgb1, rgb2)) ** 0.5

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
        """Convert hex color to RGB tuple."""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))

    @staticmethod
    def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
        """Convert RGB tuple to hex color."""
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

    @staticmethod
    def _parse_rgb_string(rgb_string: str) -> tuple[int, int, int] | None:
        """Parse 'rgb(r, g, b)' or 'rgba(r, g, b, a)' string."""
        import re
        match = re.match(r'rgba?\((\d+),\s*(\d+),\s*(\d+)', rgb_string)
        if match:
            return (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return None
```

### Phase 2: Workflow Integration

**File:** `workflows/video_generation.py`

Update `analyze_site` node to extract brand colors:

```python
async def _analyze_site(self, state: GraphState) -> GraphState:
    job = state["job"]

    # ... existing site analysis code ...

    # NEW: Extract brand colors
    if job.config.overlays.use_site_colors:
        from video_generator.services.brand_color_extractor import BrandColorExtractor

        extractor = BrandColorExtractor()
        screenshot = await page.screenshot()  # Get screenshot for fallback
        brand_colors = await extractor.extract(page, screenshot)

        site_model.brand_colors = brand_colors

        logger.info(
            f"Extracted brand colors: primary={brand_colors.primary.hex if brand_colors.primary else 'none'}, "
            f"method={brand_colors.extraction_method}, confidence={brand_colors.extraction_confidence:.2f}"
        )

    state["site_model"] = site_model
    return state
```

### Phase 3: Overlay Service Integration

**File:** `services/overlay_service.py`

Update to use brand colors:

```python
class OverlayService:

    def build_style_from_brand_colors(
        self,
        brand_colors: BrandColors | None,
        user_overrides: OverlayConfig | None = None
    ) -> OverlayStyle:
        """Build overlay style from extracted brand colors."""

        style = OverlayStyle()  # Start with defaults

        # Apply brand colors if available
        if brand_colors and brand_colors.extraction_confidence > 0.3:
            style.accent_color = brand_colors.get_accent_color()
            # Optionally tint background
            # style.background_color = brand_colors.get_background_color()

        # Apply user overrides (take precedence)
        if user_overrides:
            if user_overrides.accent_color:
                style.accent_color = user_overrides.accent_color
            if user_overrides.background_color:
                style.background_color = user_overrides.background_color
            if user_overrides.text_color:
                style.text_color = user_overrides.text_color

        return style

    async def apply_overlays(
        self,
        video_overlays: VideoOverlays,
        frames: list[CapturedFrame],
        brand_colors: BrandColors | None = None,
    ) -> list[CapturedFrame]:
        """Apply overlays to frames using brand colors."""

        # Build style with brand colors
        style = self.build_style_from_brand_colors(
            brand_colors,
            video_overlays.config_overrides
        )

        # Update default style
        video_overlays.default_style = style

        # ... rest of overlay application ...
```

### Phase 4: Template Updates

Update all HTML templates to use CSS variables for easy color injection:

```html
<!-- templates/step_label.html -->
<style>
  :root {
    --accent: {{ style.accent_color }};
    --bg: {{ style.background_color }};
    --text: {{ style.text_color }};
  }

  .step-badge {
    background: var(--accent);
    color: var(--text);
    box-shadow: 0 4px 16px rgba(0,0,0,0.3);
  }

  .step-container {
    background: var(--bg);
  }
</style>
```

---

## Dependencies

Add to `pyproject.toml`:

```toml
[project]
dependencies = [
    # ... existing ...
    "colorthief>=0.2.1",  # NEW: Image color extraction
]
```

---

## API Changes

### Request

```json
POST /api/videos/generate
{
  "url": "https://stripe.com",
  "goal": "Show how to create a payment link",
  "overlays": {
    "use_site_colors": true,
    "accent_color": null
  }
}
```

### Response (extended job details)

```json
GET /api/videos/{job_id}/details
{
  "job": { ... },
  "site_model": {
    "brand_colors": {
      "primary": {
        "hex": "#635BFF",
        "source": "css_variable",
        "confidence": 0.95,
        "css_variable": "--accent-color"
      },
      "secondary": {
        "hex": "#0A2540",
        "source": "computed_header",
        "confidence": 0.8
      },
      "extraction_method": "css_variable",
      "extraction_confidence": 0.95
    }
  }
}
```

---

## File Changes Summary

| File | Change |
|------|--------|
| `models/brand_colors.py` | NEW - BrandColors, ExtractedColor models |
| `models/site_model.py` | ADD brand_colors field |
| `models/__init__.py` | Export new models |
| `services/brand_color_extractor.py` | NEW - Color extraction service |
| `services/__init__.py` | Export new service |
| `workflows/video_generation.py` | Call extractor in analyze_site |
| `services/overlay_service.py` | Use brand colors for styling |
| `templates/*.html` | Use CSS variables |
| `api/server.py` | Add use_site_colors option |
| `pyproject.toml` | Add colorthief dependency |

---

## Testing Plan

### Unit Tests

```python
# tests/unit/test_brand_color_extractor.py

def test_hex_to_rgb():
    assert BrandColorExtractor._hex_to_rgb("#3B82F6") == (59, 130, 246)

def test_rgb_to_hex():
    assert BrandColorExtractor._rgb_to_hex((59, 130, 246)) == "#3b82f6"

def test_is_interesting_color_filters_grayscale():
    assert not BrandColorExtractor()._is_interesting_color((128, 128, 128))
    assert BrandColorExtractor()._is_interesting_color((59, 130, 246))

def test_is_interesting_color_filters_near_white():
    assert not BrandColorExtractor()._is_interesting_color((250, 250, 250))

def test_dedupe_similar_colors():
    extractor = BrandColorExtractor()
    colors = [
        ExtractedColor(hex="#3B82F6", rgb=(59, 130, 246), source="meta"),
        ExtractedColor(hex="#3A81F5", rgb=(58, 129, 245), source="css"),  # Very similar
        ExtractedColor(hex="#10B981", rgb=(16, 185, 129), source="button"),  # Different
    ]
    unique = extractor._dedupe_similar_colors(colors)
    assert len(unique) == 2
```

### Integration Tests

```python
# tests/integration/test_color_extraction.py

async def test_extract_from_stripe():
    """Test extraction from a real site with known brand colors."""
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        await page.goto("https://stripe.com")

        extractor = BrandColorExtractor()
        colors = await extractor.extract(page)

        # Stripe's purple is #635BFF
        assert colors.primary is not None
        assert colors.extraction_confidence > 0.5

        await browser.close()
```

---

## Rollout Plan

1. **Phase 1** (Day 1): Core extractor service + models
2. **Phase 2** (Day 1): Workflow integration
3. **Phase 3** (Day 2): Overlay service integration
4. **Phase 4** (Day 2): Template CSS variable updates
5. **Testing** (Day 2): Unit + integration tests
6. **Documentation** (Day 2): Update CLAUDE.md

---

## Fallback Behavior

| Scenario | Behavior |
|----------|----------|
| No colors extracted | Use default blue (#3B82F6) |
| Low confidence (<0.3) | Use default, log warning |
| User provides override | Override takes precedence |
| `use_site_colors: false` | Skip extraction entirely |

---

## Future Enhancements

1. **Color harmony** - Generate complementary colors from primary
2. **Dark/light mode detection** - Adjust overlay style accordingly
3. **Logo extraction** - Add site logo to intro/outro cards
4. **Font detection** - Match site typography (complex, low priority)
