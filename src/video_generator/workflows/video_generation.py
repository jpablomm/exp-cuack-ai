"""LangGraph workflow for video generation."""

import asyncio
import logging
from datetime import datetime
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

from video_generator.config import get_settings
from video_generator.models.video_job import VideoJob, VideoJobStatus, VideoJobConfig
from video_generator.models.shot import Shot, ShotAction, ShotActionType, CinematographyEffect
from video_generator.models.narration import NarrationScript, NarrationSegment
from video_generator.models.overlay import (
    VideoOverlays,
    VideoOverlayConfig,
    Overlay,
    OverlayType,
    OverlayPosition,
    OverlayStyle,
)
from video_generator.models.agent_results import (
    ShotPlanResult,
    PlannedShot,
    NarrationScriptResult,
    ActionParsed,
)
from video_generator.utils.pydantic_agent import create_agent, run_with_retry
from video_generator.utils.logfire_config import instrument_workflow

logger = logging.getLogger(__name__)
settings = get_settings()


# ==================== Workflow State ====================


class VideoGenerationState(TypedDict):
    """State for video generation workflow."""

    job: VideoJob
    page_content: dict[str, Any] | None
    page_semantics: dict[str, Any] | None  # A11y-based page analysis
    shot_plan: ShotPlanResult | None
    shots: list[Shot]
    element_positions: dict[str, dict[str, int]]  # Selector -> {x, y, width, height}
    cursor_positions: list[tuple[int, int]]  # Cursor positions for animation
    video_overlays: VideoOverlays | None  # Overlay configuration and state
    narration_script: NarrationScript | None
    audio_path: str | None
    video_path: str | None
    video_url: str | None
    error: str | None
    next: str


# ==================== System Prompts ====================


SHOT_PLANNER_PROMPT = """You are a professional video producer creating engaging product demo videos.

Given a URL, goal, and semantic page analysis, plan a sequence of INTERACTIVE shots that demonstrate the product.

**CRITICAL: Make videos visually engaging with REAL interactions:**
- SCROLL to reveal content below the fold
- HOVER over menus and interactive elements
- CLICK buttons, links, and form elements
- TYPE in form fields with example content
- ZOOM into important UI elements (specify focus_element)
- HIGHLIGHT key areas (specify highlight_elements)

**Semantic Page Data:**
You'll receive accessibility tree data with:
- Page type (product, dashboard, form, etc.)
- Buttons with their accessible names
- Links, inputs, and other interactive elements

**Shot Structure:**
Each shot MUST have 1-3 actions. Never have a shot with 0 actions.

Good shot examples:
1. "Overview the page" -> [scroll down 300px, pause]
2. "Focus on navigation" -> [hover menu, click Settings link]
3. "Fill the form" -> [click textbox, type 'demo@example.com']
4. "Submit the form" -> [click Submit button, wait for response]

Bad shot (avoid):
- "Look at the page" with no actions (boring, static)

**Element References:**
Use accessible names from the analysis:
- "click on the button 'Create Project'" -> get_by_role('button', name='Create Project')
- "type in the textbox 'Email'" -> get_by_role('textbox', name='Email')
- "hover over the link 'Settings'" -> get_by_role('link', name='Settings')

**Video Flow:**
1. OVERVIEW: Scroll/pan to show the full page
2. INTERACTION: Demonstrate the main feature with clicks/typing
3. RESULT: Show what happens after the action
4. CONCLUSION: Final state or next steps

**Cinematography:**
- Use focus_element for zoom effects on important UI
- Use highlight_elements to draw attention to key areas
- Keep shot durations 2-5 seconds (longer for typing)
"""

NARRATION_GENERATOR_PROMPT = """You are a professional voiceover scriptwriter for product demo videos.

Given a shot plan, write natural, engaging narration for each shot.

Guidelines:
- Keep each segment concise (15-30 words per shot)
- Use active voice and present tense
- Sound natural, not robotic
- Match timing to shot duration
- Explain what's happening and why it matters
- Avoid jargon unless necessary
- Be helpful and friendly

The narration should guide the viewer through the demo smoothly.
"""

ACTION_PARSER_PROMPT = """You are a technical assistant that converts natural language actions into structured Playwright commands.

Given an action description, extract:
- action_type: click, type, scroll, hover, wait, navigate
- selector: Playwright selector - prefer get_by_role() for accessible names
- value: for type actions, the text to enter; for scroll, the pixel amount
- duration_ms: how long the action should take (500ms default, longer for typing)

Selector patterns (in order of preference):
1. get_by_role('button', name='Submit') - for buttons with accessible names
2. get_by_role('link', name='Settings') - for links
3. get_by_role('textbox', name='Email') - for input fields
4. get_by_label('Password') - for labeled inputs
5. button:has-text('Create') - fallback for text matching

Examples:
- "click on the button 'Create Project'" -> action_type: click, selector: get_by_role('button', name='Create Project')
- "click the link 'Settings'" -> action_type: click, selector: get_by_role('link', name='Settings')
- "type 'hello' in the textbox 'Search'" -> action_type: type, selector: get_by_role('textbox', name='Search'), value: hello
- "scroll down 500 pixels" -> action_type: scroll, value: 500
- "click the Submit button" -> action_type: click, selector: get_by_role('button', name='Submit')
"""


# ==================== Workflow Nodes ====================


class VideoGenerationWorkflow:
    """LangGraph workflow for generating demo videos."""

    def __init__(self):
        """Initialize the workflow."""
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(VideoGenerationState)

        # Add nodes
        workflow.add_node("plan_shots", self._plan_shots)
        workflow.add_node("capture_frames", self._capture_frames)
        workflow.add_node("apply_cinematography", self._apply_cinematography)
        workflow.add_node("apply_overlays", self._apply_overlays)
        workflow.add_node("generate_narration", self._generate_narration)
        workflow.add_node("synthesize_audio", self._synthesize_audio)
        workflow.add_node("render_video", self._render_video)
        workflow.add_node("upload_video", self._upload_video)
        workflow.add_node("handle_error", self._handle_error)

        # Set entry point
        workflow.set_entry_point("plan_shots")

        # Add edges
        workflow.add_conditional_edges(
            "plan_shots",
            self._route_after_planning,
            {
                "capture": "capture_frames",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "capture_frames",
            self._route_after_capture,
            {
                "cinematography": "apply_cinematography",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "apply_cinematography",
            self._route_after_cinematography,
            {
                "overlays": "apply_overlays",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "apply_overlays",
            self._route_after_overlays,
            {
                "narration": "generate_narration",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "generate_narration",
            self._route_after_narration,
            {
                "synthesize": "synthesize_audio",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "synthesize_audio",
            self._route_after_synthesis,
            {
                "render": "render_video",
                "error": "handle_error",
            },
        )

        workflow.add_conditional_edges(
            "render_video",
            self._route_after_render,
            {
                "upload": "upload_video",
                "error": "handle_error",
            },
        )

        workflow.add_edge("upload_video", END)
        workflow.add_edge("handle_error", END)

        return workflow.compile()

    # ==================== Routing Functions ====================

    def _route_after_planning(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "capture"

    def _route_after_capture(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "cinematography"

    def _route_after_cinematography(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "overlays"

    def _route_after_overlays(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "narration"

    def _route_after_narration(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "synthesize"

    def _route_after_synthesis(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "render"

    def _route_after_render(self, state: VideoGenerationState) -> str:
        return "error" if state.get("error") else "upload"

    # ==================== Workflow Nodes ====================

    @instrument_workflow("plan_shots")
    async def _plan_shots(self, state: VideoGenerationState) -> VideoGenerationState:
        """Plan the video shots using AI with semantic page analysis.

        Uses accessibility tree for 80% token reduction and better element identification.
        """
        job = state["job"]
        job.update_status(VideoJobStatus.PLANNING, progress=5)
        job.current_step = "Analyzing page structure..."

        logger.info(f"Planning shots for job {job.id}")

        try:
            # Get semantic page analysis (80% token reduction vs raw HTML)
            from video_generator.services.browser_service import get_browser_service

            browser = await get_browser_service()

            async with browser.new_page(cookies=job.config.cookies) as page:
                await browser.navigate(page, job.config.url)

                # Get both: semantics for AI, raw content for fallback
                page_context = await browser.get_page_context_for_ai(page)
                page_content = await browser.get_page_content(page)

            state["page_content"] = page_content
            state["page_semantics"] = {
                "page_type": page_context.get("page_type"),
                "form_purpose": page_context.get("form_purpose"),
                "total_elements": page_context.get("total_elements"),
                "has_navigation": page_context.get("has_navigation"),
                "has_form": page_context.get("has_form"),
                "buttons": page_context.get("buttons", []),
                "links": page_context.get("links", []),
                "inputs": page_context.get("inputs", []),
            }

            job.current_step = "Planning video shots..."

            # Create shot planning agent
            agent = create_agent(
                result_type=ShotPlanResult,
                system_prompt=SHOT_PLANNER_PROMPT,
            )

            # Build planning prompt with semantic data (compact, token-efficient)
            prompt = f"""Plan a demo video for the following:

**URL:** {job.config.url}
**Goal:** {job.config.goal}
**Max Shots:** {job.config.max_shots}

**Page Analysis (from accessibility tree):**
{page_context.get('prompt_context', '')}

**Additional Context:**
Page Title: {page_content['title']}

Create a shot-by-shot plan that demonstrates: {job.config.goal}

Use the exact button and element names shown above for actions.
"""

            # Run planning agent
            result = await run_with_retry(agent, prompt)
            state["shot_plan"] = result

            # Convert planned shots to Shot models
            shots = []
            for planned in result.shots:
                shot = await self._convert_planned_shot(planned, job.config.url)
                shots.append(shot)

            state["shots"] = shots
            job.shot_list = [s.model_dump() for s in shots]
            job.update_status(VideoJobStatus.PLANNING, progress=15)

            logger.info(
                f"Planned {len(shots)} shots for job {job.id} "
                f"(page_type={page_context.get('page_type')}, "
                f"elements={page_context.get('total_elements')})"
            )

        except Exception as e:
            logger.error(f"Shot planning failed: {e}")
            state["error"] = f"Shot planning failed: {e}"

        return state

    @instrument_workflow("capture_frames")
    async def _capture_frames(self, state: VideoGenerationState) -> VideoGenerationState:
        """Capture frames for all shots while tracking element positions."""
        job = state["job"]
        job.update_status(VideoJobStatus.CAPTURING, progress=20)
        job.current_step = "Capturing video frames..."

        logger.info(f"Capturing frames for job {job.id}")

        try:
            from video_generator.services.frame_capture import FrameCaptureService
            from video_generator.services.browser_service import get_browser_service

            capture_service = FrameCaptureService()
            browser = await get_browser_service()

            # Track all element positions and cursor positions across shots
            all_element_positions: dict[str, dict[str, int]] = {}
            all_cursor_positions: list[tuple[int, int]] = []

            async with browser.new_page(cookies=job.config.cookies) as page:
                for shot in state["shots"]:
                    # Navigate if URL changed
                    if page.url != shot.url:
                        await browser.navigate(page, shot.url)
                        await browser.wait_for_stable(page)

                    # Capture shot with position tracking
                    frames, element_positions = await capture_service.capture_shot(
                        page=page,
                        shot=shot,
                        job_id=job.id,
                    )

                    # Merge positions into state
                    all_element_positions.update(element_positions)

                    # Get cursor positions from shot if available
                    if hasattr(shot, "_cursor_positions") and shot._cursor_positions:
                        all_cursor_positions.extend(shot._cursor_positions)

            state["shots"] = state["shots"]  # Already updated in place
            state["element_positions"] = all_element_positions
            state["cursor_positions"] = all_cursor_positions

            # Update progress
            total_frames = sum(len(s.frames) for s in state["shots"])
            job.update_status(VideoJobStatus.CAPTURING, progress=45)

            logger.info(
                f"Captured {total_frames} frames across {len(state['shots'])} shots, "
                f"tracked {len(all_element_positions)} element positions"
            )

        except Exception as e:
            logger.error(f"Frame capture failed: {e}")
            state["error"] = f"Frame capture failed: {e}"

        return state

    @instrument_workflow("apply_cinematography")
    async def _apply_cinematography(self, state: VideoGenerationState) -> VideoGenerationState:
        """Apply cinematography effects: zoom, highlights, cursor animation."""
        job = state["job"]
        job.update_status(VideoJobStatus.CAPTURING, progress=48)
        job.current_step = "Applying visual effects..."

        logger.info(f"Applying cinematography effects for job {job.id}")

        try:
            from video_generator.services.cinematography import CinematographyService

            cinematography = CinematographyService()
            element_positions = state.get("element_positions", {})
            cursor_positions = state.get("cursor_positions", [])

            effects_applied = 0

            for shot in state["shots"]:
                # Apply zoom and highlight effects
                if shot.effects:
                    await cinematography.apply_effects(
                        shot=shot,
                        element_positions=element_positions,
                    )
                    effects_applied += 1

                # Apply cursor animation if we have positions
                if settings.enable_cursor_animation and shot.frames:
                    # Get cursor positions for this shot
                    if cursor_positions:
                        # Use first two positions for start/end
                        start_pos = cursor_positions[0] if cursor_positions else (100, 100)
                        end_pos = cursor_positions[-1] if len(cursor_positions) > 1 else start_pos
                        await cinematography.add_cursor_animation(
                            frames=shot.frames,
                            start_pos=start_pos,
                            end_pos=end_pos,
                        )

            job.update_status(VideoJobStatus.CAPTURING, progress=52)

            logger.info(
                f"Applied cinematography effects to {effects_applied} shots, "
                f"cursor positions: {len(cursor_positions)}"
            )

        except Exception as e:
            logger.error(f"Cinematography failed: {e}")
            # Don't fail the entire workflow for cinematography errors
            logger.warning("Continuing without some visual effects")

        return state

    @instrument_workflow("apply_overlays")
    async def _apply_overlays(self, state: VideoGenerationState) -> VideoGenerationState:
        """Apply visual overlays: intro card, step labels, outro, etc."""
        job = state["job"]
        job.update_status(VideoJobStatus.OVERLAYING, progress=53)
        job.current_step = "Adding visual overlays..."

        logger.info(f"Applying overlays for job {job.id}")

        try:
            from video_generator.services.overlay_service import OverlayService

            overlay_service = OverlayService()
            overlay_config = job.config.overlays

            # Build VideoOverlays from job configuration
            video_overlays = self._build_video_overlays(job)
            state["video_overlays"] = video_overlays

            # Check if any overlays are enabled
            has_overlays = (
                video_overlays.intro is not None
                or video_overlays.outro is not None
                or video_overlays.show_step_numbers
                or video_overlays.show_progress_bar
            )

            if has_overlays:
                # Apply all overlays to shots
                shots = await overlay_service.apply_overlays(
                    shots=state["shots"],
                    video_overlays=video_overlays,
                )
                state["shots"] = shots

                # Count what was applied
                overlay_count = sum([
                    1 if video_overlays.intro else 0,
                    1 if video_overlays.outro else 0,
                    len([s for s in state["shots"] if s.description and s.description not in ["Introduction", "Outro"]]) if video_overlays.show_step_numbers else 0,
                ])

                logger.info(f"Applied {overlay_count} overlays to video")
            else:
                logger.info("No overlays enabled, skipping")

            job.update_status(VideoJobStatus.OVERLAYING, progress=54)

        except Exception as e:
            logger.error(f"Overlay application failed: {e}")
            # Don't fail the entire workflow for overlay errors
            logger.warning("Continuing without some overlays")

        return state

    def _build_video_overlays(self, job: VideoJob) -> VideoOverlays:
        """Build VideoOverlays configuration from job settings.

        Args:
            job: Video job with overlay configuration

        Returns:
            Configured VideoOverlays instance
        """
        overlay_config = job.config.overlays

        # Build default style from config or settings
        default_style = OverlayStyle(
            accent_color=overlay_config.accent_color or settings.overlay_accent_color,
            background_color=overlay_config.background_color or settings.overlay_background_color,
            text_color=overlay_config.text_color or settings.overlay_text_color,
            font_family=settings.overlay_font_family,
        )

        # Build intro overlay
        intro = None
        if overlay_config.enable_intro and settings.enable_intro_card:
            intro = Overlay(
                type=OverlayType.TITLE_CARD,
                position=OverlayPosition.FULL_SCREEN,
                title=overlay_config.intro_title or f"Demo: {job.config.goal}",
                subtitle=overlay_config.intro_subtitle or job.config.url,
                style=default_style,
            )

        # Build outro overlay
        outro = None
        if overlay_config.enable_outro and settings.enable_outro_card:
            outro = Overlay(
                type=OverlayType.OUTRO_CARD,
                position=OverlayPosition.FULL_SCREEN,
                title=overlay_config.outro_title or "Thanks for watching!",
                subtitle=overlay_config.outro_subtitle or "Generated with Neatix Video",
                style=default_style,
            )

        return VideoOverlays(
            job_id=job.id,
            intro=intro,
            outro=outro,
            show_step_numbers=overlay_config.enable_step_labels and settings.enable_step_labels,
            show_progress_bar=overlay_config.enable_progress_bar and settings.enable_progress_bar,
            default_style=default_style,
        )

    @instrument_workflow("generate_narration")
    async def _generate_narration(self, state: VideoGenerationState) -> VideoGenerationState:
        """Generate narration script using AI."""
        job = state["job"]
        job.update_status(VideoJobStatus.NARRATING, progress=55)
        job.current_step = "Generating narration script..."

        logger.info(f"Generating narration for job {job.id}")

        try:
            # Create narration agent
            agent = create_agent(
                result_type=NarrationScriptResult,
                system_prompt=NARRATION_GENERATOR_PROMPT,
            )

            # Build prompt from shot plan
            shots_desc = "\n".join([
                f"Shot {s.sequence}: {s.description} ({s.duration_ms / 1000:.1f}s)"
                for s in state["shots"]
            ])

            prompt = f"""Write narration for this product demo video:

**Goal:** {job.config.goal}

**Shots:**
{shots_desc}

Write natural, engaging narration for each shot. Keep each segment concise (15-30 words).
"""

            result = await run_with_retry(agent, prompt)

            # Create narration script
            script = NarrationScript(
                job_id=job.id,
                voice_id=job.config.voice_id,
            )

            for seg_result in result.segments:
                segment = NarrationSegment.from_text(
                    shot_sequence=seg_result.shot_sequence,
                    text=seg_result.text,
                )
                script.add_segment(segment)

                # Also update shot with narration text
                for shot in state["shots"]:
                    if shot.sequence == seg_result.shot_sequence:
                        shot.narration_text = seg_result.text

            state["narration_script"] = script
            job.narration_script = script.model_dump()
            job.update_status(VideoJobStatus.NARRATING, progress=65)

            logger.info(f"Generated narration: {script.total_word_count} words")

        except Exception as e:
            logger.error(f"Narration generation failed: {e}")
            state["error"] = f"Narration generation failed: {e}"

        return state

    @instrument_workflow("synthesize_audio")
    async def _synthesize_audio(self, state: VideoGenerationState) -> VideoGenerationState:
        """Synthesize audio using TTS."""
        job = state["job"]
        job.update_status(VideoJobStatus.SYNTHESIZING, progress=70)
        job.current_step = "Synthesizing voiceover..."

        logger.info(f"Synthesizing audio for job {job.id}")

        try:
            from video_generator.services.tts_service import TTSService

            tts = TTSService()
            script = state["narration_script"]

            # Synthesize all segments
            audio_path = await tts.synthesize_script(script, job.id)

            state["audio_path"] = audio_path
            job.audio_path = audio_path
            job.update_status(VideoJobStatus.SYNTHESIZING, progress=80)

            logger.info(f"Audio synthesized: {audio_path}")

        except Exception as e:
            logger.error(f"Audio synthesis failed: {e}")
            state["error"] = f"Audio synthesis failed: {e}"

        return state

    @instrument_workflow("render_video")
    async def _render_video(self, state: VideoGenerationState) -> VideoGenerationState:
        """Render final video with FFmpeg."""
        job = state["job"]
        job.update_status(VideoJobStatus.RENDERING, progress=85)
        job.current_step = "Rendering video..."

        logger.info(f"Rendering video for job {job.id}")

        try:
            from video_generator.services.video_renderer import VideoRenderer

            renderer = VideoRenderer()

            video_path = await renderer.render(
                job_id=job.id,
                shots=state["shots"],
                audio_path=state["audio_path"],
            )

            state["video_path"] = video_path
            job.video_path = video_path
            job.update_status(VideoJobStatus.RENDERING, progress=95)

            logger.info(f"Video rendered: {video_path}")

        except Exception as e:
            logger.error(f"Video rendering failed: {e}")
            state["error"] = f"Video rendering failed: {e}"

        return state

    @instrument_workflow("upload_video")
    async def _upload_video(self, state: VideoGenerationState) -> VideoGenerationState:
        """Upload video to GCS or save locally."""
        job = state["job"]
        job.update_status(VideoJobStatus.UPLOADING, progress=98)
        job.current_step = "Finalizing video..."

        logger.info(f"Finalizing video for job {job.id}")

        try:
            from video_generator.config import get_settings
            import shutil
            from pathlib import Path

            settings = get_settings()

            # Calculate duration from shots
            total_duration = sum(s.duration_ms for s in state["shots"]) / 1000

            if settings.use_gcs:
                # Upload to GCS
                from video_generator.services.gcs_storage import GCSStorageService

                gcs = GCSStorageService()
                gcs_path = gcs.upload_video(state["video_path"], job.id)
                video_url = gcs.get_signed_url(gcs_path)

                logger.info(f"Video uploaded to GCS: {video_url}")
            else:
                # Save locally and return local URL
                local_dir = Path(settings.local_video_dir)
                local_dir.mkdir(parents=True, exist_ok=True)

                # Copy video to local directory
                video_filename = f"{job.id}.mp4"
                local_path = local_dir / video_filename
                shutil.copy(state["video_path"], local_path)

                # Return URL that will be served by static file endpoint
                video_url = f"http://{settings.host}:{settings.port}/videos/{video_filename}"

                logger.info(f"Video saved locally: {local_path} -> {video_url}")

            state["video_url"] = video_url
            job.complete(video_url, total_duration)

        except Exception as e:
            logger.error(f"Video upload failed: {e}")
            state["error"] = f"Video upload failed: {e}"

        return state

    @instrument_workflow("handle_error")
    async def _handle_error(self, state: VideoGenerationState) -> VideoGenerationState:
        """Handle workflow errors."""
        job = state["job"]
        error = state.get("error", "Unknown error")

        logger.error(f"Workflow error for job {job.id}: {error}")

        job.fail(error)

        return state

    # ==================== Helper Methods ====================

    def _format_elements(self, elements: list[dict]) -> str:
        """Format interactive elements for prompt."""
        lines = []
        for el in elements:
            text = el.get("text", "")[:50]
            tag = el.get("tag", "")
            el_id = el.get("id", "")
            lines.append(f"- {tag}: {text} (id={el_id})")
        return "\n".join(lines)

    async def _convert_planned_shot(
        self,
        planned: PlannedShot,
        default_url: str,
    ) -> Shot:
        """Convert a PlannedShot to a Shot model."""
        # Parse actions from natural language
        actions = []
        for action_text in planned.actions:
            parsed = await self._parse_action(action_text)
            if parsed:
                actions.append(parsed)

        # Build cinematography effects
        effects = None
        if planned.focus_element or planned.highlight_elements:
            effects = CinematographyEffect(
                zoom=1.5 if planned.focus_element else None,
                zoom_target_selector=planned.focus_element,
                highlight_selectors=planned.highlight_elements,
            )

        return Shot(
            sequence=planned.sequence,
            description=planned.description,
            url=planned.url or default_url,
            actions=actions,
            duration_ms=int(planned.duration_seconds * 1000),
            effects=effects,
        )

    async def _parse_action(self, action_text: str) -> ShotAction | None:
        """Parse natural language action to ShotAction."""
        try:
            agent = create_agent(
                result_type=ActionParsed,
                system_prompt=ACTION_PARSER_PROMPT,
            )

            result = await run_with_retry(agent, action_text)

            # Map to ShotActionType
            action_type_map = {
                "click": ShotActionType.CLICK,
                "type": ShotActionType.TYPE,
                "scroll": ShotActionType.SCROLL,
                "hover": ShotActionType.HOVER,
                "wait": ShotActionType.WAIT,
                "navigate": ShotActionType.NAVIGATE,
            }

            action_type = action_type_map.get(result.action_type.lower())
            if not action_type:
                return None

            return ShotAction(
                type=action_type,
                selector=result.selector,
                value=result.value,
                duration_ms=result.duration_ms,
                description=action_text,
            )

        except Exception as e:
            logger.warning(f"Failed to parse action '{action_text}': {e}")
            return None

    # ==================== Public Interface ====================

    async def run(self, job: VideoJob) -> VideoJob:
        """Run the video generation workflow.

        Args:
            job: VideoJob instance

        Returns:
            Updated VideoJob with results
        """
        initial_state: VideoGenerationState = {
            "job": job,
            "page_content": None,
            "page_semantics": None,  # A11y-based page analysis
            "shot_plan": None,
            "shots": [],
            "element_positions": {},  # Selector -> {x, y, width, height}
            "cursor_positions": [],  # Cursor positions for animation
            "video_overlays": None,  # Overlay configuration and state
            "narration_script": None,
            "audio_path": None,
            "video_path": None,
            "video_url": None,
            "error": None,
            "next": "plan_shots",
        }

        logger.info(f"Starting video generation workflow for job {job.id}")

        # Run the workflow
        final_state = await self.graph.ainvoke(initial_state)

        return final_state["job"]
