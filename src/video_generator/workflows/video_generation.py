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
    narration_script: NarrationScript | None
    audio_path: str | None
    video_path: str | None
    video_url: str | None
    error: str | None
    next: str


# ==================== System Prompts ====================


SHOT_PLANNER_PROMPT = """You are a professional video producer specializing in product demo videos.

Given a URL, goal description, and semantic page analysis, plan a sequence of shots that effectively demonstrates the product feature.

You will receive structured page information from the accessibility tree including:
- Page type (product, dashboard, form, etc.)
- Available buttons with their accessible names
- Links, input fields, and other interactive elements
- Page structure (navigation, main content, forms)

Guidelines:
- Keep videos concise (5-15 shots typically)
- Each shot should have a clear purpose
- Use the exact button/element names from the semantic analysis
- Prefer get_by_role() selectors (e.g., "button named 'Submit'")
- Include navigation between pages when needed
- Consider the viewer's perspective - what would they want to see?
- Start with an overview, then dive into specifics
- End with a clear conclusion

For actions, use accessible names from the page analysis:
- "click on the button 'Create Project'" (matches get_by_role('button', name='Create Project'))
- "type 'Demo' in the textbox 'Project name'"
- "scroll down to see more content"
- "click the link 'Settings'"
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
        """Capture frames for all shots."""
        job = state["job"]
        job.update_status(VideoJobStatus.CAPTURING, progress=20)
        job.current_step = "Capturing video frames..."

        logger.info(f"Capturing frames for job {job.id}")

        try:
            from video_generator.services.frame_capture import FrameCaptureService

            capture_service = FrameCaptureService()

            # Capture all shots
            shots = await capture_service.capture_all_shots(
                shots=state["shots"],
                job_id=job.id,
                cookies=job.config.cookies,
            )

            state["shots"] = shots

            # Update progress
            total_frames = sum(len(s.frames) for s in shots)
            job.update_status(VideoJobStatus.CAPTURING, progress=50)

            logger.info(f"Captured {total_frames} frames across {len(shots)} shots")

        except Exception as e:
            logger.error(f"Frame capture failed: {e}")
            state["error"] = f"Frame capture failed: {e}"

        return state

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
