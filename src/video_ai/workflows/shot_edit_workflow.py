"""LangGraph workflow for editing existing videos.

Architecture:
    load_edit_job → apply_changes → regenerate_shots → regenerate_audio → render_video → upload_video

This workflow processes shot changes:
- edit_narration: Only regenerates audio for that shot
- redo: Re-captures the shot with Playwright
- delete: Removes the shot from the sequence
- add: Captures a new shot after the specified sequence
"""

import logging
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from video_ai.config import get_settings
from video_ai.models.narration import NarrationScript, NarrationSegment
from video_ai.models.shot import Shot
from video_ai.utils.logfire_config import instrument_workflow

logger = logging.getLogger(__name__)
settings = get_settings()


# ==================== Edit Job State ====================


class ShotChange(TypedDict, total=False):
    """A single change to a shot."""
    type: str  # 'edit_narration', 'redo', 'delete', 'add'
    sequence: int  # Target shot sequence (for edit_narration, redo, delete)
    afterSequence: int  # Insert after this sequence (for add)
    newText: str  # New narration text (for edit_narration)
    notes: str  # Notes for AI (for redo)
    description: str  # Description (for add)


class EditJobData(TypedDict):
    """Data retrieved from backend for an edit job."""
    id: str
    videoJobId: str
    changes: list[ShotChange]
    status: str
    voiceId: str
    shots: list[dict[str, Any]]


class ShotEditState(TypedDict):
    """State for shot edit workflow."""

    # Edit job info
    edit_job_id: str
    video_job_id: str
    changes: list[ShotChange]
    voice_id: str

    # Existing shots from database
    original_shots: list[dict[str, Any]]
    updated_shots: list[Shot]

    # Audio
    audio_path: str | None

    # Output
    video_path: str | None
    video_url: str | None

    # Control flow
    error: str | None


# ==================== Workflow Class ====================


class ShotEditWorkflow:
    """LangGraph workflow for editing video shots.

    Handles four types of changes:
    1. edit_narration: Change voiceover text without re-recording
    2. redo: Re-capture a shot with optional notes
    3. delete: Remove a shot from the video
    4. add: Insert a new shot after a given position

    Supports integrated mode with backend callbacks.
    """

    def __init__(self, backend_client: Any | None = None):
        """Initialize the edit workflow.

        Args:
            backend_client: Optional BackendClient for reporting progress to backend.
        """
        self.backend_client = backend_client
        self.graph = self._build_graph()

    async def _report_progress(
        self,
        edit_job_id: str,
        status: str,
        progress: int,
        step: str,
    ) -> None:
        """Report progress to backend if in integrated mode."""
        if self.backend_client:
            await self.backend_client.report_edit_progress(edit_job_id, status, progress, step)

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(ShotEditState)

        # Add nodes
        workflow.add_node("load_edit_job", self._load_edit_job)
        workflow.add_node("apply_changes", self._apply_changes)
        workflow.add_node("regenerate_audio", self._regenerate_audio)
        workflow.add_node("render_video", self._render_video)
        workflow.add_node("upload_video", self._upload_video)
        workflow.add_node("handle_error", self._handle_error)

        # Set entry point
        workflow.set_entry_point("load_edit_job")

        # Add edges with error handling
        workflow.add_conditional_edges(
            "load_edit_job",
            lambda s: "error" if s.get("error") else "apply",
            {"apply": "apply_changes", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "apply_changes",
            lambda s: "error" if s.get("error") else "audio",
            {"audio": "regenerate_audio", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "regenerate_audio",
            lambda s: "error" if s.get("error") else "render",
            {"render": "render_video", "error": "handle_error"},
        )

        workflow.add_conditional_edges(
            "render_video",
            lambda s: "error" if s.get("error") else "upload",
            {"upload": "upload_video", "error": "handle_error"},
        )

        workflow.add_edge("upload_video", END)
        workflow.add_edge("handle_error", END)

        return workflow.compile()

    # ==================== Workflow Nodes ====================

    @instrument_workflow("load_edit_job")
    async def _load_edit_job(self, state: ShotEditState) -> ShotEditState:
        """Load existing shots from backend."""
        edit_job_id = state["edit_job_id"]
        await self._report_progress(edit_job_id, "LOADING_SHOTS", 5, "Loading existing shots...")

        logger.info(f"Loading edit job {edit_job_id}")

        try:
            if not self.backend_client:
                raise ValueError("Backend client required for edit workflow")

            # Fetch edit job details including shots
            edit_job = await self.backend_client.get_edit_job(edit_job_id)
            if not edit_job:
                raise ValueError(f"Edit job {edit_job_id} not found")

            state["video_job_id"] = edit_job["videoJobId"]
            state["changes"] = edit_job["changes"]
            state["voice_id"] = edit_job.get("voiceId", "alloy")
            state["original_shots"] = edit_job["shots"]

            await self._report_progress(
                edit_job_id, "LOADING_SHOTS", 15,
                f"Loaded {len(state['original_shots'])} shots"
            )

            logger.info(f"Loaded {len(state['original_shots'])} shots for editing")

        except Exception as e:
            logger.error(f"Failed to load edit job: {e}")
            state["error"] = f"Failed to load edit job: {e}"

        return state

    @instrument_workflow("apply_changes")
    async def _apply_changes(self, state: ShotEditState) -> ShotEditState:
        """Apply changes to shots (delete, update narration, mark for redo)."""
        edit_job_id = state["edit_job_id"]
        await self._report_progress(edit_job_id, "REGENERATING_SHOTS", 20, "Applying changes...")

        logger.info(f"Applying {len(state['changes'])} changes")

        try:
            # Convert original shots to Shot models
            shots_by_sequence: dict[int, Shot] = {}
            for shot_data in state["original_shots"]:
                shot = Shot(
                    sequence=shot_data["sequence"],
                    description=shot_data["description"],
                    url=shot_data.get("pageUrl", ""),
                    duration_ms=shot_data.get("durationMs", 3000),
                    narration_text=shot_data.get("narrationText"),
                )
                # Mark existing audio if present
                if shot_data.get("audioUrl"):
                    shot.audio_url = shot_data["audioUrl"]
                    shot.audio_needs_regen = False
                shots_by_sequence[shot.sequence] = shot

            # Process changes
            deleted_sequences: set[int] = set()
            new_shots: list[Shot] = []

            for change in state["changes"]:
                change_type = change.get("type")
                sequence = change.get("sequence")

                if change_type == "delete" and sequence:
                    deleted_sequences.add(sequence)
                    logger.info(f"Marked shot {sequence} for deletion")

                elif change_type == "edit_narration" and sequence:
                    if sequence in shots_by_sequence:
                        shots_by_sequence[sequence].narration_text = change.get("newText", "")
                        shots_by_sequence[sequence].audio_needs_regen = True
                        logger.info(f"Updated narration for shot {sequence}")

                elif change_type == "redo" and sequence:
                    if sequence in shots_by_sequence:
                        shots_by_sequence[sequence].needs_recapture = True
                        shots_by_sequence[sequence].redo_notes = change.get("notes", "")
                        shots_by_sequence[sequence].audio_needs_regen = True
                        logger.info(f"Marked shot {sequence} for redo")

                elif change_type == "add":
                    after_seq = change.get("afterSequence", 0)
                    new_shot = Shot(
                        sequence=-1,  # Will be assigned after sorting
                        description=change.get("description", "New shot"),
                        url="",  # Inherit from previous shot
                        duration_ms=3000,
                        needs_recapture=True,
                        audio_needs_regen=True,
                    )
                    new_shot.insert_after = after_seq
                    new_shots.append(new_shot)
                    logger.info(f"Adding new shot after sequence {after_seq}")

            # Build final shot list: remove deleted, add new, re-sequence
            remaining_shots = [
                s for seq, s in sorted(shots_by_sequence.items())
                if seq not in deleted_sequences
            ]

            # Insert new shots at correct positions
            for new_shot in new_shots:
                insert_idx = 0
                for i, shot in enumerate(remaining_shots):
                    if shot.sequence <= new_shot.insert_after:
                        insert_idx = i + 1
                remaining_shots.insert(insert_idx, new_shot)

            # Re-sequence all shots
            for i, shot in enumerate(remaining_shots, start=1):
                shot.sequence = i

            state["updated_shots"] = remaining_shots

            # TODO: Re-capture shots marked with needs_recapture
            # For now, we skip this and just regenerate audio
            # In a full implementation, we would call ShotExecutor here

            shots_needing_audio = sum(1 for s in remaining_shots if getattr(s, 'audio_needs_regen', False))
            await self._report_progress(
                edit_job_id, "REGENERATING_SHOTS", 40,
                f"Applied changes: {len(remaining_shots)} shots, {shots_needing_audio} need audio"
            )

            logger.info(f"Applied changes: {len(remaining_shots)} shots remaining")

        except Exception as e:
            logger.error(f"Failed to apply changes: {e}")
            state["error"] = f"Failed to apply changes: {e}"

        return state

    @instrument_workflow("regenerate_audio")
    async def _regenerate_audio(self, state: ShotEditState) -> ShotEditState:
        """Regenerate audio for shots that need it."""
        edit_job_id = state["edit_job_id"]
        await self._report_progress(edit_job_id, "REGENERATING_AUDIO", 50, "Generating voiceover...")

        logger.info(f"Regenerating audio for edit job {edit_job_id}")

        try:
            from video_ai.services.tts_service import TTSService

            tts = TTSService(voice_id=state["voice_id"])
            video_job_id = state["video_job_id"]

            # Build narration script from updated shots
            script = NarrationScript(
                job_id=video_job_id,
                voice_id=state["voice_id"],
            )

            for shot in state["updated_shots"]:
                if shot.narration_text:
                    segment = NarrationSegment.from_text(
                        shot_sequence=shot.sequence,
                        text=shot.narration_text,
                    )
                    script.add_segment(segment)

            # Synthesize all audio
            shot_durations = [shot.duration_ms for shot in state["updated_shots"]]
            audio_path = await tts.synthesize_script(
                script,
                video_job_id,
                shot_durations=shot_durations,
            )

            state["audio_path"] = audio_path

            await self._report_progress(
                edit_job_id, "REGENERATING_AUDIO", 70,
                f"Generated {len(script.segments)} audio segments"
            )

            logger.info(f"Regenerated audio: {audio_path}")

        except Exception as e:
            logger.error(f"Audio regeneration failed: {e}")
            state["error"] = f"Audio regeneration failed: {e}"

        return state

    @instrument_workflow("render_video")
    async def _render_video(self, state: ShotEditState) -> ShotEditState:
        """Render the updated video."""
        edit_job_id = state["edit_job_id"]
        await self._report_progress(edit_job_id, "RENDERING", 75, "Rendering video...")

        logger.info(f"Rendering video for edit job {edit_job_id}")

        try:
            from video_ai.services.video_renderer import VideoRenderer

            renderer = VideoRenderer()
            video_job_id = state["video_job_id"]

            # For edit workflow, we need frames from the original shots
            # that weren't recaptured. For now, we assume frames exist.
            # In production, we'd download frames from GCS or re-capture.

            # TODO: Implement frame handling for edit workflow
            # For now, create placeholder - in full implementation:
            # 1. Download existing frames from GCS for unchanged shots
            # 2. Use newly captured frames for redone shots
            # 3. Combine all frames and render

            # Check if we have any shots with frames
            shots_with_frames = [
                s for s in state["updated_shots"]
                if hasattr(s, 'frames') and s.frames
            ]

            if not shots_with_frames:
                # No frames available - this is expected for narration-only edits
                # In this case, we need the original video and just swap audio
                logger.warning("No frames available - edit workflow requires original frames")
                state["error"] = "Frame-based rendering not yet implemented for edits"
                return state

            video_path = await renderer.render(
                job_id=f"{video_job_id}_edit_{edit_job_id}",
                shots=state["updated_shots"],
                audio_path=state["audio_path"],
            )

            state["video_path"] = video_path

            await self._report_progress(edit_job_id, "RENDERING", 90, "Video rendered")

            logger.info(f"Video rendered: {video_path}")

        except Exception as e:
            logger.error(f"Video rendering failed: {e}")
            state["error"] = f"Video rendering failed: {e}"

        return state

    @instrument_workflow("upload_video")
    async def _upload_video(self, state: ShotEditState) -> ShotEditState:
        """Upload the edited video to storage."""
        edit_job_id = state["edit_job_id"]
        await self._report_progress(edit_job_id, "UPLOADING", 95, "Uploading video...")

        logger.info(f"Uploading video for edit job {edit_job_id}")

        try:
            import shutil
            from pathlib import Path

            video_job_id = state["video_job_id"]
            total_duration = sum(s.duration_ms for s in state["updated_shots"]) / 1000

            if settings.use_gcs:
                from video_ai.services.gcs_storage import GCSStorageService

                gcs = GCSStorageService()
                gcs_path = gcs.upload_video(state["video_path"], f"{video_job_id}_v2")
                video_url = gcs.get_signed_url(gcs_path)

                logger.info(f"Video uploaded to GCS: {video_url}")
            else:
                local_dir = Path(settings.local_video_dir)
                local_dir.mkdir(parents=True, exist_ok=True)

                video_filename = f"{video_job_id}_v2.mp4"
                local_path = local_dir / video_filename
                shutil.copy(state["video_path"], local_path)

                video_url = f"http://{settings.host}:{settings.port}/videos/{video_filename}"

                logger.info(f"Video saved locally: {local_path}")

            state["video_url"] = video_url

            # Report completion to backend
            if self.backend_client:
                await self.backend_client.report_edit_complete(
                    edit_job_id=edit_job_id,
                    new_video_url=video_url,
                    duration_seconds=total_duration,
                )

            logger.info(f"Edit job {edit_job_id} completed: {video_url}")

        except Exception as e:
            logger.error(f"Video upload failed: {e}")
            state["error"] = f"Video upload failed: {e}"

        return state

    @instrument_workflow("handle_error")
    async def _handle_error(self, state: ShotEditState) -> ShotEditState:
        """Handle workflow errors."""
        edit_job_id = state["edit_job_id"]
        error = state.get("error", "Unknown error")

        logger.error(f"Edit workflow error for job {edit_job_id}: {error}")

        if self.backend_client:
            await self.backend_client.report_edit_failure(edit_job_id, error)

        return state

    # ==================== Public Interface ====================

    async def run(self, edit_job_id: str) -> str | None:
        """Run the shot edit workflow.

        Args:
            edit_job_id: Edit job ID from backend

        Returns:
            New video URL if successful, None otherwise
        """
        initial_state: ShotEditState = {
            "edit_job_id": edit_job_id,
            "video_job_id": "",
            "changes": [],
            "voice_id": "alloy",
            "original_shots": [],
            "updated_shots": [],
            "audio_path": None,
            "video_path": None,
            "video_url": None,
            "error": None,
        }

        logger.info(f"Starting shot edit workflow for edit job {edit_job_id}")

        final_state = await self.graph.ainvoke(initial_state)

        if final_state.get("error"):
            logger.error(f"Edit workflow failed: {final_state['error']}")
            return None

        return final_state.get("video_url")
