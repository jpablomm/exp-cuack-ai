"""FastAPI server for video generation service."""

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import logfire
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from video_ai.config import get_settings
from video_ai.models import VideoJob, VideoJobConfig, VideoJobStatus
from video_ai.models.video_job import OverlayConfig
from video_ai.storage import get_job_store, shutdown_job_store
from video_ai.utils.logfire_config import configure_logfire

logger = logging.getLogger(__name__)
settings = get_settings()


# ==================== Request/Response Models ====================


class OverlayOptions(BaseModel):
    """Request model for overlay configuration."""

    # DEPRECATED: Static intro/outro cards are replaced by logo animation
    enable_intro: bool = Field(default=False, description="DEPRECATED: Use logo animation instead")
    enable_outro: bool = Field(default=False, description="DEPRECATED: Use logo watermark instead")
    enable_step_labels: bool = Field(default=True, description="Show step number labels")
    enable_progress_bar: bool = Field(default=False, description="Show progress bar")
    enable_captions: bool = Field(default=False, description="Show captions from narration")

    # Brand color extraction
    use_site_colors: bool = Field(
        default=True,
        description="Auto-extract brand colors from website for overlay styling",
    )

    # Custom content
    intro_title: str | None = Field(default=None, description="Custom intro title")
    intro_subtitle: str | None = Field(default=None, description="Custom intro subtitle")
    outro_title: str | None = Field(default=None, description="Custom outro title")
    outro_subtitle: str | None = Field(default=None, description="Custom outro subtitle")

    # Style (overrides extracted brand colors when set)
    accent_color: str | None = Field(default=None, description="Accent color (e.g., #3B82F6)")
    background_color: str | None = Field(default=None, description="Overlay background color")
    text_color: str | None = Field(default=None, description="Text color")


class VideoGenerateRequest(BaseModel):
    """Request model for video generation."""

    url: str = Field(..., description="URL of the page to record")
    goal: str = Field(..., description="Description of what to demonstrate in the video")
    voice_id: str = Field(default="alloy", description="TTS voice ID")
    resolution: str = Field(default="1080p", description="Video resolution")
    cookies: list[dict] | None = Field(default=None, description="Cookies for authentication")
    max_shots: int = Field(default=20, ge=1, le=50, description="Maximum number of shots")

    # Overlay configuration
    overlays: OverlayOptions | None = Field(
        default=None,
        description="Overlay configuration (intro, outro, step labels, etc.)"
    )


class VideoJobResponse(BaseModel):
    """Response model for video job status."""

    job_id: str = Field(..., description="Unique job identifier")
    status: str = Field(..., description="Job status")
    progress: int = Field(default=0, description="Progress percentage (0-100)")
    current_step: str | None = Field(default=None, description="Current processing step")
    video_url: str | None = Field(default=None, description="Signed GCS URL when complete")
    duration_seconds: float | None = Field(default=None, description="Video duration")
    error: str | None = Field(default=None, description="Error message if failed")
    created_at: str = Field(..., description="Job creation timestamp")


class VideoListResponse(BaseModel):
    """Response model for listing video jobs."""

    jobs: list[VideoJobResponse]
    total: int


# ==================== Helpers ====================


def job_to_response(job: VideoJob) -> VideoJobResponse:
    """Convert VideoJob to API response."""
    return VideoJobResponse(
        job_id=job.id,
        status=job.status.value,
        progress=job.progress,
        current_step=job.current_step,
        video_url=job.video_url,
        duration_seconds=job.duration_seconds,
        error=job.error,
        created_at=job.created_at.isoformat(),
    )


# ==================== Background Processing ====================


async def process_video_job(job_id: str) -> None:
    """Process a video generation job in the background.

    Args:
        job_id: Job ID to process
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        logger.error(f"Job {job_id} not found")
        return

    logger.info(f"Starting video generation for job {job_id}")

    try:
        # Import here to avoid circular imports
        from video_ai.workflows.video_generation import VideoGenerationWorkflow

        # Create and run workflow
        workflow = VideoGenerationWorkflow()
        await workflow.run(job)

        logger.info(f"Video generation completed for job {job_id}")

    except Exception as e:
        logger.error(f"Video generation failed for job {job_id}: {e}")
        job.fail(str(e))

    finally:
        # Update job in storage
        await job_store.save(job)


# ==================== Application Lifecycle ====================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Configure Logfire observability
    configure_logfire(settings)

    # Initialize job store
    job_store = await get_job_store()
    logger.info(f"Job store initialized: {type(job_store).__name__}")

    logger.info(f"Starting video-ai service on port {settings.port}")
    logger.info(f"Mode: {'integrated' if settings.use_backend else 'standalone'}")
    logger.info(f"Environment: {settings.node_env}")
    logger.info(f"Video resolution: {settings.video_resolution}")
    logger.info(f"LLM model: {settings.default_llm_model}")

    # Log storage mode
    if settings.use_gcs:
        logger.info(f"Video storage: GCS ({settings.gcs_bucket_name})")
    else:
        # Create local video directory
        local_dir = Path(settings.local_video_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Video storage: Local ({local_dir.absolute()})")

    yield

    # Cleanup browser service
    try:
        from video_ai.services.browser_service import shutdown_browser_service
        await shutdown_browser_service()
    except Exception as e:
        logger.warning(f"Error shutting down browser service: {e}")

    # Cleanup job store
    try:
        await shutdown_job_store()
    except Exception as e:
        logger.warning(f"Error shutting down job store: {e}")

    logger.info("Shutting down video-ai service")


# ==================== FastAPI App ====================


app = FastAPI(
    title="Video AI Service",
    description="AI service for video generation - site analysis, shot planning, narration, TTS, and rendering",
    version="1.0.0",
    lifespan=lifespan,
)

# Logfire FastAPI instrumentation
logfire.instrument_fastapi(app)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.is_development else [],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Health Check ====================


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    job_store = await get_job_store()
    all_jobs = await job_store.list_all()
    active_jobs = len([j for j in all_jobs if j.status not in [
        VideoJobStatus.COMPLETED, VideoJobStatus.FAILED, VideoJobStatus.CANCELLED
    ]])

    return {
        "status": "ok",
        "service": "video-ai",
        "version": "1.0.0",
        "mode": "integrated" if settings.use_backend else "standalone",
        "resolution": settings.video_resolution,
        "storage": type(job_store).__name__,
        "active_jobs": active_jobs,
    }


# ==================== Video Generation Endpoints ====================


@app.post("/api/videos/generate", response_model=VideoJobResponse)
async def generate_video(
    request: VideoGenerateRequest,
    background_tasks: BackgroundTasks,
):
    """Start a new video generation job.

    Args:
        request: Video generation request with URL and goal
        background_tasks: FastAPI background tasks

    Returns:
        Job response with job_id for tracking
    """
    # Generate job ID
    job_id = f"vid_{int(datetime.utcnow().timestamp() * 1000)}"

    # Build overlay config from request or use defaults
    overlay_config = OverlayConfig()
    if request.overlays:
        overlay_config = OverlayConfig(
            enable_intro=request.overlays.enable_intro,
            enable_outro=request.overlays.enable_outro,
            enable_step_labels=request.overlays.enable_step_labels,
            enable_progress_bar=request.overlays.enable_progress_bar,
            enable_captions=request.overlays.enable_captions,
            use_site_colors=request.overlays.use_site_colors,
            intro_title=request.overlays.intro_title,
            intro_subtitle=request.overlays.intro_subtitle,
            outro_title=request.overlays.outro_title,
            outro_subtitle=request.overlays.outro_subtitle,
            accent_color=request.overlays.accent_color,
            background_color=request.overlays.background_color,
            text_color=request.overlays.text_color,
        )

    # Create job config
    config = VideoJobConfig(
        url=request.url,
        goal=request.goal,
        voice_id=request.voice_id,
        resolution=request.resolution,
        cookies=request.cookies,
        max_shots=request.max_shots,
        overlays=overlay_config,
    )

    # Create job
    job = VideoJob(
        id=job_id,
        config=config,
    )

    # Store job
    job_store = await get_job_store()
    await job_store.save(job)

    logger.info(f"Created video job {job_id} for URL: {request.url}")

    # Start background processing
    background_tasks.add_task(process_video_job, job_id)

    return job_to_response(job)


@app.get("/api/videos/{job_id}", response_model=VideoJobResponse)
async def get_video_job(job_id: str):
    """Get video job status.

    Args:
        job_id: Job identifier

    Returns:
        Job status and details
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return job_to_response(job)


@app.get("/api/videos/{job_id}/debug")
async def get_video_job_debug(job_id: str):
    """Get debug info for a video job.

    Returns the site model and shot plan to help understand
    what elements were found and what actions were planned.

    Args:
        job_id: Job identifier

    Returns:
        Debug info including site_model and shot_plan
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job_id": job.id,
        "status": job.status.value,
        "config": {
            "url": job.config.url,
            "goal": job.config.goal,
        },
        "debug_info": job.debug_info,
        "error": job.error,
    }


@app.get("/api/videos", response_model=VideoListResponse)
async def list_video_jobs(
    limit: int = 20,
    offset: int = 0,
    status: str | None = None,
):
    """List video jobs with pagination.

    Args:
        limit: Maximum number of jobs to return
        offset: Number of jobs to skip
        status: Filter by status (optional)

    Returns:
        List of video jobs
    """
    job_store = await get_job_store()
    all_jobs = await job_store.list_all()

    # Filter by status if provided
    filtered_jobs = all_jobs
    if status:
        try:
            status_enum = VideoJobStatus(status)
            filtered_jobs = [j for j in filtered_jobs if j.status == status_enum]
        except ValueError:
            pass

    # Sort by creation time (newest first)
    sorted_jobs = sorted(
        filtered_jobs,
        key=lambda x: x.created_at,
        reverse=True,
    )

    # Apply pagination
    paginated = sorted_jobs[offset:offset + limit]

    return VideoListResponse(
        jobs=[job_to_response(j) for j in paginated],
        total=len(filtered_jobs),
    )


@app.delete("/api/videos/{job_id}")
async def cancel_video_job(job_id: str):
    """Cancel a video generation job.

    Args:
        job_id: Job identifier

    Returns:
        Success status
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status in [VideoJobStatus.COMPLETED, VideoJobStatus.FAILED]:
        raise HTTPException(status_code=400, detail="Job already finished")

    if job.status == VideoJobStatus.CANCELLED:
        raise HTTPException(status_code=400, detail="Job already cancelled")

    # Mark as cancelled
    job.update_status(VideoJobStatus.CANCELLED)
    job.error = "Cancelled by user"

    # Save updated job
    await job_store.save(job)

    logger.info(f"Cancelled video job {job_id}")

    return {"success": True, "message": "Job cancelled"}


# ==================== Static Video Files (Local Development) ====================


@app.get("/videos/{filename}")
async def serve_video(filename: str):
    """Serve video files from local storage.

    This endpoint is only used when GCS is not configured.

    Args:
        filename: Video filename (e.g., vid_123456789.mp4)

    Returns:
        Video file
    """
    video_path = Path(settings.local_video_dir) / filename

    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video not found")

    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=filename,
    )


@app.get("/audio/{job_id}/{filename}")
async def serve_audio(job_id: str, filename: str):
    """Serve audio files from local storage.

    This endpoint serves synthesized audio files for the backend to download.

    Args:
        job_id: Job ID
        filename: Audio filename (e.g., combined.mp3)

    Returns:
        Audio file
    """
    import tempfile

    # Audio files are stored in temp directory / job_id / audio /
    audio_path = Path(tempfile.gettempdir()) / job_id / "audio" / filename

    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="Audio not found")

    return FileResponse(
        path=audio_path,
        media_type="audio/mpeg",
        filename=filename,
    )


# ==================== Debug Endpoints ====================


@app.get("/api/videos/{job_id}/details")
async def get_video_job_details(job_id: str):
    """Get full job details including shot plan (debug endpoint).

    Args:
        job_id: Job identifier

    Returns:
        Full job details
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    return {
        "job": job.model_dump(),
        "config": job.config.model_dump(),
    }


@app.get("/api/videos/{job_id}/shots")
async def get_video_job_shots(job_id: str):
    """Get shot-by-shot breakdown for debugging.

    Returns each shot with:
    - Sequence number and page URL
    - Actions (what elements to interact with)
    - Narration text
    - Element details (name, role, CDP info)

    Args:
        job_id: Job identifier

    Returns:
        Shot-by-shot breakdown
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    shots_breakdown = []

    # Get shot plan from debug_info
    shot_plan_data = job.debug_info.get("shot_plan", {}) if job.debug_info else {}
    shots_data = shot_plan_data.get("shots", [])

    # Get narration script
    narration_segments = []
    if job.narration_script:
        if hasattr(job.narration_script, "segments"):
            narration_segments = job.narration_script.segments
        elif isinstance(job.narration_script, dict):
            narration_segments = job.narration_script.get("segments", [])

    # Get site model elements for lookup
    site_model_data = job.debug_info.get("site_model", {}) if job.debug_info else {}
    elements_by_id = {}
    for page in site_model_data.get("pages", []):
        for el in page.get("elements", []):
            elements_by_id[el["id"]] = el

    # Build shot breakdown
    for shot in shots_data:
        # Find matching narration segment
        narration_text = None
        for seg in narration_segments:
            seg_seq = seg.shot_sequence if hasattr(seg, "shot_sequence") else seg.get("shot_sequence")
            if seg_seq == shot.get("sequence"):
                narration_text = seg.text if hasattr(seg, "text") else seg.get("text")
                break

        # Enrich actions with element details
        enriched_actions = []
        for action in shot.get("actions", []):
            element_id = action.get("element_id")
            element_info = elements_by_id.get(element_id, {}) if element_id else {}

            enriched_actions.append({
                "type": action.get("type"),
                "element_id": element_id,
                "value": action.get("value"),
                "element_name": element_info.get("name"),
                "element_role": element_info.get("role"),
            })

        shots_breakdown.append({
            "sequence": shot.get("sequence"),
            "page_url": shot.get("page_url"),
            "description": shot.get("description"),
            "narration": narration_text,
            "actions": enriched_actions,
            "action_count": len(enriched_actions),
        })

    return {
        "job_id": job.id,
        "status": job.status.value,
        "url": job.config.url,
        "goal": job.config.goal,
        "total_shots": len(shots_breakdown),
        "shots": shots_breakdown,
    }


@app.get("/api/videos/{job_id}/shots/{shot_sequence}")
async def get_video_job_shot_detail(job_id: str, shot_sequence: int):
    """Get detailed info for a specific shot.

    Returns:
    - Full element details including locators and CDP info
    - Page elements available on that page
    - Execution result if available

    Args:
        job_id: Job identifier
        shot_sequence: Shot sequence number (1-indexed)

    Returns:
        Detailed shot information
    """
    job_store = await get_job_store()
    job = await job_store.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    # Get shot plan
    shot_plan_data = job.debug_info.get("shot_plan", {}) if job.debug_info else {}
    shots_data = shot_plan_data.get("shots", [])

    # Find the specific shot
    shot_data = None
    for s in shots_data:
        if s.get("sequence") == shot_sequence:
            shot_data = s
            break

    if shot_data is None:
        raise HTTPException(status_code=404, detail=f"Shot {shot_sequence} not found")

    # Get site model for element details
    site_model_data = job.debug_info.get("site_model", {}) if job.debug_info else {}

    # Find page elements for this shot's URL
    page_elements = []
    shot_url = shot_data.get("page_url", "")
    for page in site_model_data.get("pages", []):
        if page.get("url") == shot_url or shot_url in page.get("url", ""):
            page_elements = page.get("elements", [])
            break

    # Get narration for this shot
    narration_text = None
    if job.narration_script:
        segments = []
        if hasattr(job.narration_script, "segments"):
            segments = job.narration_script.segments
        elif isinstance(job.narration_script, dict):
            segments = job.narration_script.get("segments", [])

        for seg in segments:
            seg_seq = seg.shot_sequence if hasattr(seg, "shot_sequence") else seg.get("shot_sequence")
            if seg_seq == shot_sequence:
                narration_text = seg.text if hasattr(seg, "text") else seg.get("text")
                break

    # Get execution result if available
    execution_result = None
    if job.shot_list:
        for executed_shot in job.shot_list:
            seq = executed_shot.sequence if hasattr(executed_shot, "sequence") else executed_shot.get("sequence")
            if seq == shot_sequence:
                if hasattr(executed_shot, "model_dump"):
                    execution_result = executed_shot.model_dump()
                else:
                    execution_result = executed_shot
                break

    return {
        "job_id": job.id,
        "shot": {
            "sequence": shot_data.get("sequence"),
            "page_url": shot_data.get("page_url"),
            "description": shot_data.get("description"),
            "actions": shot_data.get("actions", []),
        },
        "narration": narration_text,
        "page_elements": page_elements,
        "page_element_count": len(page_elements),
        "execution_result": execution_result,
    }


# ==================== Backend Integration Endpoints ====================
# These endpoints are called by neatix-video-backend when running in integrated mode


class ProcessVideoRequest(BaseModel):
    """Request from backend to process a full video job."""

    job_id: str = Field(..., description="Job ID from backend database")
    url: str = Field(..., description="URL to record")
    goal: str = Field(..., description="User's goal for the video")
    voice_id: str = Field(default="alloy", description="TTS voice ID")
    max_shots: int = Field(default=20, ge=1, le=50, description="Maximum shots")
    cookies: list[dict] | None = Field(default=None, description="Auth cookies")
    callback_url: str | None = Field(default=None, description="URL to report progress")
    overlays: OverlayOptions | None = Field(default=None, description="Overlay config")


class ProcessVideoResponse(BaseModel):
    """Response after starting video processing."""

    job_id: str
    status: str
    message: str


async def process_video_with_callbacks(
    job_id: str,
    url: str,
    goal: str,
    voice_id: str,
    max_shots: int,
    cookies: list[dict] | None,
    callback_url: str | None,
    overlays: OverlayOptions | None,
) -> None:
    """Process video and report progress to backend via callbacks."""
    from video_ai.services.backend_client import BackendClient
    from video_ai.workflows.video_generation import VideoGenerationWorkflow

    # Create backend client if callback URL provided
    backend_client: BackendClient | None = None
    if callback_url:
        backend_client = BackendClient(callback_url)

    try:
        # Build overlay config
        overlay_config = OverlayConfig()
        if overlays:
            overlay_config = OverlayConfig(
                enable_intro=overlays.enable_intro,
                enable_outro=overlays.enable_outro,
                enable_step_labels=overlays.enable_step_labels,
                enable_progress_bar=overlays.enable_progress_bar,
                enable_captions=overlays.enable_captions,
                use_site_colors=overlays.use_site_colors,
                intro_title=overlays.intro_title,
                intro_subtitle=overlays.intro_subtitle,
                outro_title=overlays.outro_title,
                outro_subtitle=overlays.outro_subtitle,
                accent_color=overlays.accent_color,
                background_color=overlays.background_color,
                text_color=overlays.text_color,
            )

        # Create job config
        config = VideoJobConfig(
            url=url,
            goal=goal,
            voice_id=voice_id,
            resolution="1080p",
            cookies=cookies,
            max_shots=max_shots,
            overlays=overlay_config,
        )

        # Create job (use provided ID from backend)
        job = VideoJob(id=job_id, config=config)

        # Create workflow with backend client for callbacks
        workflow = VideoGenerationWorkflow(backend_client=backend_client)
        await workflow.run(job)

        # Report completion
        if backend_client and job.video_url:
            await backend_client.report_complete(
                job_id=job_id,
                video_url=job.video_url,
                duration_seconds=job.duration_seconds or 0,
            )

        logger.info(f"Backend job {job_id} completed successfully")

    except Exception as e:
        logger.error(f"Backend job {job_id} failed: {e}")
        if backend_client:
            await backend_client.report_failure(job_id, str(e))
    finally:
        if backend_client:
            await backend_client.close()


@app.post("/api/process-video", response_model=ProcessVideoResponse)
async def process_video(
    request: ProcessVideoRequest,
    background_tasks: BackgroundTasks,
):
    """Process a full video job (called by neatix-video-backend).

    This endpoint receives job details from the backend and processes
    the entire video generation workflow, reporting progress via callbacks.

    Args:
        request: Video processing request with job details
        background_tasks: FastAPI background tasks

    Returns:
        Acknowledgment that processing has started
    """
    logger.info(f"Received job {request.job_id} from backend for URL: {request.url}")

    # Start processing in background
    background_tasks.add_task(
        process_video_with_callbacks,
        job_id=request.job_id,
        url=request.url,
        goal=request.goal,
        voice_id=request.voice_id,
        max_shots=request.max_shots,
        cookies=request.cookies,
        callback_url=request.callback_url,
        overlays=request.overlays,
    )

    return ProcessVideoResponse(
        job_id=request.job_id,
        status="processing",
        message="Video generation started",
    )


class BoundingBoxInput(BaseModel):
    """Bounding box for CDP element."""

    x: float
    y: float
    width: float
    height: float


class CDPElementInput(BaseModel):
    """CDP element input from backend."""

    id: str
    backend_node_id: int = Field(alias="backendNodeId")
    name: str
    role: str
    tag_name: str = Field(alias="tagName")
    bounding_box: BoundingBoxInput | None = Field(default=None, alias="boundingBox")
    landmark: str | None = None
    selector: str | None = None

    model_config = {"populate_by_name": True}


class SiteModelInput(BaseModel):
    """Site model input from backend with CDP element data."""

    url: str
    title: str = ""
    description: str = ""
    main_content: str = ""
    headings: list[str] = []
    links: list[dict] = []
    buttons: list[dict] = []
    forms: list[dict] = []
    images: list[dict] = []
    # CDP-extracted elements with stable IDs and coordinates
    elements: list[dict] | None = None


class PlanShotsRequest(BaseModel):
    """Request for shot planning only."""

    job_id: str = Field(..., description="Job ID")
    site_model: SiteModelInput = Field(..., description="Site model from browser")
    goal: str = Field(..., description="User's goal")
    max_shots: int = Field(default=20, ge=1, le=50, description="Max shots")


@app.post("/api/plan-shots")
async def plan_shots(request: PlanShotsRequest):
    """Plan video shots from site model (called by backend).

    Accepts CDP-extracted elements with bounding boxes for coordinate-based execution.
    Returns shots with coordinates when available, falling back to selectors.
    """
    from video_ai.models.site_model import SiteElement, SiteModel, SitePage
    from video_ai.services.shot_planner import ShotPlanner

    logger.info(f"Planning shots for job {request.job_id}")

    try:
        # Build CDP element lookup for coordinate retrieval
        # Maps element ID -> CDP element data
        cdp_elements_by_id: dict[str, dict] = {}
        if request.site_model.elements:
            for el in request.site_model.elements:
                cdp_elements_by_id[el.get("id", "")] = el
            logger.info(f"Using {len(cdp_elements_by_id)} CDP elements with coordinates")

        # Build a SiteModel from input
        elements = []

        # Use CDP elements if available, otherwise fall back to links/buttons
        if request.site_model.elements:
            for el in request.site_model.elements:
                el_id = el.get("id", "")
                elements.append(SiteElement(
                    id=el_id,
                    name=el.get("name", ""),
                    role=el.get("role", "button"),
                    locator=el.get("selector", ""),
                    page_url=request.site_model.url,
                ))
        else:
            # Fallback: Convert links to elements
            for i, link in enumerate(request.site_model.links):
                link_text = link.get("text", "").replace('"', '\\"')
                el_data = link.get("element", {})
                el_id = el_data.get("id", f"link_{i}")
                elements.append(SiteElement(
                    id=el_id,
                    name=link.get("text", ""),
                    role="link",
                    locator=el_data.get("selector") or f'a:has-text("{link_text}")',
                    page_url=request.site_model.url,
                ))
                # Store CDP data if available
                if el_data:
                    cdp_elements_by_id[el_id] = el_data

            # Fallback: Convert buttons to elements
            for i, btn in enumerate(request.site_model.buttons):
                btn_text = btn.get("text", "").replace('"', '\\"')
                el_data = btn.get("element", {})
                el_id = el_data.get("id", f"btn_{i}")
                selector = el_data.get("selector") or btn.get("selector") or f'button:has-text("{btn_text}")'
                elements.append(SiteElement(
                    id=el_id,
                    name=btn.get("text", ""),
                    role="button",
                    locator=selector,
                    page_url=request.site_model.url,
                ))
                # Store CDP data if available
                if el_data:
                    cdp_elements_by_id[el_id] = el_data

        page = SitePage(
            url=request.site_model.url,
            title=request.site_model.title,
            elements=elements,
        )

        site_model = SiteModel(
            base_url=request.site_model.url,
            pages=[page],
        )
        site_model.build_registry()

        # Plan shots
        planner = ShotPlanner()
        shot_plan = await planner.plan(
            site_model=site_model,
            goal=request.goal,
            max_shots=request.max_shots,
        )

        logger.info(f"Planned {len(shot_plan.shots)} shots for job {request.job_id}")

        # Transform shots to match backend's expected format
        # Include coordinates when CDP bounding boxes are available
        shots_for_backend = []
        for shot in shot_plan.shots:
            actions_for_backend = []
            for action in shot.actions:
                # Look up element data
                selector = None
                coordinates = None
                backend_node_id = None

                if action.element_id:
                    # First check CDP elements for coordinates
                    cdp_el = cdp_elements_by_id.get(action.element_id)
                    if cdp_el:
                        # Get bounding box for coordinates
                        bbox = cdp_el.get("boundingBox")
                        if bbox:
                            # Calculate center point
                            coordinates = {
                                "x": int(bbox.get("x", 0) + bbox.get("width", 0) / 2),
                                "y": int(bbox.get("y", 0) + bbox.get("height", 0) / 2),
                            }
                        backend_node_id = cdp_el.get("backendNodeId")
                        selector = cdp_el.get("selector")
                    else:
                        # Fall back to site_model element
                        element = site_model.get_element(action.element_id)
                        if element:
                            selector = element.locator
                        else:
                            selector = action.element_id

                action_data = {
                    "type": action.type.value if hasattr(action.type, "value") else action.type,
                    "selector": selector,
                    "value": action.value,
                    "duration": action.duration_ms,
                }

                # Add CDP data if available (preferred execution path)
                if coordinates:
                    action_data["coordinates"] = coordinates
                if backend_node_id:
                    action_data["backendNodeId"] = backend_node_id

                actions_for_backend.append(action_data)

            shots_for_backend.append({
                "id": f"shot_{shot.sequence}",
                "name": shot.description,
                "description": shot.description,
                "url": shot.page_url,
                "actions": actions_for_backend,
                "narration": "",
                "duration": shot.duration_ms / 1000,
                "trackElements": [],
            })

        # Log coordinate usage
        actions_with_coords = sum(
            1 for s in shots_for_backend
            for a in s["actions"]
            if a.get("coordinates")
        )
        total_actions = sum(len(s["actions"]) for s in shots_for_backend)
        logger.info(f"Actions with coordinates: {actions_with_coords}/{total_actions}")

        return {
            "job_id": request.job_id,
            "shots": shots_for_backend,
            "totalDuration": shot_plan.total_duration_ms / 1000,
            "theme": shot_plan.summary,
        }

    except Exception as e:
        logger.error(f"Shot planning failed for job {request.job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


class NarrationSegmentInput(BaseModel):
    """Narration segment input."""

    shot_id: str = Field(alias="shotId")
    text: str
    duration: float
    emphasis: list[str] = []

    class Config:
        populate_by_name = True


class GenerateNarrationRequest(BaseModel):
    """Request for narration generation only."""

    job_id: str
    shots: list[dict]
    goal: str
    voice_style: str | None = None


NARRATION_GENERATOR_PROMPT = """You are a professional voiceover scriptwriter for product demo videos.

Given a shot plan, write natural, engaging narration for each shot.

## CRITICAL: Duration Constraints
- Each shot has a duration in seconds shown in parentheses
- You MUST respect the max words limit for each shot
- At 180 words/minute speaking rate: 1 second ≈ 3 words
- Example: A 3.0s shot can have max ~9 words

## Guidelines
- Use active voice and present tense
- Sound natural, not robotic
- Explain what's happening and why it matters
- Be concise - shorter is better
- Avoid filler words

The narration must fit within the shot's duration when spoken at normal pace.
"""


@app.post("/api/generate-narration")
async def generate_narration(request: GenerateNarrationRequest):
    """Generate narration script from shots (called by backend)."""
    from video_ai.models.agent_results import NarrationScriptResult
    from video_ai.models.narration import NarrationScript, NarrationSegment
    from video_ai.utils.pydantic_agent import create_agent, run_with_retry

    logger.info(f"Generating narration for job {request.job_id}")

    try:
        # Create narration agent
        agent = create_agent(
            result_type=NarrationScriptResult,
            system_prompt=NARRATION_GENERATOR_PROMPT,
            reasoning_effort="low",
        )

        # Build shots description with word limits
        shots_desc = "\n".join([
            f"Shot {i}: {shot.get('description', '')} "
            f"({shot.get('duration', 3):.1f}s, max ~{int(shot.get('duration', 3) * 3)} words)"
            for i, shot in enumerate(request.shots, 1)
        ])

        prompt = f"""Write narration for this product demo video:

**Goal:** {request.goal}

**Shots:**
{shots_desc}

IMPORTANT: Each shot has a duration and max word count. At ~180 words/minute (3 words/second),
you MUST stay within the word limits to avoid audio overlapping into the next shot.
"""

        result = await run_with_retry(agent, prompt)

        # Build narration script
        script = NarrationScript(
            job_id=request.job_id,
            voice_id="alloy",
        )

        for seg_result in result.segments:
            segment = NarrationSegment.from_text(
                shot_sequence=seg_result.shot_sequence,
                text=seg_result.text,
            )
            script.add_segment(segment)

        logger.info(f"Generated {len(script.segments)} narration segments")

        return {
            "job_id": request.job_id,
            "segments": [
                {
                    "shotId": f"shot_{seg.shot_sequence}",
                    "text": seg.text,
                    "duration": seg.duration_ms / 1000,
                    "emphasis": [],  # Not supported in current model
                }
                for seg in script.segments
            ],
            "totalDuration": script.total_duration_ms / 1000,
            "voice": script.voice_id,
        }

    except Exception as e:
        logger.error(f"Narration generation failed for job {request.job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


class NarrationScriptInput(BaseModel):
    """Narration script input for audio synthesis."""

    segments: list[dict]
    total_duration: float = Field(alias="totalDuration")
    voice: str = "alloy"

    model_config = {"populate_by_name": True}


# ==================== Edit Job Models ====================


class ProcessEditRequest(BaseModel):
    """Request from backend to process an edit job."""

    edit_job_id: str = Field(..., description="Edit job ID from backend database")
    callback_url: str | None = Field(default=None, description="URL to report progress")


class SynthesizeAudioRequest(BaseModel):
    """Request for audio synthesis only."""

    job_id: str
    narration_script: NarrationScriptInput
    voice_id: str = "alloy"


@app.post("/api/synthesize-audio")
async def synthesize_audio(request: SynthesizeAudioRequest):
    """Synthesize audio from narration script (called by backend)."""
    from video_ai.models.narration import NarrationScript, NarrationSegment
    from video_ai.services.tts_service import TTSService

    logger.info(f"Synthesizing audio for job {request.job_id}")

    try:
        # Build NarrationScript from input
        script = NarrationScript(
            job_id=request.job_id,
            voice_id=request.voice_id,
        )

        for seg in request.narration_script.segments:
            shot_id = seg.get("shotId", "shot_1")
            try:
                sequence = int(shot_id.split("_")[1])
            except (IndexError, ValueError):
                sequence = 1

            # Use from_text to auto-calculate duration and word count
            segment = NarrationSegment.from_text(
                shot_sequence=sequence,
                text=seg.get("text", ""),
            )
            script.add_segment(segment)

        # Synthesize audio using synthesize_script (not synthesize_all)
        tts = TTSService(voice_id=request.voice_id)
        await tts.synthesize_script(script, request.job_id)

        logger.info(f"Synthesized {len(script.segments)} audio segments")

        # Build audio URL for backend to download
        # Use localhost if host is 0.0.0.0 (for local dev), otherwise use configured host
        audio_host = "localhost" if settings.host == "0.0.0.0" else settings.host
        ai_base_url = f"http://{audio_host}:{settings.port}"
        combined_audio_url = f"{ai_base_url}/audio/{request.job_id}/combined.mp3"

        return {
            "job_id": request.job_id,
            "segments": [
                {
                    "shotId": f"shot_{seg.shot_sequence}",
                    "audioUrl": f"{ai_base_url}/audio/{request.job_id}/segment_{seg.shot_sequence:03d}.mp3",
                    "duration": seg.duration_ms / 1000,
                }
                for seg in script.segments
            ],
            "combinedAudioUrl": combined_audio_url,
            "totalDuration": script.total_duration_ms / 1000,
        }

    except Exception as e:
        logger.error(f"Audio synthesis failed for job {request.job_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e)) from e


# ==================== Edit Job Endpoints ====================


async def process_edit_with_callbacks(
    edit_job_id: str,
    callback_url: str | None,
) -> None:
    """Process an edit job and report progress to backend via callbacks."""
    from video_ai.services.backend_client import BackendClient
    from video_ai.workflows.shot_edit_workflow import ShotEditWorkflow

    # Create backend client if callback URL provided
    backend_client: BackendClient | None = None
    if callback_url:
        backend_client = BackendClient(callback_url)

    try:
        # Create and run edit workflow
        workflow = ShotEditWorkflow(backend_client=backend_client)
        video_url = await workflow.run(edit_job_id)

        if video_url:
            logger.info(f"Edit job {edit_job_id} completed: {video_url}")
        else:
            logger.error(f"Edit job {edit_job_id} failed")

    except Exception as e:
        logger.error(f"Edit job {edit_job_id} failed: {e}")
        if backend_client:
            await backend_client.report_edit_failure(edit_job_id, str(e))
    finally:
        if backend_client:
            await backend_client.close()


@app.post("/api/process-edit")
async def process_edit(
    request: ProcessEditRequest,
    background_tasks: BackgroundTasks,
):
    """Process an edit job (called by neatix-video-backend).

    This endpoint receives an edit job ID and processes the changes,
    reporting progress via callbacks to the backend.

    Args:
        request: Edit job processing request
        background_tasks: FastAPI background tasks

    Returns:
        Acknowledgment that processing has started
    """
    logger.info(f"Received edit job {request.edit_job_id} from backend")

    # Start processing in background
    background_tasks.add_task(
        process_edit_with_callbacks,
        edit_job_id=request.edit_job_id,
        callback_url=request.callback_url,
    )

    return {
        "editJobId": request.edit_job_id,
        "status": "processing",
        "message": "Edit job processing started",
    }


# ==================== Server Runner ====================


def run_server():
    """Run the FastAPI server."""
    uvicorn.run(
        "video_ai.api.server:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
