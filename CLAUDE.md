# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**neatix-video** is an AI-powered demo video generation service. Users provide a URL and describe what they want to demonstrate, and the service automatically creates an MP4 video with AI-generated narration.

**Tech Stack**: LangGraph (workflow orchestration) + PydanticAI (type-safe LLM) + Playwright (browser) + FFmpeg (video) + OpenAI TTS (voiceover)

This is a **standalone service** that runs independently from other neatix services (neatix-ai, neatix-backend, neatix-web). It shares no code with them but follows similar patterns.

## Development Commands

### Running the Service

```bash
# Install dependencies
uv sync --all-extras

# Install Playwright browsers (required once)
uv run playwright install chromium

# Development mode (with auto-reload)
uv run video-generator-dev

# Production mode
uv run video-generator
```

The service starts on `http://localhost:8002` by default.

### Testing

```bash
# Run all tests
uv run python -m pytest

# Run with coverage
uv run python -m pytest --cov=video_generator

# Run specific test
uv run python -m pytest tests/unit/test_models.py -v
```

### Code Quality

```bash
# Linting
uv run ruff check .

# Auto-fix
uv run ruff check . --fix

# Type checking
uv run mypy src/video_generator

# Format
uv run black src/ tests/
```

### Docker

```bash
# Build and run
docker-compose up --build

# With Redis (for job queue)
docker-compose --profile with-redis up --build
```

## Architecture

### Video Generation Workflow (LangGraph)

```
plan_video_script (AI plans shots)
        │
        ▼
execute_shots (Playwright captures frames)
        │
        ▼
add_cinematography (zoom/highlights)
        │
        ▼
apply_overlays (title cards, step labels, etc.)
        │
        ▼
generate_narration (AI writes script)
        │
        ▼
synthesize_audio (OpenAI TTS)
        │
        ▼
render_video (FFmpeg assembly)
        │
        ▼
upload_to_gcs (signed URL)
```

### Project Structure

```
neatix-video/
├── pyproject.toml              # Dependencies (uv)
├── Dockerfile                  # Container config
├── docker-compose.yaml         # Local development
├── .env.example                # Environment template
├── CLAUDE.md                   # This file
│
└── src/video_generator/
    ├── main.py                 # Entry point
    │
    ├── api/
    │   └── server.py           # FastAPI + endpoints
    │
    ├── config/
    │   └── settings.py         # Pydantic Settings
    │
    ├── models/
    │   ├── video_job.py        # VideoJob, VideoJobConfig
    │   ├── shot.py             # Shot, ShotAction, CapturedFrame
    │   └── narration.py        # NarrationScript, NarrationSegment
    │
    ├── workflows/              # (Phase 3+)
    │   └── video_generation.py # LangGraph workflow
    │
    ├── services/
    │   ├── gcs_storage.py      # GCS upload + signed URLs
    │   ├── browser_service.py  # Playwright pool
    │   ├── frame_capture.py    # Screenshot service
    │   ├── cinematography.py   # Zoom, highlights, cursor
    │   ├── overlay_service.py  # Title cards, step labels, captions
    │   ├── tts_service.py      # OpenAI TTS
    │   └── video_renderer.py   # FFmpeg assembly
    │
    ├── templates/              # HTML/CSS overlay templates
    │   ├── title_card.html     # Intro slide
    │   ├── step_label.html     # Step number badge
    │   ├── lower_third.html    # Info bar
    │   ├── side_panel.html     # Split-screen panel
    │   ├── caption.html        # Subtitles
    │   ├── callout.html        # Arrow + label
    │   ├── progress_bar.html   # Video progress
    │   └── outro_card.html     # Closing slide
    │
    ├── utils/
    │   ├── logger.py           # Rich logging
    │   └── logfire_config.py   # Observability
    │
    └── storage/                # (Phase 7)
        └── job_store.py        # Redis job persistence
```

## Key API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/api/videos/generate` | Start video generation |
| GET | `/api/videos/{job_id}` | Get job status |
| GET | `/api/videos` | List jobs (paginated) |
| DELETE | `/api/videos/{job_id}` | Cancel job |

### POST /api/videos/generate

```json
{
  "url": "https://app.example.com",
  "goal": "Show how to create a new project",
  "voice_id": "alloy",
  "resolution": "1080p",
  "cookies": [{"name": "session", "value": "..."}],
  "overlays": {
    "enable_intro": true,
    "enable_outro": true,
    "enable_step_labels": true,
    "enable_progress_bar": false,
    "intro_title": "Custom Title",
    "intro_subtitle": "Custom Subtitle",
    "accent_color": "#10B981"
  }
}
```

### Response

```json
{
  "job_id": "vid_1234567890",
  "status": "pending",
  "progress": 0,
  "video_url": null,
  "created_at": "2024-01-15T10:30:00Z"
}
```

## Key Data Models

### VideoJob

Main job state model tracking the entire video generation process.

```python
class VideoJob(BaseModel):
    id: str
    config: VideoJobConfig
    status: VideoJobStatus  # pending|planning|capturing|rendering|completed|failed
    progress: int  # 0-100
    shot_list: list[Shot] | None
    narration_script: NarrationScript | None
    video_url: str | None  # Final signed GCS URL
```

### Shot

Represents a single recording segment with actions and effects.

```python
class Shot(BaseModel):
    sequence: int
    description: str
    url: str
    actions: list[ShotAction]  # click, type, scroll, hover
    duration_ms: int
    effects: CinematographyEffect | None
    frames: list[CapturedFrame]
```

### NarrationScript

Complete voiceover script with timing information.

```python
class NarrationScript(BaseModel):
    job_id: str
    segments: list[NarrationSegment]
    voice_id: str
    total_duration_ms: int
    combined_audio_path: str | None
```

## Environment Variables

All environment variables are prefixed with `VIDEO_` to avoid conflicts with other tools (e.g., npm's DEBUG variable).

```bash
# Required
VIDEO_OPENAI_API_KEY=sk-...           # For planning, narration, TTS
VIDEO_GCS_PROJECT_ID=your-project     # GCS project
VIDEO_GCS_BUCKET_NAME=neatix-videos   # Video storage bucket
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json

# Server
VIDEO_HOST=0.0.0.0
VIDEO_PORT=8002
VIDEO_DEBUG=true
VIDEO_LOG_LEVEL=INFO
VIDEO_NODE_ENV=development

# TTS
VIDEO_TTS_VOICE_ID=alloy              # alloy|echo|fable|onyx|nova|shimmer

# Video
VIDEO_VIDEO_RESOLUTION=1080p          # 720p|1080p
VIDEO_VIDEO_FPS=30

# Job Queue (optional - falls back to in-memory if not set)
VIDEO_REDIS_URL=redis://localhost:6379/0
VIDEO_REDIS_JOB_TTL=86400             # Job data TTL in seconds (default: 24h)

# Observability (optional)
VIDEO_LOGFIRE_TOKEN=...
VIDEO_LOGFIRE_PROJECT=neatix-video
```

## Implementation Status

### Phase 1: Core Infrastructure ✅
- [x] Project scaffolding (pyproject.toml, directory structure)
- [x] Pydantic Settings (config/settings.py)
- [x] FastAPI server with lifespan (api/server.py)
- [x] Data models (models/*.py)
- [x] GCS storage service (services/gcs_storage.py)
- [x] Logfire observability (utils/logfire_config.py)
- [x] Docker configuration (Dockerfile, docker-compose.yaml)

### Phase 2: Browser & Capture ✅
- [x] Browser service with Playwright pool (services/browser_service.py)
- [x] Frame capture service (services/frame_capture.py)
- [x] Action execution - click, type, scroll, hover, wait, navigate
- [x] Cookie injection for authentication
- [x] Page content extraction for AI analysis

### Phase 3: AI Planning Workflow ✅
- [x] PydanticAI agent factory (utils/pydantic_agent.py)
- [x] Shot planning with GPT-4o (workflows/video_generation.py)
- [x] Page analysis for interactive elements
- [x] Natural language action parsing
- [x] Agent result models (models/agent_results.py)

### Phase 4: Narration & TTS ✅
- [x] Narration generation via AI (workflows/video_generation.py)
- [x] OpenAI TTS integration (services/tts_service.py)
- [x] Audio segment synthesis
- [x] Audio file concatenation with FFmpeg

### Phase 5: Video Rendering ✅
- [x] FFmpeg service (services/video_renderer.py)
- [x] Frame sequence to video assembly
- [x] Audio overlay with synchronization
- [x] Resolution handling (720p/1080p)

### Phase 6: Cinematography ✅
- [x] Zoom effects with Pillow (services/cinematography.py)
- [x] Element highlighting with glow effects
- [x] Cursor animation overlay
- [x] Fade in/out transitions

### Phase 7: Job Queue ✅
- [x] Background task processing with FastAPI
- [x] Progress tracking per job
- [x] Redis job persistence with TTL support
- [x] In-memory fallback for development
- [x] Job store abstraction (JobStore interface)

### Phase 8: Testing & Deploy ✅
- [x] Dockerfile ready
- [x] docker-compose.yaml ready
- [x] Unit tests for models (25+ tests)
- [x] Unit tests for services (TTS, GCS, Video Renderer, Cinematography)
- [x] Unit tests for job store (In-memory + Redis)
- [x] Integration tests for API endpoints (20+ tests)
- [ ] Cloud Run deployment (infrastructure)
- [ ] Production configuration (pending deployment)

## Patterns & Conventions

### Service Pattern

Services are stateless classes initialized with settings:

```python
class MyService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
```

### Workflow Node Pattern

LangGraph nodes are async functions that transform state:

```python
@instrument_workflow("my_node")
async def _my_node(self, state: GraphState) -> GraphState:
    job = state["job"]
    job.update_status(VideoJobStatus.PROCESSING, progress=50)

    # Do work...

    state["next"] = "next_node"
    return state
```

### Error Handling

Jobs should never crash - capture errors in the job state:

```python
try:
    result = await do_something()
except Exception as e:
    job.fail(f"Failed: {e}")
    state["next"] = "error"
```

## Troubleshooting

### Playwright Issues

```bash
# Reinstall browsers
uv run playwright install chromium

# Debug mode (show browser)
PLAYWRIGHT_HEADLESS=false uv run video-generator-dev
```

### FFmpeg Issues

```bash
# Verify FFmpeg is installed
ffmpeg -version

# On macOS
brew install ffmpeg

# On Ubuntu
apt-get install ffmpeg
```

### GCS Permission Issues

```bash
# Set credentials
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json

# Verify access
gsutil ls gs://your-bucket-name
```

## Cost Estimate (per 5-min video)

| Component | Cost |
|-----------|------|
| GPT-4o (planning + narration) | ~$0.10 |
| OpenAI TTS (~750 words) | ~$0.06 |
| Compute (Playwright + FFmpeg) | ~$0.02 |
| GCS Storage + Egress | ~$0.01 |
| **Total** | **~$0.19** |

## Job Storage

The service supports two storage backends for job persistence:

### In-Memory (Default for Development)
```bash
# No REDIS_URL set - uses in-memory storage
uv run video-generator-dev
```
- Jobs are stored in memory
- Lost on service restart
- Good for development and testing

### Redis (Recommended for Production)
```bash
# Start Redis
docker run -d --name video-redis -p 6379:6379 redis:7-alpine

# Set REDIS_URL in .env
REDIS_URL=redis://localhost:6379/0
REDIS_JOB_TTL=86400  # 24 hours

# Start service
uv run video-generator
```
- Jobs persist across restarts
- Automatic TTL expiration (default: 24 hours)
- Uses SCAN for safe key iteration

## Important Notes

- **Standalone service**: Does not share code with neatix-ai or neatix-backend
- **Package manager**: Always use `uv` (not pip)
- **Browser**: Playwright requires Chromium - install with `playwright install chromium`
- **Video**: Requires FFmpeg installed on system
- **Storage**: All videos uploaded to GCS with 24-hour signed URLs
- **Job persistence**: Redis for production, in-memory for development
