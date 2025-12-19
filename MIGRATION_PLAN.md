# Migration Plan: neatix-video → neatix-video-ai

## Overview

**Goal**: Replace the minimal `neatix-video-ai` with the feature-rich `neatix-video`, making it work with `neatix-video-backend` as the orchestrator.

**Result**:
- `neatix-video-backend` (Node.js) → Database, Auth, Browser orchestration
- `neatix-video-ai` (Python) → AI planning, Site analysis, Narration, TTS, Video rendering

---

## Current State

### neatix-video (to become neatix-video-ai)
- **36 files, ~11,768 lines**
- Full LangGraph workflow
- CDP-based element extraction
- Site analyzer, Shot executor, Cinematography
- Overlay service, Brand color extraction
- TTS, Video renderer, GCS storage
- **Problem**: No database, no auth, standalone mode only

### neatix-video-ai (to be replaced)
- **17 files, ~1,719 lines**
- Minimal: Shot planner, Narration generator, TTS
- Stateless API endpoints
- **Problem**: Missing 80% of features

### neatix-video-backend (unchanged)
- PostgreSQL with Prisma
- Firebase auth
- Stores: User, VideoJob (with siteModel, shotPlan, narrationScript as JSONB)
- Browser service for page extraction (to be deprecated)
- Calls neatix-video-ai for AI operations

---

## Migration Phases

### Phase 1: Rename and Restructure (Day 1)

#### 1.1 Backup current neatix-video-ai
```bash
mv neatix-video-ai neatix-video-ai-old
```

#### 1.2 Copy neatix-video to neatix-video-ai
```bash
cp -r neatix-video neatix-video-ai
```

#### 1.3 Update package name
- Rename `video_generator` → `video_ai` in:
  - `pyproject.toml`
  - `src/video_generator/` → `src/video_ai/`
  - All imports throughout the codebase

#### 1.4 Update pyproject.toml
```toml
[project]
name = "neatix-video-ai"
description = "AI service for video generation"

[project.scripts]
video-ai = "video_ai.main:run_server"
video-ai-dev = "video_ai.main:run_dev"

[tool.hatch.build.targets.wheel]
packages = ["src/video_ai"]
```

---

### Phase 2: Add Backend Integration API (Day 1-2)

The backend expects these endpoints. Add them to `api/server.py`:

#### 2.1 Endpoints to ADD (backend compatibility)

```python
# POST /api/plan-shots - Called by backend
@app.post("/api/plan-shots")
async def plan_shots(request: PlanShotsRequest):
    """Plan shots from site model (called by backend)."""
    # Use existing ShotPlanner service
    pass

# POST /api/generate-narration - Called by backend
@app.post("/api/generate-narration")
async def generate_narration(request: GenerateNarrationRequest):
    """Generate narration from shots (called by backend)."""
    # Use existing services
    pass

# POST /api/synthesize-audio - Called by backend
@app.post("/api/synthesize-audio")
async def synthesize_audio(request: SynthesizeAudioRequest):
    """Synthesize TTS audio (called by backend)."""
    # Use existing TTSService
    pass
```

#### 2.2 Endpoints to KEEP (standalone mode)

```python
# POST /api/videos/generate - Standalone mode
# GET /api/videos/{job_id} - Standalone mode
# GET /api/videos/{job_id}/shots - Debug endpoint
# GET /api/videos/{job_id}/shots/{shot_sequence} - Debug endpoint
```

#### 2.3 NEW: Full workflow endpoint for backend

```python
# POST /api/process-video - Full workflow (NEW)
@app.post("/api/process-video")
async def process_video(request: ProcessVideoRequest):
    """
    Full video generation workflow.
    Called by backend with job config.
    Reports progress via callbacks.
    """
    # 1. Analyze site (CDP extraction)
    # 2. Plan shots
    # 3. Execute shots (capture frames)
    # 4. Apply cinematography
    # 5. Generate narration
    # 6. Synthesize audio
    # 7. Render video
    # 8. Upload to GCS
    # 9. Return video URL
    pass
```

---

### Phase 3: Add Callback System (Day 2)

Backend needs progress updates. Add callback reporting:

#### 3.1 Callback client

```python
# services/backend_client.py
class BackendClient:
    def __init__(self, backend_url: str):
        self.backend_url = backend_url

    async def report_progress(self, job_id: str, status: str, progress: int, step: str):
        await httpx.post(f"{self.backend_url}/internal/jobs/{job_id}/progress", json={
            "status": status,
            "progress": progress,
            "currentStep": step
        })

    async def report_shot_plan(self, job_id: str, shot_plan: dict):
        await httpx.post(f"{self.backend_url}/internal/jobs/{job_id}/shot-plan", json={
            "shotPlan": shot_plan
        })

    async def report_complete(self, job_id: str, video_url: str, duration: float):
        await httpx.post(f"{self.backend_url}/internal/jobs/{job_id}/complete", json={
            "videoUrl": video_url,
            "durationSeconds": duration
        })

    async def report_failure(self, job_id: str, error: str):
        await httpx.post(f"{self.backend_url}/internal/jobs/{job_id}/fail", json={
            "error": error
        })
```

#### 3.2 Integrate callbacks into workflow

```python
# In video_generation.py workflow
async def _analyze_site(self, state: GraphState) -> GraphState:
    job = state["job"]

    # Report progress to backend if callback URL provided
    if state.get("callback_url"):
        await self.backend_client.report_progress(
            job.id, "ANALYZING", 10, "Analyzing website"
        )

    # ... existing code ...
```

---

### Phase 4: Remove Standalone Storage (Day 2-3)

Since backend handles storage, simplify neatix-video-ai:

#### 4.1 Remove job store
- Delete `storage/job_store.py`
- Remove Redis dependency from `pyproject.toml`
- Remove job store initialization from `api/server.py`

#### 4.2 Keep in-memory for standalone mode (optional)
- If you want standalone mode to still work, keep a simple in-memory dict
- But mark it as "development only"

---

### Phase 5: Update Backend to Use Full Workflow (Day 3)

#### 5.1 Simplify neatix-video-backend

The backend currently has these services that DUPLICATE neatix-video-ai:
- `browser.service.ts` → **Remove** (use AI service)
- `frame-capture.service.ts` → **Remove** (use AI service)
- `cinematography.service.ts` → **Remove** (use AI service)
- `video-renderer.service.ts` → **Remove** (use AI service)

Keep only:
- `video.service.ts` → Orchestration + DB
- `video-ai.client.ts` → Call AI service
- `gcs-storage.service.ts` → May keep for direct uploads

#### 5.2 Update video.service.ts

```typescript
async processVideoJob(jobId: string): Promise<void> {
  const job = await this.getJob(jobId);

  // Instead of doing everything here, call AI service
  await this.videoAIClient.processFullVideo({
    jobId: job.id,
    url: job.url,
    goal: job.goal,
    voiceId: job.voiceId,
    cookies: job.cookies,
    maxShots: job.maxShots,
    callbackUrl: `${process.env.SERVICE_URL}/internal`,
  });

  // AI service will call back with progress and final result
}
```

#### 5.3 Update video-ai.client.ts

```typescript
async processFullVideo(request: ProcessVideoRequest): Promise<void> {
  // Fire and forget - AI service will callback with results
  await this.request('/api/process-video', request);
}
```

---

### Phase 6: Testing (Day 3-4)

#### 6.1 Test standalone mode
```bash
cd neatix-video-ai
uv run video-ai-dev

# Test standalone generation
curl -X POST http://localhost:8002/api/videos/generate \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "goal": "Show the homepage"}'
```

#### 6.2 Test with backend
```bash
# Terminal 1: Backend
cd neatix-video-backend
npm run dev

# Terminal 2: AI Service
cd neatix-video-ai
uv run video-ai-dev

# Terminal 3: Test via backend
curl -X POST http://localhost:3003/api/videos/generate \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://example.com", "goal": "Show the homepage"}'
```

#### 6.3 Test debug endpoints
```bash
# Get shot-by-shot breakdown
curl http://localhost:8002/api/videos/{job_id}/shots

# Get specific shot detail
curl http://localhost:8002/api/videos/{job_id}/shots/1
```

---

### Phase 7: Cleanup (Day 4)

#### 7.1 Delete old neatix-video-ai-old
```bash
rm -rf neatix-video-ai-old
```

#### 7.2 Delete neatix-video (now moved to neatix-video-ai)
```bash
rm -rf neatix-video
```

#### 7.3 Update docker-compose files
- Update service names
- Update port mappings
- Update environment variables

#### 7.4 Update CI/CD
- Update build scripts
- Update deployment configs

---

## File Mapping

### What moves from neatix-video → neatix-video-ai

| Source | Destination | Notes |
|--------|-------------|-------|
| `src/video_generator/` | `src/video_ai/` | Rename package |
| `services/site_analyzer.py` | `services/site_analyzer.py` | Keep |
| `services/cdp_service.py` | `services/cdp_service.py` | Keep (new!) |
| `services/shot_planner.py` | `services/shot_planner.py` | Keep |
| `services/shot_executor.py` | `services/shot_executor.py` | Keep |
| `services/cinematography.py` | `services/cinematography.py` | Keep |
| `services/overlay_service.py` | `services/overlay_service.py` | Keep |
| `services/tts_service.py` | `services/tts_service.py` | Keep |
| `services/video_renderer.py` | `services/video_renderer.py` | Keep |
| `services/gcs_storage.py` | `services/gcs_storage.py` | Keep |
| `workflows/video_generation.py` | `workflows/video_generation.py` | Keep |
| `models/*.py` | `models/*.py` | Keep all |
| `storage/job_store.py` | DELETE | Backend handles storage |

### What to ADD to neatix-video-ai

| File | Purpose |
|------|---------|
| `services/backend_client.py` | NEW - Callback to backend |
| `api/backend_endpoints.py` | NEW - Endpoints backend expects |

---

## Environment Variables

### neatix-video-ai (.env)
```bash
# Server
VIDEO_HOST=0.0.0.0
VIDEO_PORT=8002
VIDEO_DEBUG=true
VIDEO_LOG_LEVEL=INFO

# AI
VIDEO_OPENAI_API_KEY=sk-...
VIDEO_DEFAULT_LLM_MODEL=gpt-4o

# TTS
VIDEO_TTS_VOICE_ID=alloy

# GCS (for video upload)
VIDEO_GCS_PROJECT_ID=neatix-production
VIDEO_GCS_BUCKET_NAME=neatix-videos
GOOGLE_APPLICATION_CREDENTIALS=/path/to/sa.json

# Backend integration (optional - for callback mode)
VIDEO_BACKEND_URL=http://localhost:3003

# Observability
VIDEO_LOGFIRE_TOKEN=...
```

### neatix-video-backend (.env)
```bash
# AI Service
VIDEO_AI_URL=http://localhost:8002

# Database
DATABASE_URL=postgresql://...

# Firebase
FIREBASE_PROJECT_ID=...
```

---

## API Contract

### Standalone Mode (neatix-video-ai only)

```
POST /api/videos/generate
  → Returns job_id
  → Processes internally
  → Poll GET /api/videos/{job_id} for status

GET /api/videos/{job_id}
  → Returns status, progress, video_url

GET /api/videos/{job_id}/shots
  → Returns shot-by-shot debug info
```

### Backend Mode (neatix-video-backend + neatix-video-ai)

```
Backend calls:
  POST /api/process-video
    → AI service processes full workflow
    → Calls back to backend with progress

  POST /api/plan-shots (optional, for partial workflow)
  POST /api/generate-narration (optional)
  POST /api/synthesize-audio (optional)

AI service calls back:
  POST {backend}/internal/jobs/{id}/progress
  POST {backend}/internal/jobs/{id}/shot-plan
  POST {backend}/internal/jobs/{id}/complete
  POST {backend}/internal/jobs/{id}/fail
```

---

## Rollback Plan

If something goes wrong:

1. Keep `neatix-video-ai-old` for 1 week
2. Backend can switch back by changing `VIDEO_AI_URL`
3. Old API endpoints still work

---

## Success Criteria

- [ ] `neatix-video-ai` has all features from `neatix-video`
- [ ] CDP extraction works
- [ ] Backend can call `/api/process-video`
- [ ] Progress callbacks work
- [ ] Debug endpoints (`/shots`) work
- [ ] Standalone mode still works (optional)
- [ ] All tests pass
- [ ] Video generation produces same quality output
