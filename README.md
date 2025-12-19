# neatix-video

AI-powered demo video generation service using LangGraph, PydanticAI, Playwright, and FFmpeg.

## Overview

Users provide a URL and describe what they want to demonstrate, and the service automatically creates an MP4 video with AI-generated narration.

**Tech Stack**: LangGraph (workflow orchestration) + PydanticAI (type-safe LLM) + Playwright (browser) + FFmpeg (video) + OpenAI TTS (voiceover)

## Quick Start

```bash
# Install dependencies
uv sync --all-extras

# Install Playwright browsers
uv run playwright install chromium

# Set environment variables
cp .env.example .env
# Edit .env with your API keys

# Development mode
uv run video-generator-dev

# Production mode
uv run video-generator
```

The service starts on `http://localhost:8002` by default.

## API Usage

### Start Video Generation
```bash
curl -X POST http://localhost:8002/api/videos/generate \
  -H "Content-Type: application/json" \
  -d '{
    "url": "https://app.example.com",
    "goal": "Show how to create a new project"
  }'
```

### Check Job Status
```bash
curl http://localhost:8002/api/videos/{job_id}
```

### List All Jobs
```bash
curl http://localhost:8002/api/videos
```

## Testing

```bash
# Run all tests
uv run python -m pytest

# Run with coverage
uv run python -m pytest --cov=video_generator

# Run specific test file
uv run python -m pytest tests/unit/test_models.py -v
```

## Documentation

See [CLAUDE.md](CLAUDE.md) for detailed documentation.
