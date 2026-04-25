import os
import uuid
import logging
import threading
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, BackgroundTasks, Request, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import JSONResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="BestAIProduction", version="1.0.0")

OUTPUT_DIR = Path("outputs")
for sub in ["images", "videos", "audio"]:
    (OUTPUT_DIR / sub).mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

templates = Jinja2Templates(directory="templates")

jobs: Dict[str, Dict[str, Any]] = {}
jobs_lock = threading.Lock()


# ── Request models ────────────────────────────────────────────────────────────

class ImageRequest(BaseModel):
    prompt: str
    negative_prompt: str = "blurry, low quality, distorted, ugly"
    model: str = "sd15"
    steps: int = 25
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 512
    seed: int = -1


class VideoRequest(BaseModel):
    prompt: str
    model: str = "modelscope"
    num_frames: int = 16
    steps: int = 25
    guidance_scale: float = 7.5
    width: int = 256
    height: int = 256
    seed: int = -1


class AudioRequest(BaseModel):
    prompt: str
    model: str = "musicgen-small"
    duration: int = 10
    seed: int = -1


# ── Job helpers ───────────────────────────────────────────────────────────────

def create_job(job_type: str) -> str:
    job_id = str(uuid.uuid4())
    with jobs_lock:
        jobs[job_id] = {
            "id": job_id,
            "type": job_type,
            "status": "pending",
            "progress": 0,
            "result": None,
            "error": None,
        }
    return job_id


def update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/generate/image")
async def api_generate_image(req: ImageRequest, bg: BackgroundTasks):
    job_id = create_job("image")
    bg.add_task(_run_image, job_id, req)
    return {"job_id": job_id}


@app.post("/api/generate/video")
async def api_generate_video(req: VideoRequest, bg: BackgroundTasks):
    job_id = create_job("video")
    bg.add_task(_run_video, job_id, req)
    return {"job_id": job_id}


@app.post("/api/generate/audio")
async def api_generate_audio(req: AudioRequest, bg: BackgroundTasks):
    job_id = create_job("audio")
    bg.add_task(_run_audio, job_id, req)
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def api_job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs")
async def api_list_jobs():
    with jobs_lock:
        return list(reversed(list(jobs.values())))


@app.delete("/api/jobs")
async def api_clear_jobs():
    with jobs_lock:
        jobs.clear()
    return {"ok": True}


@app.get("/api/models")
async def api_models():
    from generators.image_gen import IMAGE_MODELS
    from generators.video_gen import VIDEO_MODELS
    from generators.audio_gen import AUDIO_MODELS
    return {
        "image": {k: {"label": v["label"], "description": v["description"]} for k, v in IMAGE_MODELS.items()},
        "video": {k: {"label": v["label"], "description": v["description"]} for k, v in VIDEO_MODELS.items()},
        "audio": {k: {"label": v["label"], "description": v["description"]} for k, v in AUDIO_MODELS.items()},
    }


# ── Background workers ────────────────────────────────────────────────────────

def _run_image(job_id: str, req: ImageRequest):
    try:
        update_job(job_id, status="running", progress=5)
        from generators.image_gen import generate_image
        filename = generate_image(
            job_id=job_id,
            prompt=req.prompt,
            negative_prompt=req.negative_prompt,
            model_key=req.model,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            width=req.width,
            height=req.height,
            seed=req.seed,
            on_progress=lambda p: update_job(job_id, progress=p),
        )
        update_job(job_id, status="completed", progress=100, result=f"/outputs/images/{filename}")
    except Exception as exc:
        logger.exception("Image generation failed")
        update_job(job_id, status="failed", error=str(exc))


def _run_video(job_id: str, req: VideoRequest):
    try:
        update_job(job_id, status="running", progress=5)
        from generators.video_gen import generate_video
        filename = generate_video(
            job_id=job_id,
            prompt=req.prompt,
            model_key=req.model,
            num_frames=req.num_frames,
            steps=req.steps,
            guidance_scale=req.guidance_scale,
            width=req.width,
            height=req.height,
            seed=req.seed,
            on_progress=lambda p: update_job(job_id, progress=p),
        )
        update_job(job_id, status="completed", progress=100, result=f"/outputs/videos/{filename}")
    except Exception as exc:
        logger.exception("Video generation failed")
        update_job(job_id, status="failed", error=str(exc))


def _run_audio(job_id: str, req: AudioRequest):
    try:
        update_job(job_id, status="running", progress=5)
        from generators.audio_gen import generate_audio
        filename = generate_audio(
            job_id=job_id,
            prompt=req.prompt,
            model_key=req.model,
            duration=req.duration,
            seed=req.seed,
            on_progress=lambda p: update_job(job_id, progress=p),
        )
        update_job(job_id, status="completed", progress=100, result=f"/outputs/audio/{filename}")
    except Exception as exc:
        logger.exception("Audio generation failed")
        update_job(job_id, status="failed", error=str(exc))


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
