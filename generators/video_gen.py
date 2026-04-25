"""Video generation using Hugging Face diffusers."""
import random
import logging
from pathlib import Path
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

VIDEO_MODELS: dict = {
    "modelscope": {
        "model_id": "damo-vilab/text-to-video-ms-1.7b",
        "label": "ModelScope T2V 1.7B",
        "description": "Lightweight text-to-video — 256×256, ~1.7 B params",
        "pipeline": "TextToVideoSDPipeline",
        "default_size": (256, 256),
        "default_frames": 16,
    },
    "zeroscope": {
        "model_id": "cerspense/zeroscope_v2_576w",
        "label": "ZeroScope v2",
        "description": "Higher-resolution text-to-video — 576×320, no watermark",
        "pipeline": "TextToVideoSDPipeline",
        "default_size": (576, 320),
        "default_frames": 24,
    },
    "cogvideox": {
        "model_id": "THUDM/CogVideoX-2b",
        "label": "CogVideoX 2B",
        "description": "High-quality video — 720×480, ~2 B params, requires ≥16 GB VRAM",
        "pipeline": "CogVideoXPipeline",
        "default_size": (720, 480),
        "default_frames": 49,
    },
}

_pipeline = None
_pipeline_key = None


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(model_key: str):
    global _pipeline, _pipeline_key

    if _pipeline_key == model_key and _pipeline is not None:
        return _pipeline

    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cfg = VIDEO_MODELS.get(model_key, VIDEO_MODELS["modelscope"])
    model_id = cfg["model_id"]
    device = _device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    logger.info("Loading video model %s on %s …", model_id, device)

    if cfg["pipeline"] == "CogVideoXPipeline":
        from diffusers import CogVideoXPipeline
        pipe = CogVideoXPipeline.from_pretrained(model_id, torch_dtype=dtype)
    else:
        from diffusers import TextToVideoSDPipeline
        pipe = TextToVideoSDPipeline.from_pretrained(model_id, torch_dtype=dtype)

    if device == "cuda":
        pipe.enable_model_cpu_offload()
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass
    else:
        pipe = pipe.to(device)

    _pipeline = pipe
    _pipeline_key = model_key
    logger.info("Video model %s ready.", model_id)
    return _pipeline


def generate_video(
    job_id: str,
    prompt: str,
    model_key: str = "modelscope",
    num_frames: int = 16,
    steps: int = 25,
    guidance_scale: float = 7.5,
    width: int = 256,
    height: int = 256,
    seed: int = -1,
    on_progress: Optional[Callable[[int], None]] = None,
) -> str:
    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    if on_progress:
        on_progress(8)

    pipe = _load(model_key)
    cfg = VIDEO_MODELS.get(model_key, VIDEO_MODELS["modelscope"])

    if on_progress:
        on_progress(25)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    # CogVideoX has a fixed resolution; ignore user width/height
    if cfg["pipeline"] == "CogVideoXPipeline":
        w, h = cfg["default_size"]
        nf = cfg["default_frames"]
    else:
        w, h = width, height
        nf = num_frames

    def _cb(pipe, step, timestep, callback_kwargs):
        if on_progress:
            pct = 25 + int((step / steps) * 65)
            on_progress(min(pct, 90))
        return callback_kwargs

    call_kwargs: dict = {
        "prompt": prompt,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "num_frames": nf,
        "width": w,
        "height": h,
        "generator": generator,
        "callback_on_step_end": _cb,
    }

    output = pipe(**call_kwargs)

    if on_progress:
        on_progress(92)

    frames = output.frames[0] if hasattr(output, "frames") else output.images

    filename = f"{job_id}.mp4"
    out_path = str(Path("outputs/videos") / filename)

    from diffusers.utils import export_to_video
    export_to_video(frames, out_path, fps=8)

    if on_progress:
        on_progress(98)

    return filename
