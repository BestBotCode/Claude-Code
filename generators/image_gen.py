"""Image generation using Hugging Face diffusers."""
import random
import logging
from pathlib import Path
from typing import Callable, Optional

import torch

logger = logging.getLogger(__name__)

IMAGE_MODELS: dict = {
    "sd15": {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "label": "Stable Diffusion 1.5",
        "description": "Fast & lightweight — 512×512, good for quick drafts",
        "pipeline": "StableDiffusionPipeline",
        "default_size": (512, 512),
        "max_steps": 50,
    },
    "sd21": {
        "model_id": "stabilityai/stable-diffusion-2-1",
        "label": "Stable Diffusion 2.1",
        "description": "Improved quality — 768×768, less NSFW bias",
        "pipeline": "StableDiffusionPipeline",
        "default_size": (768, 768),
        "max_steps": 50,
    },
    "sdxl": {
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "label": "Stable Diffusion XL",
        "description": "High-fidelity — 1024×1024, requires ~8 GB VRAM",
        "pipeline": "StableDiffusionXLPipeline",
        "default_size": (1024, 1024),
        "max_steps": 50,
    },
    "flux-schnell": {
        "model_id": "black-forest-labs/FLUX.1-schnell",
        "label": "FLUX.1 Schnell",
        "description": "State-of-the-art quality — 4-step distilled, fast",
        "pipeline": "FluxPipeline",
        "default_size": (1024, 1024),
        "max_steps": 8,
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

    # release previous model
    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cfg = IMAGE_MODELS.get(model_key, IMAGE_MODELS["sd15"])
    model_id = cfg["model_id"]
    device = _device()
    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    logger.info("Loading image model %s on %s …", model_id, device)

    from diffusers import (
        StableDiffusionPipeline,
        StableDiffusionXLPipeline,
        FluxPipeline,
    )

    cls_map = {
        "StableDiffusionPipeline": StableDiffusionPipeline,
        "StableDiffusionXLPipeline": StableDiffusionXLPipeline,
        "FluxPipeline": FluxPipeline,
    }
    Cls = cls_map[cfg["pipeline"]]

    kwargs: dict = {"torch_dtype": dtype, "use_safetensors": True}
    if device == "cuda" and cfg["pipeline"] != "FluxPipeline":
        kwargs["variant"] = "fp16"

    pipe = Cls.from_pretrained(model_id, **kwargs)

    if device == "cuda":
        pipe.enable_model_cpu_offload()
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    else:
        pipe = pipe.to(device)

    _pipeline = pipe
    _pipeline_key = model_key
    logger.info("Model %s ready.", model_id)
    return _pipeline


def generate_image(
    job_id: str,
    prompt: str,
    negative_prompt: str = "",
    model_key: str = "sd15",
    steps: int = 25,
    guidance_scale: float = 7.5,
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    on_progress: Optional[Callable[[int], None]] = None,
) -> str:
    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    if on_progress:
        on_progress(8)

    pipe = _load(model_key)
    cfg = IMAGE_MODELS.get(model_key, IMAGE_MODELS["sd15"])

    if on_progress:
        on_progress(25)

    generator = torch.Generator(device="cpu").manual_seed(seed)

    call_kwargs: dict = {
        "prompt": prompt,
        "num_inference_steps": min(steps, cfg["max_steps"]),
        "guidance_scale": guidance_scale if cfg["pipeline"] != "FluxPipeline" else 0.0,
        "width": width,
        "height": height,
        "generator": generator,
    }
    if negative_prompt and cfg["pipeline"] not in ("FluxPipeline",):
        call_kwargs["negative_prompt"] = negative_prompt

    step_count = call_kwargs["num_inference_steps"]

    def _cb(pipe, step, timestep, callback_kwargs):
        if on_progress:
            pct = 25 + int((step / step_count) * 65)
            on_progress(min(pct, 90))
        return callback_kwargs

    call_kwargs["callback_on_step_end"] = _cb

    output = pipe(**call_kwargs)
    image = output.images[0]

    filename = f"{job_id}.png"
    image.save(Path("outputs/images") / filename)

    if on_progress:
        on_progress(98)

    return filename
