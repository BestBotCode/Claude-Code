"""Audio generation using Hugging Face transformers (MusicGen / Bark)."""
import random
import logging
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

AUDIO_MODELS: dict = {
    "musicgen-small": {
        "model_id": "facebook/musicgen-small",
        "label": "MusicGen Small",
        "description": "Fast music generation — 300 M params, stereo output",
        "type": "musicgen",
        "sample_rate": 32000,
    },
    "musicgen-medium": {
        "model_id": "facebook/musicgen-medium",
        "label": "MusicGen Medium",
        "description": "Higher quality music — 1.5 B params, richer textures",
        "type": "musicgen",
        "sample_rate": 32000,
    },
    "musicgen-melody": {
        "model_id": "facebook/musicgen-melody",
        "label": "MusicGen Melody",
        "description": "Melody-conditioned music — 1.5 B params",
        "type": "musicgen",
        "sample_rate": 32000,
    },
    "bark": {
        "model_id": "suno/bark-small",
        "label": "Bark Small",
        "description": "Speech, music & sound effects — multilingual TTS",
        "type": "bark",
        "sample_rate": 24000,
    },
}

_pipeline: Optional[dict] = None
_pipeline_key: Optional[str] = None


def _device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load(model_key: str) -> dict:
    global _pipeline, _pipeline_key

    if _pipeline_key == model_key and _pipeline is not None:
        return _pipeline

    if _pipeline is not None:
        del _pipeline
        _pipeline = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cfg = AUDIO_MODELS.get(model_key, AUDIO_MODELS["musicgen-small"])
    model_id = cfg["model_id"]
    device = _device()

    logger.info("Loading audio model %s on %s …", model_id, device)

    if cfg["type"] == "musicgen":
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        processor = AutoProcessor.from_pretrained(model_id)
        model = MusicgenForConditionalGeneration.from_pretrained(model_id)
        model = model.to(device)
        state = {"processor": processor, "model": model, "type": "musicgen", "device": device}
    else:
        from transformers import AutoProcessor, BarkModel
        processor = AutoProcessor.from_pretrained(model_id)
        model = BarkModel.from_pretrained(model_id)
        model = model.to(device)
        state = {"processor": processor, "model": model, "type": "bark", "device": device}

    _pipeline = state
    _pipeline_key = model_key
    logger.info("Audio model %s ready.", model_id)
    return _pipeline


def generate_audio(
    job_id: str,
    prompt: str,
    model_key: str = "musicgen-small",
    duration: int = 10,
    seed: int = -1,
    on_progress: Optional[Callable[[int], None]] = None,
) -> str:
    if seed != -1:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed % (2**31))

    if on_progress:
        on_progress(8)

    state = _load(model_key)
    cfg = AUDIO_MODELS.get(model_key, AUDIO_MODELS["musicgen-small"])

    if on_progress:
        on_progress(25)

    device = state["device"]

    if state["type"] == "musicgen":
        processor = state["processor"]
        model = state["model"]
        inputs = processor(text=[prompt], padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
        # ~50 tokens/second for MusicGen
        max_new_tokens = int(duration * 50)

        if on_progress:
            on_progress(35)

        with torch.no_grad():
            audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)

        if on_progress:
            on_progress(85)

        sr = cfg["sample_rate"]
        audio_data = audio_values[0, 0].cpu().numpy()

    else:  # bark
        processor = state["processor"]
        model = state["model"]
        inputs = processor(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        if on_progress:
            on_progress(35)

        with torch.no_grad():
            audio_array = model.generate(**inputs)

        if on_progress:
            on_progress(85)

        sr = model.generation_config.sample_rate
        audio_data = audio_array.cpu().numpy().squeeze()

    # Normalise and write WAV
    if np.max(np.abs(audio_data)) > 0:
        audio_data = audio_data / np.max(np.abs(audio_data))
    audio_int16 = (audio_data * 32767).astype(np.int16)

    filename = f"{job_id}.wav"
    out_path = Path("outputs/audio") / filename

    import scipy.io.wavfile as wavfile
    wavfile.write(str(out_path), sr, audio_int16)

    if on_progress:
        on_progress(98)

    return filename
