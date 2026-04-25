# BestAIProduction

Open-source AI media studio — generate images, videos, and audio locally using state-of-the-art open-source models. A self-hosted alternative to Higgsfield AI, Freepik AI, and similar platforms.

![Dark glassmorphism UI with image, video, and audio tabs](docs/screenshot.png)

---

## Features

| Studio | Models |
|---|---|
| **Image** | Stable Diffusion 1.5, SD 2.1, SDXL, FLUX.1 Schnell |
| **Video** | ModelScope T2V 1.7B, ZeroScope v2, CogVideoX-2B |
| **Audio** | MusicGen Small / Medium / Melody, Bark Small |

- Dark glassmorphism web UI — no front-end build step required
- Async job queue — generate without blocking the browser
- Real-time progress tracking per job
- Persistent generation history (in-memory, survives tab refresh)
- Full-screen lightbox viewer, one-click download
- GPU auto-detection (CUDA → MPS → CPU fallback)
- Model lazy-loading — only downloads what you actually use

---

## Requirements

| | Minimum | Recommended |
|---|---|---|
| Python | 3.10+ | 3.11 |
| RAM | 8 GB | 16 GB+ |
| VRAM | — (CPU) | 8 GB+ (GPU) |
| Disk | 10 GB | 50 GB (for all models) |

---

## Quick Start

```bash
# 1. Clone and enter the project
git clone https://github.com/bestbotcode/claude-code.git
cd claude-code

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) configure
cp .env.example .env

# 5. Start the server
python app.py
```

Then open **http://localhost:7860** in your browser.

> Models are downloaded automatically from Hugging Face on first use.  
> The first run for each model may take several minutes.

---

## Model Notes

### Image
| Key | HF Model | VRAM | Notes |
|---|---|---|---|
| `sd15` | `runwayml/stable-diffusion-v1-5` | ~4 GB | Best for speed |
| `sd21` | `stabilityai/stable-diffusion-2-1` | ~5 GB | |
| `sdxl` | `stabilityai/stable-diffusion-xl-base-1.0` | ~8 GB | High quality |
| `flux-schnell` | `black-forest-labs/FLUX.1-schnell` | ~8 GB | 4-step generation |

### Video
| Key | HF Model | VRAM | Notes |
|---|---|---|---|
| `modelscope` | `damo-vilab/text-to-video-ms-1.7b` | ~6 GB | Recommended starter |
| `zeroscope` | `cerspense/zeroscope_v2_576w` | ~8 GB | Higher resolution |
| `cogvideox` | `THUDM/CogVideoX-2b` | ~16 GB | Best quality |

### Audio
| Key | HF Model | Notes |
|---|---|---|
| `musicgen-small` | `facebook/musicgen-small` | Fast, 300 M params |
| `musicgen-medium` | `facebook/musicgen-medium` | Better quality |
| `musicgen-melody` | `facebook/musicgen-melody` | Melody conditioning |
| `bark` | `suno/bark-small` | Speech + sound effects |

---

## Architecture

```
app.py                    FastAPI server + job queue
generators/
  image_gen.py            diffusers StableDiffusion / FLUX pipelines
  video_gen.py            diffusers TextToVideoSD / CogVideoX pipelines
  audio_gen.py            transformers MusicGen / Bark
templates/index.html      Single-page UI (Jinja2)
static/css/app.css        Dark glassmorphism theme
static/js/app.js          Vanilla JS — tab switching, polling, gallery
outputs/                  Generated media (gitignored)
```

---

## License

MIT — use, modify, and distribute freely.
