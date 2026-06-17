# Z-Image Turbo Extension for Stable Diffusion WebUI Forge

A dedicated tab for generating images using [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) GGUF models inside [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge). Uses a memory-efficient 3-stage pipeline that loads one model component at a time, fitting within 16 GB system RAM.

---

## Features

- **Dedicated "Z-Image Turbo" tab** in the WebUI, separate from the main txt2img/img2img tabs
- **GGUF model support** -- load quantized `.gguf` checkpoints placed in `models/Stable-diffusion/`
- **3-stage memory-efficient pipeline**: Text Encoder -> Transformer Denoising -> VAE Decode, with each component loaded and freed sequentially
- **Action buttons**: open output folder, save images, save ZIP archive, send to img2img, send to extras
- **A1111-compatible infotext** for cross-tab parameter pasting (prompt, seed, size, steps, CFG)
- **PyTorch 2.4 compatibility** -- scoped SDPA patch strips `enable_gqa` kwarg only during Z-Image generation
- **Fully isolated** from the main Forge safetensors pipeline -- does not modify any global state

---

## Requirements

| Requirement | Minimum Version | Notes |
|---|---|---|
| **WebUI Forge** | Latest | Required host application |
| **Python** | 3.10+ | Bundled or system Python |
| **CUDA GPU** | 6 GB+ VRAM | Tested on GTX 1080 Ti (11 GB) |
| **System RAM** | 16 GB | Components loaded one at a time |
| **PyTorch** | 2.4+ | With CUDA support |

### Python Packages (auto-installed by `install.py`)

| Package | Minimum Version | Purpose |
|---|---|---|
| `diffusers` | 0.36.0 | `ZImageTransformer2DModel`, `GGUFQuantizationConfig`, GGUF loading |
| `transformers` | 4.57.0 | `Qwen3Model` text encoder, `AutoTokenizer` |
| `gguf` | 0.15.0 | GGUF file deserialization (required by diffusers) |
| `huggingface-hub` | 0.30.0 | Model downloads from HuggingFace Hub |

---

## Installation

### From WebUI Extensions Tab (recommended)

1. Open **Extensions** tab in WebUI Forge
2. Go to **Install from URL**
3. Paste: `https://github.com/codomium/Z-Image-Turbo-Extension`
4. Click **Install**
5. Restart WebUI -- the `install.py` script will automatically install/upgrade dependencies

### Manual Installation

```bash
cd webui/extensions/
git clone https://github.com/codomium/Z-Image-Turbo-Extension.git z_image_turbo
```

Then restart WebUI. Dependencies will be installed automatically on first launch.

---

## Model Setup

### GGUF Models

Place your Z-Image Turbo `.gguf` files in:

```
models/Stable-diffusion/
```

The extension auto-scans this directory (including subdirectories) for any `.gguf` files and lists them in the model dropdown.

### Companion Pipeline Files

The extension also needs the non-GGUF companion files (tokenizer, text encoder, VAE, scheduler). These are resolved in two ways:

1. **Automatic download from HuggingFace** -- on first generation, the extension downloads the `Tongyi-MAI/Z-Image-Turbo` pipeline components from HuggingFace Hub (requires internet connection)

2. **Local pipeline** (offline) -- place the full pipeline in `models/z-image-turbo/` with this structure:
   ```
   models/z-image-turbo/
     model_index.json
     text_encoder/
     tokenizer/
     vae/
     scheduler/
   ```
   When detected, the extension uses local files only (no internet required).

---

## Usage

### Settings

| Setting | Default | Range | Description |
|---|---|---|---|
| **Model** | First `.gguf` found | Dropdown | Select from discovered GGUF models |
| **Prompt** | *(empty)* | Text | Image description |
| **Negative Prompt** | *(empty)* | Text | What to avoid (used when CFG > 1.0) |
| **Width** | 1024 | 256 - 2048 | Output image width (multiple of 64) |
| **Height** | 1024 | 256 - 2048 | Output image height (multiple of 64) |
| **Steps** | 9 | 1 - 50 | Denoising steps. **9 recommended** for Turbo (8 DiT forwards) |
| **Guidance Scale** | 0.0 | 0.0 - 10.0 | **0.0 for Turbo models**. Set >1.0 to enable CFG |
| **Seed** | -1 | Any integer | -1 for random seed |
| **Batch Size** | 1 | 1 - 4 | Number of images to generate |

### Advanced Options

| Setting | Default | Description |
|---|---|---|
| **Compute Dtype** | bfloat16 | **bfloat16** (recommended) or float16. See hardware notes below |

### Output Buttons

Below the gallery, five action buttons mirror the main txt2img panel:

| Button | Function |
|---|---|
| Open Folder | Opens the `outputs/z-image/` directory |
| Save | Saves selected image to `outputs/z-image/log/images/` |
| Save ZIP | Creates a ZIP archive of all gallery images |
| Send to img2img | Sends image + generation parameters to the img2img tab |
| Send to Extras | Sends image to the extras tab for upscaling |

---

## Hardware Notes

### Pascal GPUs (GTX 10xx series, e.g. GTX 1080 Ti)

- **Use bfloat16** -- float16 produces NaN/Inf outputs due to lack of native fp16 tensor cores on compute capability 6.1
- The extension auto-detects Pascal GPUs and shows a warning about float16
- The 3-stage pipeline keeps peak VRAM usage under 8 GB

### Turing and newer GPUs (RTX 20xx, 30xx, 40xx)

- Both bfloat16 and float16 should work
- bfloat16 is still recommended for stability with GGUF models

---

## How It Works

The extension uses a 3-stage pipeline to stay within memory constraints:

```
Stage 1: Text Encoding (~8 GB RAM)
  Load Qwen3Model + AutoTokenizer -> encode prompt -> free both

Stage 2: Transformer Denoising (~4 GB RAM for GGUF)
  Load ZImageTransformer2DModel from .gguf file
  Run FlowMatchEulerDiscreteScheduler for N steps
  Free transformer

Stage 3: VAE Decoding (~160 MB RAM)
  Load AutoencoderKL -> decode latents to pixels -> free VAE
```

Each stage loads its component, processes data, then explicitly frees GPU memory before the next stage. A `try/finally` block guarantees cleanup even on crashes, preventing leftover allocations from affecting the main Forge pipeline.

### SDPA Compatibility

diffusers 0.36.0 passes an `enable_gqa` keyword to `torch.nn.functional.scaled_dot_product_attention`, which was added in PyTorch 2.5. For PyTorch 2.4, the extension uses a scoped context manager that temporarily strips this kwarg during Z-Image generation only, then restores the original function -- leaving the main Forge pipeline completely unaffected.

---

## File Structure

```
Z-Image-Turbo-Extension/
  scripts/
    z_image_script.py    -- Full extension (UI + 3-stage pipeline)
  install.py             -- Auto-installs/upgrades pip dependencies
  requirements.txt       -- Minimum package versions
  .gitignore
```

---

## Troubleshooting

| Issue | Cause | Solution |
|---|---|---|
| **No models in dropdown** | No `.gguf` files in `models/Stable-diffusion/` | Download a Z-Image Turbo GGUF model and place it there, then click "Refresh Models" |
| **Black/noisy output** | float16 on Pascal GPU | Switch to **bfloat16** in Advanced Options |
| **`ModuleNotFoundError: ZImageTransformer2DModel`** | diffusers version too old | The `install.py` should upgrade diffusers. Manually run: `pip install -U diffusers>=0.36.0` |
| **`ModuleNotFoundError: Qwen3Model`** | transformers version too old | Manually run: `pip install -U transformers>=4.57.0` |
| **`ModuleNotFoundError: gguf`** | gguf package not installed | Manually run: `pip install gguf>=0.15.0` |
| **NaN/Inf warnings in terminal** | Numerical instability | Use bfloat16 compute dtype. The output is clamped but may still be corrupted |
| **CUDA out of memory** | Not enough VRAM | Reduce image size (e.g., 512x512) or batch size to 1 |
| **Generation hangs** | HuggingFace download stalled | Download the pipeline locally (see Model Setup > Local pipeline) |
| **Extension tab missing** | Extension not loaded | Check WebUI Extensions tab shows Z-Image Turbo as enabled. Restart WebUI |
| **`scaled_dot_product_attention` error** | PyTorch < 2.4 | The extension requires PyTorch 2.4+ with CUDA |

---

## Compatibility

- Tested with **Stable Diffusion WebUI Forge** on Windows (Python 3.10, PyTorch 2.4, CUDA 12.4)
- The extension is fully isolated -- it does not modify any Forge internals, global monkey-patches, or shared state
- The main txt2img/img2img safetensors pipeline works normally alongside this extension

---

## Credits

- [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) by Tongyi-MAI
- [diffusers](https://github.com/huggingface/diffusers) by HuggingFace
- [Stable Diffusion WebUI Forge](https://github.com/lllyasviel/stable-diffusion-webui-forge) by lllyasviel
