# Diffusers backend (Flux / Krea, Z-Image, Qwen-Image, MiniMax-H3, SD3.5, …)

Fooocus' own engine only runs SDXL. This backend adds every model family that Hugging Face
`diffusers` supports, without touching the SDXL engine.

```
Fooocus_win64/
  python_embeded/      Fooocus + SDXL, unchanged
  python_diffusers/    torch 2.11 (CUDA 12.8), diffusers 0.41, transformers 5 — created by the installer
  Fooocus/
    diffusers_worker/  worker.py (runs in python_diffusers), installer, requirements
    modules/diffusers_client.py   Fooocus side: model list, worker process, downloads
    models/diffusers/  one folder per model (diffusers format, has model_index.json)
```

## Install (once)

Close Fooocus, double-click `install_diffusers_backend.bat` (≈6 GB). `--upgrade` reinstalls the libraries.

## Use

1. **Models tab → "Download diffusers model from Hugging Face"**, enter a repo id, e.g.

   | Model | Repo id | Download | Notes for 8 GB VRAM / 16 GB RAM |
   |---|---|---|---|
   | Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | 32.8 GB (fp32 files) | runs well (auto 4-bit, model offload, 9 steps) |
   | FLUX.1-Krea-dev | `black-forest-labs/FLUX.1-Krea-dev` | 33.8 GB | gated: accept license + token; auto 4-bit |
   | FLUX.1-schnell | `black-forest-labs/FLUX.1-schnell` | 33.7 GB | gated; 4 steps |
   | SD 3.5 Medium | `stabilityai/stable-diffusion-3.5-medium` | ~16 GB | gated; only the T5 encoder gets 4-bit |
   | Qwen-Image | `Qwen/Qwen-Image` | 57.7 GB | ~16 GB even in 4-bit: needs ≥ 24–32 GB RAM, swaps on 16 GB |
   | MiniMax-H3-Image | `MiniMaxAI/MiniMax-H3-Image` | 68.6 + 66.7 GB (text encoder from `MiniMaxAI/MiniMax-H3`) | ~40 GB even in 4-bit: workstation only |

   Pre-quantized repos (e.g. `…-bnb-4bit`, `…-nf4`) download smaller and load faster.

   **GGUF** (ComfyUI-style quantized finetunes) also work for transformer families diffusers can load
   from a single file (Z-Image, Krea-2, Flux, Flux.2, Qwen-Image, SD3, …). Paste the repo or the file link,
   e.g. `org/name/model-Q4_K_M.gguf` or `https://huggingface.co/org/name/blob/main/model-Q8_0.gguf`.
   Repos with several files list them so
   you can pick one. The family is detected from the file and the text encoder + VAE are fetched once from
   the official repo (Z-Image → `Tongyi-MAI/Z-Image-Turbo` ≈ 8.2 GB, Krea-2 → `krea/Krea-2-Raw` ≈ 9.4 GB,
   gated) into `models/diffusers/.hf_cache`, shared by all finetunes of that family. You can also drop
   `.gguf` files into `models/diffusers/` yourself once the base has been downloaded.
   Q8_0 ≈ original quality; Q6_K/Q5_K_M very close; Q4_K_M smaller, slightly lower quality.

   Other ComfyUI single-file repos (e.g. `Comfy-Org/...` safetensors) are refused with a hint.
2. Pick `[Diffusers] <name>` as **Base Model** and press Generate.

Shared with SDXL: prompt, negative prompt, styles, Fooocus V2 expansion, wildcards, `[[arrays]]`,
multi-line prompts, seed, image number, aspect ratios, LoRAs (for that model family), Stop/Skip,
NSFW filter, metadata, output formats.

**Input Image tools** use the same Fooocus logic as SDXL (Vary strengths 0.5 / 0.85, Upscale with the
Fooocus upscaler + 0.382 refinement, inpaint crop-around-mask + paste-back that keeps every pixel outside
the mask, outpaint 30 % per side, the *Developer Debug Mode* strength overrides):

| Model family | Vary / Upscale | Inpaint / Outpaint |
|---|---|---|
| Z-Image (incl. GGUF finetunes), Flux / FLUX.1-Krea-dev, Qwen-Image, SD3 / SD3.5, Chroma | ✅ | ✅ |
| Qwen-Image 2.1, Krea-2, HiDream, MiniMax-H3, Flux.2 | ❌ (no img2img pipeline in diffusers yet) | ❌ |

*Upscale (Fast 2x)* works for every model (no diffusion involved).
Not available for diffusers models (ignored with a console note): Image Prompt (IP-Adapter/ControlNet are
SDXL models), Enhance, refiner, FreeU, sharpness/ADM, SDXL speed modes (Lightning/Hyper/LCM).

**LoRAs** go into `models/loras` like SDXL ones and use the same slots/weights. Transformer LoRAs in
ComfyUI / AI-Toolkit / Kohya / PEFT format are matched layer by layer against the loaded model (including
fused layers such as Qwen-Image 2.1's `gate_up`, which diffusers' own loader would silently drop); a LoRA
made for a different model version is rejected with a message instead of half-applying. SD/SDXL LoRAs
are skipped automatically for non-SDXL models.

| Extra model | Repo id | Download | Notes for 8 GB VRAM / 16 GB RAM |
|---|---|---|---|
| Qwen-Image 2.1 | `Qwen/Qwen-Image-2.1` | ~33 GB | fits (~10 GB in 4-bit, model offload); text-to-image only |

**Steps / guidance**: left at the Fooocus defaults, the model's own recommended values are used
(e.g. Z-Image-Turbo 9 steps no CFG, Krea 28 steps guidance 4.5, Qwen-Image 50 steps true-CFG 4).
Set *Developer Debug Mode → Forced Overwrite of Sampling Step* or change *Guidance Scale* to override.

## Google Colab

Open [`fooocus_diffusers_colab.ipynb`](https://colab.research.google.com/github/kadiryavuz1/foocus26/blob/main/fooocus_diffusers_colab.ipynb)
in Colab (for a private repo Colab asks to authorize GitHub), add a read-only GitHub token as the Colab secret
`GITHUB_TOKEN`, pick a GPU runtime and run the cells in order; the notebook clones this repo.
On Linux the installer creates a normal venv (`setup_env.py --target /content/python_diffusers`)
and Fooocus finds it through the `diffusers_python` setting. Free Colab (T4 16 GB VRAM, ~12 GB RAM) runs
SDXL, Z-Image and the GGUF models in fp16; Qwen-Image 2.1 / Krea-2 / Flux want an L4 or A100 with High-RAM.

## Memory / speed (config.txt)

| key | default | values |
|---|---|---|
| `diffusers_quantization` | `auto` | `auto` (full precision unless it doesn't fit; then 4-bit NF4 largest parts first), `none`, `nf4`, `int8` |
| `diffusers_offload` | `auto` | `auto`, `none` (all on GPU, fastest), `model` (swap components), `group` (stream layers, for parts bigger than VRAM), `sequential` |
| `diffusers_dtype` | `auto` | `auto` (bf16 on RTX 30xx+/A100/L4, fp16 on T4/RTX 20xx), `bf16`, `fp16`, `fp32` |
| `hf_token` | `""` | Hugging Face token for gated repos (or run `hf auth login`) |
| `path_diffusers` | `models/diffusers` | where diffusers models live |
| `diffusers_python` | `""` | custom Python for the worker (default `../python_diffusers/python.exe`) |

Switching between an SDXL model and a diffusers model unloads the other one, so each gets all RAM/VRAM.
The first worker start after installing can take a few minutes (Windows Defender scans the new DLLs);
after that it starts in ~10 s and keeps the model loaded between generations.
