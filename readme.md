# foocus26

Image generation UI with two engines:

- **SDXL engine** – the classic Fooocus pipeline (SDXL / Pony / Illustrious checkpoints, styles, prompt
  expansion, inpaint, image prompts, upscale, enhance).
- **Diffusers engine** – the newer model families through Hugging Face `diffusers`, in their own Python
  environment: **Qwen-Image 2.1**, **Z-Image**, **FLUX.1 / Krea**, **Qwen-Image**, **SD 3.5**, **MiniMax-H3**,
  GGUF finetunes, plus their LoRAs.

## Features

- One UI for both engines: pick `[Diffusers] …` models in *Base Model*; memory is handed over between them.
- Download any diffusers or GGUF model from Hugging Face inside the UI (*Models* tab), including gated repos.
- Automatic memory planning for small GPUs: full precision when it fits, otherwise 4-bit quantization of the
  largest parts and CPU / layer offloading (8 GB VRAM works for Z-Image, Flux, Qwen-Image 2.1).
- LoRAs for the new models with exact layer matching (incl. fused layers diffusers' own loader drops).
- Vary / Upscale / Inpaint / Outpaint for Z-Image, Flux, Qwen-Image and SD 3.5.
- Model-specific recommended steps / guidance (e.g. turbo and distilled models).
- Google Colab notebook that starts with **Qwen-Image 2.1 + anatomy LoRA** preselected.

## Run on Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kadiryavuz1/foocus26/blob/main/fooocus_diffusers_colab.ipynb)

1. Open the notebook with the badge above.
2. *Runtime → Change runtime type → GPU* (L4 / A100 with High-RAM for Qwen-Image 2.1).
3. Run the cells in order and open the `gradio.live` link. Optional: Hugging Face token as Colab secret
   `HF_TOKEN` for gated models.

## Own LLM on Colab for Cline (VS Code)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kadiryavuz1/foocus26/blob/main/llm_server_colab.ipynb)

Runs any Hugging Face model on the Colab GPU (paste its link; normal weights run on vLLM, GGUF on llama.cpp) and
prints the settings for Cline's **OpenAI Compatible** provider (Base URL, API key, model id, context size).
Auto model choice by GPU: L4 → Qwen3-Coder-30B (4-bit), A100 40 GB → Qwen3-Coder-30B FP8,
A100 80 GB → Qwen3-Coder-30B full precision, 96 GB → Qwen3-Coder-Next FP8.

## Run on Windows (portable)

1. Put this folder as `Fooocus` next to `python_embeded` (Fooocus Windows portable layout).
2. Once: `python_embeded\python.exe -s Fooocus\diffusers_worker\setup_env.py` (installs the diffusers engine
   into `python_diffusers`, ~5 GB).
3. Start with `run.bat`. Qwen-Image 2.1 + LoRA preset: `python_embeded\python.exe -s Fooocus\entry_with_update.py --preset qwen21_anatomy`.

## Models

| Model | Repo id | Vary / Inpaint | 8 GB VRAM / 16 GB RAM |
|---|---|---|---|
| Qwen-Image 2.1 | `Qwen/Qwen-Image-2.1` | text-to-image only | fits (4-bit) |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | ✅ | fits (4-bit) |
| FLUX.1-Krea-dev | `black-forest-labs/FLUX.1-Krea-dev` (gated) | ✅ | fits (4-bit) |
| SD 3.5 Medium | `stabilityai/stable-diffusion-3.5-medium` (gated) | ✅ | fits |
| Qwen-Image | `Qwen/Qwen-Image` | ✅ | needs 24–32 GB RAM |
| MiniMax-H3-Image | `MiniMaxAI/MiniMax-H3-Image` | text-to-image only | workstation only |
| GGUF finetunes | `org/name/model-Q4_K_M.gguf` | as their family | Q4/Q5 recommended |

Settings, memory options and details: [diffusers_worker/README.md](diffusers_worker/README.md).

## License and credits

Licensed under the GNU GPL v3 ([LICENSE](LICENSE)). Built on [Fooocus](https://github.com/lllyasviel/Fooocus)
(GPL-3.0); third-party licenses are in `ldm_patched/licenses-3rd`.
