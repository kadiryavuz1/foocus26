"""
Fooocus diffusers worker.

Runs inside the separate `python_diffusers` environment (see setup_env.py) so the newest
torch / diffusers / transformers never touch Fooocus' own `python_embeded`.

Two modes:
  * worker.py                 -> long-running JSON-lines server (used by modules/diffusers_client.py)
  * worker.py --download REPO DEST [--token T]
                              -> downloads a diffusers-format model from Hugging Face

Protocol (one JSON object per line):
  in  (stdin):  {"cmd": "generate", ...} | {"cmd": "interrupt"} | {"cmd": "unload"} | {"cmd": "ping"}
  out (stdout): {"event": "ready" | "status" | "progress" | "warning" | "result" | "interrupted" | "error" | "unloaded" | "pong", ...}
All library logging goes to stderr (Fooocus' console), stdout is reserved for the protocol.
"""

import os
import sys

# Reserve the real stdout for the protocol and send every print()/tqdm from libraries to stderr.
_PROTOCOL_OUT = os.fdopen(os.dup(1), 'w', encoding='utf8', buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

# Read commands from a private duplicate of stdin and point the standard stdin at NUL. On Windows a thread
# blocked reading a pipe also blocks every other call touching that pipe (e.g. libraries calling
# sys.stdin.isatty() during `import torch`), which would deadlock the worker.
_PROTOCOL_IN = os.fdopen(os.dup(0), 'r', encoding='utf8')
_nul = os.open(os.devnull, os.O_RDONLY)
os.dup2(_nul, 0)
os.close(_nul)
sys.stdin = open(os.devnull, 'r')

import argparse
import gc
import glob
import inspect
import json
import queue
import re
import threading
import time
import traceback

_send_lock = threading.Lock()


def send(event, **kwargs):
    kwargs['event'] = event
    with _send_lock:
        _PROTOCOL_OUT.write(json.dumps(kwargs) + '\n')
        _PROTOCOL_OUT.flush()


def log(msg):
    print(f'[Diffusers] {msg}', file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# Model inspection helpers (no torch needed)
# ---------------------------------------------------------------------------------------------

WEIGHT_EXTS = ('.safetensors', '.bin', '.gguf', '.pt', '.pth', '.ckpt')

# Large text encoders that are worth quantizing when memory is tight.
LARGE_ENCODER_HINTS = ('T5EncoderModel', 'ForConditionalGeneration', 'ForCausalLM', 'Qwen', 'Llama', 'Gemma',
                       'Mistral', 'Glm', 'UMT5', 'Phi')


def read_json(path):
    with open(path, encoding='utf8') as f:
        return json.load(f)


def model_components(model_path):
    """Returns {name: (library, class_name, external_ref_or_None)} from model_index.json."""
    index = read_json(os.path.join(model_path, 'model_index.json'))
    comps = {}
    for k, v in index.items():
        if k.startswith('_') or not isinstance(v, list) or len(v) < 2 or v[1] is None:
            continue
        ext = v[2] if len(v) > 2 and isinstance(v[2], dict) else None
        comps[k] = (v[0], v[1], ext)
    return index, comps


VARIANT_RE = re.compile(r'\.(fp16|fp32|bf16|fp8)([.-])')


def safetensors_dtype_scale(path):
    """Weights are loaded as bf16/fp16 (2 bytes). fp32 files take half their file size in memory."""
    try:
        with open(path, 'rb') as f:
            n = int.from_bytes(f.read(8), 'little')
            header = json.loads(f.read(n))
        dtypes = [v.get('dtype') for k, v in header.items() if k != '__metadata__']
        if dtypes and sum(d == 'F32' for d in dtypes) > len(dtypes) / 2:
            return 0.5
    except Exception:
        pass
    return 1.0


def folder_weight_bytes(folder):
    """Approximate in-memory (bf16) size of one component folder."""
    if not os.path.isdir(folder):
        return 0
    files = [f for f in glob.glob(os.path.join(folder, '*')) if f.endswith(WEIGHT_EXTS)]
    st = [f for f in files if f.endswith('.safetensors')]
    files = st if st else files  # diffusers only loads one format; don't double count .bin copies
    plain = [f for f in files if not VARIANT_RE.search(os.path.basename(f))]
    files = plain if plain else files  # don't double count fp16 variant copies
    if not files:
        return 0
    scale = safetensors_dtype_scale(files[0]) if files[0].endswith('.safetensors') else 1.0
    return int(sum(os.path.getsize(f) for f in files) * scale)


def external_weight_bytes(ext):
    """Size of a component that model_index.json loads from another repo (e.g. MiniMax text encoder)."""
    try:
        from huggingface_hub import snapshot_download
        repo = ext.get('pretrained_model_name_or_path')
        sub = ext.get('subfolder') or ''
        local = snapshot_download(repo, allow_patterns=[f'{sub}/*' if sub else '*'], local_files_only=True)
        return folder_weight_bytes(os.path.join(local, sub))
    except Exception:
        return 0


def is_prequantized(model_path, name):
    cfg = os.path.join(model_path, name, 'config.json')
    try:
        return 'quantization_config' in read_json(cfg)
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------
# GGUF single-file transformers (e.g. city96 / QuantStack / community finetunes made for ComfyUI).
# Only the transformer is in the .gguf; text encoders, VAE and configs come from the official
# diffusers repo of the same family ("base"), downloaded once into the shared HF cache.
# ---------------------------------------------------------------------------------------------

def gguf_base_repo(gguf_path):
    """Detects the model family from tensor names/shapes (no weights are read) and returns
    (model_type, base_repo_id), using diffusers' own single-file detection."""
    import gguf
    import torch
    from diffusers.loaders.single_file_utils import DIFFUSERS_DEFAULT_PIPELINE_PATHS, infer_diffusers_model_type

    reader = gguf.GGUFReader(gguf_path)
    checkpoint = {}
    for t in reader.tensors:
        shape = tuple(int(x) for x in reversed(list(t.shape)))  # GGUF stores dims fastest-first
        checkpoint[t.name] = torch.empty(shape, device='meta')
    model_type = infer_diffusers_model_type(checkpoint)
    base = DIFFUSERS_DEFAULT_PIPELINE_PATHS.get(model_type, {}).get('pretrained_model_name_or_path')
    if base is None or model_type in ('v1', 'v2', 'xl_base', 'xl_refiner', 'xl_inpaint', 'playground-v2-5'):
        raise RuntimeError(f'Unsupported GGUF ({model_type}): only transformer models (Flux, Krea-2, Z-Image, '
                           f'Qwen-Image, SD3, ...) are supported as GGUF.')
    return model_type, base


def gguf_base_path(base_repo):
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(base_repo, local_files_only=True)
    except Exception:
        path = None
    if path is None or not os.path.isfile(os.path.join(path, 'model_index.json')):
        raise RuntimeError(f'This GGUF needs the base components (text encoder, VAE) from "{base_repo}". '
                           f'Download the GGUF again with the Download button (it fetches them automatically) or '
                           f'enter "{base_repo}" there.')
    return path


# ---------------------------------------------------------------------------------------------
# Recommended sampling settings. Unknown models fall back to the pipeline's own defaults,
# which the model authors set, so quality is never worse than the reference implementation.
# ---------------------------------------------------------------------------------------------

def recommended_settings(pipe, name_hint, call_params):
    name = name_hint.lower()
    cls = type(pipe).__name__

    def default_of(p):
        param = call_params.get(p)
        if param is None or param.default is inspect.Parameter.empty:
            return None
        return param.default

    steps = default_of('num_inference_steps')

    # Main guidance knob: Qwen-Image style pipelines use true CFG (`true_cfg_scale`) and keep
    # `guidance_scale` (default None) for guidance-distilled checkpoints only.
    if 'true_cfg_scale' in call_params and 'guidance_scale' in call_params and default_of('guidance_scale') is None:
        guidance_param = 'true_cfg_scale'
    elif 'guidance_scale' in call_params:
        guidance_param = 'guidance_scale'
    elif 'true_cfg_scale' in call_params:
        guidance_param = 'true_cfg_scale'
    else:
        guidance_param = None
    guidance = default_of(guidance_param) if guidance_param else None

    distilled = False
    transformer = getattr(pipe, 'transformer', None)
    t_cfg = getattr(transformer, 'config', {}) if transformer is not None else {}

    if cls.startswith('Flux') and not cls.startswith('Flux2'):
        if not t_cfg.get('guidance_embeds', True) or 'schnell' in name:
            steps, guidance, distilled = 4, 0.0, True       # FLUX.1-schnell
        elif 'krea' in name:
            steps, guidance = 28, 4.5                        # FLUX.1-Krea-dev model card
    if cls.startswith('ZImage') and 'turbo' in name:
        steps, guidance, distilled = 9, 0.0, True            # Z-Image-Turbo: 8 NFEs, no CFG
    if any(k in name for k in ('lightning', 'turbo', 'hyper', 'distill', 'schnell', 'lcm', 'fast')):
        distilled = True
    if cls.startswith('MiniMax'):
        distilled = True                                     # distilled to 6 steps, no CFG

    if steps is None:
        steps = 28
    return dict(steps=steps, guidance=guidance, guidance_param=guidance_param, distilled=distilled)


# ---------------------------------------------------------------------------------------------
# LoRA conversion: ComfyUI / AI-Toolkit / Kohya / PEFT transformer LoRAs -> diffusers PEFT keys.
# diffusers' own converters cover many formats but can silently drop layers whose names differ
# (e.g. Qwen-Image 2.1 LoRAs train a fused `img_mlp.gate_up`, diffusers splits it into
# `gate_layer` + `proj`). This maps every LoRA layer onto a real module by name *and* shape, or
# returns None so diffusers' loader is used instead.
# ---------------------------------------------------------------------------------------------

LORA_SUFFIXES = (('.lora_A.default.weight', 'A'), ('.lora_B.default.weight', 'B'), ('.lora_A.weight', 'A'),
                 ('.lora_B.weight', 'B'), ('.lora_down.weight', 'A'), ('.lora_up.weight', 'B'),
                 ('.lora_alpha', 'alpha'), ('.alpha', 'alpha'))
LORA_PREFIXES = ('', 'transformer.', 'diffusion_model.', 'model.diffusion_model.', 'base_model.model.')
# fused layer in the original model -> (first half, second half) of the diffusers modules, split by output rows
FUSED_SPLITS = {'gate_up': ('gate_layer', 'proj')}


def convert_transformer_lora(path, transformer):
    if transformer is None or not path.endswith('.safetensors'):
        return None
    import torch
    from safetensors.torch import load_file

    shapes = {}
    for name, module in transformer.named_modules():
        if '.lora_' in name or '.base_layer' in name:
            continue
        if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
            shapes[name] = (int(module.out_features), int(module.in_features))
    if not shapes:
        return None

    aliases = {}

    def add_alias(alias_base, target):
        for prefix in LORA_PREFIXES:
            aliases[prefix + alias_base] = target
        for prefix in ('lora_unet_', 'lora_transformer_'):
            aliases[prefix + alias_base.replace('.', '_')] = target

    for name in shapes:
        add_alias(name, name)
    for fused, (first, second) in FUSED_SPLITS.items():
        for name in shapes:
            if name.endswith('.' + first) and name[:-len(first)] + second in shapes:
                add_alias(name[:-len(first)] + fused, name[:-len(first)] + fused)

    state = load_file(path, device='cpu')
    groups = {}
    for key, value in state.items():
        hit = next(((key[:-len(s)], kind) for s, kind in LORA_SUFFIXES if key.endswith(s)), None)
        if hit is None or hit[0] not in aliases:
            return None  # not a pure transformer LoRA we fully understand -> let diffusers handle it
        groups.setdefault(aliases[hit[0]], {})[hit[1]] = value
    if not groups:
        return None

    converted = {}

    def emit(name, down, up):
        if shapes.get(name) != (up.shape[0], down.shape[1]):
            raise ValueError(f'layer {name} has a different shape than this model (LoRA for another model version?)')
        converted[f'transformer.{name}.lora_A.weight'] = down.contiguous()
        converted[f'transformer.{name}.lora_B.weight'] = up.contiguous()

    for name, g in groups.items():
        if 'A' not in g or 'B' not in g:
            return None
        down, up = g['A'], g['B']
        if 'alpha' in g:  # fold alpha/rank into B; diffusers then uses scale 1
            up = (up.float() * (float(g['alpha'].float().item()) / down.shape[0])).to(up.dtype)
        fused = next((f for f in FUSED_SPLITS if name.endswith('.' + f) and name not in shapes), None)
        if fused:
            first, second = FUSED_SPLITS[fused]
            a, b = up.chunk(2, dim=0)
            emit(name[:-len(fused)] + first, down, a)
            emit(name[:-len(fused)] + second, down, b)
        else:
            emit(name, down, up)
    return converted


def count_adapter_layers(module, adapter_name):
    return sum(1 for _, m in module.named_modules() if hasattr(m, 'lora_A') and adapter_name in getattr(m, 'lora_A', {}))


# ---------------------------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------------------------

class Worker:
    def __init__(self):
        self.pipe = None
        self.key = None
        self.model_path = None
        self.placement = ''
        self.loaded_loras = None
        self.variants = {}
        self.name_hint = ""
        self.bad_loras = set()
        self.interrupt = threading.Event()

    # ---------------- memory ----------------

    def unload(self):
        import torch
        if self.pipe is not None:
            log(f'Unloading {self.model_path}')
            try:
                self.pipe.remove_all_hooks()
            except Exception:
                pass
        self.pipe = None
        self.key = None
        self.model_path = None
        self.loaded_loras = None
        self.variants = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    @staticmethod
    def memory():
        import torch
        vram = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
        try:
            import psutil
            ram = psutil.virtual_memory().total
        except Exception:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            ram = stat.ullTotalPhys
        return vram, ram

    # ---------------- loading ----------------

    def plan(self, model_path, quantization, offload, gguf_path=None):
        """Decide quantization + placement from component sizes and available memory.
        model_path is the diffusers folder (for GGUF models: the base repo snapshot)."""
        _, comps = model_components(model_path)
        sizes = {}
        for name, (lib, cls, ext) in comps.items():
            if lib not in ('diffusers', 'transformers') or 'Tokenizer' in cls or 'Processor' in cls or 'Scheduler' in cls:
                continue
            if gguf_path and name == 'transformer':
                size = os.path.getsize(gguf_path)  # already quantized; stays compressed in memory
            else:
                size = external_weight_bytes(ext) if ext else folder_weight_bytes(os.path.join(model_path, name))
            sizes[name] = (cls, size)

        vram, ram = self.memory()
        vram_budget = vram * 0.75  # a component swapped onto the GPU also needs room for its activations
        ram_budget = ram * 0.70  # leave room for Windows + the Fooocus process

        def big(name, cls, size):
            if name.startswith('transformer') or name == 'unet' or 'Transformer' in cls:
                return True
            if name.startswith('text_encoder') and (size > 2.5e9 or (size == 0 and any(h in cls for h in LARGE_ENCODER_HINTS))):
                return True
            return False

        candidates = [n for n, (c, s) in sizes.items() if big(n, c, s) and not is_prequantized(model_path, n)
                      and not (gguf_path and n == 'transformer')]
        candidates.sort(key=lambda n: -sizes[n][1])
        factor = {'nf4': 0.28, 'int8': 0.53}

        if quantization == 'auto':
            # Full precision is the best quality, so quantize as little as possible: largest components first,
            # only until the model fits in RAM and every component fits in VRAM (so fast model-offload works).
            to_quantize = []
            est = {n: s for n, (_, s) in sizes.items()}
            for n in candidates:
                if sum(est.values()) <= ram_budget and max(est.values()) <= vram_budget:
                    break
                to_quantize.append(n)
                est[n] = sizes[n][1] * factor['nf4']
            quantization = 'nf4' if to_quantize else 'none'
        else:
            to_quantize = candidates if quantization in factor else []

        est = {n: (s * factor.get(quantization, 1.0) if n in to_quantize else s) for n, (_, s) in sizes.items()}
        est_total = sum(est.values())
        est_largest = max(est.values() or [0])

        if offload == 'auto':
            # Keep ~35% of VRAM free for activations (1-2 GB at 1 MP for a large DiT) and the Fooocus process.
            if est_total <= vram * 0.65:
                offload = 'none'          # everything on GPU: fastest
            elif est_largest <= vram_budget:
                offload = 'model'         # swap whole components in/out of VRAM
            else:
                offload = 'group'         # stream layers of the too-big component

        return dict(quantization=quantization, to_quantize=to_quantize, offload=offload,
                    sizes_gb={n: round(s / 1e9, 2) for n, (_, s) in sizes.items()},
                    est_total_gb=round(est_total / 1e9, 2), vram_gb=round(vram / 1e9, 1), ram_gb=round(ram / 1e9, 1))

    @staticmethod
    def pick_dtype(pref):
        import torch
        if pref == 'bf16':
            return torch.bfloat16
        if pref == 'fp16':
            return torch.float16
        if pref == 'fp32':
            return torch.float32
        # bf16 is native from Ampere (RTX 30xx, A100, L4) on; older GPUs (T4, RTX 20xx) only emulate it slowly
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return torch.bfloat16
        return torch.float16

    def load(self, model_path, quantization='auto', offload='auto', dtype_pref='auto'):
        key = (os.path.abspath(model_path), quantization, offload, dtype_pref)
        if self.pipe is not None and self.key == key:
            return
        self.unload()

        import torch
        import diffusers
        from diffusers import DiffusionPipeline

        gguf_path, base_path, self.name_hint = None, model_path, os.path.basename(os.path.normpath(model_path))
        if model_path.lower().endswith('.gguf'):
            gguf_path = model_path
            model_type, base_repo = gguf_base_repo(gguf_path)
            base_path = gguf_base_path(base_repo)
            self.name_hint = f'{os.path.basename(gguf_path)} {base_repo}'
            log(f'GGUF {os.path.basename(gguf_path)}: {model_type}, base {base_repo}')

        plan = self.plan(base_path, quantization, offload, gguf_path=gguf_path)
        log(f'Loading {model_path} | plan: {plan}')
        send('status', text=f'Loading {os.path.basename(model_path)} ({"gguf+" if gguf_path else ""}'
                            f'{plan["quantization"]}, offload={plan["offload"]}) ...')

        dtype = self.pick_dtype(dtype_pref)
        self.dtype = dtype
        kwargs = dict(torch_dtype=dtype)

        if gguf_path:
            from diffusers import GGUFQuantizationConfig
            index, _ = model_components(base_path)
            transformer_cls = getattr(diffusers, index['transformer'][1])
            kwargs['transformer'] = transformer_cls.from_single_file(
                gguf_path, quantization_config=GGUFQuantizationConfig(compute_dtype=dtype), config=base_path,
                subfolder='transformer', torch_dtype=dtype)

        if plan['to_quantize']:
            from diffusers.quantizers import PipelineQuantizationConfig
            if plan['quantization'] == 'nf4':
                quant_kwargs = dict(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype)
                backend = 'bitsandbytes_4bit'
            else:
                quant_kwargs = dict(load_in_8bit=True)
                backend = 'bitsandbytes_8bit'
            kwargs['quantization_config'] = PipelineQuantizationConfig(
                quant_backend=backend, quant_kwargs=quant_kwargs, components_to_quantize=plan['to_quantize'])

        pipe = DiffusionPipeline.from_pretrained(base_path, **kwargs)

        placement = plan['offload']
        try:
            if placement == 'none':
                pipe.to('cuda')
            elif placement == 'model':
                pipe.enable_model_cpu_offload()
            elif placement == 'group':
                try:
                    pipe.enable_group_offload(onload_device=torch.device('cuda'), offload_device=torch.device('cpu'),
                                              offload_type='leaf_level', use_stream=True)
                except Exception as e:
                    log(f'Group offload unavailable ({e}); using sequential offload')
                    pipe.enable_sequential_cpu_offload()
                    placement = 'sequential'
            elif placement == 'sequential':
                pipe.enable_sequential_cpu_offload()
        except Exception as e:
            log(f'Placement "{placement}" failed ({e}); falling back to model offload')
            pipe.enable_model_cpu_offload()
            placement = 'model'

        try:
            pipe.set_progress_bar_config(disable=False, file=sys.stderr)
        except Exception:
            pass

        self.pipe = pipe
        self.key = key
        self.model_path = model_path
        self.placement = f'{plan["quantization"]}/{placement}'
        self.loaded_loras = None
        self.variants = {}
        log(f'Loaded {type(pipe).__name__} ({self.placement})')

    # ---------------- LoRAs ----------------

    @staticmethod
    def looks_like_sd_unet_lora(path):
        """SD1.5/SDXL LoRAs target a UNet; they can never apply to transformer models."""
        if not path.endswith('.safetensors'):
            return False
        try:
            with open(path, 'rb') as f:
                n = int.from_bytes(f.read(8), 'little')
                keys = json.loads(f.read(n)).keys()
        except Exception:
            return False
        markers = ('lora_unet_input_blocks', 'lora_unet_down_blocks', 'lora_unet_output_blocks', 'lora_te1_',
                   'lora_te2_', 'input_blocks.', 'down_blocks.')
        return any(any(m in k for m in markers) for k in keys)

    def apply_loras(self, loras):
        pipe = self.pipe
        wanted = [(p, float(w)) for p, w in loras if p and abs(float(w)) > 1e-6]
        if wanted == self.loaded_loras:
            return
        if not hasattr(pipe, 'load_lora_weights'):
            if wanted:
                send('warning', text=f'{type(pipe).__name__} does not support LoRAs; ignoring them.')
            self.loaded_loras = wanted
            return

        if self.loaded_loras:
            pipe.unload_lora_weights()

        is_unet = hasattr(pipe, 'unet')
        names, weights = [], []
        for i, (path, weight) in enumerate(wanted):
            bad_key = (self.model_path, path)
            if bad_key in self.bad_loras:
                continue
            if not is_unet and self.looks_like_sd_unet_lora(path):
                send('warning', text=f'Skipping LoRA {os.path.basename(path)}: it is an SD/SDXL LoRA and cannot be used '
                                     f'with {type(pipe).__name__}.')
                self.bad_loras.add(bad_key)
                continue
            name = f'fooocus_{i}'
            try:
                converted = convert_transformer_lora(path, getattr(pipe, 'transformer', None))
                if converted is not None:
                    # Every layer was matched against the model: exact, complete load.
                    expected = len(converted) // 2
                    pipe.load_lora_weights(converted, adapter_name=name)
                    applied = count_adapter_layers(pipe.transformer, name)
                    if applied < expected:
                        send('warning', text=f'LoRA {os.path.basename(path)}: only {applied}/{expected} layers applied.')
                else:
                    pipe.load_lora_weights(path, adapter_name=name)  # diffusers' own format converters
                names.append(name)
                weights.append(weight)
                log(f'LoRA loaded: {os.path.basename(path)} @ {weight}')
            except Exception as e:
                send('warning', text=f'Skipping LoRA {os.path.basename(path)}: not compatible with this model ({e})')
                self.bad_loras.add(bad_key)
                try:
                    pipe.delete_adapters(name)
                except Exception:
                    pass
        if names:
            pipe.set_adapters(names, adapter_weights=weights)
        self.loaded_loras = wanted

    # ---------------- generation ----------------

    def variant(self, mode):
        """img2img / inpaint pipelines built from the loaded one: same components, LoRAs and offload hooks,
        so no extra memory and no reload."""
        if mode == 'txt2img':
            return self.pipe
        if mode in self.variants:
            return self.variants[mode]
        import diffusers
        base_cls = type(self.pipe).__name__
        suffix = {'img2img': 'Img2ImgPipeline', 'inpaint': 'InpaintPipeline'}[mode]
        cls = getattr(diffusers, base_cls.replace('Pipeline', suffix), None)
        if cls is None:
            try:
                from diffusers.pipelines import auto_pipeline as ap
                mapping = ap.AUTO_IMAGE2IMAGE_PIPELINES_MAPPING if mode == 'img2img' else ap.AUTO_INPAINT_PIPELINES_MAPPING
                cls = ap._get_task_class(mapping, base_cls, throw_error_if_not_exist=False)
            except Exception:
                cls = None
            if cls is not None and ('Edit' in cls.__name__ or 'Kontext' in cls.__name__ or cls is type(self.pipe)):
                cls = None  # editing models / the text-to-image pipeline itself are not img2img
        if cls is None:
            what = 'Vary/Upscale' if mode == 'img2img' else 'Inpaint/Outpaint'
            raise RuntimeError(f'{what} is not available for {base_cls}: diffusers has no {mode} pipeline for this '
                               f'model family (works with Z-Image, Flux/Krea-1, Qwen-Image, SD3, Chroma).')
        # Build from the already-loaded components. (DiffusionPipeline.from_pipe casts the shared components
        # to float32 by default: double memory for normal models, and an error for GGUF ones.)
        init_params = inspect.signature(cls.__init__).parameters
        components = {k: v for k, v in self.pipe.components.items() if k in init_params}
        pipe = cls(**components)
        try:
            pipe.set_progress_bar_config(disable=False, file=sys.stderr)
        except Exception:
            pass
        self.variants[mode] = pipe
        log(f'{mode}: using {type(pipe).__name__}')
        return pipe

    def generate(self, req):
        import numpy as np
        import torch
        from PIL import Image

        self.interrupt.clear()
        self.load(req['model_path'], req.get('quantization', 'auto'), req.get('offload', 'auto'), req.get('dtype', 'auto'))
        self.apply_loras(req.get('loras', []))

        mode = req.get('mode', 'txt2img')
        pipe = self.variant(mode)
        params = inspect.signature(pipe.__call__).parameters
        # recommended values come from the text-to-image pipeline (the model authors' defaults)
        rec = recommended_settings(self.pipe, self.name_hint, inspect.signature(self.pipe.__call__).parameters)

        steps = int(req['steps']) if req.get('steps') else rec['steps']
        guidance = float(req['guidance']) if req.get('guidance') is not None else rec['guidance']
        width, height = int(req['width']), int(req['height'])
        out_size = (width, height)

        # sizes must be a multiple of the latent patch size (VAE factor x 2) -> round, and restore at the end
        multiple = int(getattr(pipe, 'vae_scale_factor', 8)) * 2
        width, height = max(multiple, width // multiple * multiple), max(multiple, height // multiple * multiple)

        kwargs = dict(prompt=req['prompt'])
        if 'num_inference_steps' in params:
            kwargs['num_inference_steps'] = steps
        if 'width' in params:
            kwargs['width'] = width
        if 'height' in params:
            kwargs['height'] = height
        if rec['guidance_param'] and rec['guidance_param'] in params and guidance is not None:
            kwargs[rec['guidance_param']] = guidance

        strength = None
        if mode in ('img2img', 'inpaint'):
            image = Image.fromarray(np.load(req['image_path'])).convert('RGB')
            if image.size != (width, height):
                image = image.resize((width, height), Image.LANCZOS)
            kwargs['image'] = image
            if mode == 'inpaint':
                mask = Image.fromarray(np.load(req['mask_path'])).convert('L')
                if mask.size != (width, height):
                    mask = mask.resize((width, height), Image.LANCZOS)
                kwargs['mask_image'] = mask
            if 'strength' in params and req.get('strength') is not None:
                strength = float(req['strength'])
                kwargs['strength'] = strength

        negative = req.get('negative_prompt') or ''
        if 'negative_prompt' in params:
            cfg_active = guidance is not None and guidance > 1.0
            if negative.strip():
                kwargs['negative_prompt'] = negative
            elif rec['guidance_param'] == 'true_cfg_scale' and cfg_active:
                kwargs['negative_prompt'] = ' '  # Qwen-Image only runs true CFG when a negative prompt is given

        if 'generator' in params:
            kwargs['generator'] = torch.Generator('cpu').manual_seed(int(req['seed']) % (2 ** 63))

        # Large images: decode the VAE in tiles to avoid VRAM spikes (no effect at normal sizes).
        vae = getattr(pipe, 'vae', None)
        if vae is not None and hasattr(vae, 'enable_tiling'):
            vram, _ = self.memory()
            if width * height > (1536 * 1536 if vram > 14e9 else 1280 * 1280):
                vae.enable_tiling()
            elif hasattr(vae, 'disable_tiling'):
                vae.disable_tiling()

        # img2img runs only the last `strength` part of the schedule
        total = max(1, int(steps * strength)) if strength is not None else steps
        start = time.perf_counter()

        def on_step_end(p, i, t, callback_kwargs):
            send('progress', step=min(i + 1, total), total=total)
            if self.interrupt.is_set():
                p._interrupt = True
            return callback_kwargs

        if 'callback_on_step_end' in params:
            kwargs['callback_on_step_end'] = on_step_end

        log(f'{mode} {width}x{height}, steps={steps}, {rec["guidance_param"]}={guidance}, strength={strength}, '
            f'seed={req["seed"]}')
        with torch.inference_mode():
            out = pipe(**kwargs)

        if self.interrupt.is_set():
            send('interrupted')
            return

        image = out.images[0]
        if not hasattr(image, 'convert'):
            arr = np.asarray(image)
            if arr.dtype != np.uint8:
                arr = (np.clip(arr, 0, 1) * 255).round().astype(np.uint8)
            image = Image.fromarray(arr)
        image = image.convert('RGB')
        if image.size != out_size:
            image = image.resize(out_size, Image.LANCZOS)
        arr = np.asarray(image)
        if arr.max() == 0 and getattr(self, 'dtype', None) is torch.float16:
            send('warning', text='The image is black: this model overflows in fp16 on this GPU. Set '
                                 '"diffusers_dtype": "bf16" in config.txt (slower on pre-RTX-30 GPUs, but correct).')
        np.save(req['out_path'], arr)
        send('result', path=req['out_path'], steps=steps, guidance=guidance,
             guidance_param=rec['guidance_param'], pipeline=type(pipe).__name__, placement=self.placement,
             strength=strength, mode=mode, seconds=round(time.perf_counter() - start, 2))

    # ---------------- loop ----------------

    def serve(self):
        commands = queue.Queue()

        def reader():
            for line in _PROTOCOL_IN:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except Exception:
                    continue
                if msg.get('cmd') == 'interrupt':
                    self.interrupt.set()
                else:
                    commands.put(msg)
            commands.put({'cmd': 'exit'})

        threading.Thread(target=reader, daemon=True).start()

        import torch
        log(f'torch {torch.__version__}, cuda={torch.cuda.is_available()}')
        send('ready', torch=torch.__version__)

        while True:
            msg = commands.get()
            cmd = msg.get('cmd')
            try:
                if cmd == 'exit':
                    return
                elif cmd == 'ping':
                    send('pong')
                elif cmd == 'unload':
                    self.unload()
                    send('unloaded')
                elif cmd == 'generate':
                    self.generate(msg)
                else:
                    send('error', message=f'unknown command {cmd}')
            except Exception as e:
                traceback.print_exc()
                if 'out of memory' in str(e).lower():
                    self.unload()
                    e = RuntimeError(f'{e}\nOut of GPU memory. Try a smaller resolution, or set '
                                     f'"diffusers_quantization": "nf4" / "diffusers_offload": "group" in config.txt.')
                send('error', message=str(e), trace=traceback.format_exc()[-4000:])


# ---------------------------------------------------------------------------------------------
# Downloader
# ---------------------------------------------------------------------------------------------

SKIP_EXTS = ('.bin', '.pt', '.pth', '.ckpt', '.onnx', '.onnx_data', '.msgpack', '.h5', '.pb', '.tflite', '.ot')


def select_files(siblings, index):
    """Pick only the files diffusers actually loads: no root-level single-file duplicates, no .bin/onnx/flax
    copies when safetensors exist, no fp16/fp32 variant duplicates."""
    comps = [k for k, v in index.items() if not k.startswith('_') and isinstance(v, list) and len(v) >= 2 and v[1]
             # components that model_index.json loads from another repo are fetched from there; skip local copies
             and not (len(v) > 2 and isinstance(v[2], dict) and v[2].get('pretrained_model_name_or_path'))]
    by_folder = {}
    selected = []
    for s in siblings:
        path = s.rfilename
        if '/' not in path:
            if path.endswith(WEIGHT_EXTS) or path.endswith(SKIP_EXTS):
                continue  # e.g. flux1-dev.safetensors (a 23 GB single-file copy of the same weights)
            selected.append(path)
            continue
        folder = path.split('/')[0]
        if folder in comps:
            by_folder.setdefault(folder, []).append(s)

    for folder, files in by_folder.items():
        names = [f.rfilename for f in files]
        has_st = any(n.endswith('.safetensors') for n in names)
        # variants look like model.fp16.safetensors or sharded model.fp16-00001-of-00002.safetensors
        plain_st = [n for n in names if n.endswith('.safetensors') and not VARIANT_RE.search(n.split('/')[-1])]
        for n in names:
            base = n.split('/')[-1]
            if n.endswith(SKIP_EXTS) and has_st:
                continue
            if plain_st and VARIANT_RE.search(base) and (n.endswith('.safetensors') or n.endswith('.index.json')):
                continue
            if '/' in n[len(folder) + 1:]:
                continue  # nested junk (e.g. onnx/ subfolders)
            selected.append(n)
    sizes = {s.rfilename: (s.size or 0) for s in siblings}
    return selected, sum(sizes.get(p, 0) for p in selected)


def parse_repo_spec(spec):
    """Accepts 'org/name', 'org/name/file.gguf' or any huggingface.co URL (tree/blob/resolve, ?query)."""
    spec = spec.strip().split('?')[0].split('#')[0].strip('/')
    for prefix in ('https://huggingface.co/', 'http://huggingface.co/', 'huggingface.co/'):
        if spec.startswith(prefix):
            spec = spec[len(prefix):]
    parts = [p for p in spec.split('/') if p]
    repo_id = '/'.join(parts[:2])
    rest = parts[2:]
    if rest and rest[0] in ('tree', 'blob', 'resolve'):
        rest = rest[2:]  # drop "blob/main"
    filename = '/'.join(rest) or None
    return repo_id, filename


def download(spec, dest_root, token=None):
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    repo_id, filename = parse_repo_spec(spec)
    gated_repo = repo_id
    try:
        return _download(repo_id, filename, dest_root, token)
    except GatedRepoError as e:
        url = getattr(getattr(e, 'response', None), 'url', '') or ''
        for part in url.split('/models/')[-1:] + url.split('huggingface.co/')[-1:]:
            if part.count('/') >= 1 and not part.startswith('http'):
                gated_repo = '/'.join(part.split('/')[:2])
                break
        print(f'ERROR: {gated_repo} is gated. Open https://huggingface.co/{gated_repo}, accept the license, then create '
              f'a token at https://huggingface.co/settings/tokens and put it in the Token box (or run "hf auth login").')
        return 2
    except RepositoryNotFoundError:
        print(f'ERROR: {repo_id} not found (or private: a token is needed).')
        return 2


def check_disk(dest_root, needed):
    import shutil
    free = shutil.disk_usage(dest_root).free
    print(f'Download size: {needed / 1e9:.1f} GB | free disk: {free / 1e9:.1f} GB', flush=True)
    if needed > free * 0.98:
        print('ERROR: not enough free disk space.')
        return False
    return True


def download_base_components(api, base_repo, token):
    """Everything of a diffusers repo except the transformer weights (they come from the GGUF)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    info = api.model_info(base_repo, files_metadata=True)
    index = read_json(hf_hub_download(base_repo, 'model_index.json', token=token))
    files, _ = select_files(info.siblings, index)
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    files = [f for f in files if not (f.startswith('transformer/') and f.endswith(WEIGHT_EXTS + ('.index.json',)))]
    files += [s.rfilename for s in info.siblings if s.rfilename == 'transformer/config.json']
    total = sum(sizes.get(f, 0) for f in files)
    return files, total, (lambda: snapshot_download(base_repo, allow_patterns=files, token=token))


def _download(repo_id, filename, dest_root, token=None):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi(token=token)
    info = api.model_info(repo_id, files_metadata=True)
    names = [s.rfilename for s in info.siblings]
    sizes = {s.rfilename: (s.size or 0) for s in info.siblings}
    dest = os.path.join(dest_root, repo_id.replace('/', '--'))

    ggufs = [n for n in names if n.lower().endswith('.gguf')]
    if 'model_index.json' not in names and ggufs:
        return _download_gguf(api, repo_id, filename, ggufs, sizes, dest, token)

    if 'model_index.json' not in names:
        weights = [n for n in names if n.endswith(('.safetensors', '.gguf'))]
        print(f'ERROR: {repo_id} is not a diffusers-format repo (no model_index.json) and has no GGUF files.')
        if weights:
            print('It contains single files (ComfyUI / A1111 style):')
            for n in weights[:15]:
                print('   ', n)
            print('SDXL checkpoints/LoRAs from such repos go into models/checkpoints or models/loras. For other model '
                  'families use the official diffusers repo (has model_index.json) or a GGUF repo.')
        return 2

    index = read_json(hf_hub_download(repo_id, 'model_index.json', token=token))
    files, total = select_files(info.siblings, index)

    externals = []
    for k, v in index.items():
        if not k.startswith('_') and isinstance(v, list) and len(v) > 2 and isinstance(v[2], dict) \
                and v[2].get('pretrained_model_name_or_path'):
            externals.append((k, v[2]['pretrained_model_name_or_path'], v[2].get('subfolder') or ''))

    ext_total = 0
    for _, ext_repo, sub in externals:
        try:
            ext_info = api.model_info(ext_repo, files_metadata=True)
            ext_total += sum((s.size or 0) for s in ext_info.siblings
                             if s.rfilename.startswith(f'{sub}/') and not s.rfilename.endswith(SKIP_EXTS))
        except Exception:
            pass

    print(f'{repo_id}: {len(files)} files, {total / 1e9:.1f} GB'
          + (f' + {ext_total / 1e9:.1f} GB of components from other repos' if ext_total else ''), flush=True)
    if not check_disk(dest_root, total + ext_total):
        return 3

    snapshot_download(repo_id, local_dir=dest, allow_patterns=files, token=token)
    for comp, ext_repo, sub in externals:
        print(f'Downloading component "{comp}" from {ext_repo}/{sub} ...', flush=True)
        snapshot_download(ext_repo, allow_patterns=[f'{sub}/*'], token=token)

    print(f'DONE: saved to {dest}')
    return 0


def _download_gguf(api, repo_id, filename, ggufs, sizes, dest, token):
    from huggingface_hub import hf_hub_download

    if filename is None:
        if len(ggufs) > 1:
            print(f'{repo_id} has several GGUF files. Enter the one you want as "{repo_id}/<file>":')
            for n in sorted(ggufs, key=lambda n: sizes.get(n, 0)):
                print(f'   {sizes.get(n, 0) / 1e9:6.2f} GB  {repo_id}/{n}')
            print('Q8_0 is near-lossless; Q6_K/Q5_K_M are close; Q4_K_M is smaller with slightly lower quality. '
                  'Pick a file smaller than ~70% of your RAM.')
            return 2
        filename = ggufs[0]
    if filename not in ggufs:
        print(f'ERROR: {filename} not found in {repo_id}. GGUF files: {", ".join(ggufs)}')
        return 2

    print(f'{repo_id}/{filename}: {sizes.get(filename, 0) / 1e9:.2f} GB', flush=True)
    if not check_disk(os.path.dirname(dest), sizes.get(filename, 0)):
        return 3
    path = hf_hub_download(repo_id, filename, local_dir=dest, token=token)

    model_type, base_repo = gguf_base_repo(path)
    print(f'Detected {model_type}; base components (text encoder, VAE) from {base_repo}', flush=True)
    files, total, fetch = download_base_components(api, base_repo, token)
    if not check_disk(os.path.dirname(dest), total):
        return 3
    fetch()  # into the shared cache: several GGUF finetunes of one family reuse the same base
    print(f'DONE: saved to {path}')
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download', nargs=2, metavar=('REPO_ID', 'DEST_ROOT'))
    parser.add_argument('--token', default=None)
    args = parser.parse_args()

    if args.download:
        # Downloader output is meant for humans: print to the protocol stdout too.
        sys.stdout = _PROTOCOL_OUT
        os.environ.pop('HF_HUB_OFFLINE', None)
        sys.exit(download(args.download[0], args.download[1], token=args.token or os.environ.get('HF_TOKEN')))

    # Never download silently in the middle of a generation: models come from the Download button.
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    Worker().serve()


if __name__ == '__main__':
    main()
