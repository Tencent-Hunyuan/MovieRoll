[中文文档](./README_CN.md)

<div align="center">

<img src="./assets/movieroll-logo.png" alt="MovieRoll: And... Action!" width="800">

### A Systematic Framework for Rolling Out Long-Form Videos

<p align="center">
  <a href="https://scholar.google.com/citations?user=bbgjlg0AAAAJ&amp;hl=zh-CN&amp;oi=ao"><b>Yunyang&nbsp;Ge</b></a><sup>1,2,&ast;,‡</sup>, <a href="https://scholar.google.com/citations?user=gsOklKAAAAAJ&amp;hl=zh-CN&amp;oi=ao"><b>Weijie&nbsp;Kong</b></a><sup>2,&ast;</sup>, <a href="https://scholar.google.com/citations?user=MDrO_twAAAAJ&amp;hl=zh-CN&amp;oi=ao"><b>Ryan&nbsp;Xu</b></a><sup>2,&ast;</sup>, <a href="https://scholar.google.com/citations?view_op=list_works&amp;hl=en&amp;user=1xTR6qoAAAAJ"><b>Yue&nbsp;Wu</b></a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=Ypu45nIAAAAJ&amp;hl=zh-CN"><b>Qi&nbsp;Tian</b></a><sup>2</sup>, <a href="https://scholar.google.com/citations?user=lHbXg_0AAAAJ"><b>Jiangfeng&nbsp;Xiong</b></a><sup>2</sup><br>
  <a href="https://scholar.google.com/citations?user=GCOVDKoAAAAJ&amp;hl=zh-CN"><b>Bin&nbsp;Lin</b></a><sup>1,2</sup>, <a href="https://scholar.google.com/citations?user=U6bikksAAAAJ&amp;hl=zh-CN&amp;oi=ao"><b>Mingzhe&nbsp;Zheng</b></a><sup>2,3</sup>, <a href="https://scholar.google.com/citations?user=kcgdO0sAAAAJ&amp;hl=zh-CN&amp;oi=ao"><b>Shenghai&nbsp;Yuan</b></a><sup>1</sup>, <a href="https://scholar.google.com/citations?hl=zh-CN&amp;user=vtO33vQAAAAJ"><b>Zheyuan&nbsp;Liu</b></a><sup>1,2</sup>, <a href="https://scholar.google.com/citations?hl=zh-CN&amp;authuser=1&amp;user=nF_klRIAAAAJ"><b>Jian-Wei&nbsp;Zhang</b></a><sup>2,§</sup>, <a href="https://scholar.google.com/citations?user=-5juAR0AAAAJ&amp;hl=en"><b>Li&nbsp;Yuan</b></a><sup>1,†</sup><br>
  <sup>1</sup> Peking University &nbsp;·&nbsp; <sup>2</sup> Tencent Hunyuan &nbsp;·&nbsp; <sup>3</sup> The Hong Kong University of Science and Technology<br>
  <sub><sup>&ast;</sup> Equal contribution &nbsp;·&nbsp; <sup>§</sup> Project leader &nbsp;·&nbsp; <sup>†</sup> Corresponding author<br>
  <sup>‡</sup> Work done during internship at Tencent Hunyuan</sub>
</p>

[![arXiv](https://img.shields.io/badge/arXiv-2611.21339-b31b1b?logo=arxiv)](https://arxiv.org/abs/2611.21339)
[![HF Paper](https://img.shields.io/badge/%F0%9F%A4%97_Paper-Hugging_Face-red)](https://huggingface.co/papers/2611.21339)
[![Project Page](https://img.shields.io/badge/Page-Project_Page-2ea44f)](https://tencent-hunyuan.github.io/MovieRoll/)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97_Models-Hugging_Face-yellow)](https://huggingface.co/yunyangge/MovieRoll)
[![ModelScope](https://img.shields.io/badge/ModelScope-Models-624aff)](https://modelscope.cn/models/beihai123/MovieRoll)<br>
[![SGLang](https://img.shields.io/badge/Backend-SGLang_Diffusion-orange)](./sglang_movieroll/README.md)
[![vLLM-Omni](https://img.shields.io/badge/Backend-vLLM--Omni-blue)](./vllm_omni_movieroll/README.md)
[![Agent Guide](https://img.shields.io/badge/Agent-Guide-8A2BE2)](./agent/README.md)
[![License](https://img.shields.io/badge/License-Tencent_Hunyuan_Community-green)](./LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/Tencent-Hunyuan/MovieRoll?style=flat&logo=github)](https://github.com/Tencent-Hunyuan/MovieRoll/stargazers)

</div>

## 🎬 Video Demo

https://github.com/user-attachments/assets/2d4287cd-ae78-4870-8cd9-fec0edb21ecf

## 🔥 News!

- **[2026.12.18]** ⚡ Major inference speedup & **8 GB VRAM** support for `MovieRoll-Distilled` (T2V & I2V, up to 1-minute / 1,441-frame 864×480 @ 24 fps): BF16 fused fast path + two-slot async block offload, offline INT8 W8A8 + AdaLN-128 weights (now available on Hugging Face & ModelScope), SpargeAttn structured sparse attention (`--sparge-mode stable`), and untiled fused FP8/FP16 streaming VAE. On a single RTX 5090, 1-minute generation drops from **553.9 s** (lossless BF16 + SDPA/FA2 + FP16 VAE) to **170.2 s** (**3.25×**) in `32gb` mode, and runs untiled at **7.13 GiB** peak VRAM (**217.4 s**, **2.55×**) in `8gb` mode. This optimization workflow benefited from [ResearchBoost-Agent (RBA)](https://github.com/DAGroup-PKU/ResearchBoost-Agent). See [Fast & 8 GB inference](#int8-8gb).
- **[2026.12.14]** 🎉 Consumer GPU support for `MovieRoll-Distilled` (T2V & I2V) with automatic VRAM tiering, staged low-RAM loading, and `FA3 → FA2 → SDPA` attention fallback.
- **[2026.11.16]** 🚀 Day-0 support for [SGLang Diffusion](./sglang_movieroll/README.md) and [vLLM-Omni](./vllm_omni_movieroll/README.md).
- **[2026.11.16]** 🎉 We release the MovieRoll code!

<a id="todo"></a>

## ✅ TODO List

- [x] Release training and inference code
- [x] Release model weights
- [x] Support SGLang and vLLM-Omni
- [x] Support consumer GPUs (RTX 5090 / 4090 / 4070 Ti and **8 GB+ VRAM** GPUs for `MovieRoll-Distilled`, including 1-minute generation)
- [ ] Add Gradio support
- [x] Improve inference efficiency (BF16 fused fast path, offline INT8 + AdaLN-128 folding, SpargeAttn `stable` mode, untiled fused streaming VAE)
- [x] Add streaming playback (12 GB+): decode and output video while generation continues (native inference via `--stream-playback`)

<a id="overview"></a>

## 🔎 Overview

MovieRoll is a systematic framework for rolling out long-form videos, from a supervised Base model to a few-step Distilled model. Its training and inference designs work together to reduce degradation as generation continues.

- **Base to Distilled:** window-wise teacher forcing trains MovieRoll-Base; ODE initialization and cumulative long tuning (CuLT-DMD) produce MovieRoll-Distilled.
- **Long-rollout generation:** joint window denoising, hierarchical KV caching, and cache recomputation support continuous generation; AnnealCFG reduces guidance toward the clean endpoint in the Base model.
- **Single- and multi-event control:** generate from one prompt or an ordered sequence of event prompts, with released text-to-video and image-to-video checkpoints.

<p align="center">
  <img src="./assets/movieroll-overview.webp" alt="MovieRoll overview: window-wise training, hierarchical KV caching, cumulative long tuning, and rolling generation" width="100%">
</p>

<a id="models"></a>

## 🎁 Model Zoo

| Model | Supported tasks | Resolution (H × W) | Denoising steps | Guidance | Download |
|---|---|---|---|---|---|
| MovieRoll-Base | T2V (text-to-video), I2V (image-to-video) | 480p (arbitrary aspect ratios) | 50 | AnnealCFG | [HuggingFace](https://huggingface.co/yunyangge/MovieRoll/tree/main/base)/[ModelScope](https://modelscope.cn/models/beihai123/MovieRoll) |
| MovieRoll-Distilled (T2V) | T2V (text-to-video) | 480 × 864 / 864 × 480 | 5 | No CFG | [HuggingFace](https://huggingface.co/yunyangge/MovieRoll/tree/main/distilled/t2v)/[ModelScope](https://modelscope.cn/models/beihai123/MovieRoll) |
| MovieRoll-Distilled (I2V) | I2V (image-to-video) | 480 × 864 / 864 × 480 | 5 | No CFG | [HuggingFace](https://huggingface.co/yunyangge/MovieRoll/tree/main/distilled/i2v)/[ModelScope](https://modelscope.cn/models/beihai123/MovieRoll) |
| MovieRoll-Distilled (T2V, INT8) | T2V (inference-only, INT8 + AdaLN-128) | 480 × 864 / 864 × 480 | 5 | No CFG | [HuggingFace](https://huggingface.co/yunyangge/MovieRoll/tree/main/distilled/t2v-int8)/[ModelScope](https://modelscope.cn/models/beihai123/MovieRoll) |
| MovieRoll-Distilled (I2V, INT8) | I2V (inference-only, INT8 + AdaLN-128) | 480 × 864 / 864 × 480 | 5 | No CFG | [HuggingFace](https://huggingface.co/yunyangge/MovieRoll/tree/main/distilled/i2v-int8)/[ModelScope](https://modelscope.cn/models/beihai123/MovieRoll) |

<a id="setup"></a>

## 🛠️ Environment

### Runtime and GPU setup

The commands below use Python 3.12, CUDA-enabled PyTorch >= 2.10, torchvision >= 0.25, and the installed FlashAttention kernels. FlashAttention-3 is built from its `hopper/` directory and needs a Hopper (sm90) GPU such as the H100; check that the kernel build supports your GPU before starting a long run. Run all commands from the repository root after installation.

| Launch configuration | Purpose | Settings |
|---|---|---|
| 8 GPUs | Optional multi-GPU inference | `torchrun --nproc_per_node=8`; `--sp-size 8`, `--shard-world 8` |
| 1 GPU (Server) | Default Quick Start (Base & Distilled) | `python`; `--sp-size 1`; Distilled auto mode stages models at 36–48 GiB and keeps them on GPU above 48 GiB |
| 1 GPU (Consumer, >= 8 GB) | `MovieRoll-Distilled` (T2V & I2V, up to 1 min) | `python`; `--sp-size 1`; auto-detected via `--vram-mode auto` (or `8gb` / `12gb` / `16gb` / `24gb` / `32gb`) |

For other GPU counts, `--sp-size` must divide both the GPU count and the model's 16 attention heads; with FSDP, `--shard-world` must also divide the GPU count and be divisible by `--sp-size`. Single-process inference does not use FSDP. The examples use BF16 transformer computation.

**Consumer GPUs (`MovieRoll-Distilled` T2V & I2V):** Single-GPU distilled inference selects a preset automatically with `--vram-mode auto`, or explicitly via `--vram-mode {auto,8gb,12gb,16gb,24gb,32gb,off}` (32 GB host RAM recommended; INT8 AdaLN-128 recommended on 8 GB GPUs).

| `--vram-mode` | Target GPUs | Recommended Weights | Offload / KV / VAE Strategy | Peak VRAM (1-min 1,441f, 864×480) |
|---|---|---|---|---|
| `8gb` | 8 GB | INT8 AdaLN-128 | Two-slot async block offload, CPU KV, untiled low-memory fused VAE (tiling fallback) | **7.13 GiB** (INT8 + stable Sparge) |
| `12gb` / `16gb` | 12–16 GB (e.g., RTX 4070 Ti / 4080 / 5070 Ti / 5080) | BF16 or INT8 | Resident prefix blocks + two-slot async offload, CPU KV, untiled fused VAE (tiling fallback) | **~10–15 GiB** (tier / precision dependent) |
| `24gb` | 24 GB (e.g., RTX 4090 / 3090) | BF16 or INT8 | Resident prefix (all 54 blocks for INT8 AdaLN-128) + async offload, hybrid KV (6 GPU + 48 CPU), untiled fused VAE | **~18–22 GiB** |
| `32gb` | 32 GB (e.g., RTX 5090) | BF16 or INT8 | Resident prefix (all 54 blocks for INT8 AdaLN-128) + async offload, all-GPU KV, untiled fused VAE | **~18–25 GiB** |
| `off` | >= 48 GB (e.g., A100 / H100 / H200) | BF16 | Disable presets; keep weights on GPU unless explicitly offloaded | Full GPU-resident path |

**1-minute (1,441 frames, 864×480 @ 24 fps) benchmark on a single RTX 5090** (same prompt, warm DiT + untiled streaming VAE + MP4):

| Configuration | Precision (DiT / VAE) | `--vram-mode` | DiT | VAE + MP4 | Total | Speedup | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|
| BF16 + SDPA + FP16 cuDNN VAE | Lossless / Lossless | `32gb` | 471.8 s | 82.2 s | **553.9 s** | 1.00× | 27.46 GiB |
| BF16 + FA2 + FP16 cuDNN VAE | Lossless / Lossless | `32gb` | 469.4 s | 82.0 s | **551.4 s** | 1.00× | 27.46 GiB |
| BF16 + SageAttention + FP8 VAE | BF16 weights + Sage / FP8 | `32gb` | 318.1 s | 38.1 s | **356.3 s** | 1.55× | 17.37 GiB |
| INT8 AdaLN-128 + SageAttention + FP8 VAE | INT8 + Sage / FP8 | `32gb` | 193.0 s | 36.1 s | **229.1 s** | 2.42× | 22.95 GiB |
| INT8 AdaLN-128 + SpargeAttn (`stable`) + FP8 VAE | INT8 + Sparge / FP8 | `32gb` | 133.7 s | 36.5 s | **170.2 s** | **3.25×** | 25.27 GiB |
| INT8 AdaLN-128 + SpargeAttn (`stable`, capped 8 GB) + FP8 VAE | INT8 + Sparge / Low-mem FP8 | `8gb` | — | — | **217.4 s** | **2.55×** | **7.13 GiB** |

```bash
git clone --single-branch https://github.com/Tencent-Hunyuan/MovieRoll.git && cd MovieRoll
conda create -n movieroll python=3.12 -y && conda activate movieroll
pip install -e .                              # core inference & training (or: pip install -r requirements.txt)
# pip install -e ".[train]"                   # optional: wandb, webcolors, modelscope for training

# Optional on consumer GPUs: attention automatically falls back FA3 -> FA2 -> PyTorch SDPA.
# Install FlashAttention-2 (Ampere / Ada / Blackwell) and/or FlashAttention-3 (Hopper / sm90) for faster inference:
pip install flash-attn --no-build-isolation        # FlashAttention-2
git clone --recursive https://github.com/Dao-AILab/flash-attention.git
cd flash-attention/hopper && pip install . --no-build-isolation && cd ../..  # FlashAttention-3 (Hopper only)
```

<details>
<summary>⚡ Optional: SageAttention 2 (Hopper & Consumer GPUs: RTX 30/40/50 Series)</summary>

SageAttention speeds up DiT sampling by about **1.4×–1.5×** (verified on Hopper `sm90` and single-GPU RTX 5090 `sm120`
with `--vram-mode auto`: 81-frame DiT rollout drops from 33 s to 23 s). Install from the verified commit **`eed55af`**
(fixes the `v2.2.0` tag Hopper kernel bug and adds CUDA stream / device-guard / int64-offset / Blackwell fixes), then
pass `--attention-backend sage`. Outputs are visually very close to default FA3/SDPA, but not bit-identical.

Minimum CUDA Toolkit versions by GPU architecture: Ampere (`8.0`/`8.6`, RTX 3090) ≥ 12.0 · Hopper (`9.0`, H100/H200) ≥ 12.3 · Ada (`8.9`, RTX 4090/4070 Ti) ≥ 12.4 · Blackwell (`12.0`, RTX 5090/5080/5070 Ti) ≥ 12.8.

```bash
# PyTorch 2.10–2.13:
pip install -e ".[sage]" --no-build-isolation

# Or build from source (recommended when targeting a specific arch or on PyTorch >= 2.14):
git clone https://github.com/thu-ml/SageAttention.git && cd SageAttention
git checkout eed55af
# If using PyTorch >= 2.14 (which requires C++20 ATen headers):
#   sed -i 's/-std=c++17/-std=c++20/g' setup.py
# Optional: set TORCH_CUDA_ARCH_LIST (e.g. "8.9" for 4090, "12.0" for 5090, "9.0" for H100/H200)
EXT_PARALLEL=4 MAX_JOBS=8 pip install . --no-build-isolation && cd ..
```

</details>

<details>
<summary>⚡ Optional: SpargeAttn (Sparse Attention for Distilled 1-Minute Speedup)</summary>

[SpargeAttn](https://github.com/thu-ml/SpargeAttn) (`spas_sage_attn`) accelerates long-context DiT sampling on Ampere / Ada / Hopper / Blackwell GPUs. Pass `--attention-backend sparge --sparge-mode stable` (recommended; keeps clean KV writes, KV rebuilds, and event-switch transitions dense). Installing `sage` alongside `sparge` accelerates those dense calls too.

```bash
# PyTorch 2.10–2.13 (install both SageAttention and SpargeAttn):
pip install -e ".[sage,sparge]" --no-build-isolation

# Or build SpargeAttn from source (recommended when targeting a specific arch or on PyTorch >= 2.14):
git clone https://github.com/thu-ml/SpargeAttn.git && cd SpargeAttn
git checkout ae5b629
# If using PyTorch >= 2.14 (which requires C++20 ATen headers):
#   sed -i 's/-std=c++17/-std=c++20/g' setup.py
# Optional: set TORCH_CUDA_ARCH_LIST (e.g. "8.9" for 4090, "12.0" for 5090, "9.0" for H100/H200)
EXT_PARALLEL=4 MAX_JOBS=8 pip install . --no-build-isolation && cd ..
```

</details>

### 🧱 Download Checkpoints

The MovieRoll weights are hosted on Hugging Face ([yunyangge/MovieRoll](https://huggingface.co/yunyangge/MovieRoll)) and ModelScope ([beihai123/MovieRoll](https://modelscope.cn/models/beihai123/MovieRoll)). For Hugging Face, accept the repository's access conditions and authenticate with `hf auth login` before downloading gated weights.

**1. Download one MovieRoll checkpoint.** Set `MODEL` to `base`, `distilled/t2v`, `distilled/i2v`, `distilled/t2v-int8`, or `distilled/i2v-int8`:

```bash
MODEL=distilled/t2v
# From Hugging Face
hf download yunyangge/MovieRoll --include "$MODEL/*" --local-dir ./ckpts/movieroll
# Or from ModelScope
modelscope download --model beihai123/MovieRoll --include "$MODEL/*" --local_dir ./ckpts/movieroll
```

**2. Download the shared VAE and text encoders.** These are required for inference with any of the three checkpoints:

```bash
hf download tencent/HunyuanVideo-1.5 --include 'vae/*' --local-dir ./ckpts
hf download Qwen/Qwen2.5-VL-7B-Instruct --local-dir ./ckpts/text_encoder/llm
hf download google/byt5-small --local-dir ./ckpts/text_encoder/byt5-small
modelscope download --model AI-ModelScope/Glyph-SDXL-v2 --local_dir ./ckpts/text_encoder/Glyph-SDXL-v2
```

```text
ckpts/
├── vae/
├── text_encoder/
│   ├── llm/
│   ├── byt5-small/
│   └── Glyph-SDXL-v2/
└── movieroll/
    ├── base/                    # download if selected
    └── distilled/
        ├── t2v/                 # download if selected
        ├── i2v/                 # download if selected
        ├── t2v-int8/            # optional pre-quantized INT8 (inference-only)
        └── i2v-int8/            # optional pre-quantized INT8 (inference-only)
```

Each selected model directory contains `config.json` and `model.safetensors`. Its config supplies model-specific sampling defaults; reference copies are in [`movieroll/configs/models/`](./movieroll/configs/models). Training initialization weights are covered in the [training guide](./docs/TRAINING.md).

<a id="for-agents"></a>

## 🤖 For Agents

You can ask a coding agent with access to this repository to read the relevant task folder under [`agent/`](./agent). Start with its `SKILL.md` (or `SKILL_CN.md` for Chinese), follow the linked references as needed, and carry out your task using those instructions.

| Task | Skill folder |
|---|---|
| Rewrite text-to-video, image-to-video, or multi-event prompts | [streaming-video-prompt-rewrite](./agent/streaming-video-prompt-rewrite) |
| Run inference or any training stage | [movieroll-run](./agent/movieroll-run) |
| Port MovieRoll's methods to another codebase | [movieroll-port](./agent/movieroll-port) |
| Deploy and run inference with SGLang Diffusion | [movieroll-sglang](./agent/movieroll-sglang) |
| Deploy and run inference with vLLM-Omni | [movieroll-vllm-omni](./agent/movieroll-vllm-omni) |

For example, tell your agent:

> Read `agent/movieroll-run/SKILL.md` and its relevant references, then help me run MovieRoll-Distilled text-to-video inference on a single GPU using the prompt in Quick Start.

See [`agent/README.md`](./agent/README.md) for more details.

<a id="quick-start"></a>

## 🚀 Quick Start

After downloading the model weights, run the following command from the repository root to generate a video.

```bash
python generate_movieroll.py \
  --model ckpts/movieroll/distilled/t2v --sp-size 1 \
  --prompt "In a softly lit, modern living room, a surreal event unfolds as a single orange and white clownfish swims gracefully through the air, continuously circling the head of a young man. The man, in his early twenties with dark, curly hair, sits calmly at a wooden desk, wearing a comfortable cream-colored knit sweater. His expression is one of quiet awe, his eyes subtly tracking the fish's rhythmic, looping path around him. The clownfish moves as if through water, its fins gently propelling it forward in a steady, circular motion. Its scales glisten with a wet sheen under the warm, diffused light coming from a large window to the left, and a few stray, glistening water droplets seem to trail in its wake, hanging in the air for a moment before vanishing. In the background, intentionally out of focus, sits a rectangular glass fish tank filled with clear blue water and swaying green aquatic plants, the source of this airborne marvel. The camera remains static in a medium shot, maintaining an eye-level perspective with the seated man. This fixed viewpoint captures both the man's serene reaction and the fish's complete, unending orbit around his head, emphasizing the dreamlike and continuous nature of the scene. Cinematic photography realistic style." \
  --seed 4890 --video-length 721 \
  --output-dir ./outputs
```

Output: `./outputs/samples/default/rank0_sample_0.mp4`.

<a id="int8-8gb"></a>

### Fast consumer GPU & 8 GB inference

**Option A — Lossless BF16 fast path (16–32 GB GPUs, out of the box):** Use the downloaded BF16 distilled checkpoint directly with `--sp-size 1` and `--vram-mode auto` (the default). Fused BF16 DiT kernels, two-slot async block offload, and the untiled fused streaming VAE activate automatically; add `--attention-backend sage` for extra speedup if SageAttention is installed.

**Option B — Offline INT8 + SpargeAttn (fastest on 12–32 GB GPUs, recommended on 8 GB GPUs):** Install SageAttention and [SpargeAttn](https://github.com/thu-ml/SpargeAttn) (`spas_sage_attn`), then either download the pre-quantized `distilled/t2v-int8` / `distilled/i2v-int8` folder directly from Hugging Face or ModelScope, or generate it locally once on CPU via `quantize_int8` (**inference-only**, rejected by training entry points). The same quantized folder works across `8gb`–`32gb` single-GPU presets and multi-GPU sequence parallelism.

```bash
# 1. Download pre-quantized weights (or quantize locally on CPU):
# hf download yunyangge/MovieRoll --include "distilled/t2v-int8/*" --local-dir ./ckpts/movieroll
python -m movieroll.scripts.quantize_int8 \
  --input ckpts/movieroll/distilled/t2v \
  --output ckpts/movieroll/distilled/t2v-int8 --device cpu --adaln-rank 128

# 2. 1-minute (1,441 frames) inference (use --vram-mode auto on any GPU, or --vram-mode 8gb explicitly)
python generate_movieroll.py \
  --model ckpts/movieroll/distilled/t2v-int8 --sp-size 1 \
  --prompt "A climber ascends an indoor climbing wall as the camera follows her." \
  --seed 3374 --video-length 1441 --vram-mode auto \
  --attention-backend sparge --sparge-mode stable --vae-conv-mode auto \
  --output-dir ./outputs
```

Leave `--stream-playback` disabled on 8 GB GPUs so the DiT is released before VAE decoding. Streaming playback keeps both models resident and requires at least 12 GB of VRAM.

<a id="inference-options"></a>

## ⚙️ Inference Options

Common inference options are listed below. `--model` (or `--dit-weight`) is required; model-dependent defaults such as `--context-noise` come from the selected checkpoint config.

```bash
--model ckpts/movieroll/base       # required (or --dit-weight for a bare .safetensors), the model folder: base (50 steps with AnnealCFG), distilled/t2v or distilled/i2v (5 steps)
--prompt "..."                     # one prompt for the whole video
--prompt-list "..." "..." "..."    # several prompts, played one after another in a single video (multi-event)
--prompt-csv prompts.csv           # a batch: columns index, seed, prompt (or event_1..event_N), optional input_image
--input-image first_frame.jpg      # image-to-video: the image, scaled and center-cropped to the video size, becomes the first frame (best with distilled/i2v)
--video-length 721                 # frames, of the form 16k+1: 241 = 10 s, 721 = 30 s, 1441 = 60 s
--height 480 --width 864           # resolution, multiples of 16
--seed 930                         # noise seed of --prompt / --prompt-list (defaults to --global-seed 930); CSV rows use their seed column
--context-noise 0.15               # noise added to the cached history; the model's config sets it: 0.05 (base), 0.15 (distilled/t2v), 0 (distilled/i2v)
--vram-mode auto                   # auto | 8gb | 12gb | 16gb | 24gb | 32gb | off (single-GPU distilled VRAM tier)
--attention-backend auto           # auto (FA3 -> FA2 -> SDPA), or explicit fa3 | fa2 | sdpa | sage | sparge
--sparge-mode stable               # stable (layered + dense KV/event-switch protection) or uniform (with --sparge-topk 0.35)
--vae-conv-mode auto               # auto | fp8 | cudnn | eager (convolution mode for the fused FP16 streaming VAE)
--vae-parallel-mode none           # sp: split the VAE decode (PS-VAE) across each sequence-parallel group
--sp-size 8                        # sequence-parallel group size; 8 for eight GPUs, 1 for a single GPU
--shard-world 8                    # FSDP shard group size; must divide the number of GPUs (with fewer than 8, use that number)
--num-videos-per-prompt 1          # videos per prompt, each with its own noise
--output-type video                # video (mp4), pt (decoded tensor) or latent (distilled only)
--output-dir ./outputs             # where the videos are written
--stream-playback false            # write MP4 during rollout (distilled only, 12 GB+ VRAM, incompatible with PS-VAE)
```

Example `--prompt-csv` files, single- and multi-event, for the base and distilled models, are in [`example/`](./example).
Each column used by the reader must appear only once. For example, use `event_1,event_2` for two events. A repeated `event_1` is rejected on line 1.

<a id="prompt-rewriting"></a>

### ✍️ Prompt Rewriting

MovieRoll works best with long, detailed prompts: a fixed or subject-tracking camera, motion that can keep going, and
one consistent setting across events. The prompt-rewrite skills in [`agent/`](./agent) turn a short idea, or a list
of events, into prompts of that kind:

- [`SKILL.md`](./agent/streaming-video-prompt-rewrite/SKILL.md) for English prompts
- [`SKILL_CN.md`](./agent/streaming-video-prompt-rewrite/SKILL_CN.md) for Chinese prompts

Both live in [`agent/streaming-video-prompt-rewrite`](./agent/streaming-video-prompt-rewrite) and a coding agent can
load either (for Claude Code, copy the folder into `.claude/skills/`). The matching `system_prompt.md` /
`system_prompt_CN.md` also works as a system prompt for any LLM (its base section plus one mode's section, or
`build_system_prompt(mode)` in `scripts/validate_prompt.py`), and the same script checks the rewritten prompts in
either language.

<a id="backends"></a>

## ⚡ Inference Backends

The examples above use the native MovieRoll entry point. For framework integration, follow the corresponding backend guide; each guide includes its own environment, model assembly, and inference commands.

| Backend | Documentation |
|---|---|
| SGLang Diffusion | [Setup and inference](./sglang_movieroll/README.md) |
| vLLM-Omni | [Setup and inference](./vllm_omni_movieroll/README.md) |

<a id="training"></a>

## 🎓 Training

MovieRoll is trained in four stages:

```
HunyuanVideo-1.5 480p T2V
  └─① Streaming SFT, single-event ──▶ MovieRoll-Base
       └─② Streaming SFT, multi-event ──▶ multi-event Base
            └─③ ODE initialization ──▶ few-step student
                 ├─④ CuLT-DMD ──▶ MovieRoll-Distilled (text-to-video)
                 └─④ CuLT-DMD with ACS ──▶ MovieRoll-Distilled (image-to-video)
```

See the [training guide](./docs/TRAINING.md) for data preparation, stage-specific configurations, and launch commands.

<a id="contributing"></a>

## 🤝 Contributing

Contributions are welcome! Before opening a Pull Request, please read the [contributing guide](./docs/CONTRIBUTING.md) for PR format, verification guidelines, and licensing terms, and follow the [PR template](./docs/PULL_REQUEST_TEMPLATE.md).

## 🙏 Acknowledgement

- [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5)
- [LongLive](https://github.com/NVlabs/LongLive)
- [Self Forcing](https://github.com/guandeh17/Self-Forcing)
- [Causal Forcing](https://github.com/thu-ml/Causal-Forcing)
- [Helios](https://github.com/PKU-YuanGroup/Helios)
- [Rolling Forcing](https://github.com/TencentARC/RollingForcing)
- [FlashAttention](https://github.com/Dao-AILab/flash-attention)
- [SageAttention](https://github.com/thu-ml/SageAttention)
- [SpargeAttn](https://github.com/thu-ml/SpargeAttn)
- [SGLang](https://github.com/sgl-project/sglang)
- [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL)
- [Glyph-ByT5](https://github.com/AIGText/Glyph-ByT5)
- [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent)

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Tencent-Hunyuan/MovieRoll&type=Date)](https://star-history.com/#Tencent-Hunyuan/MovieRoll&Date)

<a id="community-contributors"></a>

## 🤝 Community Contributors

<a href="https://github.com/Tencent-Hunyuan/MovieRoll/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=Tencent-Hunyuan/MovieRoll" alt="Community contributors" />
</a>

<a id="license"></a>

## 📄 License

MovieRoll was forked from [HunyuanVideo-1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) at commit `60783e7`
and is released under the same [TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT](./LICENSE).

<a id="citation"></a>

## 📚 Citation

If you find our work useful, please cite:

```bibtex
@misc{ge2026movierollsystematicframeworkrolling,
      title={MovieRoll: A Systematic Framework for Rolling Out Long-Form Videos},
      author={Yunyang Ge and Weijie Kong and Ryan Xu and Yue Wu and Qi Tian and Jiangfeng Xiong and Bin Lin and Mingzhe Zheng and Shenghai Yuan and Zheyuan Liu and Jian-Wei Zhang and Li Yuan},
      year={2026},
      eprint={2611.21339},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.21339},
}
```

<a id="contact"></a>

## 📬 Contact

For questions or collaboration, please contact [yunyang@stu.pku.edu.cn](mailto:yunyang@stu.pku.edu.cn).
