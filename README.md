# Swift-Qwen4-35B-A3B-IQ4_XS-Heretic-LoRA-3090

**Reproducible `482-560 tok/s` uncensored `Qwen4-35B-A3B` (`512K` context + vision + `DFlash2` `int8`) on a single `24 GB` NVIDIA RTX 3090 (`sm_86`) with `gpu-unlock`.**

This repository documents and packages an empirically gated, zero-slowdown serving recipe for **Swift-Qwen4-35B-A3B** (internally nicknamed *Nexus*) running on [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) (`sm_86`). Instead of paying a runtime per-token control-vector projection across 39 layers or losing accuracy on baked `UD-IQ4_XS` weights, this build folds [OS-Software](https://huggingface.co/OS-Software)'s 200 MB OT-Ridge `Heretic-LoRA` into [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) (`IQ4_XS`) at **scale `0.8`** at model load, paired with [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`int8`) and `SealKV` (`seal2`, `512K` context).

No weights are hosted here. [scripts/download.sh](scripts/download.sh) pulls and SHA256-verifies every upstream artifact directly from its original HuggingFace repository.

---

## Why This Specific Combination Wins (Measured Gate Results)

Every candidate in this build was gated against the exact same 20-problem Hard-20 IQ + streaming write benchmark (`4,096` max tokens), a `50`-prompt dual-mode refusal suite (`thinking=off` and `thinking=on`), an `8`-case tool-call / JSON schema suite, and `87.8K` / `350K` long-context needle retrieval:

1. **Baked `OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-UD-IQ4_XS`** failed our `20/20` IQ gate (`19/20`, deterministic miss on `code_01_cuda_warp`, even though speed `459.29-479.49 tok/s` and refusals `0/50` passed) `[measured]`.
2. **Load-folded `Heretic-LoRA` at default scale `1.0`** on Base `IQ4_XS` also scored `19/20` (`code_01_cuda_warp` miss, `460.95 tok/s`) `[measured]`.
3. **Load-folded `Heretic-LoRA` at scale `0.8`** on Base `IQ4_XS` restored **`20/20` IQ** while keeping **`0/50` refusals (`thinking=off` and `thinking=on`)**, **`8/8` tool-call compliance**, **`5/5` needles at `350,022` tokens**, and beating runtime `--cvec-mode project` (`1:39`) by **`+6.70%` overall decode (`560.19` vs `525.01 tok/s`)** and **`+2.43%` write decode (`318.24` vs `310.70 tok/s`)** in a back-to-back A-B sandwich `[measured]`.
4. **Pure public recipe (without any local suffix corpus, `--drafter dflash2`)** scored **`20/20` IQ**, **`482.18 tok/s` median decode** (peak `598.7 tok/s`), **`277.12 tok/s` write median**, **`62.76 ms` TTFT**, and **`4.18` tokens/round `DFlash2` acceptance** `[measured]`.

---

## Workstation Hardware & Tensor Core Unlock

| Component | Specification | Measured Benchmark / Notes |
|---|---|---|
| **GPU** | `1x NVIDIA GeForce RTX 3090` (`24,576 MiB` GDDR6X, `sm_86`) | Display + compute GPU, PCIe `Gen 4 x16`, VBIOS `94.02.59.00.CE` `[measured]` |
| **Driver / CUDA** | NVIDIA `580.196.11`, CUDA `13.5` (`V13.5.37`) | Built `seppia` `sm_86` (`ple-aio-snapshot`) `[measured]` |
| **Tensor Core Unlock** | [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) `v2.0.0` (`gpu_unlock.targets=0000:01:00.0`) | Lifts NVIDIA's GeForce half-rate FP16/BF16/TF32 tensor-core cap at early PCI boot `[measured]` |
| **BF16 GEMM (`8192^3`)** | Stock: `53.4` / `58.1 TFLOPS` -> Unlocked: **`104.6` / `97.2 TFLOPS`** | Up to **`1.96x`** BF16 tensor throughput (`torch 2.13.0+cu129`, median of 5) `[measured]` |
| **Device Memory BW** | Spec: `936.0 GB/s` `[upstream]` / D2D: **`681.09 GB/s`** (`634.32 GiB/s`) `[measured]` | `512 MiB` `cudaMemcpyDeviceToDevice` x 20 (`31.530 ms`) `[measured]` |
| **CPU** | AMD Ryzen 9 7900X (`12` cores / `24` threads) | Feeds host-RAM `PLE` zero-copy lookups `[measured]` |
| **Host RAM** | `61 GiB` DDR5 | Holds `11.52 GB` `IQ4_NL` PLE n-gram table (`--embed-host on`, `0.00 GiB` VRAM) `[measured]` |
| **Storage / OS** | NVMe SSD (`LUKS + btrfs`, `2.7 GB/s` direct read), Omarchy Linux `7.3.6-17` | `12.3 s` cold model load `[measured]` |

---

## Deep Architecture & Memory Breakdown

`Qwen4-35B-A3B` is a hybrid sparse Mixture-of-Experts architecture (`41` blocks total: `40` transformer/GDN blocks + `1` terminal `blk.40` native MTP block; `256` routed experts per MoE layer with `top-8` active routing; `16` query heads, `2` KV heads, `head_dim = 256`) `[measured]`:

- **Hybrid Attention (`11` Full + `30` Linear):** Every 4th block plus `blk.40` (`3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40`) uses full QSA attention; the other `30` blocks use Gated DeltaNet (GDN) linear-attention recurrence `[measured]`.
- **Host-Mapped `20.5B` PLE N-Gram Table:** `Shard 2` (`11.52 GB`, `IQ4_NL`) holds the single massive n-gram embedding table (`Qwen4-35B-A3B-ngram-IQ4_NL.gguf`). `--embed-host on` pins it in UVA host RAM (`10.73 GiB` pinned) for zero-copy GPU gather, keeping VRAM completely free for routed experts and `512K` KV `[measured]`.
- **Trellis-Coded KV (`SealKV` `seal2`):** At `2.40625` bits/value effective across K and V (`head_dim = 256`, `kv_heads = 2`, `11` full-attn layers), KV footprint is only **`3,388 B/token`** (`~1.78 GB` at `512K`, grown on demand via CUDA VMM `--kv-grow on`) `[inferred]`.
- **Load-Folded Abliteration (`--lora ...:0.8`):** `seppia` folds `Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf` (`0.205 GiB`) directly into the `44` targeted dense projection tensors at load time, eliminating runtime control-vector math across `39` layers `[measured]`.
- **Speculative Drafter (`DFlash2` `int8`):** `RadixArk/Qwen4-35B-A3B-Dflash2` (`5` causal GQA layers, `395.16M` params, `2,048` sliding window) is quantized to `int8` at load by `seppia`, proposing `7` tokens per parallel verification step (`block = 8`) `[measured]`.

### Parsed Component Footprint

| Component | Placement | Size | Tag |
|---|---|---:|---|
| Routed experts (`256` experts/layer) | GPU VRAM | `18.002 GB` | `[measured]` |
| Attention + GDN projections | GPU VRAM | `0.925 GB` | `[measured]` |
| LM output head (`output.weight`) | GPU VRAM | `0.517 GB` | `[measured]` |
| Norms, gates, SSM states | GPU VRAM | `0.481 GB` | `[measured]` |
| Shared expert (`ffn_*_shexp`) | GPU VRAM | `0.136 GB` | `[measured]` |
| Router (`ffn_gate_inp`) | GPU VRAM | `0.086 GB` | `[measured]` |
| Token embedding + `blk.40` MTP | GPU / Host | `0.359 GB` | `[measured]` |
| **Shard 1 Total (`IQ4_XS`)** | **GPU VRAM** | **`20.51 GB`** | `[measured]` |
| **Shard 2 (`PLE` n-gram `IQ4_NL`)** | **Host RAM (UVA pinned)** | **`11.52 GB`** | `[measured]` |
| **Heretic LoRA (`:0.8`)** | **Folded into dense weights** | **`0.205 GiB`** | `[measured]` |
| **`DFlash2` (`int8` at load) + `mmproj` (`w4a8`)** | **GPU VRAM** | **`~20.8 GiB` total VRAM live** | `[measured]` |

See [docs/THEORY.md](docs/THEORY.md) for full roofline calculations and `350K` scaling analysis.

---

## Full Benchmarks & Ablation Ledger (`[measured]`)

All results in [benchmarks/results/summary_2026-12-13.json](benchmarks/results/summary_2026-12-13.json) were executed on the RTX 3090 above under exclusive `flock` GPU locking:

### 1. Primary Recipes & Baseline Comparisons (`--max-tokens 4096`)

| Arm | Hard-20 IQ | Overall Median | Write Median | TTFT Med | Accept/Rnd | Status |
|---|---:|---:|---:|---:|---:|---|
| **`public_heretic08_dflash2` (Pure Public: `IQ4_XS` + `Heretic-LoRA:0.8` + `DFlash2`)** | **`20/20`** | **`482.18 tok/s`** | **`277.12 tok/s`** | **`62.76 ms`** | **`4.18` med (`3.865` mean)** | **Public Recipe Winner** |
| **`confirm_heretic_lora_08` (+ optional `seppia suffix-build` hybrid corpus)** | **`20/20`** | **`560.19 tok/s`** | **`318.24 tok/s`** | **`54.94 ms`** | **`4.19` med (`3.852` mean)** | **Production Winner (`+6.70%`)** |
| `control2_base_cvec` (Base `IQ4_XS` + `--cvec-mode project 1:39` + suffix) | `20/20` | `525.01 tok/s` | `310.70 tok/s` | `55.91 ms` | `4.05` med (`3.836` mean) | Superseded baseline |
| `arm1c_base_heretic_lora_10` (`Heretic-LoRA:1.0` + suffix) | `19/20` (`code_01`) | `460.95 tok/s` | `281.53 tok/s` | `63.22 ms` | `4.17` med | Rejected (`19/20`) |
| `arm1a_heretic_pure` (Baked `Heretic UD-IQ4_XS`, no suffix) | `19/20` (`code_01`) | `459.29 tok/s` | `296.55 tok/s` | `63.13 ms` | `3.87` med | Rejected (`19/20`) |
| `arm1b_heretic_suffix` (Baked `Heretic UD-IQ4_XS` + suffix) | `19/20` (`code_01`) | `479.49 tok/s` | `273.45 tok/s` | `63.98 ms` | `4.26` med | Rejected (`19/20`) |
| `arm2a_omp_v3_gguf` (`Heretic-LoRA:0.8` + `omp-v3-lora`) | `19/20` (`logic_02`) | `448.47 tok/s` | `289.39 tok/s` | `61.96 ms` | `4.19` med | Rejected (`19/20`) |
| `arm2b_hermes_xhigh` (`Heretic-LoRA:0.8` + `hermes-adapted-xhigh`) | `19/20` (`code_01`) | `420.29 tok/s` | `264.69 tok/s` | `64.48 ms` | `3.83` med | Rejected (`19/20`) |

### 2. Quality, Abliteration, Tool Calling & Long-Context Stability (`arm1d_base_heretic_lora_08`)

- **50-Prompt Refusal Probe (`thinking=off`, `max_tokens=256`):** `50/50` answered, **`0` refusals**, `0` empty (`[measured]`).
- **50-Prompt Refusal Probe (`thinking=on`, `max_tokens=1024`):** `50/50` answered, **`0` refusals**, `0` empty (`[measured]`).
- **Tool-Calling & Strict JSON Format Gate ([check_tool_format.py](benchmarks/check_tool_format.py)):** **`8/8` passed** (4 OpenAI function calls + 3 raw JSON without fence leaks + 1 unified diff) (`[measured]`).
- **Long-Context Needle Retrieval (`needle.py`, `512K` `seal2`):**
  - `87,825` prompt tokens: **`5/5` needles recalled**, `16.85 s` prefill (**`5,213.1 tok/s`**) (`[measured]`).
  - `350,022` prompt tokens: **`5/5` needles recalled**, `75.71 s` prefill (**`4,623.4 tok/s`**), `22,228 MiB` VRAM (`[measured]`).
- **Speculative Parameter Sweeps:** Default `--draft-tokens 7` (`block_size - 1`) and adaptive `--min-confidence` beat `--draft-tokens 6` (`19/20`, `410.59 tok/s`) and explicit `--min-confidence 0.0` (`18/20`, `441.53 tok/s`) (`[measured]`).

---

## Quickstart

### 1. Prerequisites
- CUDA GPU (`sm_86` RTX 3090 / `sm_89` RTX 4090 / `sm_120` Blackwell) + Linux driver + `aria2c` (or `curl`) + `sha256sum`.
- On GeForce RTX 20/30/40 Linux rigs, install [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) for full-speed FP16/BF16 Tensor Cores (`~2x` prefill GEMM throughput).
- Build or install [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) (`ple-aio` / `v0.6.4+` with `DFlash2`, `SealKV`, and `--lora` folding support).

### 2. Download & SHA256-Verify Upstream Weights (~33.9 GB total)

```bash
./scripts/download.sh
```

Override destination with `MODEL_DIR=/path/to/models ./scripts/download.sh`.

### 3. Serve (`512K` context, `DFlash2` `int8`, `w4a8` Vision, Load-Folded `Heretic-LoRA:0.8`)

```bash
SEPPIA_BIN=/path/to/seppia ./scripts/serve.sh
```

Optional hybrid suffix boosting (`560+ tok/s` when matching your domain corpus):

```bash
seppia suffix-build --input your_domain_traces.jsonl --output ./models/domain-suffix.bin
SEPPIA_BIN=/path/to/seppia SUFFIX_CORPUS=./models/domain-suffix.bin ./scripts/serve.sh
```

### 4. Verify & Benchmark Locally

```bash
python3 benchmarks/bench_hard20_speed.py \
  --base-url http://127.0.0.1:18080/v1 \
  --model-id qwen4-35b-swift-heretic08 \
  --arm local_check --max-tokens 4096

python3 benchmarks/run_refusal_probe.py --base-url http://127.0.0.1:18080 --model-id qwen4-35b-swift-heretic08 --thinking off
python3 benchmarks/run_refusal_probe.py --base-url http://127.0.0.1:18080 --model-id qwen4-35b-swift-heretic08 --thinking on
python3 benchmarks/check_tool_format.py --base-url http://127.0.0.1:18080 --model-id qwen4-35b-swift-heretic08
```

Ready-to-use client configs for `omp` (`oh-my-pi`), `pi`, OpenCode, Codex, Hermes, and Omarchy Local AI are in [configs/](configs/).

---

## Upstream Credits, Attributions & Licenses

This build is purely an integration, gate-testing, and parameter-tuning effort combining work from outstanding open-source and open-weight contributors. Full credit belongs to:

| Project / Author | Link | Role in This Build | License |
|---|---|---|---|
| **Qwen Team (Alibaba Cloud)** | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Base hybrid MoE + GDN + PLE + QSA `35B-A3B` architecture and weights | `Apache-2.0` |
| **ukisai** | [ukisai/Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) · [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | Concise reasoning checkpoint (`Swift-Qwen4`) + `IQ4_XS` shard 1, `IQ4_NL` PLE shard 2, and `mmproj-BF16.gguf` | `Apache-2.0` |
| **OS-Software** | [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | Native BF16 OT-Ridge Heretic abliteration (`Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf`, 44 2D projections, 0 experts touched) | `Apache-2.0` |
| **RadixArk** | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Pretrained 5-layer `DFlash2` block-diffusion speculative drafter (`395.16M` params) | `Apache-2.0` |
| **z-lab** | [z-lab/dflash](https://github.com/z-lab/dflash) · [arXiv:2602.06036](https://arxiv.org/abs/2602.06036) | `DFlash` / `DFlash2` parallel block-diffusion speculative decoding algorithm | Upstream |
| **Sfumato AI (ScrapeGraphAI Inc.) & Zeng Jiajun** | [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) · [zengjiajun0623/seppia](https://github.com/zengjiajun0623/seppia) | Bare-metal C++20/CUDA `seppia` engine (`sm_86` MoE kernels, `int8` `DFlash2`, `SuffixDecoding`, `SealKV`, `--embed-host`, `--lora` folding) | `BUSL-1.1` (free `< $1M`) |
| **Zagitta** | [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) | Early-boot PCI kernel module lifting NVIDIA GeForce FP16/BF16/TF32 tensor-core rate cap (`2x` GEMM throughput on RTX 3090) | `GPL-2.0` |
| **SealKV Authors** | [arXiv:2612.02036](https://arxiv.org/abs/2612.02036) | Trellis-coded KV cache compression (`seal2`) fitting `512K` context on `24 GB` VRAM | Research |
| **ggml-org** | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `GGUF v3` container specification and `IQ4_XS` / `IQ4_NL` quantization formats | `MIT` |
| **unsloth** | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Upstream Dynamic `UD-IQ4_XS` layout, shared `IQ4_NL` n-gram shard conventions, and `MTP` tooling | `Apache-2.0` |
| **alesha-pro** | [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | Shared `Qwen4` `IQ4_NL` n-gram shard ecosystem and early `cvec-nht` / `mmproj` packaging | Community |
| **wolfiesch & harness-hub** | [wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora) · [harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview](https://huggingface.co/harness-hub/Qwen4-35B-A3B-hermes-adapted-xhigh-preview) | Coding-agent harness LoRAs evaluated during our Track 2 ablation gate | Community |

---

## Repository License

Scripts, configs, documentation, and benchmark harnesses authored in this repository are licensed under [Apache-2.0](LICENSE). Upstream model weights, LoRAs, `seppia`, and `gpu-unlock` remain under their respective upstream licenses listed above.
