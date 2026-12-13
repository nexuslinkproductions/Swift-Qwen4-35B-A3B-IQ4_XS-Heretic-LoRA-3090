# Roofline, Memory Footprint, and Tensor Core Unlock Analysis

## Hardware Platform & Tensor Core Unlock

Measured on a single consumer workstation GPU (`1x NVIDIA GeForce RTX 3090`, `24,576 MiB` GDDR6X, `sm_86`, PCIe Gen 4 x16, VBIOS `94.02.59.00.CE`, driver `580.196.11`, CUDA `13.5`, Linux kernel `7.3.6-17-omarchy`, AMD Ryzen 9 7900X 12C/24T, `61 GiB` host RAM, NVMe root SSD at `2.7 GB/s` direct read).

NVIDIA caps GeForce RTX 30/40/20 Tensor Cores to half rate for FP16/BF16/TF32 matrix multiplication with FP32 accumulation. Loading [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) (`v2.0.0`) at early PCI boot (`gpu_unlock.targets=0000:01:00.0`) lifts that cap without a patched driver or VBIOS flash:

| Metric | Stock RTX 3090 | Unlocked (`gpu-unlock`) | Gain / Tag |
|---|---:|---:|---|
| BF16 `8192^3` GEMM (Run 1) | `53.4 TFLOPS` | `104.6 TFLOPS` | `1.96x` `[measured]` |
| BF16 `8192^3` GEMM (Run 2) | `58.1 TFLOPS` | `97.2 TFLOPS` | `1.67x` `[measured]` |
| Bidirectional D2D Bandwidth (`512 MiB` `cudaMemcpyD2D` x 20) | N/A | `681.09 GB/s` (`634.32 GiB/s`) | `[measured]` |
| GDDR6X Spec Bandwidth | `936.0 GB/s` | `936.0 GB/s` | `[upstream]` |

Note: Bidirectional `cudaMemcpyD2D` measures concurrent read+write (`681.09 GB/s`). Read-only weight-streaming CUDA kernels in `seppia` reach higher effective read bandwidth (`~847 GB/s` inferred from `476+ tok/s` DFlash2 decode) `[inferred]`.

---

## Model Architecture & Parsed GGUF Footprint

Base model: `ukisai/Swift-Qwen4-35B-A3B` (`IQ4_XS`, 41 blocks, `256` routed experts with top-8 routing, `16` query heads, `2` KV heads, head dim `256`). Full attention appears every 4th block plus the terminal block (`11` full-attention blocks: `3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40`); the remaining `30` blocks use Gated DeltaNet (GDN) linear-attention recurrence.

| Component | Location | Size (GB) | Tag |
|---|---|---:|---|
| Routed experts (`256` experts/layer) | GPU VRAM | `18.002` | `[measured]` |
| Full & linear attention projections | GPU VRAM | `0.925` | `[measured]` |
| LM output head (`output.weight`) | GPU VRAM | `0.517` | `[measured]` |
| Other block tensors (norms, gates, SSM states) | GPU VRAM | `0.481` | `[measured]` |
| Shared expert (`ffn_*_shexp`) | GPU VRAM | `0.136` | `[measured]` |
| Router (`ffn_gate_inp`) | GPU VRAM | `0.086` | `[measured]` |
| Built-in MTP (`blk.40`) | GPU VRAM | `0.009` | `[measured]` |
| Token embedding (`token_embd`, lookup) | GPU / Host | `0.350` | `[measured]` |
| **Shard 1 Total (`IQ4_XS`)** | **GPU VRAM** | **`20.51`** | `[measured]` |
| **Shard 2 (`20.5B` PLE n-gram table, `IQ4_NL`)** | **Host RAM (`--embed-host on`)** | **`11.52`** | `[measured]` |
| **Heretic LoRA (`OS-Software`, `0.8` scale)** | **Folded into dense weights at load** | **`0.20`** | `[measured]` |
| **RadixArk DFlash2 (`5` causal GQA layers)** | **GPU VRAM (`int8` quantized at load)** | **`0.79` BF16 -> `~0.40` `int8`** | `[measured/inferred]` |
| **Vision Projector (`mmproj-BF16`, `w4a8`)** | **GPU VRAM** | **`0.90` BF16 -> `w4a8`** | `[measured]` |

---

## KV Cache Budget (`SealKV` `seal2`)

`SealKV` (`seal2`) uses trellis-coded `2.40625` bits/value effective compression across K and V (`head_dim = 256`, `kv_heads = 2`, `11` full-attention blocks):

```text
bytes_per_token = 256 * 2 * (2.40625 / 8) * 2 * 11 = 3,388 B/token (3.31 KiB/token) [inferred]
```

- At `512K` (`524,288` tokens): `~1.78 GB` KV (`~1.61 GB` if block `40` is excluded from main KV pool) `[inferred]`.
- Measured VRAM at `350,022` prompt tokens (`bench/needle.py`, `5/5` needles recalled): **`22,228 MiB`** used out of `24,576 MiB`, leaving `~2.3 GiB` headroom `[measured]`.

---

## Decode & Prefill Roofline

### Decode (Memory-Bandwidth Bound with Parallel DFlash2 Block Verification)

DFlash2 drafts `7` tokens per parallel pass (`verify_rows = 8` including anchor). For `verify_rows = 8` on top-8 of `256` experts, the expected routed-expert union per verification step is `1 - (1 - 8/256)^8 = 22.43%` (`~4.04 GB` active experts per step) plus `1.628 GB` dense weights and `0.517 GB` LM head = `~6.18 GB` per 8-row verify step (`+` negligible draft KV) `[inferred]`. Dividing by measured `accept/rnd` (`4.19` median across mixed Hard-20 + write probes, `4.29` on IQ probes) yields:

| Context | Spec Bandwidth (`936 GB/s`, `accept = 3.91`) | Measured D2D Scaled (`681.09 GB/s`, `accept = 3.91`) | Tag |
|---:|---:|---:|---|
| `4K` | `526.5 tok/s` | `383.1 tok/s` | `[inferred]` |
| `32K` | `519.3 tok/s` | `377.9 tok/s` | `[inferred]` |
| `128K` | `495.8 tok/s` | `360.8 tok/s` | `[inferred]` |
| `512K` | `420.0 tok/s` | `305.6 tok/s` | `[inferred]` |

With `accept = 4.19-4.29/rnd` and `seppia`'s read-only streaming kernels, measured Hard-20 + write medians reach **`500-560 tok/s`** `[measured]`.

### Prefill (Compute Bound, `71 TFLOPS` Reference / `97-105 TFLOPS` Unlocked)

At `MFU = 0.5` on `71 TFLOPS` (`~3B` active params + sparse full-attention term):

| Context | Conservative Ceiling (`71 TFLOPS`, `MFU 0.5`) | Measured `seppia` Prefill (`needle.py`) | Tag |
|---:|---:|---:|---|
| `4K` | `5,574 tok/s` | N/A | `[inferred]` |
| `87.8K` | `~2,500 tok/s` interpolated | **`5,213.1 tok/s`** (`16.85s`) | `[measured]` |
| `350.0K` | `< 1,000 tok/s` dense | **`4,623.4 tok/s`** (`75.71s`) | `[measured]` |

Why measured `350K` prefill (`4,623.4 tok/s`) exceeds the dense-attention roofline (`667 tok/s` at `512K`): `seppia` executes QSA sparse key selection over the `11` full-attention layers and leverages unlocked RTX 3090 Tensor Cores (`97.2-104.6 TFLOPS` BF16) `[measured/inferred]`.
