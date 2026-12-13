# Swift-Qwen4-35B-A3B · IQ4_XS + Heretic LoRA 0.8 · RTX 3090

Running a 35B reasoning model at 300 to 390+ tok/s in everyday writing (and 500+ tok/s on structured reasoning) with half a million tokens of context on a single six-year-old RTX 3090 should not work, yet here we are. This is my first public local inference build. Every core component comes from brilliant builders across the open-source local AI community, and I spent the past few days dialing in the LoRA scale, pushing the 3090's memory bus to its real ceiling, and benchmarking the full stack end to end so anyone with a 24 GB card can run it out of the box. Say hi or follow the next builds on X at [@_nexuslink](https://x.com/_nexuslink).

**20/20 on Hard-20 IQ, 0/50 refusals with thinking off and on, 8/8 tool calls, 5/5 needle recall at 350K tokens.**
**539.3 tok/s median decode on Hard-20, 390.0 tok/s sustained write median (355.9 to 435.8 tok/s; 448.9 tok/s confirm), 294.3 tok/s general writing (`c1`), and 4,656 to 6,635 tok/s prefill from 4K to 512K tokens, served at 512K context with a 32K output budget and natural EOS.**
**One 24 GB RTX 3090 with `gpu-unlock`: 22,758 MiB (22.2 GiB) VRAM used at full 512K context (514,058 prompt tokens, vision included), 969.9 GB/s short-burst DRAM read (802 to 832 GB/s sustained SM streaming read).**

Weights: **[huggingface.co/nexuslink/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic-LoRA-3090](https://huggingface.co/nexuslink/Swift-Qwen4-35B-A3B-IQ4_XS-Heretic-LoRA-3090)**, a byte-identical mirror of every upstream file below. [scripts/download.sh](scripts/download.sh) downloads and SHA256-verifies them (`HF_MIRROR=0` pulls from the original repos instead).

> **Credits:** [ukisai](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) (Swift base GGUF), [OS-Software](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) (Heretic LoRA), [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (DFlash2 drafter), [Sfumato AI](https://github.com/sfumato-ai/seppia) & [Zeng Jiajun](https://github.com/zengjiajun0623/seppia) (seppia engine) and [Zagitta](https://github.com/Zagitta/gpu-unlock) (gpu-unlock).

## What was taken from each repo

| Upstream repo | File taken | Size | Role | License |
|---|---|---:|---|---|
| [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | `IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` | 20.52 GB | Base weights (`IQ4_XS`, in VRAM) | Apache-2.0 |
| [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | `IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00002-of-00002.gguf` | 11.52 GB | 20.5B PLE n-gram table (`IQ4_NL`, in host RAM) | Apache-2.0 |
| [ukisai/Swift-Qwen4-35B-A3B-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF) | `mmproj-BF16.gguf` | 902.8 MB | Vision projector (`w4a8` at load) | Apache-2.0 |
| [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | `lora/Swift-Qwen4-35B-A3B-Uncensored-Heretic-LoRA.gguf` | 199.6 MB | Heretic abliteration LoRA, folded at scale `0.8` | Apache-2.0 |
| [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `model.safetensors`, `config.json` | 790.3 MB | 5-layer DFlash2 drafter (`int8` at load) | Apache-2.0 |
| [sfumato-ai/seppia](https://github.com/sfumato-ai/seppia) / [zengjiajun0623/seppia](https://github.com/zengjiajun0623/seppia) | `seppia` CUDA engine, `sm_86` build | binary | GGUF + host-RAM PLE + `SealKV` `seal2` + DFlash2 + LoRA fold | BUSL-1.1 (free under $1M) |
| [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) | `gpu-unlock` `v2.0.0` kernel module | kernel module | Lifts the GeForce half-rate FP16/BF16/TF32 tensor-core cap | GPL-2.0 |

## Why this build works

- **Zero VRAM for the n-gram shard.** `--embed-host on` pins the 11.52 GB PLE table in host RAM with zero-copy GPU gather, leaving the 24 GB card for routed experts, dense weights, drafter, vision and KV cache.
- **512K context fits cleanly.** `SealKV` `seal2` packs the 11 full-attention layers into 3,388 bytes per token (about 1.78 GB at 512K) and grows on demand.
- **Uncensored with zero runtime overhead.** The Heretic LoRA is folded into the base weights once at load (scale `0.8`), so decode runs the plain model plus pure DFlash2 speculative decoding.

Footprint, KV math, bandwidth audit and decode/prefill rooflines: [docs/THEORY.md](docs/THEORY.md).

## Benchmarks

Production settings for every row below: server `--ctx 524288` (512K), client `max_tokens` 32768 (32K) with natural EOS, `temperature 0.0`, pure DFlash2 drafter, one request at a time, exclusive GPU.

**Prefill and write/decode by context depth (4K to 512K).** One uncached prompt per depth (unique nonce, KV `reused=0` at every depth) ending in a ~400-word technical writing task (plus 514K full-window run), thinking off.

| Context | Prompt tokens | Prefill | TTFT | Write / Decode | Output tokens | Accept/round | VRAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4K | 4,255 | 6,332 tok/s | 0.67 s | 290.4 tok/s | 846 | 2.00 | 21,329 MiB |
| 16K | 16,740 | 6,635 tok/s | 2.53 s | 245.3 tok/s | 761 | 1.57 | 21,350 MiB |
| 32K | 33,276 | 6,350 tok/s | 5.25 s | 259.9 tok/s | 769 | 1.75 | 21,390 MiB |
| 64K | 66,384 | 6,046 tok/s | 10.99 s | 229.8 tok/s | 699 | 1.43 | 21,568 MiB |
| 128K | 132,686 | 5,765 tok/s | 23.04 s | 232.5 tok/s | 708 | 1.54 | 21,754 MiB |
| 256K | 265,343 | 5,139 tok/s | 51.69 s | 241.4 tok/s | 668 | 1.81 | 21,920 MiB |
| 350K | 354,341 | 4,759 tok/s | 74.54 s | 228.0 tok/s | 768 | 1.76 | 22,221 MiB |
| **512K** | **514,058** | **4,656 tok/s** | **110.52 s** | **247.0 tok/s** | **859** | **2.07** | **22,758 MiB** |

**Write speeds (sustained long-form generation).**

| Probe | Output tokens | Write speed | TTFT |
|---|---:|---:|---:|
| Code (`write_01_code`) | 4,359 | 390.0 tok/s (448.9 tok/s confirm) | 43.6 ms |
| Math derivation (`write_02_math`) | 32,768 (32K cap) | 435.8 tok/s (463.7 tok/s confirm) | 41.3 ms |
| Structured JSON (`write_03_json`) | 14,181 | 355.9 tok/s (363.6 tok/s confirm) | 47.0 ms |
| **Sustained write median** | **51,308 total** | **390.0 tok/s** (**448.9 tok/s** confirm) | **43.6 ms** |
| General working prompts (`c1`, 6 prompts, thinking off) | 681 to 2,621 each | **294.3 tok/s** median (230.0 to 453.9 tok/s) | 37.9 ms |

**Workload throughput and quality.**

| Test | Result | Speed | TTFT |
|---|---:|---:|---:|
| Hard-20 IQ (math, quant, code, logic) | **20/20** | 539.3 tok/s decode median, 638.7 peak | 58.6 ms |
| Refusals, 50 prompts, thinking off / on | **0/50** / **0/50** | | |
| Tool calls and strict JSON | **8/8** | | |
| Needle recall at 87,825 / 350,022 tokens | **5/5** / **5/5** | prefill 5,708 / 5,060 tok/s | |

Decode speed tracks draft acceptance: math and code reasoning lets DFlash2 land more tokens per round than free prose. On the sustained write test, `write_02_math` hit the 32K ceiling without emitting EOS; the other two stopped naturally. An independent confirmation run at the exact same GPU settings scored `20/20` IQ at `545.6 tok/s` decode median, `448.9 tok/s` write median, `54.2 ms` TTFT and `7,015` / `5,057 tok/s` prefill at `16K` / `350K`.

**Test machine**

- GPU: 1x NVIDIA GeForce RTX 3090, 24,576 MiB GDDR6X, `sm_86`, PCIe Gen 4 x16, driver 580.196.11, CUDA 13.5
- Tensor cores: [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) `v2.0.0`, BF16 `8192^3` GEMM 53.4 to 58.1 TFLOPS stock, 97.2 to 104.6 TFLOPS unlocked
- VRAM bandwidth (retained `350 W`, `+2000` NVML mem = `10501 MHz`, `gpc 0`, auto boost): **969.9 GB/s** CUPTI short-burst DRAM read (`96.2%` of `1,008.1 GB/s` nominal pin rate), **832.0 GB/s** cold / **802.0 GB/s** hot sustained `512 MiB` SM streaming read (vs `698.0 GB/s` stock `v1` at `300 W / 9501 MHz`). `cudaMemcpyD2D` reports `671.5` / `749.9 GB/s`, which counts DMA read plus write rather than SM weight reads
- Host: AMD Ryzen 9 7900X (12C/24T), 61 GiB RAM, NVMe SSD, Omarchy Linux

Raw results: [benchmarks/results/summary_2026-12-13.json](benchmarks/results/summary_2026-12-13.json). Benchmark scripts: [benchmarks/](benchmarks/).

## Running it

Requires a `seppia` `sm_86` build, `aria2c` (or `curl`) and `sha256sum`:

```sh
./scripts/download.sh
SEPPIA_BIN=/path/to/seppia ./scripts/serve.sh
```

The server listens on `127.0.0.1:18080` with an OpenAI-compatible API (model id `qwen4-35b-swift-heretic08`). Client configs for `omp`, `pi`, `opencode`, `codex`, `hermes` and Omarchy Local AI are in [configs/](configs/).

## Support the work

Frontier AI should not live solely behind rate-limited APIs and cloud subscriptions. Putting fast, uncensored, genuinely capable intelligence on hardware regular people own takes long nights, pushed hardware, and relentless benchmarking. If this build earned a spot on your rig and you want to back deeper local AI research, hardware tuning, and more open community builds, donations and sponsorships directly fund the time and silicon to keep going. Reach out on X at [@_nexuslink](https://x.com/_nexuslink) to sponsor a build or collaborate.

Scripts and docs here are [Apache-2.0](LICENSE); the weights and binaries keep the licenses listed above.
