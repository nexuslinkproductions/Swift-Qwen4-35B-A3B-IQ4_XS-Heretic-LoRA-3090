# Theory: footprint, bandwidth and rooflines

## Hardware and tensor-core unlock

Single NVIDIA GeForce RTX 3090 (24,576 MiB GDDR6X, `sm_86`, 82 SMs, PCIe Gen 4 x16, VBIOS 94.02.59.00.CE, driver 580.196.11, CUDA 13.5), AMD Ryzen 9 7900X (12C/24T), 61 GiB host RAM, NVMe SSD, Omarchy Linux (kernel 7.3.6-17-omarchy).

GeForce RTX 20/30/40 cards run FP16/BF16/TF32 tensor-core matmul with FP32 accumulation at half rate. [Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock) `v2.0.0`, loaded at early PCI boot (`gpu_unlock.targets=<pci-address>`), removes that cap without a patched driver or VBIOS:

| BF16 `8192^3` GEMM | Stock | Unlocked | Gain |
|---|---:|---:|---:|
| Run 1 | 53.4 TFLOPS | 104.6 TFLOPS | 1.96x |
| Run 2 | 58.1 TFLOPS | 97.2 TFLOPS | 1.67x |

Prefill is compute bound, so it benefits directly. Decode is bandwidth bound (next section).

## VRAM bandwidth: what decode actually sees

Decode streams the active weights from VRAM once per verification round. Those are read-only SM loads. The common `cudaMemcpyDeviceToDevice` figure measures something else: a DMA copy that reads N bytes and writes N bytes, usually reported as 2N/t. It is neither the read-only weight-streaming rate nor executed by the SMs.

We audited the RTX 3090 across DMA copy, SM streaming read kernels (`512 MiB` buffers with full bit-exact checksum verification), and CUPTI hardware DRAM read counters, reading the loaded memory clock back from NVML after every step:

| Measurement path | Stock (`300 W`, `9501 MHz`) | Retained tuned (`350 W`, `+2000` -> `10501 MHz`, `gpc 0`, auto boost) | Notes |
|---|---:|---:|---|
| CUPTI hardware DRAM read (short-burst per-kernel median) | - | **969.91 GB/s** (`969.25 GB/s` payload) | `96.2%` of `1,008.1 GB/s` nominal pin rate (`read_bytes / payload = 1.000048`) |
| Fixed `512 MiB` SM streaming read (cold / hot repeat) | 709.67 GB/s (v2) | **832.01 GB/s** cold / **802.04 GB/s** hot | `copy_rw` `776.80` cold / `761.88 GB/s` hot |
| `v1` SM `float4` streaming read | 698.03 GB/s | 780.20 GB/s | `+11.8%` vs stock |
| `cudaMemcpyD2D` (DMA read + write) | 671.49 GB/s (`335.7` 1-way) | 749.87 GB/s (`374.9` 1-way) | DMA copy counting both directions, not SM weight reads |

Why `350 W / +2000 (10501 MHz) / gpc 0 / auto boost` was retained:

- Under CUDA load the card sits in P2, where the memory clock drops to `9501 MHz` instead of the `9751 MHz` P0 maximum. A GDDR6X clock offset (`nvmlDeviceSetMemClkVfOffset`) moves the loaded clock by half the requested offset (`+2000` -> `10501 MHz`, peak GPU core temp `69 C`).
- Locking the graphics clock at `1620 MHz` eliminated software power-cap throttling and saved `58.27 W` on fixed streams (`274.94 W` vs `348.36 W`), but slowed live `seppia` `c1` decode by `6.30%`. Auto graphics boost was kept.
- Pushing memory offsets `>= +2200` under auto boost lost sustained/hot SM streaming read throughput, and `+2800` (`10901 MHz`) hit the GDDR6X EDC replay knee (`copy_rw` collapsed from `769.92` to `731.59 GB/s`).
- On the live server the retained `350 W / 10501 MHz` state lifted 6-prompt decode by `15.3%` over `300 W / 9501 MHz` in an alternating A/B/A/B check.

## Model and memory footprint

`Swift-Qwen4-35B-A3B` (`IQ4_XS`): 41 blocks, 256 routed experts with top-8 routing plus 1 shared expert, 16 query heads, 2 KV heads, head dim 256. Blocks 3, 7, 11, ..., 39 and 40 use full attention (11 blocks); the other 30 use Gated DeltaNet linear attention.

| Component | Location | Size |
|---|---|---:|
| Routed experts | VRAM | 18.002 GB |
| Attention projections (full and linear) | VRAM | 0.925 GB |
| LM head | VRAM | 0.517 GB |
| Norms, gates, SSM state tensors | VRAM | 0.481 GB |
| Shared expert | VRAM | 0.136 GB |
| Router | VRAM | 0.086 GB |
| Built-in MTP block | VRAM | 0.009 GB |
| Token embedding | VRAM / host | 0.350 GB |
| **Shard 1 total (`IQ4_XS`)** | **VRAM** | **20.51 GB** |
| **Shard 2: 20.5B PLE n-gram table (`IQ4_NL`)** | **pinned host RAM (`--embed-host on`)** | **11.52 GB** |
| Heretic LoRA (scale 0.8) | folded into weights at load | 0.20 GB file |
| DFlash2 drafter (5 layers) | VRAM, `int8` at load | 0.79 GB BF16, about 0.40 GB `int8` |
| Vision projector | VRAM, `w4a8` at load | 0.90 GB BF16 file |

## KV cache (`SealKV` `seal2`)

`seal2` stores K and V at 2.40625 bits per value:

```text
bytes_per_token = 256 (head_dim) * 2 (kv_heads) * 2.40625 / 8 * 2 (K and V) * 11 (layers) = 3,388 B
```

That is about 1.78 GB at 524,288 tokens, allocated as the context grows (`--kv-grow on`). Total VRAM in use goes from `21,329 MiB` at `4K` prompt tokens to `22,221 MiB` at `354,341` prompt tokens and `22,758 MiB` at `514,058` prompt tokens (with 859 generated tokens), leaving `1.8 GiB` headroom at full `512K` context on a 24 GiB card.

## Decode roofline

Each DFlash2 round drafts 7 tokens and verifies 8 rows (draft plus anchor) in one target pass. The round emits the accepted draft tokens plus one token from the target, so tokens per round = `accept + 1` (the needle runs confirm it: 63 accepted over 18 rounds for 80 tokens).

Bytes read per round:

- Routed experts: with 8 rows each picking 8 of 256 experts, the expected union is `1 - (1 - 8/256)^8 = 22.4%` of 18.0 GB, about `4.04 GB`.
- Dense weights `1.63 GB` and LM head `0.52 GB`, read every round.
- KV for the 11 full-attention layers: `3,388 B` per context token.

So `bytes_per_round = 6.18 GB + 3,388 B x context`, and the roofline ceiling against sustained hot SM streaming read (`802.04 GB/s`) is `802.04 GB/s / bytes_per_round x (accept + 1)`:

| Context | Prompt tokens | Bytes per round | Accept/round | Ceiling (802 GB/s) | Decode | Of ceiling |
|---:|---:|---:|---:|---:|---:|---:|
| 4K | 4,255 | 6.19 GB | 2.00 | 388.4 tok/s | 290.4 tok/s | 75% |
| 16K | 16,740 | 6.24 GB | 1.57 | 330.5 tok/s | 245.3 tok/s | 74% |
| 32K | 33,276 | 6.29 GB | 1.75 | 350.5 tok/s | 259.9 tok/s | 74% |
| 64K | 66,384 | 6.40 GB | 1.43 | 304.3 tok/s | 229.8 tok/s | 76% |
| 128K | 132,686 | 6.63 GB | 1.54 | 307.3 tok/s | 232.5 tok/s | 76% |
| 256K | 265,343 | 7.08 GB | 1.81 | 318.4 tok/s | 241.4 tok/s | 76% |
| 350K | 354,341 | 7.38 GB | 1.76 | 299.9 tok/s | 228.0 tok/s | 76% |
| 512K | 514,058 | 7.92 GB | 2.07 | 310.8 tok/s | 247.0 tok/s | 79% |

Decode holds `74%` to `79%` of the sustained hot SM-read ceiling across every depth (host PLE gather, draft proposal, dequantisation and verify overhead make up the remaining gap). The depth penalty is small because the 30 Gated DeltaNet blocks keep a fixed-size state and `seal2` KV adds only `1.74 GB` per round even at `514K`. The rest of the variation is acceptance: structured reasoning such as Hard-20 math and code (`539.3 tok/s` median) lets DFlash2 land more tokens per round than free prose (`228` to `290 tok/s`).

## Prefill roofline

Prefill is compute bound. With about 3B active parameters per token, the linear layers cost roughly 6 GFLOP per token, so `6,635 tok/s` at `16K` is about 40 TFLOPS of useful work on unlocked tensor cores (`97.2` to `104.6 TFLOPS` BF16 peak, with `IQ4_XS` dequantisation on the way).

Dense causal attention over the 11 full-attention layers would add `4 x context/2 x 16 heads x 256 x 11` FLOPs per token: about 32 GFLOP per token at `354K` and 46 GFLOP at `514K`. Actual prefill falls only `30%` from `16K` to `514K`:

| Context | Prompt tokens | Prefill | TTFT |
|---:|---:|---:|---:|
| 4K | 4,255 | 6,332 tok/s | 0.67 s |
| 16K | 16,740 | 6,635 tok/s | 2.53 s |
| 32K | 33,276 | 6,350 tok/s | 5.25 s |
| 64K | 66,384 | 6,046 tok/s | 10.99 s |
| 128K | 132,686 | 5,765 tok/s | 23.04 s |
| 256K | 265,343 | 5,139 tok/s | 51.69 s |
| 350K | 354,341 | 4,759 tok/s | 74.54 s |
| 512K | 514,058 | 4,656 tok/s | 110.52 s |

That matches `seppia`'s sparse key selection on the full-attention layers: long-context prefill scales far better than dense attention while keeping `5/5` needle recall at `350,022` tokens.
