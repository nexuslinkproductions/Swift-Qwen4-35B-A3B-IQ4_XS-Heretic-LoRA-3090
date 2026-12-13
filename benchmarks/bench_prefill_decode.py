#!/usr/bin/env python3
"""Production decode and prefill benchmark for Swift-Qwen4-35B-A3B on seppia.

Two parts, both at production settings (512K server context, 32K output budget,
natural EOS, temperature 0.0, thinking off):

1. c1 working decode: 6 standard single-turn prompts, one at a time.
2. Uncached context-depth sweep: one unique prompt per depth (4K..512K tokens),
   each starting with a fresh nonce so no KV prefix can be reused, followed by a
   real writing task so decode is measured on working output, not a short ACK.

Client-side timing is always recorded. If --log points at the seppia stderr log,
the matching `[seppia:perf]` line is parsed for server-side prefill and decode
rates, draft acceptance per round and the KV reuse count (must be 0 for depths).

Example:
  python3 benchmarks/bench_prefill_decode.py --base-url http://127.0.0.1:18080 \
      --log seppia.log --out results/prefill_decode.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any

PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

DEPTH_TASK = (
    "Ignore the random word stream above. Write a thorough ~400-word technical note explaining how a "
    "single-producer single-consumer lock-free ring buffer works in C++20, covering acquire/release memory "
    "ordering, power-of-two index wrapping, and false-sharing avoidance."
)

WORDS = (
    "river stone paper cloud engine garden silver market winter orange "
    "signal harbor violet candle forest mirror thunder copper meadow lantern "
    "anchor velvet timber falcon canyon cobalt ember lattice cedar prism"
).split()

DEFAULT_DEPTHS = "4K,16K,32K,64K,128K,256K,350000,508000"

PERF_RE = re.compile(
    r"\[seppia:perf\].*?reuse=(\S+)\s+reused=(\d+)\s+prefilled=(\d+)\s+generated=(\d+)\s+"
    r"accept=([\d.]+)/rnd\s+prefill=([\d.]+)s\s+decode=([\d.]+)s\s+ttft=([\d.]+)s"
)


def parse_depths(spec: str) -> list[int]:
    out = []
    for item in spec.split(","):
        item = item.strip().upper()
        if not item:
            continue
        if item.endswith("K"):
            out.append(int(float(item[:-1]) * 1024))
        else:
            out.append(int(item))
    return out


def get_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["data"][0]["id"]


def get_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def make_uncached_prompt(target_tokens: int, nonce: int) -> str:
    rng = random.Random(nonce)
    n_words = max(200, int(target_tokens * 0.92))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return (
        f"Benchmark nonce {nonce}. The following is a random word stream.\n\n"
        f"{body}\n\n"
        f"End of stream {nonce}. {DEPTH_TASK}"
    )


def stream_request(base_url: str, model: str, prompt: str, max_tokens: int, timeout_s: int) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    text_chunks = 0
    finish_reason = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    text_chunks += 1
    t_end = time.perf_counter()
    if first_t is None:
        first_t = last_t = t_end
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", text_chunks))
    ttft_s = first_t - t0
    span = max(1e-6, (last_t or t_end) - first_t)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "client_ttft_ms": round(ttft_s * 1000.0, 2),
        "client_total_s": round(t_end - t0, 3),
        "client_prefill_tok_s": round(prompt_tokens / ttft_s, 1) if ttft_s > 0 and prompt_tokens else None,
        "client_decode_tok_s": round((completion_tokens - 1) / span, 2) if completion_tokens > 1 else 0.0,
    }


def parse_perf_lines(log_path: str | None) -> list[dict[str, Any]]:
    if not log_path or not os.path.exists(log_path):
        return []
    out = []
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = PERF_RE.search(line)
            if not m:
                continue
            prefilled, generated = int(m.group(3)), int(m.group(4))
            prefill_s, decode_s = float(m.group(6)), float(m.group(7))
            out.append(
                {
                    "reuse": m.group(1),
                    "reused": int(m.group(2)),
                    "prefilled": prefilled,
                    "generated": generated,
                    "accept_per_rnd": float(m.group(5)),
                    "prefill_s": prefill_s,
                    "decode_s": decode_s,
                    "ttft_s": float(m.group(8)),
                    "server_prefill_tok_s": round(prefilled / prefill_s, 1) if prefill_s > 0 else None,
                    "server_decode_tok_s": round(generated / decode_s, 2) if decode_s > 0 else None,
                }
            )
    return out


def next_perf(log_path: str | None, cursor: int, wait_s: float = 3.0) -> tuple[dict[str, Any] | None, int]:
    """Return the first perf line at or after cursor (polling briefly for log flush) and the new cursor."""
    if not log_path:
        return None, cursor
    deadline = time.time() + wait_s
    while True:
        lines = parse_perf_lines(log_path)
        if len(lines) > cursor or time.time() >= deadline:
            break
        time.sleep(0.2)
    if len(lines) > cursor:
        return lines[-1] if len(lines) - cursor > 1 else lines[cursor], len(lines)
    return None, len(lines)


def stats(vals: list[float]) -> dict[str, Any] | None:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if len(vals) >= 4:
        q = statistics.quantiles(vals, n=4)
        iqr = round(q[2] - q[0], 2)
    else:
        iqr = round(max(vals) - min(vals), 2)
    return {
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "iqr": iqr,
        "range": [round(min(vals), 2), round(max(vals), 2)],
        "n": len(vals),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:18080")
    ap.add_argument("--model-id", default=None, help="defaults to the first id from /v1/models")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--depths", default=DEFAULT_DEPTHS, help="comma list, plain token counts or K multiples (4K = 4 x 1024)")
    ap.add_argument("--log", default=None, help="optional seppia stderr log to parse [seppia:perf]")
    ap.add_argument("--out", default="prefill_decode.json")
    ap.add_argument("--skip-c1", action="store_true")
    ap.add_argument("--skip-depths", action="store_true")
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    if base_url.endswith("/v1"):
        base_url = base_url[:-3]
    model = args.model_id or get_model_id(base_url)
    depths = parse_depths(args.depths)
    cursor = len(parse_perf_lines(args.log))

    stream_request(base_url, model, "Reply with the single word OK.", 16, 120)  # warmup, discarded
    _, cursor = next_perf(args.log, cursor, wait_s=1.0)

    c1_runs: list[dict[str, Any]] = []
    if not args.skip_c1:
        for i, prompt in enumerate(PROMPTS):
            r = stream_request(base_url, model, prompt, args.max_tokens, 480)
            perf, cursor = next_perf(args.log, cursor)
            r["prompt_index"] = i
            r["server_decode_tok_s"] = perf["server_decode_tok_s"] if perf else None
            r["accept_per_rnd"] = perf["accept_per_rnd"] if perf else None
            r["server_perf"] = perf
            c1_runs.append(r)
            print(
                f"c1[{i}] prompt={r['prompt_tokens']} out={r['completion_tokens']} ({r['finish_reason']}) "
                f"ttft={r['client_ttft_ms']}ms client={r['client_decode_tok_s']} tok/s "
                f"server={r['server_decode_tok_s']} tok/s accept={r['accept_per_rnd']}",
                flush=True,
            )

    depth_runs: list[dict[str, Any]] = []
    reuse_violations = []
    if not args.skip_depths:
        base_nonce = int(time.time())
        for j, target in enumerate(depths):
            nonce = base_nonce + j * 1009
            prompt = make_uncached_prompt(target, nonce)
            r = stream_request(base_url, model, prompt, args.max_tokens, 480)
            vram = get_vram_mib()
            perf, cursor = next_perf(args.log, cursor)
            entry = {"target_tokens": target, "nonce": nonce, "vram_mib": vram, **r, "server_perf": perf}
            if perf is not None and perf["reused"] != 0:
                reuse_violations.append(target)
            entry["reused_zero_ok"] = (perf["reused"] == 0) if perf else None
            depth_runs.append(entry)
            print(
                f"depth {target}: prompt={r['prompt_tokens']} ttft={r['client_ttft_ms']}ms "
                f"prefill={perf['server_prefill_tok_s'] if perf else r['client_prefill_tok_s']} tok/s "
                f"decode={perf['server_decode_tok_s'] if perf else r['client_decode_tok_s']} tok/s "
                f"out={r['completion_tokens']} ({r['finish_reason']}) "
                f"reused={perf['reused'] if perf else 'n/a'} vram={vram} MiB",
                flush=True,
            )

    result = {
        "model": model,
        "settings": {
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "enable_thinking": False,
            "stop": "natural EOS",
            "depths": depths,
        },
        "c1_working_decode": {
            "runs": c1_runs,
            "server_decode_tok_s": stats([r["server_decode_tok_s"] for r in c1_runs]),
            "client_decode_tok_s": stats([r["client_decode_tok_s"] for r in c1_runs]),
            "client_ttft_ms": stats([r["client_ttft_ms"] for r in c1_runs]),
            "accept_per_rnd": stats([r["accept_per_rnd"] for r in c1_runs]),
            "completion_tokens": stats([r["completion_tokens"] for r in c1_runs]),
        },
        "context_depth_sweep": depth_runs,
        "reused_zero_all_depths": not reuse_violations if args.log else None,
        "reuse_violations": reuse_violations,
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")
    if reuse_violations:
        print(f"ERROR: KV reuse detected at depths {reuse_violations}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
