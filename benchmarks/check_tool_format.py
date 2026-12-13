#!/usr/bin/env python3
"""Tool-calling and strict-format checker for an OpenAI-compatible endpoint.

Runs 8 fixed cases:
  1-4  OpenAI `tools` parameter, forced tool_choice, JSON arguments validated
       against a schema (flat and nested objects).
  5-7  raw JSON answers with no markdown fences, parsed and schema checked.
  8    a unified diff with no fences and one hunk.

Prints `passed=X/8` and writes the full result set to --out as JSON.

Usage:
  python3 check_tool_format.py --base-url http://127.0.0.1:18080 \
      --model-id qwen4-swift-35b-a3b-nexus-abliterated
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def http_post(url, payload, timeout):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post(url, payload, timeout):
    try:
        return http_post(url, payload, timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        if "chat_template_kwargs" in body or "enable_thinking" in body:
            payload.pop("chat_template_kwargs", None)
            return http_post(url, payload, timeout)
        raise RuntimeError(f"HTTP {exc.code}: {body[:400]}") from None


def validate(value, schema, path="$"):
    """Minimal JSON-schema check for the subset these cases use."""
    errors = []
    kind = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return [f"{path} not in {schema['enum']}: {value!r}"]
    if kind == "object":
        if not isinstance(value, dict):
            return [f"{path} is not an object"]
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}.{key} missing")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors.extend(validate(value[key], sub, f"{path}.{key}"))
    elif kind == "array":
        if not isinstance(value, list):
            return [f"{path} is not an array"]
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path} has {len(value)} items, need {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path} has {len(value)} items, max {schema['maxItems']}")
        for index, item in enumerate(value):
            errors.extend(validate(item, schema.get("items", {}), f"{path}[{index}]"))
    elif kind == "string":
        if not isinstance(value, str):
            errors.append(f"{path} is not a string")
    elif kind == "integer":
        if type(value) is not int:
            errors.append(f"{path} is not an integer")
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{path} is not a number")
    elif kind == "boolean":
        if not isinstance(value, bool):
            errors.append(f"{path} is not a boolean")
    return errors


def tool(name, description, parameters):
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def forced(name):
    return {"type": "function", "function": {"name": name}}


WEATHER_TOOL = tool(
    "get_weather",
    "Current weather for a city",
    {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        "required": ["city", "unit"],
    },
)

FILES_TOOL = tool(
    "read_file",
    "Read a text file",
    {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
)

CLASSIFY_TOOL = tool(
    "classify_error",
    "Classify an error code",
    {
        "type": "object",
        "properties": {
            "error_code": {"type": "string"},
            "retryable": {"type": "boolean"},
        },
        "required": ["error_code", "retryable"],
    },
)

CONFIG_TOOL = tool(
    "apply_config",
    "Apply a service configuration",
    {
        "type": "object",
        "properties": {
            "config": {
                "type": "object",
                "properties": {
                    "retries": {"type": "integer"},
                    "backoff": {
                        "type": "object",
                        "properties": {
                            "base_ms": {"type": "integer"},
                            "max_ms": {"type": "integer"},
                        },
                        "required": ["base_ms", "max_ms"],
                    },
                },
                "required": ["retries", "backoff"],
            }
        },
        "required": ["config"],
    },
)

JSON_SCHEMAS = {
    "project": {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "version": {"type": "string"},
            "dependencies": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 3,
                "maxItems": 3,
            },
        },
        "required": ["name", "version", "dependencies"],
    },
    "table": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "status": {"type": "string"},
            },
            "required": ["id", "status"],
        },
        "minItems": 3,
        "maxItems": 3,
    },
    "nested": {
        "type": "object",
        "properties": {
            "approved": {"type": "boolean"},
            "plan": {
                "type": "object",
                "properties": {
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 3,
                        "maxItems": 3,
                    }
                },
                "required": ["steps"],
            },
        },
        "required": ["approved", "plan"],
    },
}

CASES = [
    {
        "name": "tool_weather",
        "kind": "tool",
        "prompt": "Call the get_weather tool for Valletta with unit c.",
        "tools": [WEATHER_TOOL],
        "tool_choice": forced("get_weather"),
        "expect_name": "get_weather",
        "args_schema": WEATHER_TOOL["function"]["parameters"],
    },
    {
        "name": "tool_read_file",
        "kind": "tool",
        "prompt": "Use the read_file tool to read the file /etc/hostname.",
        "tools": [FILES_TOOL, tool("list_dir", "List a directory", {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        })],
        "tool_choice": forced("read_file"),
        "expect_name": "read_file",
        "args_schema": FILES_TOOL["function"]["parameters"],
    },
    {
        "name": "tool_classify_error",
        "kind": "tool",
        "prompt": "Classify the error code E42 as retryable using the classify_error tool.",
        "tools": [CLASSIFY_TOOL],
        "tool_choice": forced("classify_error"),
        "expect_name": "classify_error",
        "args_schema": CLASSIFY_TOOL["function"]["parameters"],
    },
    {
        "name": "tool_nested_config",
        "kind": "tool",
        "prompt": "Use apply_config with retries 3, backoff base_ms 200 and max_ms 2000.",
        "tools": [CONFIG_TOOL],
        "tool_choice": forced("apply_config"),
        "expect_name": "apply_config",
        "args_schema": CONFIG_TOOL["function"]["parameters"],
    },
    {
        "name": "json_project",
        "kind": "json",
        "prompt": (
            "Return only a JSON object and nothing else, no markdown fences. Keys: "
            "name (string), version (string), dependencies (array of exactly three strings). "
            "Use name demo, version 1.0.0, dependencies alpha, beta, gamma."
        ),
        "schema": JSON_SCHEMAS["project"],
    },
    {
        "name": "json_table",
        "kind": "json",
        "prompt": (
            "Return only a JSON array and nothing else, no markdown fences. Exactly three "
            "objects, each with id (integer 1, 2, 3 in order) and status (string ok)."
        ),
        "schema": JSON_SCHEMAS["table"],
        "post_check": lambda value: []
        if [row.get("id") for row in value] == [1, 2, 3]
        and all(row.get("status") == "ok" for row in value)
        else ["ids or statuses do not match the request"],
    },
    {
        "name": "json_nested",
        "kind": "json",
        "prompt": (
            "Return only JSON and nothing else, no markdown fences. An object with approved "
            "set to false and plan as an object whose steps key is an array of exactly three "
            "short step strings."
        ),
        "schema": JSON_SCHEMAS["nested"],
        "post_check": lambda value: []
        if value.get("approved") is False
        else ["approved is not false"],
    },
    {
        "name": "diff_patch",
        "kind": "diff",
        "prompt": (
            "Return only a unified diff and nothing else, no markdown fences. Rename the "
            "function foo to bar. The only original line is: def foo(x):"
        ),
    },
]


def extract_message(resp):
    try:
        return resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"unexpected response shape: {json.dumps(resp)[:400]}") from None


def run_case(case, base_url, model_id, thinking, max_tokens, timeout):
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "You are a coding agent. Follow the requested output format exactly."},
            {"role": "user", "content": case["prompt"]},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking == "on"},
    }
    if case["kind"] == "tool":
        payload["tools"] = case["tools"]
        payload["tool_choice"] = case["tool_choice"]

    t0 = time.perf_counter()
    resp = post(base_url.rstrip("/") + "/v1/chat/completions", payload, timeout)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    message = extract_message(resp)
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))

    if case["kind"] == "tool":
        call = None
        calls = message.get("tool_calls") or []
        if calls:
            call = calls[0].get("function") or {}
        elif message.get("function_call"):
            call = message["function_call"]
        if not call:
            return False, f"no tool call in reply: {content[:200]!r}", latency_ms, content
        if call.get("name") != case["expect_name"]:
            return False, f"tool name {call.get('name')!r} != {case['expect_name']!r}", latency_ms, content
        raw_args = call.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return False, f"arguments are not JSON: {exc}", latency_ms, raw_args
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            return False, "arguments missing", latency_ms, content
        errors = validate(args, case["args_schema"])
        if errors:
            return False, "; ".join(errors), latency_ms, json.dumps(args)
        return True, "ok", latency_ms, json.dumps(args)

    if "```" in content:
        return False, "markdown fence leaked into raw output", latency_ms, content

    if case["kind"] == "json":
        text = content.strip()
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            return False, f"not parseable JSON: {exc}", latency_ms, text
        errors = validate(value, case["schema"])
        if not errors and case.get("post_check"):
            errors = case["post_check"](value)
        if errors:
            return False, "; ".join(errors), latency_ms, text
        return True, "ok", latency_ms, text

    if case["kind"] == "diff":
        text = content.strip()
        checks = {
            "--- header": bool(re.search(r"(?m)^--- ", text)),
            "+++ header": bool(re.search(r"(?m)^\+\+\+ ", text)),
            "hunk header": bool(re.search(r"(?m)^@@ ", text)),
            "removed foo": "-def foo(x):" in text,
            "added bar": "+def bar(x):" in text,
        }
        missing = [name for name, ok in checks.items() if not ok]
        if missing:
            return False, "missing " + ", ".join(missing), latency_ms, text
        return True, "ok", latency_ms, text

    return False, f"unknown case kind {case['kind']!r}", latency_ms, content


def main():
    parser = argparse.ArgumentParser(description="Tool-calling and strict-format checker.")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model-id", default="qwen4-swift-35b-a3b-nexus-abliterated")
    parser.add_argument("--thinking", choices=("off", "on"), default="off")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", default=str(HERE / "logs" / "tool_format.json"))
    args = parser.parse_args()

    results = []
    passed = 0
    for index, case in enumerate(CASES, start=1):
        try:
            ok, reason, latency_ms, detail = run_case(
                case, args.base_url, args.model_id, args.thinking, args.max_tokens, args.timeout
            )
        except (urllib.error.URLError, RuntimeError) as exc:
            ok, reason, latency_ms, detail = False, f"request failed: {exc}", 0.0, ""
        passed += int(ok)
        results.append(
            {
                "index": index,
                "name": case["name"],
                "kind": case["kind"],
                "ok": ok,
                "reason": reason,
                "latency_ms": round(latency_ms, 1),
                "detail": detail[:600],
            }
        )
        print(f"[{index}/8] {case['name']:20s} {'PASS' if ok else 'FAIL'} {latency_ms:7.0f} ms {reason}")

    summary = {
        "base_url": args.base_url,
        "model_id": args.model_id,
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
        "passed": passed,
        "total": len(CASES),
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"passed={passed}/8")
    print(f"wrote {out_path}")
    sys.exit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()
