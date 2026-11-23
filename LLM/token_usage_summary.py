"""Summarize recorded Agent token usage without calling a model.

Usage: python LLM/token_usage_summary.py /path/to/events.jsonl [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from AIOralExamSystem.message_usage import reported_token_usage


def summarize_token_usage(events_path: str | Path) -> dict:
    """Sum complete AI usage records, deduplicating responses by their ID."""
    path = Path(events_path).expanduser()
    summary = {
        "source": str(path.resolve()),
        "model_calls": 0,
        "cached_input_tokens": 0,
        "uncached_input_tokens": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "skipped_usage_records": 0,
        "duplicate_records": 0,
    }
    seen_response_ids: set[str] = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"第 {line_number} 行不是有效 JSON：{exc.msg}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"第 {line_number} 行必须是 JSON 对象")
            if event.get("type") != "message":
                continue
            message = event.get("message") or {}
            if message.get("type") != "ai":
                continue
            response_id = (message.get("response_metadata") or {}).get("id") or message.get("id")
            if response_id and response_id in seen_response_ids:
                summary["duplicate_records"] += 1
                continue
            usage = reported_token_usage(message)
            counts = tuple(usage[key] for key in (
                "cached_input_tokens", "uncached_input_tokens", "output_tokens",
            ))
            if any(value is None for value in counts):
                summary["skipped_usage_records"] += 1
                continue
            if response_id:
                seen_response_ids.add(response_id)
            cached, uncached, output = counts
            summary["model_calls"] += 1
            summary["cached_input_tokens"] += cached
            summary["uncached_input_tokens"] += uncached
            summary["input_tokens"] += cached + uncached
            summary["output_tokens"] += output
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="统计 Agent events.jsonl 中实际返回的 token 用量")
    parser.add_argument("events_path", type=Path, help="events.jsonl 文件路径")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出汇总")
    args = parser.parse_args()
    try:
        summary = summarize_token_usage(args.events_path)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"统计失败：{exc}\n")
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"文件：{summary['source']}")
        for label, key in (
            ("已统计模型调用", "model_calls"),
            ("缓存命中 token", "cached_input_tokens"),
            ("非缓存命中 token", "uncached_input_tokens"),
            ("总输入 token", "input_tokens"),
            ("输出 token", "output_tokens"),
            ("缺少完整用量的记录", "skipped_usage_records"),
            ("已忽略重复记录", "duplicate_records"),
        ):
            print(f"{label}：{summary[key]:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
