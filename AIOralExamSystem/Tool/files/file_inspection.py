"""Bounded, local file overviews without sending full datasets to a model."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import re


MAX_INSPECT_SCAN_BYTES = 8 * 1024 * 1024
MAX_INSPECT_OUTPUT_CHARS = 4000


def inspect_path(path: Path) -> dict:
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(MAX_INSPECT_SCAN_BYTES + 1)
    complete = len(raw) <= MAX_INSPECT_SCAN_BYTES
    raw = raw[:MAX_INSPECT_SCAN_BYTES]
    result = {
        "path": str(path), "size_bytes": size,
        "scanned_bytes": len(raw), "scan_complete": complete,
        "kind": "text", "truncated": not complete,
    }
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    if encoding != "utf-16" and b"\x00" in raw[:8192]:
        return {**result, "kind": "binary", "recommended_access": "metadata"}
    text = raw.decode(encoding, errors="replace")
    if not complete:
        text = text.rsplit("\n", 1)[0] if "\n" in text else ""
    lines = text.splitlines()
    result.update({
        "encoding": encoding, "decode_replaced": "\ufffd" in text,
        "line_count": len(lines) if complete else None,
        "scanned_lines": len(lines),
        "samples": _line_samples(lines, complete),
        "structure": _text_structure(lines),
        "recommended_access": "targeted_search",
        "note": "概览只展示抽样，不证明全文没有异常；scan_complete=false 时行数和结构仅覆盖已扫描前缀。",
    })
    table = _table_structure(text)
    if table is not None:
        result.update(kind="table", structure=table, recommended_access="aggregate")
    while len(json.dumps(result, ensure_ascii=False)) > MAX_INSPECT_OUTPUT_CHARS:
        if result["samples"]:
            result["samples"].pop()
            result["samples_limited"] = True
        elif result["structure"].get("columns"):
            result["structure"]["columns"].pop()
            result["structure"]["columns_limited"] = True
        else:
            break
    return result


def _line_samples(lines: list[str], complete: bool) -> list[dict]:
    samples = []
    used = set()
    middle = max(0, len(lines) // 2 - 1)
    for region, start in (("head", 0), ("middle", middle), ("tail" if complete else "scan_end", max(0, len(lines) - 3))):
        for index in range(start, min(start + 3, len(lines))):
            if index in used:
                continue
            used.add(index)
            samples.append({
                "region": region, "line_number": index + 1,
                "text": lines[index][:140], "line_truncated": len(lines[index]) > 140,
            })
    return samples


def _text_structure(lines: list[str]) -> dict:
    count = min(200, len(lines))
    indices = {round(i * (len(lines) - 1) / max(1, count - 1)) for i in range(count)}
    shapes = [
        re.sub(r"\s+", " ", re.sub(r"\d+(?:\.\d+)?", "#", lines[i][:1000])).strip()
        for i in sorted(indices) if lines[i].strip()
    ]
    return {
        "max_line_chars": max(map(len, lines), default=0),
        "sampled_lines": len(shapes),
        "sampled_shape_repeat_ratio": round(1 - len(set(shapes)) / len(shapes), 3) if shapes else 0,
        "repeat_measure": "对最多200条均匀抽样行归一化数字和空白后计算结构重复率；不表示内容无价值。",
    }


def _table_structure(text: str) -> dict | None:
    sample = text[:8192]
    if len(text) > len(sample) and "\n" in sample:
        sample = sample.rsplit("\n", 1)[0]
    try:
        sniffer = csv.Sniffer()
        dialect = sniffer.sniff(sample, delimiters=",\t;|")
        reader = csv.reader(io.StringIO(text), dialect, strict=True)
        first = next((row for row in reader if row), None)
        if first is None or not 2 <= len(first) <= 64:
            return None
        rows = 1
        mismatched = 0
        for row in reader:
            if row:
                rows += 1
                mismatched += len(row) != len(first)
        if rows < 3 or mismatched / rows > 0.05:
            return None
        header = sniffer.has_header(sample)
    except (csv.Error, StopIteration):
        return None
    return {
        "delimiter": dialect.delimiter, "header_inferred": header,
        "column_count": len(first),
        "columns": [value[:60] for value in first[:16]] if header else [],
        "columns_limited": header and (len(first) > 16 or any(len(value) > 60 for value in first[:16])),
        "data_rows": rows - int(header), "mismatched_rows": mismatched,
    }
