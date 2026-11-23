"""Read-only, project-scoped filesystem operations shared by Agent tools."""

from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess

from AIOralExamSystem.Tool.files.file_inspection import inspect_path


PROJECT_ROOT = Path("/root/AI-Oral-exam").resolve()
MAX_READ_BYTES = 1024 * 1024
MAX_ANALYSIS_CONTENT_FILE_BYTES = 8 * 1024 * 1024
MAX_LINES = 1000
TREE_PAGE_SIZE = 100
MAX_SEARCH_OUTPUT_BYTES = 2 * 1024 * 1024

_CODE_FILE_SUFFIXES = frozenset({
    ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".py", ".rs", ".go", ".java",
    ".js", ".jsx", ".ts", ".tsx", ".vue", ".html", ".css", ".sh", ".bat", ".ps1", ".cmake", ".sql",
})
_CODE_FILE_NAMES = frozenset({"makefile", "kconfig", "cmakelists.txt", "dockerfile"})
_TEXT_FILE_SUFFIXES = frozenset({
    ".md", ".markdown", ".txt", ".rst", ".log", ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".xml", ".env",
})
_TEXT_FILE_NAMES = frozenset({"readme", "license", ".gitignore", ".gitattributes", ".gitmodules", ".editorconfig"})
_METADATA_ONLY_SUFFIXES = frozenset({
    ".7z", ".a", ".apk", ".bin", ".bz2", ".class", ".deb", ".dll",
    ".dtb", ".elf", ".exe", ".gz", ".img", ".iso", ".jar",
    ".o", ".pyc", ".rar", ".rpm", ".so", ".tar", ".tbz",
    ".tgz", ".txz", ".wasm", ".xz", ".zip", ".zst",
})
_BINARY_SIGNATURES = (
    b"\x7fELF", b"MZ", b"PK\x03\x04", b"\x1f\x8b", b"7z\xbc\xaf\x27\x1c",
    b"Rar!", b"\xfd7zXZ\x00", b"BZh", b"\x28\xb5\x2f\xfd", b"\x00asm",
)


class FileToolError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class ProjectFiles:
    """Filesystem access confined to a project root and one allowed scope."""

    def __init__(self, root: str | Path = PROJECT_ROOT, scope: str | Path | None = None):
        self.root = Path(root).resolve()
        self.scope = Path(scope or self.root).resolve()
        if not self._inside(self.scope, self.root):
            raise FileToolError("PATH_OUTSIDE_PROJECT", "scope escapes project root")
        if not self.scope.is_dir():
            raise FileToolError("SCOPE_NOT_FOUND", "scope must be an existing directory")

    @staticmethod
    def _inside(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def resolve(self, path: str) -> Path:
        if not str(path or "").strip():
            raise FileToolError("PATH_REQUIRED", "path is required")
        raw = Path(str(path))
        if not raw.is_absolute():
            raise FileToolError("ABSOLUTE_PATH_REQUIRED", "path must be an absolute path")
        candidate = Path(os.path.abspath(str(raw)))
        resolved = candidate.resolve(strict=False)
        if not self._inside(candidate, self.root) or not self._inside(resolved, self.root):
            raise FileToolError("PATH_OUTSIDE_PROJECT", "path escapes project root")
        if not self._inside(candidate, self.scope) or not self._inside(resolved, self.scope):
            raise FileToolError("PATH_OUTSIDE_SCOPE", "path escapes allowed scope")
        return candidate

    def _file(self, path: str) -> Path:
        target = self.resolve(path)
        if not target.exists():
            raise FileToolError("FILE_NOT_FOUND", "file does not exist")
        if not target.is_file():
            raise FileToolError("PATH_IS_NOT_FILE", "path is not a file")
        return target

    def _directory(self, path: str) -> Path:
        target = self.resolve(path)
        if not target.exists():
            raise FileToolError("DIRECTORY_NOT_FOUND", "directory does not exist")
        if not target.is_dir():
            raise FileToolError("PATH_IS_NOT_DIRECTORY", "path is not a directory")
        return target

    @staticmethod
    def _positive(value: int, name: str, maximum: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise FileToolError("INVALID_INPUT", f"{name} must be an integer") from exc
        if not 1 <= number <= maximum:
            raise FileToolError("INVALID_INPUT", f"{name} must be between 1 and {maximum}")
        return number

    @staticmethod
    def _metadata_only_kind(target: Path) -> str | None:
        if target.stat().st_size > MAX_ANALYSIS_CONTENT_FILE_BYTES:
            return "large"
        if target.suffix.lower() in _METADATA_ONLY_SUFFIXES or ".so." in target.name.lower():
            return "binary"
        with target.open("rb") as stream:
            head = stream.read(512)
        if head.startswith(_BINARY_SIGNATURES) or (
            b"\x00" in head and not head.startswith((b"\xff\xfe", b"\xfe\xff"))
        ):
            return "binary"
        return None

    def _require_content_access(self, target: Path) -> None:
        if self._metadata_only_kind(target) is not None:
            raise FileToolError(
                "CONTENT_ACCESS_BLOCKED",
                "Large or binary files are metadata-only; use tree or file_info and cite the filename.",
            )

    def inspect_file(self, path: str) -> dict:
        """Return bounded samples and structural facts inside the allowed scope."""
        target = self._file(path)
        kind = self._metadata_only_kind(target)
        if kind is not None:
            return {
                "path": str(target), "size_bytes": target.stat().st_size,
                "kind": kind, "recommended_access": "metadata",
                "note": "仅核对文件名和元信息，不读取内容；使用 tree 或 file_info。",
            }
        return inspect_path(target)

    def read_file(
        self, path: str, offset: int = 0, length: int | None = None,
        mode: str = "text",
    ) -> dict:
        target = self._file(path)
        self._require_content_access(target)
        try:
            offset = int(offset)
        except (TypeError, ValueError) as exc:
            raise FileToolError("INVALID_INPUT", "offset must be an integer") from exc
        if offset < 0:
            raise FileToolError("INVALID_INPUT", "offset must be nonnegative")
        if length is not None:
            length = self._positive(length, "length", 2**63 - 1)
        if mode not in {"text", "binary"}:
            raise FileToolError("INVALID_INPUT", "mode must be text or binary")
        size = target.stat().st_size
        read_limit = min(length if length is not None else MAX_READ_BYTES, MAX_READ_BYTES)
        try:
            with target.open("rb") as stream:
                stream.seek(offset)
                chunk = stream.read(read_limit)
        except OSError as exc:
            raise FileToolError("FILE_READ_FAILED", str(exc)) from exc
        next_offset = offset + len(chunk)
        result = {
            "path": str(target),
            "mode": mode,
            "offset": offset,
            "bytes_read": len(chunk),
            "total_bytes": size,
            "next_offset": next_offset if next_offset < size else None,
            "eof": next_offset >= size,
            "truncated": next_offset < size,
        }
        if mode == "binary":
            result["encoding"] = "base64"
            result["content"] = base64.b64encode(chunk).decode("ascii")
        else:
            codec = "utf-8-sig" if offset == 0 else "utf-8"
            try:
                result["content"] = chunk.decode(codec)
                result["decode_replaced"] = False
            except UnicodeDecodeError:
                result["content"] = chunk.decode(codec, errors="replace")
                result["decode_replaced"] = True
        return result

    def read_lines(self, path: str, start_line: int = 1, end_line: int | None = None) -> dict:
        target = self._file(path)
        self._require_content_access(target)
        start_line = self._positive(start_line, "start_line", 2**63 - 1)
        if end_line is not None:
            end_line = self._positive(end_line, "end_line", 2**63 - 1)
            if end_line < start_line:
                raise FileToolError("INVALID_INPUT", "end_line must be >= start_line")
        selected = []
        used_bytes = 0
        total_lines = 0
        limited = False
        try:
            with target.open("r", encoding="utf-8-sig", errors="replace") as stream:
                for total_lines, raw_line in enumerate(stream, start=1):
                    if total_lines < start_line or (end_line is not None and total_lines > end_line):
                        continue
                    if limited:
                        continue
                    if len(selected) >= MAX_LINES:
                        limited = True
                        continue
                    line = raw_line.rstrip("\n").rstrip("\r")
                    line_bytes = len(line.encode("utf-8"))
                    if line_bytes > MAX_READ_BYTES:
                        raise FileToolError("LINE_TOO_LONG", "line exceeds 1 MiB; use read_file with byte ranges")
                    if used_bytes + line_bytes > MAX_READ_BYTES:
                        limited = True
                        continue
                    selected.append({"line_number": total_lines, "text": line})
                    used_bytes += line_bytes
        except OSError as exc:
            raise FileToolError("FILE_READ_FAILED", str(exc)) from exc
        last_line = selected[-1]["line_number"] if selected else None
        has_more = limited or (
            last_line is not None
            and total_lines > last_line
            and (end_line is None or end_line > last_line)
        )
        return {
            "path": str(target),
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": total_lines,
            "returned_lines": len(selected),
            "lines": selected,
            "truncated": has_more,
            "next_line": last_line + 1 if has_more and last_line is not None else None,
        }

    def read_head(self, path: str, n: int = 10) -> dict:
        n = self._positive(n, "n", MAX_LINES)
        result = self.read_lines(path, 1, n)
        result["n"] = n
        return result

    def read_tail(self, path: str, n: int = 10) -> dict:
        target = self._file(path)
        self._require_content_access(target)
        n = self._positive(n, "n", MAX_LINES)
        tail = deque(maxlen=n)
        total_lines = 0
        try:
            with target.open("r", encoding="utf-8-sig", errors="replace") as stream:
                for total_lines, raw_line in enumerate(stream, start=1):
                    tail.append({"line_number": total_lines, "text": raw_line.rstrip("\n").rstrip("\r")})
        except OSError as exc:
            raise FileToolError("FILE_READ_FAILED", str(exc)) from exc
        lines = list(tail)
        while lines and sum(len(item["text"].encode("utf-8")) for item in lines) > MAX_READ_BYTES:
            lines.pop(0)
        return {
            "path": str(target),
            "n": n,
            "total_lines": total_lines,
            "returned_lines": len(lines),
            "lines": lines,
            "truncated": len(lines) < min(n, total_lines),
        }

    def file_info(self, path: str) -> dict:
        target = self.resolve(path)
        try:
            info = target.lstat()
        except FileNotFoundError as exc:
            raise FileToolError("FILE_NOT_FOUND", "path does not exist") from exc
        except OSError as exc:
            raise FileToolError("FILE_INFO_FAILED", str(exc)) from exc
        kind = (
            "symlink" if stat.S_ISLNK(info.st_mode)
            else "directory" if stat.S_ISDIR(info.st_mode)
            else "file" if stat.S_ISREG(info.st_mode)
            else "other"
        )
        return {
            "path": str(target),
            "type": kind,
            "size": info.st_size,
            "modified_at": datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
            "permissions": oct(stat.S_IMODE(info.st_mode)),
            "symlink_target": os.readlink(target) if kind == "symlink" else None,
        }

    @staticmethod
    def _directory_entries(path: Path) -> tuple[list[dict], dict[str, int]]:
        entries = []
        counts = {"directories": 0, "code_files": 0, "text_files": 0, "other_files": 0}
        try:
            with os.scandir(path) as children:
                for child in children:
                    if child.name == ".git":
                        continue
                    if child.is_symlink():
                        kind, category = "symlink", "other_files"
                    elif child.is_dir(follow_symlinks=False):
                        kind, category = "directory", "directories"
                    else:
                        name = child.name.casefold()
                        suffix = Path(name).suffix
                        if child.is_file(follow_symlinks=False) and (
                            name in _CODE_FILE_NAMES or suffix in _CODE_FILE_SUFFIXES
                        ):
                            kind, category = "code", "code_files"
                        elif child.is_file(follow_symlinks=False) and (
                            name in _TEXT_FILE_NAMES or suffix in _TEXT_FILE_SUFFIXES
                        ):
                            kind, category = "text", "text_files"
                        else:
                            kind, category = "other", "other_files"
                    entries.append({"name": child.name, "type": kind})
                    counts[category] += 1
        except OSError as exc:
            raise FileToolError("DIRECTORY_READ_FAILED", str(exc)) from exc
        entries.sort(key=lambda item: (item["type"] != "directory", item["name"].casefold(), item["name"]))
        return entries, counts

    def tree(self, path: str, offset: int = 0) -> dict:
        """Show one level, with direct-child counts for each displayed folder."""
        base = self._directory(path)
        try:
            offset = int(offset)
        except (TypeError, ValueError) as exc:
            raise FileToolError("INVALID_INPUT", "offset must be an integer") from exc
        if offset < 0:
            raise FileToolError("INVALID_INPUT", "offset must be nonnegative")
        entries, counts = self._directory_entries(base)
        page = entries[offset:offset + TREE_PAGE_SIZE]
        truncated = offset + len(page) < len(entries)

        def label(values: dict[str, int]) -> str:
            return (f"文件夹{values['directories']}，代码{values['code_files']}，"
                    f"文本{values['text_files']}，其他{values['other_files']}")

        lines = [f"{base.name}/ [{label(counts)}]"]
        types = {"code": "代码", "text": "文本", "other": "其他", "symlink": "链接，不展开"}
        for index, entry in enumerate(page):
            branch = "└──" if index == len(page) - 1 and not truncated else "├──"
            name = entry["name"]
            if entry["type"] == "directory":
                try:
                    child = self._directory(str(base / name))
                    _, child_counts = self._directory_entries(child)
                    details = label(child_counts)
                except FileToolError as exc:
                    details = f"统计不可用：{exc.code}"
                lines.append(f"{branch} {name}/ [{details}]")
            else:
                lines.append(f"{branch} {name} [{types[entry['type']]}]")
        if truncated:
            lines.append(f"└── …（还有直属条目，下一页offset={offset + len(page)}）")
        return {
            "path": str(base), "tree": "\n".join(lines),
            "counts": counts, "count_scope": "direct_children",
            "count": len(page), "total_entries": len(entries), "offset": offset,
            "next_offset": offset + len(page) if truncated else None,
            "truncated": truncated,
        }

    def search_files(
        self, pattern: str, path: str, regex: bool = False,
        context: int = 0, case_sensitive: bool = False,
        file_globs: list[str] | None = None,
        max_matches: int = 200, timeout_seconds: int = 10,
    ) -> dict:
        target = self.resolve(path)
        if not target.exists() or not (target.is_file() or target.is_dir()):
            raise FileToolError("PATH_NOT_FOUND", "search path does not exist")
        if target.is_file():
            self._require_content_access(target)
        if not str(pattern or ""):
            raise FileToolError("INVALID_INPUT", "pattern is required")
        try:
            context = int(context)
        except (TypeError, ValueError) as exc:
            raise FileToolError("INVALID_INPUT", "context must be an integer") from exc
        if not 0 <= context <= 5:
            raise FileToolError("INVALID_INPUT", "context must be between 0 and 5")
        max_matches = self._positive(max_matches, "max_matches", 1000)
        timeout_seconds = self._positive(timeout_seconds, "timeout_seconds", 30)
        globs = file_globs or []
        if not isinstance(globs, list) or not all(isinstance(item, str) and item for item in globs):
            raise FileToolError("INVALID_INPUT", "file_globs must be a list of nonempty strings")
        executable = shutil.which("rg")
        if executable:
            command = [executable, "--json", "--color", "never", "-n", "--max-count", str(max_matches)]
            command.extend(["--max-filesize", str(MAX_ANALYSIS_CONTENT_FILE_BYTES)])
            if not regex:
                command.append("-F")
            if not case_sensitive:
                command.append("-i")
            if context:
                command.extend(["-C", str(context)])
            for glob in globs:
                command.extend(["-g", glob])
            command.extend(["-e", pattern, "--", str(target)])
            parser = "rg"
        else:
            executable = shutil.which("grep")
            if not executable:
                raise FileToolError("COMMAND_NOT_FOUND", "rg or grep is required")
            command = [executable, "-H", "-n", "-I", "-m", str(max_matches)]
            if target.is_dir():
                command.append("-r")
            if not regex:
                command.append("-F")
            if not case_sensitive:
                command.append("-i")
            if context:
                command.extend(["-C", str(context)])
            for glob in globs:
                command.append(f"--include={glob}")
            command.extend(["-e", pattern, "--", str(target)])
            parser = "grep"
        try:
            completed = subprocess.run(
                command, cwd=str(target if target.is_dir() else target.parent),
                capture_output=True, timeout=timeout_seconds, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise FileToolError("TIMEOUT", f"search timed out after {timeout_seconds}s") from exc
        except OSError as exc:
            raise FileToolError("SEARCH_FAILED", str(exc)) from exc
        stdout = completed.stdout[:MAX_SEARCH_OUTPUT_BYTES]
        output_truncated = len(completed.stdout) > MAX_SEARCH_OUTPUT_BYTES
        text = stdout.decode("utf-8", errors="replace")
        if parser == "rg":
            matches = self._parse_rg(text, context, max_matches)
        else:
            matches = self._parse_grep(text, context, max_matches)
        if completed.returncode not in (0, 1):
            raise FileToolError("SEARCH_FAILED", completed.stderr[:4000].decode("utf-8", errors="replace"))
        return {
            "path": str(target),
            "pattern": pattern,
            "regex": regex,
            "context": context,
            "count": len(matches),
            "matches": matches,
            "truncated": output_truncated or len(matches) >= max_matches,
            "returncode": completed.returncode,
        }

    def _parse_rg(self, text: str, context: int, max_matches: int) -> list[dict]:
        matches = []
        lines_by_file = {}
        for raw in text.splitlines():
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if event.get("type") not in {"match", "context"}:
                continue
            data = event.get("data") or {}
            filename = (data.get("path") or {}).get("text")
            number = data.get("line_number")
            if not filename or not isinstance(number, int):
                continue
            file_lines = lines_by_file.setdefault(filename, {})
            line_text = (data.get("lines") or {}).get("text", "").rstrip("\r\n")
            file_lines[number] = line_text
            if event["type"] == "match" and len(matches) < max_matches:
                matches.append({
                    "file_path": str(Path(filename)),
                    "line_number": number,
                    "line": line_text,
                    "submatches": [
                        {"start": part.get("start"), "end": part.get("end")}
                        for part in data.get("submatches") or []
                    ],
                    "_filename": filename,
                })
        for match in matches:
            filename = match.pop("_filename")
            number = match["line_number"]
            nearby = lines_by_file.get(filename, {})
            match["context_before"] = [
                {"line_number": line, "text": nearby[line]}
                for line in range(number - context, number) if line in nearby
            ]
            match["context_after"] = [
                {"line_number": line, "text": nearby[line]}
                for line in range(number + 1, number + context + 1) if line in nearby
            ]
        return matches

    def _parse_grep(self, text: str, context: int, max_matches: int) -> list[dict]:
        matches = []
        lines_by_file = {}
        for raw in text.splitlines():
            found = re.match(r"^(.*)([:-])(\d+)\2(.*)$", raw)
            if not found:
                continue
            filename, separator, number_text, line = found.groups()
            number = int(number_text)
            lines_by_file.setdefault(filename, {})[number] = line
            if separator == ":" and len(matches) < max_matches:
                matches.append({
                    "file_path": str(Path(filename)),
                    "line_number": number,
                    "line": line,
                    "submatches": [],
                    "_filename": filename,
                })
        for match in matches:
            filename = match.pop("_filename")
            number = match["line_number"]
            nearby = lines_by_file.get(filename, {})
            match["context_before"] = [
                {"line_number": line, "text": nearby[line]}
                for line in range(number - context, number) if line in nearby
            ]
            match["context_after"] = [
                {"line_number": line, "text": nearby[line]}
                for line in range(number + 1, number + context + 1) if line in nearby
            ]
        return matches
