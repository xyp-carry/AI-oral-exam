import json
from pathlib import Path

from AIOralExamSystem.Tool.base_tool import BaseTool


PROJECT_ROOT = Path("/root/AI-Oral-exam").resolve()


class DocumentChunkReadTool(BaseTool):
    """Read a project-scoped file and split it into bounded text chunks."""

    def __init__(self, name: str):
        super().__init__(name)
        self.description = "读取项目主目录下的明确文件路径，并按字符数切分为文本块"

    def _run(
        self,
        file_path: str,
        max_chunk_chars: int = 12000,
    ) -> str:
        path = self._resolve_project_file(file_path)
        if path is None:
            return self._json_error("PATH_OUTSIDE_PROJECT", file_path)
        if not path.exists():
            return self._json_error("DOCUMENT_NOT_FOUND", str(path))
        if not path.is_file():
            return self._json_error("PATH_IS_NOT_FILE", str(path))

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            return self._json_error("FILE_DECODE_FAILED", str(path), str(exc))
        except OSError as exc:
            return self._json_error("FILE_READ_FAILED", str(path), str(exc))

        if not text.strip():
            return self._json_error("EMPTY_DOCUMENT", str(path))

        max_chunk_chars = int(max_chunk_chars)
        if max_chunk_chars <= 0:
            return self._json_error("INVALID_INPUT", str(path), "max_chunk_chars must be positive")
        chunks = self.build_document_chunks(text, max_chunk_chars)
        return json.dumps(
            {
                "ok": True,
                "flag": "FILE_CHUNKS_READY",
                "file_path": str(path),
                "file_name": path.name,
                "document_chars": len(text),
                "max_chunk_chars": max_chunk_chars,
                "chunk_count": len(chunks),
                "chunks": [
                    {
                        "chunk_index": index,
                        "char_count": len(chunk),
                        "content": chunk,
                    }
                    for index, chunk in enumerate(chunks, start=1)
                ],
            },
            ensure_ascii=False,
        )

    def _resolve_project_file(self, file_path: str) -> Path | None:
        if not file_path:
            return None
        raw_path = Path(str(file_path)).expanduser()
        if not raw_path.is_absolute():
            raw_path = PROJECT_ROOT / raw_path
        path = raw_path.resolve()
        try:
            path.relative_to(PROJECT_ROOT)
        except ValueError:
            return None
        return path

    def build_document_chunks(self, text: str, max_chunk_chars: int) -> list[str]:
        return [
            text[start:start + max_chunk_chars]
            for start in range(0, len(text), max_chunk_chars)
        ]

    def _json_error(self, flag: str, file_path: str, error_message: str = "") -> str:
        return json.dumps(
            {
                "ok": False,
                "flag": flag,
                "project_root": str(PROJECT_ROOT),
                "file_path": str(file_path or ""),
                "error_message": error_message,
                "chunks": [],
            },
            ensure_ascii=False,
        )

# Keep the old import name available to existing callers.
FileReadTool = DocumentChunkReadTool
