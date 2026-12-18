from __future__ import annotations
import argparse, functools, json, re, time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Protocol, TypeVar, runtime_checkable

F = TypeVar("F", bound=Callable[..., Any])
SUPPORTED_TEXT_EXTS = {".txt", ".md", ".csv", ".json"}

def log_latency(func: F) -> F:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            print(f"[TRACE] {func.__name__}: {(time.perf_counter() - start) * 1000:.2f} ms")
    return wrapper  # type: ignore[return-value]

def retry_io(max_attempts: int = 3, delay: float = 0.15) -> Callable[[F], F]:
    def dec(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except OSError:
                    if attempt == max_attempts:
                        raise
                    time.sleep(delay * attempt)
        return wrapper  # type: ignore[return-value]
    return dec

@dataclass(frozen=True, slots=True)
class FileAuditRecord:
    relative_path: str; extension: str; size_kb: float; status: str; reason: str; estimated_tokens: int

@dataclass(frozen=True, slots=True)
class DocumentChunk:
    chunk_id: str; source_file: str; content: str; metadata: dict[str, str] = field(default_factory=dict)

@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: DocumentChunk; score: float

@runtime_checkable
class RetrieverProtocol(Protocol):
    def retrieve(self, query: str, *, top_k: int = 3) -> list[ScoredChunk]: ...

@contextmanager
def workspace_session(target_dir: Path) -> Iterator[Path]:
    if not target_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {target_dir}")
    resolved = target_dir.resolve()
    try:
        yield resolved
    finally:
        pass

@retry_io(max_attempts=3)
def inspect_file(path: Path, root: Path) -> FileAuditRecord:
    rel, ext, size = str(path.relative_to(root)), path.suffix.lower(), path.stat().st_size
    kb = round(size / 1024, 2)
    if ext not in SUPPORTED_TEXT_EXTS and ext != ".pdf":
        return FileAuditRecord(rel, ext or "<none>", kb, "UNSUPPORTED", "Extension not allowed", 0)
    if size == 0:
        return FileAuditRecord(rel, ext, 0.0, "FLAGGED", "Empty 0-byte file", 0)
    if ext == ".pdf":
        with path.open("rb") as fh:
            if fh.read(5) != b"%PDF-":
                return FileAuditRecord(rel, ext, kb, "FLAGGED", "Invalid PDF header", 0)
        return FileAuditRecord(rel, ext, kb, "READY", "Valid PDF header", size // 6)
    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        return FileAuditRecord(rel, ext, kb, "FLAGGED", "Non-UTF-8 encoding", 0)
    if not text:
        return FileAuditRecord(rel, ext, kb, "FLAGGED", "Whitespace only", 0)
    return FileAuditRecord(rel, ext, kb, "READY", "Valid UTF-8 text", max(1, len(text) // 4))

def stream_text_chunks(root: Path, *, chunk_size: int = 400) -> Iterator[DocumentChunk]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(p.startswith(".") for p in path.parts) or path.suffix.lower() not in SUPPORTED_TEXT_EXTS:
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError:
            continue
        rel = str(path.relative_to(root))
        for i in range(0, len(text), chunk_size):
            if snippet := text[i : i + chunk_size].strip():
                yield DocumentChunk(f"{rel}::{i // chunk_size}", rel, snippet)

class KeywordRetriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
    def retrieve(self, query: str, *, top_k: int = 3) -> list[ScoredChunk]:
        q = set(re.findall(r"[a-z0-9]+", query.lower()))
        if not q:
            return []
        res = [ScoredChunk(c, round(len(q & set(re.findall(r"[a-z0-9]+", c.content.lower()))) / len(q), 4)) for c in self._chunks]
        return sorted([r for r in res if r.score > 0], key=lambda x: x.score, reverse=True)[:top_k]

@log_latency
def run_audit(target_dir: Path) -> dict[str, Any]:
    with workspace_session(target_dir) as root:
        recs = [inspect_file(p, root) for p in sorted(root.rglob("*")) if p.is_file() and not any(x.startswith(".") for x in p.parts)]
    return {"total": len(recs), "ready": sum(r.status == "READY" for r in recs), "flagged": [asdict(r) for r in recs if r.status != "READY"]}

@log_latency
def run_query(target_dir: Path, text: str, *, top_k: int = 3) -> list[dict[str, Any]]:
    with workspace_session(target_dir) as root:
        retriever: RetrieverProtocol = KeywordRetriever(list(stream_text_chunks(root)))
    return [{"chunk_id": m.chunk.chunk_id, "score": m.score, "preview": m.chunk.content[:180]} for m in retriever.retrieve(text, top_k=top_k)]

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="RAG Pre-Audit & Keyword Query CLI")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit"); a.add_argument("directory", type=Path)
    q = sub.add_parser("query"); q.add_argument("directory", type=Path); q.add_argument("text"); q.add_argument("--top-k", type=int, default=3)
    args = p.parse_args()
    print(json.dumps(run_audit(args.directory) if args.cmd == "audit" else run_query(args.directory, args.text, top_k=args.top_k), indent=2))
