"""
JARVIS Document RAG agent (v6.55.0).

The blueprint's "Document Analytics Agent": semantic retrieval over the
household's manuals and receipts, so JARVIS can answer "what's the filter size
for the furnace?" or "when did we buy the dishwasher?" from your own paperwork
instead of guessing.

Design, mirroring memory.py's proven ChromaDB approach exactly:
  - A SEPARATE Chroma collection ('jarvis_documents') in the same persistent
    client. Documents are a different corpus from conversation turns — a manual
    is not a chat message, and a furnace-spec query should not surface old
    conversations, nor should "what did I say yesterday" surface the manual.
  - Same default embedding function Chroma uses for memory (documents are
    embedded internally on add/query — no extra model dependency), cosine space.
  - FTS5 fallback in the existing jarvis.db when ChromaDB isn't installed, so
    keyword retrieval still works on a minimal install.

Ingestion source: /config/jarvis/documents/ — drop PDFs or .txt files there
(via the HA File editor, Samba, etc.) and JARVIS ingests them. No upload UI
needed; it uses infrastructure the user already has, exactly like config.json.

PDF text extraction degrades honestly: it tries pypdf, then pdfplumber, then
PyPDF2; if none is installed it says so and skips that file rather than
crashing — plain-text files always work regardless. Nothing here ever raises
to the caller.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import logging
import os
import re
import sqlite3
import stat
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .paths import config_path_str
from .sqlite_utils import ClosingConnection

_LOGGER = logging.getLogger(__name__)

DOCS_DIR = config_path_str("jarvis", "documents")
MEMORY_DIR = config_path_str("jarvis_memory")          # same Chroma client as memory.py
_COLLECTION_NAME = "jarvis_documents"
_DB_PATH = config_path_str("jarvis.db")

_CHUNK_CHARS = 900            # ~1 chunk ≈ a paragraph or two — good recall granularity
_CHUNK_OVERLAP = 150         # carry context across chunk boundaries
_MAX_FILE_MB = 25            # skip absurdly large files
_SUPPORTED = (".pdf", ".txt", ".md")

_chroma_ok = False
_collection = None
_fts_ok = False
_initialized = False
_INGEST_LOCK = threading.RLock()
# In-flight Ollama requests live only in this process. Keep the last successful
# revision under the same lock as ingest/delete, never across a network await.
_INDEXED_REVISION: dict[str, str] = {}


# ── init (mirrors memory.py) ─────────────────────────────────────────────────

def _init_chroma() -> bool:
    global _chroma_ok, _collection
    try:
        import chromadb
        client = chromadb.PersistentClient(path=MEMORY_DIR)
        _collection = client.get_or_create_collection(
            name=_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        _chroma_ok = True
        _LOGGER.info("JARVIS documents: ChromaDB collection ready at %s", MEMORY_DIR)
        return True
    except ImportError:
        _LOGGER.debug("JARVIS documents: ChromaDB not available, FTS5 fallback")
        return False
    except Exception as exc:
        _LOGGER.warning("JARVIS documents: ChromaDB init failed: %s", exc)
        return False


def _init_fts() -> bool:
    global _fts_ok
    try:
        with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS document_fts "
                "USING fts5(content, source, chunk_id, ingested)"
            )
        _fts_ok = True
        _LOGGER.info("JARVIS documents: FTS5 fallback ready")
        return True
    except Exception as exc:
        _LOGGER.warning("JARVIS documents: FTS5 init failed: %s", exc)
        return False


def _ensure_init() -> None:
    global _initialized
    if _initialized:
        return
    with _INGEST_LOCK:
        if not _initialized:
            # A transient failure (e.g. busy database at startup) can be retried.
            _initialized = _init_chroma() or _init_fts()


# ── PDF text extraction (graceful across libs / none) ────────────────────────

def extract_text(path: str) -> tuple[str, Optional[str]]:
    """
    (text, error). Plain text/markdown read directly; PDFs via whichever of
    pypdf / pdfplumber / PyPDF2 is installed. error is a human string when we
    couldn't read it (missing lib, unreadable) — text is "" in that case.
    """
    p = Path(path)
    ext = p.suffix.lower()
    try:
        if ext in (".txt", ".md"):
            return p.read_text(encoding="utf-8", errors="ignore"), None
        if ext == ".pdf":
            return _extract_pdf(path)
        return "", f"unsupported type {ext}"
    except Exception as exc:
        return "", f"read error: {exc}"


def _extract_pdf(path: str) -> tuple[str, Optional[str]]:
    # pypdf (current), then pdfplumber (better layout), then PyPDF2 (legacy).
    try:
        import pypdf
        reader = pypdf.PdfReader(path)
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        return text, None
    except ImportError:
        pass
    except Exception as exc:
        return "", f"pypdf failed: {exc}"
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            text = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        return text, None
    except ImportError:
        pass
    except Exception as exc:
        return "", f"pdfplumber failed: {exc}"
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(path)
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        return text, None
    except ImportError:
        pass
    except Exception as exc:
        return "", f"PyPDF2 failed: {exc}"
    return "", ("no PDF library installed — add 'pypdf' to read PDFs "
                "(plain .txt/.md files work without it)")


# ── chunking (pure) ──────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = _CHUNK_CHARS,
               overlap: int = _CHUNK_OVERLAP) -> list[str]:
    """Split into overlapping chunks on paragraph/sentence-ish boundaries.
    Pure and deterministic — the retrieval-quality core, fully testable."""
    text = re.sub(r"[ \t]+", " ", (text or "")).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # prefer to break at a paragraph, then sentence, then space
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                idx = window.rfind(sep)
                if idx > size * 0.5:          # don't make a tiny chunk
                    end = start + idx + len(sep)
                    break
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _doc_id(source: str, idx: int, chunk: str) -> str:
    h = hashlib.sha1(f"{source}:{idx}:{chunk[:60]}".encode()).hexdigest()[:12]
    return f"{source}__{idx}__{h}"


# ── ingest ───────────────────────────────────────────────────────────────────

def _purge_index(source: str, path: Path) -> None:
    """Clean up optional indexes, including ones created by earlier settings."""
    with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "document_fts" in tables:
            conn.execute("DELETE FROM document_fts WHERE source = ?", (source,))
        if "doc_vectors" in tables:
            conn.execute("DELETE FROM doc_vectors WHERE source = ?", (source,))
        if "document_watch_seen" in tables:
            conn.execute("DELETE FROM document_watch_seen WHERE path = ?", (str(path),))
    if _chroma_ok and _collection is not None:
        _collection.delete(where={"source": source})


def delete_source(filename: str) -> dict:
    """Delete exactly the listed source. A missing file still needs index cleanup."""
    # Unlike an upload, a delete must never transform a name into another file.
    if (not isinstance(filename, str) or any(c in filename for c in "/\\\0")
            or Path(filename).suffix.lower() not in _SUPPORTED):
        return {"ok": False, "error": "invalid filename"}
    with _INGEST_LOCK:
        _ensure_init()
        if not _initialized:
            return {"ok": False, "filename": filename, "error": "index unavailable"}
        path = Path(DOCS_DIR) / filename
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            return {"ok": False, "filename": filename, "error": f"file remove failed: {exc}"}
        try:
            _INDEXED_REVISION.pop(filename, None)
            _purge_index(filename, path)
        except Exception as exc:
            _LOGGER.warning("doc index cleanup failed: %s", exc)
            return {"ok": False, "filename": filename,
                    "error": "File removed. Retry deletion to finish index cleanup."}
    return {"ok": True, "filename": filename}


def _discard_changed_vectors(conn, source: str, chunks: list[str]) -> None:
    """Keep unchanged vectors during outages, never return superseded text."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='doc_vectors'").fetchone():
        return
    rows = conn.execute("SELECT chunk, content FROM doc_vectors WHERE source = ?", (source,))
    if any(not isinstance(i, int) or not 0 <= i < len(chunks) or chunks[i] != content
           for i, content in rows):
        conn.execute("DELETE FROM doc_vectors WHERE source = ?", (source,))


def ingest_file(path: str) -> dict:
    """Ingest one document file into keyword (FTS) search. Returns
    {"source", "chunks", "ok", "chunk_texts"?, "error"?}. Never raises.
    chunk_texts is included on success so an async caller can also embed them
    for semantic search (v6.57.0)."""
    with _INGEST_LOCK:
        _ensure_init()
        source = os.path.basename(path)
        try:
            info = Path(path).stat(follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_FILE_MB * 1_000_000:
                return {"source": source, "chunks": 0, "ok": False,
                        "error": "expected a regular file within the size limit"}
        except OSError as exc:
            return {"source": source, "chunks": 0, "ok": False, "error": str(exc)}
        text, err = extract_text(path)
        if err:
            return {"source": source, "chunks": 0, "ok": False, "error": err}
        chunks = chunk_text(text)
        if not chunks:
            return {"source": source, "chunks": 0, "ok": False,
                    "error": "no extractable text (scanned image PDF?)"}

        ingested = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()

        if _chroma_ok and _collection is not None:
            try:
                _collection.delete(where={"source": source})
                _collection.add(
                    documents=chunks,
                    metadatas=[{"source": source, "chunk": i, "ingested": ingested}
                               for i in range(len(chunks))],
                    ids=[_doc_id(source, i, c) for i, c in enumerate(chunks)],
                )
                if Path(_DB_PATH).is_file():
                    with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
                        _discard_changed_vectors(conn, source, chunks)
                _INDEXED_REVISION[source] = ingested
                return {"source": source, "chunks": len(chunks), "ok": True,
                        "chunk_texts": chunks, "ingested": ingested}
            except Exception as exc:
                _LOGGER.debug("doc chroma add failed: %s", exc)

        if _fts_ok:
            try:
                with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
                    # Readers see the previous revision until the whole replacement
                    # commits. A failed insert also rolls back the preceding delete.
                    conn.execute("DELETE FROM document_fts WHERE source = ?", (source,))
                    conn.executemany(
                        "INSERT INTO document_fts (content, source, chunk_id, ingested) "
                        "VALUES (?, ?, ?, ?)",
                        ((c, source, str(i), ingested) for i, c in enumerate(chunks)),
                    )
                    _discard_changed_vectors(conn, source, chunks)
                _INDEXED_REVISION[source] = ingested
                return {"source": source, "chunks": len(chunks), "ok": True,
                        "chunk_texts": chunks, "ingested": ingested}
            except Exception as exc:
                return {"source": source, "chunks": 0, "ok": False,
                        "error": f"fts store failed: {exc}"}

        return {"source": source, "chunks": 0, "ok": False,
                "error": "no vector or FTS store available"}


def _store_current_vectors(source, ingested, model, chunks, vectors) -> int:
    from . import embeddings
    with _INGEST_LOCK:
        if (_INDEXED_REVISION.get(source) != ingested or not embeddings.is_enabled()
                or embeddings._model() != model):
            return 0
        return embeddings.store_vectors(source, chunks, vectors, ingested, model=model)


async def _embed_revision(hass, res, chunks) -> int | None:
    """Return a count, zero for a superseded/failed write, or None when offline."""
    from . import embeddings
    model = embeddings._model()
    try:
        vectors = await embeddings.embed_texts(hass, chunks)
        if vectors is None:
            return None
        return await _run_blocking(hass, _store_current_vectors, res["source"],
                                   res["ingested"], model, chunks, vectors)
    except Exception as exc:
        _LOGGER.debug("document embedding unavailable: %s", type(exc).__name__)
        return None


async def ingest_directory_async(hass, directory: str | None = None) -> dict:
    """Ingest the documents folder, adding Ollama-embedded vectors when semantic
    search is enabled (v6.57.0). Always does keyword (FTS) ingest; layers vector
    embeddings on top when available. Falls back silently to keyword-only if
    Ollama is unreachable."""
    from . import embeddings
    semantic = embeddings.is_enabled()
    base = await _run_blocking(hass, ingest_directory, directory, semantic)
    # The result goes to both the panel and the conversation tool. Keep raw
    # document text private to the indexing job, even on an early return.
    pending = [(res, res.pop("chunk_texts")) for res in base.get("files", [])
               if "chunk_texts" in res]
    if not base.get("ok") or not semantic:
        base["semantic"] = False
        return base

    if not await _run_blocking(hass, embeddings.init_store):
        base.update(semantic=False, semantic_error="Vector store unavailable. Keyword index retained.")
        return base
    embedded_files = 0
    embedded_chunks = 0
    semantic_error = None
    for res, chunks in pending:
        stored = await _embed_revision(hass, res, chunks)
        if stored is None:
            semantic_error = ("Ollama embeddings unavailable — pull the embed "
                              "model and check the host; keyword search is active")
            break
        if not stored:
            semantic_error = "Some vector updates failed or were superseded."
        else:
            embedded_files += 1
            embedded_chunks += stored

    base["semantic"] = embedded_files > 0
    base["embedded_files"] = embedded_files
    base["embedded_chunks"] = embedded_chunks
    if semantic_error:
        base["semantic_error"] = semantic_error
    return base


def _safe_filename(name: str) -> Optional[str]:
    """Sanitize a user-supplied filename to a bare, safe basename. Returns None
    if it can't be made safe or isn't a supported type. Prevents path traversal
    (../, absolute paths, separators) since this name is written to disk."""
    import os as _os
    import re as _re
    if not name:
        return None
    # strip any directory components — keep only the final name
    base = _os.path.basename(str(name).replace("\\", "/").strip())
    # drop anything that isn't a sane filename char
    base = _re.sub(r"[^A-Za-z0-9._ \-()]", "_", base).strip(". ")
    if not base or base in (".", ".."):
        return None
    stem, suffix = _os.path.splitext(base)
    if suffix.lower() not in _SUPPORTED:
        return None
    return stem[:180 - len(suffix)] + suffix


def save_uploaded_file(filename: str, b64_content: str) -> dict:
    """Write an uploaded document (base64) into DOCS_DIR, safely. Returns
    {"ok", "filename"?, "path"?, "error"?}. Does NOT ingest — caller ingests
    after. Never raises."""
    import base64 as _b64
    safe = _safe_filename(filename)
    if not safe:
        return {"ok": False, "error": "unsupported or unsafe filename "
                                      "(allowed: .pdf, .txt, .md)"}
    limit = int(_MAX_FILE_MB * 1_000_000)
    too_large = {"ok": False, "error": f"file exceeds {_MAX_FILE_MB}MB"}
    if not isinstance(b64_content, (str, bytes)) or not b64_content:
        return {"ok": False, "error": "missing file content"}
    # Reject oversized requests before allocating a second copy for decoding.
    # Padding makes the last four characters ambiguous, so check both lengths.
    if len(b64_content) > 4 * ((limit + 2) // 3):
        return too_large
    try:
        raw = _b64.b64decode(b64_content, validate=True)
    except ValueError:
        return {"ok": False, "error": "could not decode file content"}
    if len(raw) > limit:
        return too_large
    return _publish_document(safe, io.BytesIO(raw))


def _publish_document(name: str, stream) -> dict:
    """Publish a complete file in one rename, leaving existing data on failure."""
    directory = Path(DOCS_DIR)
    dest = directory / name
    temp = None
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink():
            return {"ok": False, "error": "document destination is a symbolic link"}
        size = 0
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as staging:
            temp = Path(staging.name)
            while block := stream.read(64 * 1024):
                size += len(block)
                if size > _MAX_FILE_MB * 1_000_000:
                    return {"ok": False, "error": f"file exceeds {_MAX_FILE_MB}MB"}
                staging.write(block)
        if not size:
            return {"ok": False, "error": "empty document"}
        with _INGEST_LOCK:
            os.replace(temp, dest)
        temp = None
        return {"ok": True, "filename": name, "path": str(dest), "bytes": size}
    except OSError as exc:
        return {"ok": False, "error": f"write failed: {exc}"}
    finally:
        if temp is not None:
            try:
                temp.unlink(missing_ok=True)
            except OSError as exc:
                _LOGGER.debug("document staging cleanup failed: %s", exc)


async def save_and_ingest_upload(hass, filename: str, b64_content: str) -> dict:
    """Save an uploaded file then ingest it (semantic-aware). Returns the save
    result merged with per-file ingest outcome. Never raises."""
    saved = await _run_blocking(hass, save_uploaded_file, filename, b64_content)
    if not saved.get("ok"):
        return saved
    return await save_and_ingest_upload_from_path(hass, saved["path"])


def _watch_folders() -> list[str]:
    """Configured extra folders to scan for documents (besides DOCS_DIR)."""
    raw = _cfg("document_watch_folders", "")
    if not raw:
        return []
    if isinstance(raw, list):
        items = raw
    else:
        items = [p.strip() for p in str(raw).replace(",", "\n").splitlines()]
    return [p for p in items if p]


def _cfg(key: str, default):
    try:
        from . import jarvis_config
        val = jarvis_config.get(key, default)
        return val if val is not None else default
    except Exception:
        return default


def _watch_seen() -> dict[str, tuple[float, int | None]]:
    """Retain pre-upgrade mtime entries, recording byte lengths from now on."""
    try:
        with _INGEST_LOCK, sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS document_watch_seen ("
                         "path TEXT PRIMARY KEY, mtime REAL, ingested TEXT, size INTEGER)")
            columns = {r[1] for r in conn.execute("PRAGMA table_info(document_watch_seen)")}
            if "size" not in columns:
                conn.execute("ALTER TABLE document_watch_seen ADD COLUMN size INTEGER")
            return {path: (mtime, size) for path, mtime, size in
                    conn.execute("SELECT path, mtime, size FROM document_watch_seen")}
    except sqlite3.Error as exc:
        _LOGGER.debug("watch history unavailable: %s", exc)
        return {}


def _watch_candidates(folders: list[str], seen: dict) -> list[tuple[str, tuple[float, int]]]:
    candidates = []
    for directory in dict.fromkeys(Path(folder) for folder in folders):
        try:
            if not directory.is_dir():
                continue
            for path in sorted(directory.iterdir()):
                try:
                    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in _SUPPORTED:
                        continue
                    info = path.stat()
                except OSError:
                    continue
                if info.st_size > _MAX_FILE_MB * 1_000_000:
                    continue
                key = str(path)
                revision = (info.st_mtime, info.st_size)
                if seen.get(key) in (revision, (info.st_mtime, None)):
                    continue
                candidates.append((key, revision))
        except Exception as exc:
            _LOGGER.debug("watch scan of %s failed: %s", directory, exc)
    return candidates


def _mark_watch_seen(path: str, revision: tuple[float, int]) -> None:
    mtime, size = revision
    try:
        with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
            conn.execute("INSERT OR REPLACE INTO document_watch_seen "
                         "(path, mtime, size, ingested) VALUES (?, ?, ?, ?)",
                         (path, mtime, size, datetime.now(timezone.utc).isoformat()))
    except sqlite3.Error as exc:
        _LOGGER.debug("watch history update failed: %s", exc)


async def _run_blocking(hass, func, *args):
    if hass is not None:
        return await hass.async_add_executor_job(func, *args)
    return await asyncio.to_thread(func, *args)


async def auto_ingest_new(hass) -> dict:
    """Ingest only NEW or CHANGED files in DOCS_DIR (v6.79.0).

    ingest_directory_async re-embeds the whole folder every call, which is fine
    for a manual rescan but would hammer Ollama if run on a timer. This variant
    tracks each file's mtime in document_watch_seen (the same table the watch
    folders use) and ingests a file only when it's new or its mtime changed —
    so dropping a manual into /config/jarvis/documents gets picked up
    automatically on the next scheduled scan, without re-embedding everything.
    Never raises."""
    docs_exists = await _run_blocking(hass, Path(DOCS_DIR).is_dir)
    seen = await _run_blocking(hass, _watch_seen)
    candidates = await _run_blocking(hass, _watch_candidates, [DOCS_DIR], seen)
    if not docs_exists and not candidates:
        return {"ok": True, "new_files": 0, "note": "docs dir absent"}

    results = []
    for key, revision in candidates:
        try:
            res = await save_and_ingest_upload_from_path(hass, key)
            results.append({"source": os.path.basename(key), **res})
            if res.get("ok"):
                await _run_blocking(hass, _mark_watch_seen, key, revision)
        except Exception as exc:
            _LOGGER.debug("auto-ingest of %s failed: %s", key, exc)

    ingested = sum(1 for r in results if r.get("ok"))
    return {"ok": True, "new_files": ingested, "files": results}


async def scan_watch_folders(hass) -> dict:
    """Ingest any NEW supported files found in configured watch folders (e.g. a
    Downloads or Drive-sync folder). Tracks what's been seen so re-scans only
    pick up new files. Never raises."""
    folders = _watch_folders()
    if not folders:
        return {"ok": True, "watched": 0, "new_files": 0,
                "note": "no watch folders configured"}

    seen = await _run_blocking(hass, _watch_seen)
    candidates = await _run_blocking(hass, _watch_candidates, folders, seen)

    new_results = []
    for key, revision in candidates:
        try:
            copied = await _run_blocking(hass, _copy_into_docs, key)
            if not copied.get("ok"):
                continue
            info = await _run_blocking(hass, Path(copied["path"]).stat)
            res = await save_and_ingest_upload_from_path(hass, copied["path"])
            new_results.append({"source": os.path.basename(key), **res})
            if res.get("ok"):
                await _run_blocking(hass, _mark_watch_seen, key, revision)
                await _run_blocking(hass, _mark_watch_seen, copied["path"],
                                    (info.st_mtime, info.st_size))
        except Exception as exc:
            _LOGGER.debug("watch scan of %s failed: %s", key, exc)

    ingested = sum(1 for r in new_results if r.get("ok"))
    return {"ok": True, "watched": len(folders), "new_files": ingested,
            "files": new_results}


def _copy_into_docs(src_path: str) -> dict:
    """Copy a watched file into DOCS_DIR (sanitized name). Never raises."""
    src = Path(src_path)
    safe = _safe_filename(src.name)
    if not safe:
        return {"ok": False, "error": "unsupported document type"}
    try:
        if src.is_symlink() or not src.is_file():
            return {"ok": False, "error": "expected a regular document file"}
        if src.resolve() == (Path(DOCS_DIR) / safe).resolve():
            return {"ok": False, "error": "document already in library"}
        with src.open("rb") as stream:
            return _publish_document(safe, stream)
    except OSError as exc:
        return {"ok": False, "error": f"copy failed: {exc}"}


async def save_and_ingest_upload_from_path(hass, path: str) -> dict:
    """Ingest an already-placed file (used by watch-folder copy). Semantic-aware."""
    res = await _run_blocking(hass, ingest_file, path)
    out = {"ok": bool(res.get("ok")), "filename": os.path.basename(path),
           "chunks": res.get("chunks", 0)}
    if not res.get("ok"):
        out["error"] = res.get("error")
        return out
    from . import embeddings
    if embeddings.is_enabled() and res.get("chunk_texts"):
        ready = await _run_blocking(hass, embeddings.init_store)
        count = await _embed_revision(hass, res, res["chunk_texts"]) if ready else None
        if count:
            out["embedded"] = count
        else:
            out["semantic_note"] = "Vector update unavailable or superseded."
    return out


def _merge_hits(local: list[dict], semantic: list[dict], k: int) -> list[dict]:
    """Reciprocal rank fusion across incomparable keyword and cosine scores.

    Break exact ties in favor of local matches (e.g. model numbers). Never
    present a rank-fusion weight as a percentage in the panel.
    """
    hits = {}
    weights = {}
    local_engine = "chroma" if _chroma_ok else "keyword"
    for engine, results in ((local_engine, local), ("semantic", semantic)):
        seen = set()
        for rank, hit in enumerate(results, start=1):
            # FTS returns chunk IDs as strings, vectors use integers.
            key = (hit["source"], str(hit["chunk"]))
            if key in seen:
                continue
            seen.add(key)
            if key in hits:
                if hit["text"] != hits[key]["text"]:
                    continue  # a concurrent replacement cannot corroborate old text
                hits[key]["engine"] = "hybrid"
                hits[key]["score"] = hit.get("score")
            else:
                hits[key] = {**hit, "engine": engine}
            weights[key] = weights.get(key, 0.0) + 1.0 / (60 + rank)
    order = sorted(hits, key=weights.get, reverse=True)
    return [hits[key] for key in order[:k]]


async def search_documents_async(hass, query: str, k: int = 4) -> list[dict]:
    """Combine local and optional Ollama results, retaining local-only matches."""
    k = _search_limit(k)
    if not isinstance(query, str) or not query.strip() or not k:
        return []
    from . import embeddings
    enabled = embeddings.is_enabled()
    depth = min(k * 2, 20) if enabled else k
    semantic = []
    if enabled:
        try:
            model = embeddings._model()
            qvec = await embeddings.embed_one(hass, query)
            if qvec and model == embeddings._model():
                semantic = await _run_blocking(hass, embeddings.search_vectors, qvec, depth)
        except Exception as exc:
            _LOGGER.debug("semantic query unavailable: %s", type(exc).__name__)
    local = await _run_blocking(hass, search_documents, query, depth)
    return _merge_hits(local, semantic, k)


def ingest_directory(directory: str | None = None, include_chunks: bool = False) -> dict:
    """Ingest every supported file in the documents directory. Returns a
    summary with per-file results. Creates the directory if missing."""
    with _INGEST_LOCK:
        _ensure_init()
        directory = directory or DOCS_DIR
        d = Path(directory)
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            return {"ok": False, "error": f"cannot access {directory}: {exc}",
                    "files": [], "total_chunks": 0}

        results = []
        total_chunks = 0
        for f in sorted(d.iterdir()):
            if f.is_symlink() or not f.is_file() or f.suffix.lower() not in _SUPPORTED:
                continue
            try:
                if f.stat().st_size > _MAX_FILE_MB * 1_000_000:
                    results.append({"source": f.name, "chunks": 0, "ok": False,
                                    "error": f"larger than {_MAX_FILE_MB}MB — skipped"})
                    continue
            except Exception:
                pass
            res = ingest_file(str(f))
            if not include_chunks:
                res.pop("chunk_texts", None)
            results.append(res)
            total_chunks += res.get("chunks", 0)

        ok_files = sum(1 for r in results if r.get("ok"))
        return {"ok": True, "files": results, "files_ingested": ok_files,
                "files_seen": len(results), "total_chunks": total_chunks,
                "directory": directory}


# ── retrieval ────────────────────────────────────────────────────────────────

def _search_limit(k: int) -> int:
    # In SQLite a negative LIMIT means unlimited.
    return min(20, max(0, k)) if type(k) is int else 0


def _keyword_query(query: str) -> str:
    """Treat user words as data, including FTS operators such as OR and NOT."""
    words = {}
    for match in re.finditer(r"[^\W_]+", query):
        word = match.group()
        words.setdefault(word.casefold(), word)
        if len(words) == 16:
            break
    if not words:
        return ""
    terms = " OR ".join(f'"{word}"' for word in words.values())
    # Chunk IDs and timestamps are metadata, never evidence for an answer.
    return "{content source} : (" + terms + ")"


def search_documents(query: str, k: int = 4) -> list[dict]:
    """Top-k document chunks for a query.
    Returns [{"text", "source", "chunk", "score"}]. Never raises."""
    k = _search_limit(k)
    if not isinstance(query, str) or not query.strip() or not k:
        return []
    _ensure_init()

    if _chroma_ok and _collection is not None:
        try:
            res = _collection.query(query_texts=[query], n_results=k)
            out = []
            if res and res.get("documents"):
                docs = res["documents"][0]
                metas = res["metadatas"][0] if res.get("metadatas") else [{}] * len(docs)
                dists = res["distances"][0] if res.get("distances") else [0] * len(docs)
                for doc, meta, dist in zip(docs, metas, dists):
                    out.append({
                        "text": doc,
                        "source": meta.get("source", ""),
                        "chunk": meta.get("chunk", 0),
                        "score": round(1.0 - dist, 3),
                    })
            return out
        except Exception as exc:
            _LOGGER.debug("doc chroma search failed: %s", exc)

    if _fts_ok:
        try:
            terms = _keyword_query(query)
            if not terms:
                return []
            with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT content, source, chunk_id FROM document_fts "
                    "WHERE document_fts MATCH ? ORDER BY rank, rowid LIMIT ?",
                    (terms, k),
                ).fetchall()
            return [{"text": r["content"], "source": r["source"],
                     "chunk": r["chunk_id"], "score": None} for r in rows]
        except Exception as exc:
            _LOGGER.debug("doc fts search failed: %s", exc)

    return []


def library_status() -> dict:
    """What's in the library — backends and counts, for status/UI. Never raises."""
    _ensure_init()
    info = {"chroma": _chroma_ok, "fts": _fts_ok, "directory": DOCS_DIR,
            "chunk_count": 0, "sources": []}
    if _chroma_ok and _collection is not None:
        try:
            info["chunk_count"] = _collection.count()
            got = _collection.get(include=["metadatas"])
            srcs = {}
            for m in (got.get("metadatas") or []):
                s = m.get("source", "?")
                srcs[s] = srcs.get(s, 0) + 1
            info["sources"] = [{"source": s, "chunks": n}
                               for s, n in sorted(srcs.items())]
        except Exception as exc:
            _LOGGER.debug("doc status (chroma) failed: %s", exc)
    elif _fts_ok:
        try:
            with sqlite3.connect(_DB_PATH, factory=ClosingConnection) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT source, COUNT(*) n FROM document_fts GROUP BY source ORDER BY source"
                ).fetchall()
            info["chunk_count"] = sum(r["n"] for r in rows)
            info["sources"] = [{"source": r["source"], "chunks": r["n"]} for r in rows]
        except Exception as exc:
            _LOGGER.debug("doc status (fts) failed: %s", exc)
    return info
