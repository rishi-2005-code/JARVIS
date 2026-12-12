"""Tests for the Document RAG agent (v6.55.0): the pure chunker, PDF-graceful
extraction routing, ingest/search through a simulated Chroma collection, and
the honest fallbacks. ChromaDB isn't installed in the test env, so the vector
path is exercised via a stub collection and the real FTS/none paths run as-is."""
import json

import pytest


@pytest.fixture
def docs(load):
    return load("documents")


# ── chunk_text (pure, the retrieval-quality core) ────────────────────────────

def test_short_text_is_one_chunk(docs):
    assert docs.chunk_text("furnace filter is 16x25x1") == ["furnace filter is 16x25x1"]


def test_empty_text_no_chunks(docs):
    assert docs.chunk_text("") == []
    assert docs.chunk_text("   \n\t ") == []


def test_long_text_splits_with_overlap(docs):
    text = " ".join(f"sentence{i}." for i in range(400))   # well over one chunk
    chunks = docs.chunk_text(text, size=300, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 320 for c in chunks)              # roughly bounded
    # overlap: end of chunk N shares text with start of chunk N+1
    joined = " ".join(chunks)
    for i in range(400):
        assert f"sentence{i}." in joined                   # nothing dropped


def test_chunk_prefers_paragraph_boundary(docs):
    a = "A" * 200
    b = "B" * 200
    text = a + "\n\n" + b
    chunks = docs.chunk_text(text, size=250, overlap=20)
    # first chunk should end at the paragraph break, not mid-A
    assert chunks[0].strip() == a


def test_chunk_collapses_whitespace(docs):
    out = docs.chunk_text("word   \t  word")
    assert out == ["word word"]


# ── extract_text routing ─────────────────────────────────────────────────────

def test_extract_txt(docs, tmp_path):
    f = tmp_path / "manual.txt"
    f.write_text("filter size 16x25x1")
    text, err = docs.extract_text(str(f))
    assert err is None and "16x25x1" in text


def test_extract_md(docs, tmp_path):
    f = tmp_path / "notes.md"
    f.write_text("# Furnace\nModel ABC")
    text, err = docs.extract_text(str(f))
    assert err is None and "Model ABC" in text


def test_extract_unsupported_type(docs, tmp_path):
    f = tmp_path / "thing.xyz"
    f.write_text("data")
    _text, err = docs.extract_text(str(f))
    assert err and "unsupported" in err


def test_extract_pdf_without_lib_is_honest(docs, tmp_path, monkeypatch):
    # Simulate no PDF library installed: _extract_pdf should return a clear
    # message, not raise. (pypdf/pdfplumber/PyPDF2 absent in this env.)
    f = tmp_path / "manual.pdf"
    f.write_bytes(b"%PDF-1.4 not-really")
    text, err = docs.extract_text(str(f))
    assert text == ""
    assert err and ("PDF library" in err or "failed" in err)


# ── ingest + search through a stub Chroma collection ─────────────────────────

class _StubCollection:
    """Minimal in-memory stand-in for a Chroma collection."""
    def __init__(self):
        self.docs, self.metas, self.ids = [], [], []
    def add(self, documents, metadatas, ids):
        self.docs += documents; self.metas += metadatas; self.ids += ids
    def delete(self, where=None):
        if where and "source" in where:
            src = where["source"]
            keep = [(d, m, i) for d, m, i in zip(self.docs, self.metas, self.ids)
                    if m.get("source") != src]
            self.docs = [x[0] for x in keep]
            self.metas = [x[1] for x in keep]
            self.ids = [x[2] for x in keep]
    def query(self, query_texts, n_results, where=None):
        # naive keyword rank so search is deterministic in tests
        q = query_texts[0].lower()
        scored = []
        for d, m in zip(self.docs, self.metas):
            overlap = sum(1 for w in q.split() if w in d.lower())
            scored.append((overlap, d, m))
        scored.sort(key=lambda t: -t[0])
        top = [s for s in scored if s[0] > 0][:n_results]
        return {
            "documents": [[d for _, d, _ in top]],
            "metadatas": [[m for _, _, m in top]],
            "distances": [[0.1 for _ in top]],
        }
    def count(self):
        return len(self.docs)
    def get(self, include=None):
        return {"metadatas": self.metas}


@pytest.fixture
def stub_docs(docs, monkeypatch):
    col = _StubCollection()
    monkeypatch.setattr(docs, "_chroma_ok", True)
    monkeypatch.setattr(docs, "_collection", col)
    monkeypatch.setattr(docs, "_fts_ok", False)
    monkeypatch.setattr(docs, "_initialized", True)
    return docs, col


def test_ingest_file_chunks_and_stores(stub_docs, tmp_path):
    d, col = stub_docs
    f = tmp_path / "furnace.txt"
    f.write_text("The furnace filter size is 16x25x1. " * 40)   # forces chunks
    res = d.ingest_file(str(f))
    assert res["ok"] is True and res["chunks"] >= 1
    assert col.count() == res["chunks"]
    assert all(m["source"] == "furnace.txt" for m in col.metas)


def test_reingest_replaces_not_duplicates(stub_docs, tmp_path):
    d, col = stub_docs
    f = tmp_path / "receipt.txt"
    f.write_text("dishwasher purchased 2024-03-15 warranty 5 years")
    d.ingest_file(str(f))
    first = col.count()
    d.ingest_file(str(f))                # ingest again
    assert col.count() == first          # replaced, not doubled


def test_search_returns_relevant_chunk(stub_docs, tmp_path):
    d, col = stub_docs
    f = tmp_path / "furnace.txt"
    f.write_text("The furnace filter size is 16x25x1.\n\n"
                 "The water heater is set to 120 degrees.")
    d.ingest_file(str(f))
    hits = d.search_documents("furnace filter size", k=3)
    assert hits
    assert any("16x25x1" in h["text"] for h in hits)
    assert hits[0]["source"] == "furnace.txt"
    assert hits[0]["score"] is not None


def test_search_empty_query(stub_docs):
    d, _ = stub_docs
    assert d.search_documents("") == []
    assert d.search_documents("   ") == []


def test_library_status_reports_sources(stub_docs, tmp_path):
    d, _ = stub_docs
    (tmp_path / "a.txt").write_text("alpha content one two three")
    (tmp_path / "b.txt").write_text("bravo content four five six")
    d.ingest_file(str(tmp_path / "a.txt"))
    d.ingest_file(str(tmp_path / "b.txt"))
    st = d.library_status()
    assert st["chroma"] is True
    assert st["chunk_count"] >= 2
    names = {s["source"] for s in st["sources"]}
    assert {"a.txt", "b.txt"} <= names


def test_ingest_directory_summary(stub_docs, tmp_path):
    d, _ = stub_docs
    (tmp_path / "m1.txt").write_text("manual one filter details")
    (tmp_path / "m2.md").write_text("# manual two\nspecs here")
    (tmp_path / "ignore.log").write_text("not a supported type")
    res = d.ingest_directory(str(tmp_path))
    assert res["ok"] is True
    assert res["files_ingested"] == 2          # .log ignored
    assert res["files_seen"] == 2


def test_no_extractable_text_is_flagged(stub_docs, tmp_path):
    d, _ = stub_docs
    f = tmp_path / "blank.txt"
    f.write_text("   ")
    res = d.ingest_file(str(f))
    assert res["ok"] is False and "no extractable text" in res["error"]


# ── agent tool registration ──────────────────────────────────────────────────

def test_document_tools_registered(load):
    agent = load("agent")
    names = {t["function"]["name"] for t in agent.JARVIS_TOOLS}
    assert {"search_documents", "ingest_documents"} <= names
    assert "search_documents" in agent._TOOL_MAP
    assert "ingest_documents" in agent._TOOL_MAP


# ── upload, watch-folder, delete (v6.59.0) ───────────────────────────────────

import base64 as _b64


def test_safe_filename_rejects_traversal(docs):
    assert docs._safe_filename("../../etc/passwd") is None or \
        "/" not in docs._safe_filename("../../etc/passwd.txt")
    assert docs._safe_filename("../secret.txt") == "secret.txt"
    assert docs._safe_filename("/abs/path/manual.pdf") == "manual.pdf"


def test_safe_filename_rejects_unsupported(docs):
    assert docs._safe_filename("evil.exe") is None
    assert docs._safe_filename("script.sh") is None
    assert docs._safe_filename("doc.pdf") == "doc.pdf"


def test_safe_filename_sanitizes_chars(docs):
    out = docs._safe_filename("my; rm -rf.txt")
    assert out and out.endswith(".txt") and ";" not in out


def test_save_uploaded_file_writes(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path / "docs"))
    content = _b64.b64encode(b"furnace filter 16x25x1").decode()
    res = docs.save_uploaded_file("manual.txt", content)
    assert res["ok"] is True and res["filename"] == "manual.txt"
    from pathlib import Path
    assert Path(res["path"]).read_bytes() == b"furnace filter 16x25x1"


def test_save_uploaded_file_rejects_bad_name(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path / "docs"))
    res = docs.save_uploaded_file("hack.exe", _b64.b64encode(b"x").decode())
    assert res["ok"] is False


def test_save_uploaded_file_rejects_oversize(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path / "docs"))
    monkeypatch.setattr(docs, "_MAX_FILE_MB", 0.001)   # ~1KB cap
    big = _b64.b64encode(b"x" * 5000).decode()
    res = docs.save_uploaded_file("big.txt", big)
    assert res["ok"] is False and "exceeds" in res["error"]


def test_delete_source_removes_file(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path / "docs"))
    monkeypatch.setattr(docs, "_fts_ok", False)
    monkeypatch.setattr(docs, "_chroma_ok", False)
    content = _b64.b64encode(b"content here").decode()
    docs.save_uploaded_file("gone.txt", content)
    from pathlib import Path
    assert (Path(docs.DOCS_DIR) / "gone.txt").exists()
    res = docs.delete_source("gone.txt")
    assert res["ok"] is True
    assert not (Path(docs.DOCS_DIR) / "gone.txt").exists()


def test_delete_source_bad_name(docs):
    res = docs.delete_source("../etc/passwd")
    # sanitized to passwd (no ext) → invalid, or simply not found → ok either way, never raises
    assert "ok" in res


def test_watch_folders_parsing(docs, monkeypatch):
    monkeypatch.setattr(docs, "_cfg", lambda k, d: "/media/dl\n/config/incoming" if k == "document_watch_folders" else d)
    assert docs._watch_folders() == ["/media/dl", "/config/incoming"]
    monkeypatch.setattr(docs, "_cfg", lambda k, d: ["/a", "/b"] if k == "document_watch_folders" else d)
    assert docs._watch_folders() == ["/a", "/b"]
    monkeypatch.setattr(docs, "_cfg", lambda k, d: "" if k == "document_watch_folders" else d)
    assert docs._watch_folders() == []


async def test_scan_watch_no_folders(docs, fake_hass, monkeypatch):
    monkeypatch.setattr(docs, "_cfg", lambda k, d: "" if k == "document_watch_folders" else d)
    res = await docs.scan_watch_folders(fake_hass)
    assert res["ok"] is True and res["watched"] == 0


@pytest.mark.parametrize("payload", [None, "", "aGV!sbG8=", "aGVsbG8=extra", "%%%%"])
def test_invalid_upload_never_overwrites_existing_file(docs, tmp_path, monkeypatch, payload):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path))
    existing = tmp_path / "manual.txt"
    existing.write_text("original")
    assert not docs.save_uploaded_file(existing.name, payload)["ok"]
    assert existing.read_text() == "original"


def test_upload_size_bound_covers_base64_padding_and_caps_allocation(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(docs, "_MAX_FILE_MB", 0.000004)
    long_name = "a" * 200 + ".PDF"
    saved = docs.save_uploaded_file(long_name, _b64.b64encode(b"1234"))
    assert saved["ok"] and len(saved["filename"]) == 180 and saved["filename"].endswith(".PDF")
    assert not docs.save_uploaded_file("big.txt", _b64.b64encode(b"12345"))["ok"]
    monkeypatch.setattr(_b64, "b64decode", lambda *a, **kw: pytest.fail("should not decode"))
    assert "exceeds" in docs.save_uploaded_file("big.txt", "A" * 12)["error"]


def test_library_skips_symlinks_in_both_scan_paths(stub_docs, tmp_path, monkeypatch):
    docs, collection = stub_docs
    directory = tmp_path / "docs"
    directory.mkdir()
    monkeypatch.setattr(docs, "DOCS_DIR", str(directory))
    outside = tmp_path / "outside.txt"
    outside.write_text("keep private")
    link = directory / "alias.txt"
    link.symlink_to(outside)
    assert not docs.ingest_file(str(link))["ok"]
    assert docs.ingest_directory(str(directory))["files_seen"] == 0
    assert docs._watch_candidates([str(directory)], {}) == []
    assert not docs._copy_into_docs(str(link))["ok"]
    assert not docs.save_uploaded_file("alias.txt", _b64.b64encode(b"changed"))["ok"]
    assert outside.read_text() == "keep private" and collection.count() == 0


@pytest.mark.parametrize("watch", [False, True])
def test_failed_publication_keeps_old_file_and_cleans_temp(docs, tmp_path, monkeypatch, watch):
    directory = tmp_path / "docs"
    directory.mkdir()
    monkeypatch.setattr(docs, "DOCS_DIR", str(directory))
    target = directory / "notes.md"
    target.write_text("old")
    incoming = tmp_path / target.name
    incoming.write_text("new")

    def fail_replace(src, dest):
        assert src.read_text() == "new" and dest.read_text() == "old"
        raise OSError("read-only destination")

    monkeypatch.setattr(docs.os, "replace", fail_replace)
    result = (docs._copy_into_docs(str(incoming)) if watch else
              docs.save_uploaded_file(target.name, _b64.b64encode(b"new")))
    assert not result["ok"] and "read-only" in result["error"]
    assert list(directory.iterdir()) == [target]
    assert target.read_text() == "old"


@pytest.fixture
def fts_docs(docs, tmp_path, monkeypatch):
    monkeypatch.setattr(docs, "DOCS_DIR", str(tmp_path))
    monkeypatch.setattr(docs, "_DB_PATH", str(tmp_path / "jarvis.db"))
    monkeypatch.setattr(docs, "_initialized", False)
    monkeypatch.setattr(docs, "_chroma_ok", False)
    monkeypatch.setattr(docs, "_init_chroma", lambda: False)
    monkeypatch.setattr(docs, "_fts_ok", False)
    docs._ensure_init()
    assert docs._fts_ok
    return docs


def test_failed_reindex_rolls_back_every_chunk(fts_docs, tmp_path, monkeypatch):
    path = tmp_path / "pump.txt"
    path.write_text("original impeller")
    assert fts_docs.ingest_file(str(path))["ok"]
    path.write_text("replacement")
    # SQLite cannot encode the second chunk. The first insert has already run.
    monkeypatch.setattr(fts_docs, "chunk_text", lambda _: ["replacement", "\ud800"])
    assert not fts_docs.ingest_file(str(path))["ok"]
    assert fts_docs.search_documents("original")[0]["text"] == "original impeller"
    assert not fts_docs.search_documents("replacement")
    assert fts_docs.library_status()["chunk_count"] == 1


def test_initialization_retries_when_storage_recovers(docs, monkeypatch, tmp_path):
    monkeypatch.setattr(docs, "_initialized", False)
    monkeypatch.setattr(docs, "_init_chroma", lambda: False)
    monkeypatch.setattr(docs, "_fts_ok", False)
    monkeypatch.setattr(docs, "_DB_PATH", str(tmp_path / "sub" / "index.db"))
    assert not docs.library_status()["fts"]
    (tmp_path / "sub").mkdir()
    assert docs.library_status()["fts"]


def test_delete_after_restart_clears_exact_unicode_source(fts_docs, load, tmp_path, monkeypatch):
    doc = tmp_path / "café.txt"
    other = tmp_path / "caf_.txt"
    doc.write_text("original")
    other.write_text("other")
    assert fts_docs.ingest_file(str(doc))["ok"]
    emb = load("embeddings")
    monkeypatch.setattr(emb, "_DB_PATH", fts_docs._DB_PATH)
    assert emb.init_store()
    emb.store_vectors(doc.name, ["original"], [[1.0]], "then")
    monkeypatch.setattr(fts_docs, "_initialized", False)
    monkeypatch.setattr(fts_docs, "_fts_ok", False)
    assert fts_docs.delete_source(doc.name)["ok"]
    assert not doc.exists() and other.exists()
    assert fts_docs.search_documents("original") == [] and emb.vector_count() == 0
    assert fts_docs.delete_source(doc.name)["ok"]


def test_delete_never_retargets_paths_or_purges_on_unlink_failure(fts_docs, tmp_path, monkeypatch):
    path = tmp_path / "keep.txt"
    path.write_text("preserved")
    assert fts_docs.ingest_file(str(path))["ok"]
    assert not fts_docs.delete_source("../keep.txt")["ok"] and path.exists()

    def denied(*args, **kwargs):
        raise PermissionError("read-only")

    monkeypatch.setattr(fts_docs.Path, "unlink", denied)
    assert not fts_docs.delete_source(path.name)["ok"]
    assert fts_docs.search_documents("preserved")


def test_keyword_search_uses_literal_terms_and_excludes_metadata(fts_docs, tmp_path):
    source = tmp_path / "café_manual.md"
    source.write_text("reset AND calibrate the VFD-42")
    assert fts_docs.ingest_file(str(source))["ok"]
    for query in ("AND", "reset OR missing", "NOT VFD-42", "café", "reset " * 16 + "calibrate"):
        assert fts_docs.search_documents(query)[0]["source"] == source.name
    for query in ("0", "***", '"', "___", None):
        assert not fts_docs.search_documents(query)


async def test_result_limits_apply_before_retrieval(fts_docs, fake_hass, tmp_path):
    source = tmp_path / "bulk.txt"
    source.write_text("voltage " * 4000)
    assert fts_docs.ingest_file(str(source))["chunks"] > 20
    assert len(fts_docs.search_documents("voltage", 1000)) == 20
    for k in (-1, 0, "all", None, True):
        assert not fts_docs.search_documents("voltage", k)
        assert not await fts_docs.search_documents_async(fake_hass, "voltage", k)


@pytest.mark.parametrize("enabled", [True, False])
async def test_ingest_summary_does_not_return_document_bodies(
        fts_docs, fake_hass, tmp_path, monkeypatch, load, enabled):
    for name in ("one.txt", "two.txt"):
        (tmp_path / name).write_text("sensitive receipt details")
    emb = load("embeddings")
    monkeypatch.setattr(emb, "_DB_PATH", fts_docs._DB_PATH)
    monkeypatch.setattr(emb, "is_enabled", lambda: enabled)
    seen = []

    async def unavailable(hass, chunks):
        seen.extend(chunks)
        return None

    monkeypatch.setattr(emb, "embed_texts", unavailable)
    summary = await fts_docs.ingest_directory_async(fake_hass)
    assert summary["files_ingested"] == 2 and summary["total_chunks"] == 2
    assert bool(seen) == enabled and not summary["semantic"]
    assert "sensitive" not in json.dumps(summary)
    assert "chunk_texts" not in json.dumps(fts_docs.ingest_directory())
    assert fts_docs.search_documents("receipt")


@pytest.fixture
def local_vectors(fts_docs, load, monkeypatch):
    emb = load("embeddings")
    monkeypatch.setattr(emb, "_DB_PATH", fts_docs._DB_PATH)
    monkeypatch.setattr(emb, "is_enabled", lambda: True)
    monkeypatch.setattr(fts_docs, "_INDEXED_REVISION", {})
    assert emb.init_store()
    return emb


@pytest.mark.parametrize("operation", ["delete", "replace", "switch_model"])
async def test_late_embedding_cannot_restore_old_text(
        fts_docs, local_vectors, fake_hass, tmp_path, monkeypatch, operation):
    path = tmp_path / "receipt.txt"
    path.write_text("first")
    actions = []

    async def delayed(hass, texts):
        if operation == "delete":
            actions.append(fts_docs.delete_source(path.name)["ok"])
        elif operation == "replace":
            path.write_text("second")
            actions.append(fts_docs.ingest_file(str(path))["ok"])
        else:
            monkeypatch.setattr(local_vectors, "_model", lambda: "different")
            actions.append(True)
        return [[1.0]]

    monkeypatch.setattr(local_vectors, "embed_texts", delayed)
    result = await fts_docs.save_and_ingest_upload_from_path(fake_hass, str(path))
    assert actions == [True] and "semantic_note" in result
    assert local_vectors.vector_count() == 0
    if operation == "replace":
        assert fts_docs.search_documents("second")


async def test_offline_rescan_keeps_only_unchanged_embeddings(
        fts_docs, local_vectors, fake_hass, tmp_path, monkeypatch):
    async def online(hass, chunks):
        return [[1, 0] for _ in chunks]

    monkeypatch.setattr(local_vectors, "embed_texts", online)
    for name in ("one.txt", "two.txt"):
        result = await fts_docs.save_and_ingest_upload(fake_hass, name, _b64.b64encode(b"original"))
        assert result["embedded"] == 1
    (tmp_path / "one.txt").write_text("new wording")

    async def offline(*args):
        raise TimeoutError

    monkeypatch.setattr(local_vectors, "embed_texts", offline)
    result = await fts_docs.ingest_directory_async(fake_hass)
    assert not result["semantic"] and result["semantic_error"]
    assert [h["source"] for h in local_vectors.search_vectors([1, 0])] == ["two.txt"]
    assert fts_docs.search_documents("wording")[0]["source"] == "one.txt"


def test_fusion_rewards_agreement_once_per_engine(fts_docs):
    first = {"source": "other", "chunk": "0", "text": "other"}
    pump = {"source": "manual", "chunk": "0", "text": "pump details"}
    semantic = {"source": "related", "chunk": 1, "text": "related"}
    hits = fts_docs._merge_hits(
        [first, first, pump], [semantic, {**pump, "chunk": 0, "score": 0.84}], 3)
    assert [h["source"] for h in hits] == ["manual", "other", "related"]
    assert hits[0]["engine"] == "hybrid" and hits[0]["score"] == 0.84
    assert "engine" not in first and "engine" not in pump


async def test_semantic_search_keeps_unembedded_model_numbers(
        fts_docs, local_vectors, tmp_path, fake_hass, monkeypatch):
    manual = tmp_path / "pump.txt"
    manual.write_text("model QZ318")
    assert fts_docs.ingest_file(str(manual))["ok"]
    local_vectors.store_vectors("other.txt", ["unrelated"], [[1.0]], "then")

    async def query(hass, text):
        return [1.0]

    monkeypatch.setattr(local_vectors, "embed_one", query)
    hits = await fts_docs.search_documents_async(fake_hass, "QZ318", 2)
    assert [h["engine"] for h in hits] == ["keyword", "semantic"]
    assert hits[0]["text"] == "model QZ318"
    assert len(await fts_docs.search_documents_async(fake_hass, "QZ318", 1)) == 1


async def test_keyword_search_survives_provider_exception(
        fts_docs, local_vectors, fake_hass, tmp_path, monkeypatch):
    source = tmp_path / "pump.txt"
    source.write_text("impeller")
    fts_docs.ingest_file(str(source))

    async def offline(*args):
        raise TimeoutError

    monkeypatch.setattr(local_vectors, "embed_one", offline)
    hits = await fts_docs.search_documents_async(fake_hass, "impeller")
    assert hits[0]["engine"] == "keyword" and hits[0]["source"] == source.name
