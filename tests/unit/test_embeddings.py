"""Tests for local semantic search via Ollama embeddings (v6.57.0): the pure
vector math (pack/unpack/cosine), the SQLite vector store, and the async embed
path with a mocked Ollama HTTP session. No network and no chromadb needed."""
import math
import sys
import types

import pytest


@pytest.fixture
def emb(load, tmp_path, monkeypatch):
    # Keep this file runnable in the minimal unit environment without relying
    # on test_bootstrap being collected first. HTTP is always supplied by fakes.
    if "aiohttp" not in sys.modules:
        monkeypatch.setitem(sys.modules, "aiohttp", types.SimpleNamespace(ClientTimeout=lambda **kw: None))
    m = load("embeddings")
    monkeypatch.setattr(m, "_EMBED_LAST_ERROR", [""])
    # point the store at a temp DB so tests don't touch /config
    monkeypatch.setattr(m, "_DB_PATH", str(tmp_path / "jarvis.db"))
    return m


# ── pack / unpack round-trip ─────────────────────────────────────────────────

def test_pack_unpack_roundtrip(emb):
    vec = [0.1, -0.5, 3.14159, 0.0, 100.0]
    out = emb._unpack(emb._pack(vec))
    assert len(out) == len(vec)
    for a, b in zip(vec, out):
        assert abs(a - b) < 1e-5


# ── cosine similarity ────────────────────────────────────────────────────────

def test_cosine_identical_is_one(emb):
    v = [1.0, 2.0, 3.0]
    assert abs(emb._cosine(v, v) - 1.0) < 1e-6


def test_cosine_orthogonal_is_zero(emb):
    assert abs(emb._cosine([1.0, 0.0], [0.0, 1.0])) < 1e-6


def test_cosine_opposite_is_negative(emb):
    assert emb._cosine([1.0, 0.0], [-1.0, 0.0]) < 0


def test_cosine_bad_input(emb):
    assert emb._cosine([], [1.0]) == -1.0
    assert emb._cosine([0.0, 0.0], [1.0, 1.0]) == -1.0    # zero norm


# ── SQLite vector store + search ─────────────────────────────────────────────

def test_store_and_search_ranks_by_similarity(emb):
    assert emb.init_store()
    # three orthogonal-ish vectors
    emb.store_vectors("manual.txt",
                      ["furnace filter", "water heater", "garage door"],
                      [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                      "2026-01-01")
    assert emb.vector_count() == 3
    # query closest to the first vector
    hits = emb.search_vectors([0.9, 0.1, 0.0], k=2)
    assert hits
    assert hits[0]["text"] == "furnace filter"
    assert hits[0]["source"] == "manual.txt"
    assert hits[0]["score"] > hits[-1]["score"] if len(hits) > 1 else True


def test_forget_source_removes_vectors(emb):
    emb.init_store()
    emb.store_vectors("a.txt", ["x"], [[1.0, 0.0]], "t")
    emb.store_vectors("b.txt", ["y"], [[0.0, 1.0]], "t")
    assert emb.vector_count() == 2
    emb.forget_source("a.txt")
    assert emb.vector_count() == 1
    hits = emb.search_vectors([1.0, 0.0], k=5)
    assert all(h["source"] != "a.txt" for h in hits)


def test_search_empty_when_no_vectors(emb):
    emb.init_store()
    assert emb.search_vectors([1.0, 0.0], k=4) == []


def test_store_mismatched_lengths_is_noop(emb):
    emb.init_store()
    assert emb.store_vectors("x", ["a", "b"], [[1.0]], "t") == 0


# ── is_enabled gating ────────────────────────────────────────────────────────

def test_is_enabled_follows_the_opt_in_flag(emb, monkeypatch):
    cfg = {}
    monkeypatch.setattr(emb, "_cfg", lambda k, d: cfg.get(k, d))
    assert emb.is_enabled() is False                       # opt-in off → off
    cfg["semantic_search"] = True
    # The base URL now falls back to the standard local Ollama address, so the
    # opt-in alone enables it — a blank URL no longer silently disables semantic
    # search (the "embeddings show off though I turned it on" bug). It degrades to
    # keyword search if Ollama/model isn't reachable, so this never forces a break.
    assert emb.is_enabled() is True
    cfg["llm_base_url"] = "http://gpu.local:11434"          # an explicit URL still works
    assert emb.is_enabled() is True


def test_ollama_base_strips_v1_suffix(emb, monkeypatch):
    monkeypatch.setattr(emb, "_cfg",
                        lambda k, d: "http://gpu.local:11434/v1" if k == "llm_base_url" else d)
    assert emb._ollama_base() == "http://gpu.local:11434"


def test_ollama_base_uses_ollama_base_url(emb, monkeypatch):
    # The real-world case: the Ollama endpoint is in ollama_base_url (the field
    # the LLM provider reads for ollama) while llm_base_url is blank. Embeddings
    # must honour it, not fall back to the default host.
    cfg = {"ollama_base_url": "http://18d045d7-ollama-notimeout:11434/v1",
           "llm_base_url": ""}
    monkeypatch.setattr(emb, "_cfg", lambda k, d: cfg.get(k, d))
    assert emb._ollama_base() == "http://18d045d7-ollama-notimeout:11434"


def test_embed_base_url_wins_over_ollama_base_url(emb, monkeypatch):
    cfg = {"embed_base_url": "http://embed.local:11434",
           "ollama_base_url": "http://main.local:11434"}
    monkeypatch.setattr(emb, "_cfg", lambda k, d: cfg.get(k, d))
    assert emb._ollama_base() == "http://embed.local:11434"


def test_ollama_base_url_wins_over_llm_base_url(emb, monkeypatch):
    cfg = {"ollama_base_url": "http://ollama.local:11434",
           "llm_base_url": "http://legacy.local:11434"}
    monkeypatch.setattr(emb, "_cfg", lambda k, d: cfg.get(k, d))
    assert emb._ollama_base() == "http://ollama.local:11434"


def test_ollama_base_defaults_when_blank(emb, monkeypatch):
    # No configured URL → the standard local Ollama address (same default the LLM
    # provider factory applies), never None — so is_enabled() keys on the opt-in.
    monkeypatch.setattr(emb, "_cfg", lambda k, d: d)       # everything blank
    base = emb._ollama_base()
    assert base and "11434" in base and not base.endswith("/v1")


# ── async embed with mocked Ollama session ───────────────────────────────────

class _FakeResp:
    def __init__(self, status, payload):
        self.status = status
        self._payload = payload
    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False
    async def json(self, content_type=None): return self._payload
    async def text(self): return str(self._payload)


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler
    def post(self, url, json=None, timeout=None):
        return self._handler(url, json)


async def test_embed_texts_uses_batch_endpoint(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")

    def handler(url, payload):
        assert url.endswith("/api/embed")                  # prefers batch endpoint
        n = len(payload["input"])
        return _FakeResp(200, {"embeddings": [[0.1, 0.2, 0.3]] * n})

    import homeassistant.helpers.aiohttp_client as ac
    monkeypatch.setattr(ac, "async_get_clientsession",
                        lambda h: _FakeSession(handler), raising=False)

    vecs = await emb.embed_texts(fake_hass, ["one", "two", "three"])
    assert vecs is not None and len(vecs) == 3
    assert vecs[0] == [0.1, 0.2, 0.3]


async def test_embed_falls_back_to_legacy_on_404(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")

    def handler(url, payload):
        if url.endswith("/api/embed"):
            return _FakeResp(404, {})                      # batch not supported
        assert url.endswith("/api/embeddings")             # legacy per-item
        return _FakeResp(200, {"embedding": [0.5, 0.6]})

    import homeassistant.helpers.aiohttp_client as ac
    monkeypatch.setattr(ac, "async_get_clientsession",
                        lambda h: _FakeSession(handler), raising=False)

    vecs = await emb.embed_texts(fake_hass, ["a", "b"])
    assert vecs == [[0.5, 0.6], [0.5, 0.6]]


async def test_embed_returns_none_without_base(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: None)
    assert await emb.embed_texts(fake_hass, ["x"]) is None


async def test_probe_ok_reports_dim(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")
    async def _one(hass, text, _is_probe=False): return [0.0] * 768
    monkeypatch.setattr(emb, "embed_one", _one)
    res = await emb.probe(fake_hass)
    assert res["ok"] is True and res["dim"] == 768


async def test_probe_no_base_is_honest(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: None)
    res = await emb.probe(fake_hass)
    assert res["ok"] is False and "no Ollama base URL" in res["error"]


# ── documents async retrieval wiring ─────────────────────────────────────────

def test_document_tools_still_registered(load):
    agent = load("agent")
    names = {t["function"]["name"] for t in agent.JARVIS_TOOLS}
    assert {"search_documents", "ingest_documents"} <= names


# ── actionable failure diagnostics (v6.80.1) ─────────────────────────────────
# "no vectors" is not a diagnosis. A real failure must say WHY — model not
# pulled, unreachable, HTTP error — so the fix is obvious from the status line.

async def test_missing_model_gives_pull_hint(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")
    monkeypatch.setattr(emb, "_model", lambda: "nomic-embed-text")

    def handler(url, payload):
        # both endpoints 404 → model isn't pulled
        return _FakeResp(404, {})

    import homeassistant.helpers.aiohttp_client as ac
    monkeypatch.setattr(ac, "async_get_clientsession",
                        lambda h: _FakeSession(handler), raising=False)

    emb._EMBED_LAST_ERROR[0] = ""
    vecs = await emb.embed_texts(fake_hass, ["x"])
    assert vecs is None
    reason = emb._EMBED_LAST_ERROR[0].lower()
    assert "nomic-embed-text" in reason
    assert "pull" in reason                         # actionable hint present


async def test_empty_200_gives_pull_hint(emb, fake_hass, monkeypatch):
    # some Ollama versions return 200 with an empty embeddings array when the
    # model isn't loaded — this was the exact "no vectors" case in the field
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")
    monkeypatch.setattr(emb, "_model", lambda: "nomic-embed-text")

    def handler(url, payload):
        if url.endswith("/api/embed"):
            return _FakeResp(200, {"embeddings": []})   # 200 but empty
        return _FakeResp(404, {})                       # legacy also gone

    import homeassistant.helpers.aiohttp_client as ac
    monkeypatch.setattr(ac, "async_get_clientsession",
                        lambda h: _FakeSession(handler), raising=False)

    emb._EMBED_LAST_ERROR[0] = ""
    assert await emb.embed_texts(fake_hass, ["x"]) is None
    assert "nomic-embed-text" in emb._EMBED_LAST_ERROR[0]


async def test_success_clears_sticky_error(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")
    emb._EMBED_LAST_ERROR[0] = "a stale earlier failure"

    def handler(url, payload):
        n = len(payload.get("input", [payload.get("prompt")]))
        return _FakeResp(200, {"embeddings": [[0.1, 0.2]] * n})

    import homeassistant.helpers.aiohttp_client as ac
    monkeypatch.setattr(ac, "async_get_clientsession",
                        lambda h: _FakeSession(handler), raising=False)

    vecs = await emb.embed_texts(fake_hass, ["ok"])
    assert vecs is not None
    assert emb._EMBED_LAST_ERROR[0] == ""           # cleared on success


async def test_probe_surfaces_specific_error(emb, fake_hass, monkeypatch):
    monkeypatch.setattr(emb, "_ollama_base", lambda: "http://ollama.local:11434")
    monkeypatch.setattr(emb, "_model", lambda: "nomic-embed-text")
    async def _one(hass, text, _is_probe=False):
        emb._EMBED_LAST_ERROR[0] = "model 'nomic-embed-text' not found — run: ollama pull nomic-embed-text"
        return None
    monkeypatch.setattr(emb, "embed_one", _one)
    res = await emb.probe(fake_hass)
    assert res["ok"] is False
    assert "pull" in res["error"].lower()


@pytest.mark.parametrize("bad", [
    [], [0, 0], [True, 1], ["1", 0], [math.nan, 0], [math.inf, 1],
    [1e80, 1], [1e-90, 0], None, {"embedding": [1, 2]},
])
async def test_invalid_provider_vectors_are_not_recorded_as_success(emb, fake_hass, monkeypatch, bad):
    async def batch(*args):
        return [bad]

    reports = []
    monkeypatch.setattr(emb, "_embed_batch", batch)
    monkeypatch.setattr(emb, "_record_health", lambda *args: reports.append(args))
    assert await emb.embed_texts(fake_hass, ["one"]) is None
    assert not reports[0][0] and "invalid" in reports[0][1]
    assert await emb.embed_one(fake_hass, "probe", _is_probe=True) is None
    assert len(reports) == 1


@pytest.mark.parametrize("batch_size", [1, 2])
async def test_mixed_dimensions_fail_within_and_across_batches(emb, fake_hass, monkeypatch, batch_size):
    async def batch(session, base, model, texts):
        return [[1.0] * len(text) for text in texts]

    monkeypatch.setattr(emb, "_EMBED_BATCH", batch_size)
    monkeypatch.setattr(emb, "_embed_batch", batch)
    assert await emb.embed_texts(fake_hass, ["a", "ab"]) is None
    assert "inconsistent" in emb._EMBED_LAST_ERROR[0]


def test_shorter_vector_replacement_removes_stale_tail_without_duplicates(emb):
    assert emb.init_store()
    assert emb.store_vectors("pump", ["x", "y"], [[1], [2]], "before") == 2
    assert emb.store_vectors("oven", ["other"], [[1]], "stable") == 1
    for _ in range(2):
        assert emb.store_vectors("pump", ["new"], [[1]], "after") == 1
    assert emb.vector_count() == 2
    assert {hit["text"] for hit in emb.search_vectors([1])} == {"other", "new"}


def test_vector_write_failure_preserves_previous_revision(emb):
    assert emb.init_store()
    assert emb.store_vectors("pump", ["old"], [[1]], "before") == 1
    assert emb.store_vectors("pump", ["new", None], [[1], [1]], "after") == 0
    assert emb.store_vectors("pump", ["new", "bad"], [[1], [1, 1]], "after") == 0
    assert emb.vector_count() == 1
    assert emb.search_vectors([1])[0]["text"] == "old"


def test_vector_search_filters_model_and_dimension_before_unpacking(emb, monkeypatch):
    assert emb.init_store()
    monkeypatch.setattr(emb, "_model", lambda: "old")
    emb.store_vectors("old.txt", ["different model"], [[1, 0]], "old")
    monkeypatch.setattr(emb, "_model", lambda: "current")
    emb.store_vectors("short.txt", ["different dimension"], [[1]], "old")
    emb.store_vectors("current.txt", ["right model"], [[1, 1]], "new")
    unpack = emb._unpack
    decoded = []

    def tracked(blob):
        decoded.append(blob)
        return unpack(blob)

    monkeypatch.setattr(emb, "_unpack", tracked)
    assert [r["text"] for r in emb.search_vectors([1, 0])] == ["right model"]
    assert len(decoded) == 1


def test_malformed_rows_do_not_hide_healthy_matches(emb):
    import sqlite3
    from contextlib import closing

    emb.init_store()
    emb.store_vectors("a", list("abcde"), [[1, 0]] * 5, "now")
    with closing(sqlite3.connect(emb._DB_PATH)) as conn, conn:
        conn.execute("UPDATE doc_vectors SET vec = ? WHERE chunk = 0", (b"bad",))
        conn.execute("UPDATE doc_vectors SET vec = ? WHERE chunk = 1", (emb._pack([math.nan, 0]),))
    assert [r["text"] for r in emb.search_vectors([1, 0], 2)] == ["c", "d"]
    assert not emb.search_vectors([1, 0], -1)
    assert not emb.search_vectors([math.inf, 0])
