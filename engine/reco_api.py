#!/usr/bin/env python
"""reco_api.py - persistent HTTP API over the Pi music-intelligence engine.

Wraps reco.db (tracks + clap_tracks) and keeps the CLAP model WARM in memory,
so callers (the 8082 radio "Библиотека" button, home-network clients) get fast
responses instead of paying the ~1.5 min CLAP checkpoint load on every call.

Endpoints (all JSON):
  GET  /health
  GET  /stats
  GET  /search?q=&top=&translate=
  GET  /similar?track=&top=
  GET  /filter?bpm_lo=&bpm_hi=&genre=&artist=&key=&top=
  GET  /playlist?query=&top=&target_bpm=&tol=&half_time=&bpm_lo=&bpm_hi=&...
  POST /playlist {query, top, minutes, max_per_artist, target_bpm, tol,
                  half_time, bpm_lo, bpm_hi, lufs, exclude_genre,
                  exclude_artist, translate}

Playlist items carry a share-relative ``file`` (under RECO_ARCHIVE_ROOT) plus an
absolute ``abs_path``, so the 8082 radio can serve them as source="disk".

Config via env: RECO_DB, RECO_CKPT, RECO_ARCHIVE_ROOT, RECO_API_TOKEN,
RECO_HOST, RECO_PORT. If RECO_API_TOKEN is set, every endpoint except /health
requires header ``Authorization: Bearer <token>`` or ``X-Api-Token: <token>``.
"""
import os
import sqlite3
import threading
import time

import numpy as np

import query2

DB = os.environ.get("RECO_DB", "/data/music_things/reco/reco.db")
CKPT = os.environ.get("RECO_CKPT", "/home/user/clap-ckpt/music_audioset_epoch_15_esc_90.14.pt")
ARCHIVE_ROOT = os.environ.get("RECO_ARCHIVE_ROOT", "/data/Music").rstrip("/")
API_TOKEN = os.environ.get("RECO_API_TOKEN") or None
HOST = os.environ.get("RECO_HOST", "0.0.0.0")
PORT = int(os.environ.get("RECO_PORT", "8090"))

try:
    from fastapi import Depends, FastAPI, Header, HTTPException
    from pydantic import BaseModel
    from starlette.concurrency import run_in_threadpool
except ImportError as _e:  # pragma: no cover
    raise SystemExit(
        "reco_api needs fastapi + uvicorn in the engine venv: "
        "pip install fastapi uvicorn  (%s)" % _e
    )

_LOCK = threading.Lock()
_CLAP = None
_CON = None
_KEYS = None
_EMBS = None
_YEARS = None
_ANCHOR = None
_LITERAL = None
_STATE = {"model_ready": False, "model_error": None, "reload_error": None}

# --- DB freshness tracking --------------------------------------------------
# The nightly analyze pipeline INSERTs into reco.db *in place*, so the cached
# matrices/indices above go stale until the process restarts. We remember the
# DB file's (mtime_ns, size) and rebuild the memory state when it changes.
_RELOAD_LOCK = threading.Lock()
_DB_SIG = None                                              # last-loaded signature
_RELOAD_TTL = float(os.environ.get("RECO_DB_TTL", "1.0"))   # seconds between stats
_LAST_CHECK = 0.0


def _db_signature():
    """(st_mtime_ns, st_size) of the DB file, or None if it is unreadable."""
    try:
        st = os.stat(DB)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def _connect():
    con = sqlite3.connect(DB, check_same_thread=False)
    try:
        con.execute("PRAGMA busy_timeout=5000")
    except Exception:
        pass
    return con


def get_con():
    global _CON
    if _CON is None:
        _CON = _connect()
    return _CON


def reload_state(force=False):
    """Rebuild all DB-derived in-memory state from a fresh connection.

    Cheap and idempotent: when not forced it no-ops unless the DB file
    signature changed. Returns True if a reload happened. On failure the old
    state is kept and the error is recorded in ``_STATE["reload_error"]``.
    """
    global _KEYS, _EMBS, _YEARS, _ANCHOR, _LITERAL, _CON, _DB_SIG
    with _RELOAD_LOCK:
        sig = _db_signature()
        if not force and (sig is None or sig == _DB_SIG):
            return False
        try:
            con = _connect()
            keys, embs, _ = query2.load(con, "clap_tracks", "clap_emb")
            years = query2.build_year_index(con)
            anchor = query2.build_anchor_index(con)
            literal = query2.build_literal_index(con)
        except Exception as e:  # pragma: no cover - keep serving last good state
            _STATE["reload_error"] = repr(e)
            return False
        # Atomic swap: in-flight requests keep references to the old objects,
        # and the old connection is dropped (closed by GC) rather than closed
        # explicitly, so a request still using it can finish safely.
        with _LOCK:
            _KEYS, _EMBS, _YEARS, _ANCHOR, _LITERAL = keys, embs, years, anchor, literal
            _CON = con
            _DB_SIG = sig
            _STATE["reload_error"] = None
        return True


def maybe_reload():
    """TTL-throttled freshness check; safe to call from every request."""
    global _LAST_CHECK
    now = time.monotonic()
    if now - _LAST_CHECK < _RELOAD_TTL:
        return
    _LAST_CHECK = now
    reload_state(force=False)


def get_matrix():
    global _KEYS, _EMBS
    if _KEYS is None:
        with _LOCK:
            if _KEYS is None:
                keys, embs, _ = query2.load(get_con(), "clap_tracks", "clap_emb")
                _KEYS, _EMBS = keys, embs
    return _KEYS, _EMBS


def get_year_index():
    """Module-level cached (exact, lib) year index (read-only, like CLAP cache)."""
    global _YEARS
    if _YEARS is None:
        with _LOCK:
            if _YEARS is None:
                _YEARS = query2.build_year_index(get_con())
    return _YEARS


def get_anchor_index():
    """Module-level cached artist/title anchor index (read-only, like CLAP cache)."""
    global _ANCHOR
    if _ANCHOR is None:
        with _LOCK:
            if _ANCHOR is None:
                _ANCHOR = query2.build_anchor_index(get_con())
    return _ANCHOR


def get_literal_index():
    """Module-level cached literal (artist/title/path) index (read-only)."""
    global _LITERAL
    if _LITERAL is None:
        with _LOCK:
            if _LITERAL is None:
                _LITERAL = query2.build_literal_index(get_con())
    return _LITERAL


def get_clap():
    global _CLAP
    if _CLAP is None:
        import laion_clap
        with _LOCK:
            if _CLAP is None:
                m = laion_clap.CLAP_Module(enable_fusion=False, device="cpu", amodel="HTSAT-base")
                m.load_ckpt(CKPT, verbose=False)
                _CLAP = m
    return _CLAP


def _warm():
    global _DB_SIG
    try:
        get_clap()
        get_matrix()
        _DB_SIG = _db_signature()
        # Warm the one-time-cost text path too: the ru->en MarianMT model and
        # the CLAP text branch otherwise load lazily on the FIRST real query,
        # so the first RU search after a restart could take ~2 min and the
        # 8082 UI just spins. Use a Cyrillic string so translate_query actually
        # loads the translator (it short-circuits for non-Cyrillic input).
        try:
            embed_text("тест", translate=True)
        except Exception:
            pass
        _STATE["model_ready"] = True
    except Exception as e:  # pragma: no cover
        _STATE["model_error"] = repr(e)


def embed_text(text, translate=True):
    """Normalized CLAP text embedding; optionally ru->en translate first."""
    en = query2.translate_query(text, enabled=translate)
    model = get_clap()
    with _LOCK:
        v = model.get_text_embedding([en])[0]
    v = np.asarray(v, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9), en


def _rel_file(abs_path):
    if not abs_path.startswith(ARCHIVE_ROOT + "/"):
        return None
    return abs_path[len(ARCHIVE_ROOT) + 1:]


def _item(keys, idx, cos, row, year=None):
    root, relpath, artist, title, bpm, kk, ks, genre, lufs, dance, dur = row[:11]
    # /filter may append `year` as a 12th column; honour it when present.
    if year is None and len(row) > 11:
        year = row[11]
    abs_path = query2.abs_mac_path(root, relpath)
    # The DB can outlive the files (SSD deletions not yet pruned). Skip such
    # rows here so every caller of this shared builder serves only playable
    # items; callers filter out the ``None``. The response schema is unchanged
    # (just fewer items; ``count`` is recomputed from the filtered list).
    if not os.path.exists(abs_path):
        return None
    return {
        "root": root,
        "relpath": relpath,
        "artist": artist or "",
        "title": title or os.path.basename(relpath),
        "bpm": float(bpm) if bpm is not None else None,
        "key": (f"{kk} {ks}".strip() if kk else None),
        "genre": genre,
        "loudness_lufs": float(lufs) if lufs is not None else None,
        "danceability": float(dance) if dance is not None else None,
        "duration_s": float(dur) if dur is not None else None,
        "year": int(year) if year is not None else None,
        "cos": round(float(cos), 4) if cos is not None else None,
        "abs_path": abs_path,
        "file": _rel_file(abs_path),
    }


def _present(items):
    """Drop the ``None`` placeholders _item yields for on-disk-missing files."""
    return [it for it in items if it is not None]


def _rows_by_keys(keys):
    """Fetch full feature rows for a list of (root, relpath) keys."""
    con = get_con()
    return [query2.track_row_or_stub(con, *k) for k in keys]


# --------------------------------------------------------------------------
# auth
# --------------------------------------------------------------------------

def auth(authorization: str | None = Header(default=None),
         x_api_token: str | None = Header(default=None)):
    if not API_TOKEN:
        return True
    token = x_api_token
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if token != API_TOKEN:
        raise HTTPException(status_code=401, detail="invalid or missing API token")
    return True


app = FastAPI(title="reco-api", version="1.0")


@app.on_event("startup")
def _startup():
    global _DB_SIG
    _DB_SIG = _db_signature()
    threading.Thread(target=_warm, daemon=True).start()


@app.middleware("http")
async def _freshness_middleware(request, call_next):
    """Refresh cached DB state when reco.db changed (TTL-throttled)."""
    await run_in_threadpool(maybe_reload)
    return await call_next(request)


@app.get("/health")
def health():
    con = get_con()
    try:
        nt = con.execute("SELECT count(*) FROM tracks").fetchone()[0]
        nc = con.execute("SELECT count(*) FROM clap_tracks").fetchone()[0]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"db error: {e}")
    return {
        "ok": True,
        "model_ready": _STATE["model_ready"],
        "model_error": _STATE["model_error"],
        "tracks": nt,
        "clap": nc,
        "db": DB,
        "db_sig": list(_DB_SIG) if _DB_SIG is not None else None,
        "reload_error": _STATE["reload_error"],
        "archive_root": ARCHIVE_ROOT,
        "auth": bool(API_TOKEN),
    }


@app.post("/reload")
def reload_(_=Depends(auth)):
    """Force a rebuild of the in-memory DB state (admin/manual refresh)."""
    changed = reload_state(force=True)
    con = get_con()
    return {
        "ok": True,
        "reloaded": bool(changed),
        "reload_error": _STATE["reload_error"],
        "tracks": con.execute("SELECT count(*) FROM tracks").fetchone()[0],
        "clap": con.execute("SELECT count(*) FROM clap_tracks").fetchone()[0],
    }


@app.get("/stats")
def stats(_=Depends(auth)):
    con = get_con()
    out = {"roots": {}}
    for root, n in con.execute("SELECT root, count(*) FROM tracks GROUP BY root"):
        out["roots"][root] = n
    out["tracks"] = con.execute("SELECT count(*) FROM tracks").fetchone()[0]
    out["clap"] = con.execute("SELECT count(*) FROM clap_tracks").fetchone()[0]
    out["errors"] = con.execute("SELECT count(*) FROM errors").fetchone()[0]
    return out


@app.get("/search")
def search(q: str, top: int = 20, translate: bool = True, _=Depends(auth)):
    keys, embs = get_matrix()
    qv, en = embed_text(q, translate)
    sims = embs @ qv
    order = np.argsort(sims)[::-1][: max(1, top)]
    rows = _rows_by_keys([keys[int(i)] for i in order])
    items = _present([_item(keys, int(i), float(sims[int(i)]), r)
                      for i, r in zip(order, rows)])
    return {"query": q, "translated": en, "count": len(items), "items": items}


@app.get("/similar")
def similar(track: str, top: int = 20, _=Depends(auth)):
    keys, embs = get_matrix()
    hits = query2.find_track(keys, track)
    if not hits:
        raise HTTPException(status_code=404, detail=f"no track matches {track!r}")
    idx = keys.index(hits[0])
    sims = embs @ embs[idx]
    order = [int(i) for i in np.argsort(sims)[::-1] if int(i) != idx][: max(1, top)]
    rows = _rows_by_keys([keys[i] for i in order])
    items = _present([_item(keys, i, float(sims[i]), r) for i, r in zip(order, rows)])
    return {"track": hits[0][1], "count": len(items), "items": items}


@app.get("/filter")
def filter_(bpm_lo: float | None = None, bpm_hi: float | None = None,
            genre: str | None = None, artist: str | None = None,
            key: str | None = None, year_lo: float | None = None,
            year_hi: float | None = None, top: int = 50, _=Depends(auth)):
    con = get_con()
    q = f"SELECT {query2.feat_cols(con)}, year FROM tracks WHERE 1=1"
    params = []
    if bpm_lo is not None:
        q += " AND bpm >= ?"
        params.append(bpm_lo)
    if bpm_hi is not None:
        q += " AND bpm <= ?"
        params.append(bpm_hi)
    if genre:
        q += " AND genre_top LIKE ?"
        params.append(f"%{genre}%")
    if artist:
        q += " AND artist LIKE ?"
        params.append(f"%{artist}%")
    if key:
        q += " AND key_key = ?"
        params.append(key)
    if year_lo is not None:
        q += " AND year >= ?"
        params.append(year_lo)
    if year_hi is not None:
        q += " AND year <= ?"
        params.append(year_hi)
    q += " ORDER BY artist, relpath LIMIT ?"
    params.append(max(1, top))
    items = _present([_item(None, None, None, row) for row in con.execute(q, params)])
    return {"count": len(items), "items": items}


_PCFG = query2.CONFIG.get("playlist", {})
_BCFG = query2.CONFIG.get("bpm", {})
_DEF_MAX_PER_ARTIST = int(_PCFG.get("max_per_artist", 2))
_DEF_TARGET_BPM = _BCFG.get("default_target", None)
_DEF_TOL = float(_BCFG.get("default_tol", 15.0))
_DEF_HALF_TIME = bool(_BCFG.get("default_half_time", False))


class PlaylistReq(BaseModel):
    query: str
    top: int = 20
    minutes: float = 0.0          # >0 caps total duration; 0 = rely on `top`
    max_per_artist: int = _DEF_MAX_PER_ARTIST
    target_bpm: float | None = _DEF_TARGET_BPM   # running cadence, e.g. 165
    tol: float = _DEF_TOL
    half_time: bool = _DEF_HALF_TIME
    bpm_lo: float | None = None
    bpm_hi: float | None = None
    lufs: float | None = None
    exclude_genre: str | None = None
    exclude_artist: str | None = None
    translate: bool = True
    year_lo: float | None = None  # optional era window (else parsed from query)
    year_hi: float | None = None


def _literal_selected(match_keys, keys, embs, qv):
    """Literal-match NFC keys -> select_playlist-shaped tuples.

    Maps each matched (root, relpath) key onto the embedding arrays with the
    same exact-then-lib fallback the anchor/select_playlist use, deduped by
    embedding index. ``cos`` is the track's cosine to the (translated) query
    text (display only); duration uses the same row/ffprobe/default fallback
    as select_playlist.
    """
    if not match_keys:
        return []
    exact, lib = query2._emb_key_index(keys)
    con = get_con()
    out = []
    seen = set()
    for k in match_keys:
        i = query2._key_to_emb_idx(exact, lib, k)
        if i is None or i in seen:
            continue
        abs_path = query2.abs_mac_path(keys[i][0], keys[i][1])
        # Skip literal hits whose file is gone from disk (SSD deletions not yet
        # pruned). Done before ffprobe so we never probe a missing path.
        if not os.path.exists(abs_path):
            continue
        seen.add(i)
        row = query2.track_row_or_stub(con, *keys[i])
        dur = row[10]
        if dur is None:
            dur = query2.ffprobe_duration(abs_path)
            if dur is None:
                dur = query2.DEFAULT_DURATION_S
        cos = float(embs[i] @ qv) if qv is not None else 1.0
        out.append((i, cos, row, float(dur)))
    return out


def _playlist_run(query, top, minutes, max_per_artist, target_bpm, tol, half_time,
                  bpm_lo, bpm_hi, lufs, exclude_genre, exclude_artist, translate,
                  year_lo=None, year_hi=None):
    keys, embs = get_matrix()
    qv, en = embed_text(query, translate)
    pred = query2.build_bpm_pred(lo=bpm_lo, hi=bpm_hi, target=target_bpm,
                                 tol=tol, half_time=half_time)

    # Optional artist/track anchor: if the query names a library artist/track,
    # rank the playlist by that anchor instead of plain CLAP text similarity.
    anchor = query2.resolve_anchor(query, index=get_anchor_index())

    # Optional era/year filter. Explicit year_lo/year_hi win; otherwise parse
    # the era hint out of the query text. Still both-None => no year filter.
    if year_lo is None and year_hi is None:
        era_lo, era_hi = query2.parse_era(query)
    else:
        era_lo, era_hi = year_lo, year_hi
    year_pred = query2.build_year_pred(era_lo, era_hi)

    mins = minutes if (minutes and minutes > 0) else 1e9
    selected, notes = query2.select_playlist(
        get_con(), keys, embs, qv,
        minutes=mins, max_per_artist=max(1, max_per_artist),
        bpm_pred=pred, lufs_max=lufs,
        exclude_genre=exclude_genre, exclude_artist=exclude_artist,
        year_pred=year_pred, anchor=anchor,
    )

    # Literal (artist/title/path) matches across scripts, independent of the
    # single best anchor: union them AHEAD of the semantic results so a query
    # like "авария" still surfaces mojibake-tagged tracks whose relpath is
    # correct. Dedupe by (root, relpath); no matches => behavior unchanged.
    literal_keys = query2.literal_match_keys(query, get_literal_index())
    literal = _literal_selected(literal_keys, keys, embs, qv)
    if literal:
        seen = set()
        merged = []
        for tup in literal + selected:
            row = tup[2]
            k = (row[0], row[1])
            if k in seen:
                continue
            seen.add(k)
            merged.append(tup)
        selected = merged

    if top and top > 0:
        selected = selected[:top]

    year_exact = year_lib = None
    if year_pred is not None:
        year_exact, year_lib = get_year_index()
    items = []
    for (i, cos, row, _dur) in selected:
        yr = (query2.year_from_index(year_exact, year_lib, *keys[i])
              if year_pred is not None else None)
        it = _item(keys, i, cos, row, year=yr)
        if it is not None:
            items.append(it)

    anchor_echo = ({"type": anchor.get("type"), "value": anchor.get("value"),
                    "confidence": anchor.get("confidence")}
                   if anchor else None)
    notes = dict(notes)
    notes["era_lo"] = era_lo
    notes["era_hi"] = era_hi
    notes["anchor"] = anchor_echo
    return {"query": query, "translated": en, "count": len(items),
            "notes": notes, "era": {"lo": era_lo, "hi": era_hi},
            "anchor": anchor_echo, "items": items}


@app.get("/playlist")
def playlist_get(query: str, top: int = 20, minutes: float = 0.0,
                 max_per_artist: int = _DEF_MAX_PER_ARTIST,
                 target_bpm: float | None = _DEF_TARGET_BPM,
                 tol: float = _DEF_TOL, half_time: bool = _DEF_HALF_TIME,
                 bpm_lo: float | None = None, bpm_hi: float | None = None,
                 lufs: float | None = None, exclude_genre: str | None = None,
                 exclude_artist: str | None = None, translate: bool = True,
                 year_lo: float | None = None, year_hi: float | None = None,
                 _=Depends(auth)):
    return _playlist_run(query, top, minutes, max_per_artist, target_bpm, tol,
                         half_time, bpm_lo, bpm_hi, lufs, exclude_genre,
                         exclude_artist, translate, year_lo, year_hi)


@app.post("/playlist")
def playlist_post(req: PlaylistReq, _=Depends(auth)):
    return _playlist_run(req.query, req.top, req.minutes, req.max_per_artist,
                         req.target_bpm, req.tol, req.half_time, req.bpm_lo,
                         req.bpm_hi, req.lufs, req.exclude_genre,
                         req.exclude_artist, req.translate,
                         req.year_lo, req.year_hi)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
