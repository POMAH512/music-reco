#!/usr/bin/env python
"""
query2.py - high-level query CLI over reco.db (tracks + clap_tracks).

Backward-compatible with query_reco.py (similar/text/info/filter copied verbatim)
and adds:

  hybrid     <substring>  - "similar to X, but ..." (cosine neighbors + feature filters)
  playlist   "<query>"    - CLAP text-query playlist with diversity control, m3u8 out
  bridge     <A> <B>      - embedding-interpolation chain from track A to track B
  dupes                   - duplicate pairs (high cosine + normalized title match)
  anomalies               - tracks far from their k-means cluster core / tag issues

Similarity: cosine, numpy brute-force (fast enough for <100k tracks).

NOTE on the DB join quirk (02_DATA.md): tracks x clap_tracks must be matched by
relpath, and root verified by library substring ("YandexMusic" / "MusicCollection"),
NEVER by raw root equality alone (root is a FULL path and may differ across tables).
All feature lookups here go through fetch_track() which enforces that.
"""
import argparse
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import unicodedata

import numpy as np

AUDIO_EXTS = {".flac", ".mp3", ".m4a", ".ogg", ".wav", ".aiff", ".opus"}

FFPROBE = os.environ.get("FFPROBE") or shutil.which("ffprobe") or "ffprobe"

# --- engine configuration (calibration knobs; see engine_config.yaml) --------
# All tunable knobs live in a versioned YAML so calibration needs no code edits.
CONFIG_PATH = os.environ.get("RECO_CONFIG") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "engine_config.yaml")

# Optional era/year (decade) rules. Precedence in parse_era():
#   explicit numeric range > decade/word > age > retro > fresh.
# Every mapping below is tunable from engine_config.yaml's `era:` block.
_ERA_DEFAULTS = {
    "enabled": True,
    # word -> [lo, hi] (RU + EN decade/era words)
    "decade_words": {
        "нулевые": [2000, 2009],
        "двухтысячные": [2000, 2009],
        "девяностые": [1990, 1999],
        "восьмидесятые": [1980, 1989],
        "семидесятые": [1970, 1979],
        "шестидесятые": [1960, 1969],
        "2000s": [2000, 2009],
        "90s": [1990, 1999],
        "80s": [1980, 1989],
        "70s": [1970, 1979],
        "60s": [1960, 1969],
        "nineties": [1990, 1999],
        "eighties": [1980, 1989],
        "seventies": [1970, 1979],
        "sixties": [1960, 1969],
    },
    # "N0-х"/"N0-е" tens -> decade start year
    "decade_tens": {"50": 1950, "60": 1960, "70": 1970, "80": 1980, "90": 1990},
    "age": [1975, 1995],
    "age_words": [
        "50+", "50 +", "50 лет и старше", "для старшего поколения",
        "для взрослых", "за 50",
    ],
    "retro": [1975, 1999],
    "retro_words": ["ретро", "старое", "старые", "oldies", "vintage",
                    "прошлых лет"],
    "fresh": [2020, 2100],
    "fresh_words": ["новинки", "новое", "свежее", "recent", "new"],
}

# Optional artist/track anchor resolution (idea 3). Thresholds are deliberately
# conservative so genre/mood/era phrases ("classical music", "trap music",
# "музыка для бега", "2000s russian pop", "ретро хиты") never become anchors.
_ANCHOR_DEFAULTS = {
    "enabled": True,
    "fuzzy_artist": 0.82,
    "fuzzy_title": 0.80,
    "min_len": 4,
    "same_artist_boost": 0.18,
    "max_per_artist": 10,
}

_DEFAULT_CONFIG = {
    "version": "builtin",
    "playlist": {
        "default_minutes": 60.0,
        "max_per_artist": 2,
        "dup_cosine": 0.92,
        "default_duration_s": 240.0,
    },
    "ru_rap_exclusion": {
        "enabled": True,
        "subgenres": ["Cloud Rap", "Trap", "Gangsta", "Grime"],
    },
    "bpm": {"default_target": None, "default_tol": 15.0,
            "default_half_time": False, "default_window": None},
    "translate": {"enabled": True, "model": "Helsinki-NLP/opus-mt-ru-en"},
    "gates": {"lufs_max_default": None},
    "era": _ERA_DEFAULTS,
    "anchor": _ANCHOR_DEFAULTS,
}


def _deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    """Load engine_config.yaml (RECO_CONFIG env, or file next to this script).

    Any missing/unparsable file falls back to built-in defaults, so the engine
    always runs. YAML is used when PyYAML is present, else JSON is attempted.
    """
    p = path or CONFIG_PATH
    try:
        with open(p, "r", encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return _DEFAULT_CONFIG
    over = None
    try:
        import yaml
        over = yaml.safe_load(text)
    except Exception:
        try:
            import json
            over = json.loads(text)
        except Exception:
            over = None
    if isinstance(over, dict):
        return _deep_merge(_DEFAULT_CONFIG, over)
    return _DEFAULT_CONFIG


CONFIG = load_config()

DEFAULT_DURATION_S = float(CONFIG["playlist"]["default_duration_s"])

# DB stores logical (Mac-era) root labels; files physically live on the Pi SSD.
# Map logical -> physical so ffprobe/.m3u paths resolve on the Pi.
ROOT_MAP = {
    "/Volumes/MUSIC/YandexMusic":
        "/data/music_things/music/YandexMusic",
    "/Volumes/MUSIC/MusicCollection":
        "/data/music_things/music/MusicCollection",
    # catch-all for tracks added anywhere else under the share (relpath is
    # share-relative, so it maps directly onto the share root)
    "/Volumes/MUSIC":
        "/data/Music",
}


def phys_root(root):
    if not root:
        return root
    if root in ROOT_MAP:
        return ROOT_MAP[root]
    for lab, phys in ROOT_MAP.items():
        if lab in root or root in lab:
            return phys
    return root

# --- copied from cleanup_live.py (do NOT import cleanup_live: it has import
# --- side effects - connects to the DB and runs the whole quarantine pipeline).

LIVE_RE = re.compile(
    r"\blive\s+(?:at|from|in|@)\b"
    r"|\(\s*live\b[^)]*\)"
    r"|\blive\s+version\b"
    r"|\bunplugged\b"
    r"|концерт"
    r"|\blive\s*$",
    re.I,
)

STRICT_RE = re.compile(
    r"\(\s*live\b[^)]*\)"
    r"|\[\s*live\b[^\]]*\]"
    r"|\blive\s+(?:at|from|in|@)\b"
    r"|\blive\s+version\b"
    r"|\bunplugged\b"
    r"|концерт",
    re.I,
)


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s.lower() if c.isalnum())


def strip_all_parens(t):
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", t or "")
    return re.sub(r"\s+", " ", t).strip()


def is_live(*parts):
    return any(LIVE_RE.search(p) for p in parts if p)


# --- end of cleanup_live.py copies ---

# Variant keywords for dupes labeling (studio vs remaster/radio-edit/deluxe/...).
VARIANT_RE = re.compile(
    r"remaster|remastered|radio\s*edit|\bedit\b|deluxe|\bversion\b|remix|acoustic",
    re.I,
)

CYRILLIC_RE = re.compile(r"[а-яё]", re.I)

# Genres treated as "Russian rap" by the playlist exclude heuristic (spec §2).
# NB: subgenre names must match the DB's Discogs400 values exactly
# (e.g. "Hip Hop---Gangsta", NOT "Gangsta Rap" - verified via PRAGMA probe).
RUSSIAN_RAP_GENRES = (set(CONFIG["ru_rap_exclusion"]["subgenres"])
                      if CONFIG["ru_rap_exclusion"]["enabled"] else set())


def load(con, table, emb_col):
    rows = con.execute(
        f"SELECT root, relpath, {emb_col} FROM {table} WHERE {emb_col} IS NOT NULL"
    ).fetchall()
    if not rows:
        return [], [], None
    embs = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
    embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    return [(r[0], r[1]) for r in rows], embs, None


def find_track(keys, substr):
    hits = [k for k in keys if substr.lower() in k[1].lower()]
    return hits


def show(row, score=None):
    root, relpath, artist, title, bpm, key, scale, genre = row
    name = relpath.rsplit("/", 1)[-1]
    s = f"{score:+.3f}  " if score is not None else "        "
    print(f"{s}{name}")
    print(f"          artist={artist or '?'} | genre={genre or '?'} | "
          f"bpm={bpm or '?'} | key={(key + ' ' + scale) if key else '?'} | root={root}")


# ---------------------------------------------------------------------------
# Feature lookup honoring the JOIN quirk (relpath + library-substring root).
# ---------------------------------------------------------------------------

# duration_s exists only after add_durations.py has run, and even then it is
# populated for only part of the library (the extract_features "duration" column
# is the fully-populated authoritative source). Fall back to "duration" so the
# row never carries a NULL duration when a real value exists -- otherwise
# select_playlist spawns one ffprobe per selected track (huge first-request
# latency). The output column keeps the name "duration_s" to preserve the
# 11-column row shape for all consumers.
_FEAT_COLS = None


def feat_cols(con):
    global _FEAT_COLS
    if _FEAT_COLS is None:
        names = {r[1] for r in con.execute("PRAGMA table_info(tracks)")}
        base = ("root,relpath,artist,title,bpm,key_key,key_scale,genre_top,"
                "loudness_lufs,danceability")
        if "duration_s" in names and "duration" in names:
            _FEAT_COLS = base + ",COALESCE(duration_s,duration) as duration_s"
        elif "duration_s" in names:
            _FEAT_COLS = base + ",duration_s"
        elif "duration" in names:
            _FEAT_COLS = base + ",duration as duration_s"
        else:
            _FEAT_COLS = base + ",NULL as duration_s"
    return _FEAT_COLS


def lib_sub(root):
    """Library substring contained in a FULL root path ('YandexMusic'/'MusicCollection')."""
    r = root or ""
    if "YandexMusic" in r:
        return "YandexMusic"
    if "MusicCollection" in r:
        return "MusicCollection"
    return None


def fetch_track(con, root, relpath):
    """Feature row from tracks for a clap_tracks (root, relpath) key.

    First tries exact (root, relpath); if that fails (root strings differ across
    tables), falls back to relpath + library-substring match on root - the only
    reliable join per 02_DATA.md.
    """
    row = con.execute(
        f"SELECT {feat_cols(con)} FROM tracks WHERE relpath=? AND root=?",
        (relpath, root),
    ).fetchone()
    if row is not None:
        return row
    sub = lib_sub(root)
    if sub is None:
        return None
    return con.execute(
        f"SELECT {feat_cols(con)} FROM tracks WHERE relpath=? AND root LIKE ?",
        (relpath, f"%{sub}%"),
    ).fetchone()


def track_row_or_stub(con, root, relpath):
    row = fetch_track(con, root, relpath)
    if row is None:
        return (root, relpath, "", "", None, None, None, None, None, None, None)
    return row


def build_track_index(con):
    """One-pass (root, relpath) -> feature row for select_playlist.

    Resolves every candidate from memory instead of issuing a per-candidate
    `root LIKE '%lib%'` scan. Mirrors fetch_track's lookup priority: exact
    (root, relpath) first, else relpath + library-substring root. Keys are
    NFC-normalized on both sides (relpaths may contain Cyrillic), and the row
    columns/order match feat_cols/track_row_or_stub exactly.
    """
    exact = {}
    lib = {}
    for row in con.execute(f"SELECT {feat_cols(con)} FROM tracks"):
        nroot = unicodedata.normalize("NFC", row[0] or "")
        nrel = unicodedata.normalize("NFC", row[1] or "")
        exact.setdefault((nroot, nrel), row)
        for sub in ("YandexMusic", "MusicCollection"):
            if sub in nroot:
                lib.setdefault((sub, nrel), row)
    return exact, lib


def track_row_from_index(exact, lib, root, relpath):
    """In-memory counterpart of track_row_or_stub for select_playlist."""
    nroot = unicodedata.normalize("NFC", root or "")
    nrel = unicodedata.normalize("NFC", relpath or "")
    row = exact.get((nroot, nrel))
    if row is not None:
        return row
    sub = lib_sub(root)
    if sub is not None:
        row = lib.get((sub, nrel))
        if row is not None:
            return row
    return (root, relpath, "", "", None, None, None, None, None, None, None)


# ---------------------------------------------------------------------------
# Optional era / year filter (query2 spec: parse_era + year index + predicate)
# ---------------------------------------------------------------------------
# NOTE: year is deliberately NOT part of feat_cols() - select_playlist unpacks
# fixed 11-tuples, and adding a 12th column would break every consumer. The
# year lives in a separate read-only index that mirrors build_track_index's
# key normalization exactly.

# 4-digit year ranges: 1985-1995, 1985-1995, 1985-1995, 1985 - 1995.
_ERA_RANGE_RE = re.compile(
    r"(?<!\d)(19\d{2}|20\d{2})\s*[---]\s*(19\d{2}|20\d{2})(?!\d)")

# 4-digit decade form: 1990-х, 2000-е (also -х годов).  lo = matched year.
_ERA_YEAR_DECADE_RE = re.compile(
    r"(?<!\d)((?:19|20)\d0)\s*[---]\s*(?:х|е)(?!\w)", re.I)

# 2-digit decade form: 60-х/70-х/80-х/90-х (also -е). lo from decade_tens.
_ERA_TENS_RE = re.compile(
    r"(?<!\d)([5-9]0)\s*[---]\s*(?:х|е)(?!\w)", re.I)


def _era_token_re(word):
    """Word-ish matcher for a config token.

    Uses boundaries that also work for Cyrillic, avoids matching inside longer
    words ("new" != "renew"), and guards numeric-ending phrases ("за 50" does
    not match "за 5000").
    """
    core = re.escape(word or "")
    pre = r"(?<!\w)" if (word and word[0].isalnum()) else ""
    last = word[-1] if word else ""
    if last.isdigit():
        post = r"(?!\d)"
    elif last.isalnum():
        post = r"(?!\w)"
    else:
        post = ""
    return pre + core + post


def _era_cfg():
    cfg = CONFIG.get("era")
    if not isinstance(cfg, dict):
        cfg = {}
    # Re-merge with built-in defaults so a partial/legacy config still works.
    return _deep_merge(_ERA_DEFAULTS, cfg)


def parse_era(text):
    """PURE (stdlib only) parse of an era/year hint from a free-text query.

    Returns (lo, hi) inclusive year window, or (None, None) when the query
    carries no era hint. Case-insensitive. Rules come from CONFIG["era"] with
    built-in defaults. Precedence (highest first):
      explicit numeric range > decade/word > age > retro > fresh.
    Bare numbers and BPM values ("170 bpm") must NOT match.
    """
    cfg = _era_cfg()
    if cfg.get("enabled", True) is False:
        return (None, None)
    t = (text or "").lower()
    if not t:
        return (None, None)

    # 1) explicit numeric ranges.
    m = _ERA_RANGE_RE.search(t)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = _ERA_YEAR_DECADE_RE.search(t)
    if m:
        lo = int(m.group(1))
        return (lo, lo + 9)
    m = _ERA_TENS_RE.search(t)
    if m:
        tens = m.group(1)
        tens_map = cfg.get("decade_tens") or {}
        lo = tens_map.get(tens)
        if lo is None:
            lo = 1900 + int(tens)
        return (int(lo), int(lo) + 9)

    # 2) decade/era words (config order; first match wins).
    for word, rng in (cfg.get("decade_words") or {}).items():
        if re.search(_era_token_re(str(word)), t):
            return (int(rng[0]), int(rng[1]))

    # 3) age hints.
    for word in (cfg.get("age_words") or []):
        if re.search(_era_token_re(str(word)), t):
            r = cfg.get("age") or _ERA_DEFAULTS["age"]
            return (int(r[0]), int(r[1]))

    # 4) retro hints.
    for word in (cfg.get("retro_words") or []):
        if re.search(_era_token_re(str(word)), t):
            r = cfg.get("retro") or _ERA_DEFAULTS["retro"]
            return (int(r[0]), int(r[1]))

    # 5) fresh/new hints.
    for word in (cfg.get("fresh_words") or []):
        if re.search(_era_token_re(str(word)), t):
            r = cfg.get("fresh") or _ERA_DEFAULTS["fresh"]
            return (int(r[0]), int(r[1]))

    return (None, None)


def build_year_index(con):
    """One read-only pass -> (exact, lib) year dicts for year_from_index.

    Mirrors build_track_index's normalization exactly: keys are NFC-normalized
    (root, relpath) / (sub, relpath); NULL / unparsable years are skipped.
    Never writes to the DB.
    """
    exact = {}
    lib = {}
    for row in con.execute("SELECT root, relpath, year FROM tracks"):
        year = row[2]
        if year is None:
            continue
        try:
            year = int(year)
        except (TypeError, ValueError):
            continue
        nroot = unicodedata.normalize("NFC", row[0] or "")
        nrel = unicodedata.normalize("NFC", row[1] or "")
        exact.setdefault((nroot, nrel), year)
        for sub in ("YandexMusic", "MusicCollection"):
            if sub in nroot:
                lib.setdefault((sub, nrel), year)
    return exact, lib


def year_from_index(exact, lib, root, relpath):
    """Resolve a year from build_year_index dicts; None when unknown."""
    nroot = unicodedata.normalize("NFC", root or "")
    nrel = unicodedata.normalize("NFC", relpath or "")
    year = exact.get((nroot, nrel))
    if year is not None:
        return year
    sub = lib_sub(root)
    if sub is not None:
        return lib.get((sub, nrel))
    return None


def build_year_pred(lo=None, hi=None):
    """Inclusive year-window predicate, or None when unconstrained.

    Matches build_bpm_pred's contract: returns None if neither bound is set, so
    select_playlist keeps exact pre-era behavior (no year filtering at all).
    """
    if lo is None and hi is None:
        return None

    def _ok(year):
        return (year is not None
                and (lo is None or year >= lo)
                and (hi is None or year <= hi))

    return _ok


# ---------------------------------------------------------------------------
# Optional artist/track anchor (idea 3): if the query names an artist or track
# that (fuzzily) exists in the library, build the playlist mostly from that
# artist / tracks similar to that anchor; otherwise keep plain CLAP text search.
# ---------------------------------------------------------------------------

_PUNCT_RE = re.compile(r"[-_/.,:;!?\"'()\[\]{}|]+")

# Leading "looks like the user is referring to X" fills, stripped repeatedly.
_ANCHOR_LEAD_RE = re.compile(
    r"^(?:похожее\s+на|похожие\s+на|похоже\s+на|similar\s+to|вроде|как)\s+",
    re.I)


def _strip_lead(s):
    x = (s or "").strip()
    while True:
        y = _ANCHOR_LEAD_RE.sub("", x).strip()
        if y == x:
            return x
        x = y


def normalize_text(s):
    """NFC + lower + ё→е + punctuation→space + collapse, leading fills removed."""
    x = unicodedata.normalize("NFC", s or "").lower().replace("ё", "е")
    x = _PUNCT_RE.sub(" ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return _strip_lead(x)


# --- cross-script transliteration (Cyrillic <-> Latin anchor matching) -------
# The library mixes scripts: a Cyrillic query ("авария") must still find tracks
# tagged in Latin ("Diskoteka Avariya") and vice versa. These helpers ONLY
# bridge the two scripts for anchor lookup; stored text is never rewritten.
_RU_TO_LAT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ь": "", "ы": "y", "э": "e", "ю": "yu", "я": "ya",
}
# Longest-first so "shch" beats "sh"+"ch" and "ya"/"yu" beat a bare "y":
# "avariya" -> а|в|а|р|и|й|а would be wrong; "ya" -> я gives "авария".
_LAT_TO_RU_DIGRAPHS = (
    ("shch", "щ"), ("zh", "ж"), ("kh", "х"), ("ts", "ц"), ("ch", "ч"),
    ("sh", "ш"), ("yu", "ю"), ("ya", "я"), ("yo", "ё"), ("ye", "е"),
)
_LAT_TO_RU_CHARS = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "й", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}


def _has_cyrillic(s):
    return any("\u0400" <= c <= "\u04ff" for c in (s or ""))


def _has_latin(s):
    return any(c.isascii() and c.isalpha() for c in (s or ""))


def translit_ru_to_lat(s):
    """Cyrillic -> Latin (_RU_TO_LAT); non-Cyrillic characters pass through."""
    out = []
    for c in s or "":
        r = _RU_TO_LAT.get(c.lower())
        if r is None:
            out.append(c)
        elif c.isupper() and r:
            out.append(r.upper())
        else:
            out.append(r)
    return "".join(out)


def translit_lat_to_ru(s):
    """Latin -> Cyrillic (digraphs first); non-Latin characters pass through."""
    out = []
    x = s or ""
    i = 0
    n = len(x)
    while i < n:
        c = x[i]
        if c.isascii() and c.isalpha():
            low = x[i:i + 4].lower()
            dg = next(((d, r) for d, r in _LAT_TO_RU_DIGRAPHS
                       if low.startswith(d)), None)
            if dg is not None:
                d, r = dg
                out.append(r.upper() if c.isupper() else r)
                i += len(d)
                continue
            r = _LAT_TO_RU_CHARS.get(c.lower())
            if r is not None:
                out.append(r.upper() if c.isupper() else r)
                i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


def translit_norm(s):
    """Canonical cross-script key: Cyrillic -> norm(ru->lat); Latin -> norm(lat->ru).

    Matches the translit query-variant forms produced by anchor_query_variants();
    used to index/compare both scripts without changing normalize_text/norm.
    """
    if _has_cyrillic(s):
        return norm(translit_ru_to_lat(s))
    if _has_latin(s):
        return norm(translit_lat_to_ru(s))
    return norm(s)


def anchor_query_variants(query):
    """Normalized cross-script forms of a query: raw, ru->lat, lat->ru, translit.

    Pure and de-duplicated by normalized form. resolve_anchor() tries each form
    against the anchor index so either script can match the other.
    """
    return [nq for _raw, nq in _anchor_query_forms(query)]


def _anchor_query_forms(query):
    """(raw, normalized) query forms; raw keeps spaces/dashes for "A - B" split."""
    raw = _strip_lead(query)
    forms = []
    seen = set()

    def _add(r):
        nr = normalize_text(r)
        if nr and nr not in seen:
            seen.add(nr)
            forms.append((r, nr))

    _add(raw)                          # as typed
    _add(translit_ru_to_lat(raw))      # Cyrillic -> Latin
    _add(translit_lat_to_ru(raw))      # Latin -> Cyrillic
    tn = translit_norm(raw)            # canonical translit key
    if tn and tn not in seen:
        seen.add(tn)
        forms.append((tn, tn))
    return forms


def _anchor_cfg():
    cfg = CONFIG.get("anchor")
    if not isinstance(cfg, dict):
        cfg = {}
    return _deep_merge(_ANCHOR_DEFAULTS, cfg)


def _token_contains(hay, needle):
    """Whole-token phrase containment (Cyrillic-safe; not substring-in-word)."""
    if not needle:
        return False
    return re.search(r"(?<!\w)" + re.escape(needle) + r"(?!\w)", hay) is not None


def build_anchor_index(con):
    """One read-only pass -> artist/title anchor lookup for resolve_anchor.

    Keys are the same NFC (root, relpath) space as feat_cols/embeddings, so a
    matched key can be mapped back onto clap_tracks indices (via lib-substring
    fallback, mirroring build_track_index).

    Literal (normalize_text) forms stay in artist_index/title_index. The same
    names are ALSO indexed under their cross-script transliterated forms so a
    Cyrillic query can match Latin tags and vice versa; those live in the
    separate translit_* maps and are exposed via artist_search/title_search
    (literal entries win on a collision).
    """
    artist_index = {}
    title_index = {}
    key_artist = {}
    translit_artist = {}
    translit_title = {}
    translit_artist_display = {}
    translit_title_display = {}

    def _tforms(name, plain):
        for f in (normalize_text(translit_ru_to_lat(name)),
                  normalize_text(translit_lat_to_ru(name)),
                  translit_norm(name)):
            if f and f != plain:
                yield f

    for row in con.execute("SELECT root, relpath, artist, title FROM tracks"):
        nroot = unicodedata.normalize("NFC", row[0] or "")
        nrel = unicodedata.normalize("NFC", row[1] or "")
        key = (nroot, nrel)
        an = normalize_text(row[2])
        tn = normalize_text(row[3])
        if an:
            artist_index.setdefault(an, []).append(key)
            key_artist.setdefault(key, an)
            for f in _tforms(row[2], an):
                translit_artist.setdefault(f, []).append(key)
                translit_artist_display.setdefault(f, an)
        if tn:
            title_index.setdefault(tn, []).append(key)
            for f in _tforms(row[3], tn):
                translit_title.setdefault(f, []).append(key)
                translit_title_display.setdefault(f, tn)

    # Search views = translit entries + literal entries (literal wins on a
    # collision), so resolve_anchor's existing exact/substring/fuzzy logic sees
    # both scripts. A literal key is its own display form, so drop those from
    # the display remap to avoid echoing a translit name.
    artist_search = dict(translit_artist)
    artist_search.update(artist_index)
    title_search = dict(translit_title)
    title_search.update(title_index)
    artist_display = {k: v for k, v in translit_artist_display.items()
                      if k not in artist_index}
    title_display = {k: v for k, v in translit_title_display.items()
                     if k not in title_index}
    return {
        "artist_index": artist_index,
        "title_index": title_index,
        "key_artist": key_artist,
        "artists": list(artist_search.items()),
        "titles": list(title_search.items()),
        "artist_search": artist_search,
        "title_search": title_search,
        "artist_display": artist_display,
        "title_display": title_display,
    }


# --- literal (artist/title/path) matching across scripts ---------------------
# The live DB contains rows whose artist/title tags are MOJIBAKE (UTF-8 bytes
# decoded as cp1251) while their RELPATH is still correct Cyrillic. Anchor
# resolution alone cannot see those, so this secondary matcher scans each row's
# artist, title and relpath/basename in BOTH scripts and returns every match.

def build_literal_index(con):
    """In-memory haystacks for cross-script literal (artist/title/path) matching.

    One read-only pass over `tracks`; each entry is
    (key, raw, ru2lat, lat2ru, tnorm), where key is the NFC (root, relpath)
    join space and the strings are normalized concatenations of artist, title,
    full relpath, basename and stem. raw is literal normalize_text; ru2lat /
    lat2ru are the two transliteration directions; tnorm is the run-together
    translit_norm form. This is what lets a Cyrillic query hit a Latin (or
    mojibake-tagged) track whose relpath is correct.
    """
    rows = []
    for row in con.execute("SELECT root, relpath, artist, title FROM tracks"):
        nroot = unicodedata.normalize("NFC", row[0] or "")
        nrel = unicodedata.normalize("NFC", row[1] or "")
        artist = row[2] or ""
        title = row[3] or ""
        base = os.path.basename(nrel)
        stem = os.path.splitext(base)[0]
        fields = (artist, title, nrel, base, stem)
        raw = normalize_text(" ".join(fields))
        ru2lat = normalize_text(" ".join(translit_ru_to_lat(f) for f in fields))
        lat2ru = normalize_text(" ".join(translit_lat_to_ru(f) for f in fields))
        tnorm = " ".join(x for x in (translit_norm(f) for f in fields) if x)
        rows.append(((nroot, nrel), raw, ru2lat, lat2ru, tnorm))
    return rows


def literal_match_keys(query, lit_index, min_len=None):
    """ALL keys in lit_index matching the query or one of its translit variants.

    Pure in-memory scan over build_literal_index() rows, using the same
    conservative token-phrase gate as the anchor logic (_substr_ok). Returns a
    list of NFC (root, relpath) keys in lit_index order, de-duplicated; [] when
    nothing matches. ``min_len`` defaults to the anchor config's min_len.
    """
    variants = anchor_query_variants(query)
    if not variants or not lit_index:
        return []
    if min_len is None:
        min_len = int(_anchor_cfg().get("min_len", 4))
    out = []
    for key, raw, ru2lat, lat2ru, tnorm in lit_index:
        hit = False
        for nq in variants:
            for h in (raw, ru2lat, lat2ru, tnorm):
                # Fast plain-substring pre-filter before the regex token gate.
                if h and nq in h and _substr_ok(nq, h, min_len):
                    hit = True
                    break
            if hit:
                break
        if hit:
            out.append(key)
    return out


def _substr_ok(nq, cand, min_len):
    """Conservative substring gate.

    Accepts when the query appears as a whole token-phrase inside the candidate
    (candidate longer), or when the candidate appears in the query AND the query
    is only marginally longer (so generic genre words like "музыка" inside
    "музыка для бега" do NOT match).
    """
    if len(cand) < min_len or len(nq) < 2:
        return False
    if _token_contains(cand, nq):          # query inside candidate
        return True
    if _token_contains(nq, cand):          # candidate inside query
        return (len(nq) - len(cand) <= 4) or (len(cand) >= 0.6 * len(nq))
    return False


def _match_artist(nq, artist_index, min_len):
    """Exact artist, else longest conservative substring; returns norm or None."""
    if nq in artist_index:
        return nq
    best = None
    for an in artist_index:
        if _substr_ok(nq, an, min_len) and (best is None or len(an) > len(best)):
            best = an
    return best


def _match_title(nq, title_index, min_len):
    if nq in title_index:
        return nq
    best = None
    for tn in title_index:
        if _substr_ok(nq, tn, min_len) and (best is None or len(tn) > len(best)):
            best = tn
    return best


def _artist_result(an, artist_index, confidence, display=None):
    plain = (display or {}).get(an, an)
    return {"type": "artist", "value": plain,
            "matched_keys": list(artist_index[an]),
            "confidence": confidence, "artist_norm": plain}


def _track_result(tn, title_index, index, confidence, display=None):
    keys = list(title_index[tn])
    ka = index.get("key_artist") or {}
    plain = (display or {}).get(tn, tn)
    return {"type": "track", "value": plain, "matched_keys": keys,
            "confidence": confidence,
            "artist_norm": ka.get(keys[0]) if keys else None}


def _resolve_anchor_form(raw, nq, index, artist_index, title_index,
                         artist_display, title_display, min_len, cfg):
    """One query form through the ordered anchor logic; None if no match."""
    # 1) exact artist.
    if nq in artist_index:
        return _artist_result(nq, artist_index, 1.0, artist_display)

    # 2) explicit "Artist - Song" (split on this form's RAW text: normalize_text
    #    strips dashes). A matching song title wins (it names a concrete track).
    parts = re.split(r"\s+[---]\s+", raw, maxsplit=1)
    if len(parts) == 2:
        left, right = normalize_text(parts[0]), normalize_text(parts[1])
        tn = _match_title(right, title_index, min_len)
        if tn is not None:
            return _track_result(tn, title_index, index, 0.95, title_display)
        an = _match_artist(left, artist_index, min_len)
        if an is not None:
            return _artist_result(an, artist_index, 0.9, artist_display)

    # 3) artist substring.
    an = _match_artist(nq, artist_index, min_len)
    if an is not None:
        return _artist_result(an, artist_index, 0.9, artist_display)

    # 4) title exact/substring.
    tn = _match_title(nq, title_index, min_len)
    if tn is not None:
        return _track_result(tn, title_index, index, 0.9, title_display)

    # 5) fuzzy (difflib); artist wins ties/near-ties (within 0.03).
    if len(nq) >= 3:
        from difflib import SequenceMatcher
        best_a = (0.0, None)
        for an, _ks in index.get("artists") or []:
            if len(an) < min_len:
                continue
            r = SequenceMatcher(None, nq, an).ratio()
            if r > best_a[0]:
                best_a = (r, an)
        best_t = (0.0, None)
        for tn, _ks in index.get("titles") or []:
            if len(tn) < min_len:
                continue
            r = SequenceMatcher(None, nq, tn).ratio()
            if r > best_t[0]:
                best_t = (r, tn)
        fa = float(cfg.get("fuzzy_artist", 0.82))
        ft = float(cfg.get("fuzzy_title", 0.80))
        a_ok = best_a[1] is not None and best_a[0] >= fa
        t_ok = best_t[1] is not None and best_t[0] >= ft
        if a_ok and (not t_ok or best_a[0] + 0.03 >= best_t[0]):
            return _artist_result(best_a[1], artist_index, round(best_a[0], 4),
                                  artist_display)
        if t_ok:
            return _track_result(best_t[1], title_index, index,
                                 round(best_t[0], 4), title_display)
    return None


def resolve_anchor(query, con=None, index=None):
    """Resolve a library artist/track anchor from a free-text query.

    Conservative, ordered: empty -> exact artist -> explicit "Artist - Song"
    -> artist substring -> title exact/substring -> fuzzy (difflib). Each of the
    query's cross-script forms (raw, ru->lat, lat->ru, translit_norm) is tried
    in turn, so a Cyrillic query matches Latin-tagged tracks and vice versa.
    Returns {"type","value","matched_keys","confidence","artist_norm"} or None.
    """
    if index is None:
        if con is None:
            return None
        index = build_anchor_index(con)
    cfg = _anchor_cfg()
    if not cfg.get("enabled", True):
        return None
    if not normalize_text(query):
        return None

    artist_index = index.get("artist_search") or index.get("artist_index") or {}
    title_index = index.get("title_search") or index.get("title_index") or {}
    artist_display = index.get("artist_display") or {}
    title_display = index.get("title_display") or {}
    min_len = int(cfg.get("min_len", 4))

    for raw_form, nq in _anchor_query_forms(query):
        res = _resolve_anchor_form(raw_form, nq, index, artist_index,
                                   title_index, artist_display, title_display,
                                   min_len, cfg)
        if res is not None:
            return res
    return None


def pick_track(keys, embs, substr):
    """find_track + multiple-match warning; returns (idx, key) or (None, None)."""
    hits = find_track(keys, substr)
    if not hits:
        print(f"no track matches {substr!r}", file=sys.stderr)
        return None, None
    if len(hits) > 1:
        print(f"{len(hits)} matches, using first; be more specific:")
        for h in hits[:10]:
            print("  ", h[1])
    idx = keys.index(hits[0])
    return idx, hits[0]


def title_of_row(row):
    """Title for dupes: tracks.title, else relpath stem (mirrors cleanup_live.title_of)."""
    title = row[3]
    if title:
        return title
    stem = os.path.splitext(os.path.basename(row[1]))[0]
    return stem.split(" - ", 1)[1] if " - " in stem else stem


def norm_title(t):
    """Duplicate-matching normalization: strip parens, then NFKD + alnum lowercase."""
    return norm(strip_all_parens(t))


def label_of(row):
    """Side label for dupes output: LIVE / variant keyword / ''."""
    title = title_of_row(row) or ""
    fname = os.path.basename(row[1])
    if is_live(title, fname):
        return "LIVE"
    m = VARIANT_RE.search(title) or VARIANT_RE.search(fname)
    return m.group(0).upper() if m else ""


def show_pct(row, cos, extra=""):
    """show()-style output with similarity as percent."""
    root, relpath, artist, title, bpm, key, scale, genre = row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]
    name = relpath.rsplit("/", 1)[-1]
    pct = f"{cos * 100:5.1f}%"
    bits = [f"artist={artist or '?'}", f"genre={genre or '?'}", f"bpm={bpm if bpm is not None else '?'}"]
    if extra:
        bits.append(extra)
    print(f"{pct}  {name}")
    print(f"          " + " | ".join(bits) + f" | root={root}")


# ---------------------------------------------------------------------------
# Compatibility commands (copied verbatim from query_reco.py)
# ---------------------------------------------------------------------------

def cmd_similar(con, args):
    keys, embs, _ = load(con, "clap_tracks", "clap_emb")
    hits = find_track(keys, args.track)
    if not hits:
        print(f"no track matches {args.track!r}", file=sys.stderr)
        return 1
    if len(hits) > 1:
        print(f"{len(hits)} matches, using first; be more specific:")
        for h in hits[:10]:
            print("  ", h[1])
    idx = keys.index(hits[0])
    sims = embs @ embs[idx]
    order = np.argsort(sims)[::-1]
    n = 0
    for i in order:
        if i == idx:
            continue
        root, relpath = keys[i]
        row = con.execute(
            "SELECT root,relpath,artist,title,bpm,key_key,key_scale,genre_top "
            "FROM tracks WHERE relpath=? AND root=?", (relpath, root)
        ).fetchone()
        if row is None:
            row = (root, relpath, "", "", None, None, None, None)
        show(row, float(sims[i]))
        n += 1
        if n >= args.top:
            break
    return 0


# --- optional Russian -> English translation for CLAP text queries ---
# LAION-CLAP's music text encoder is English-trained; Russian zero-shot is poor.
# For Cyrillic queries we translate ru->en (Helsinki-NLP MarianMT) first.
_TRANSLATOR = None


def translate_query(text, enabled=True):
    if not enabled or not re.search(r"[а-яёА-ЯЁ]", text or ""):
        return text
    global _TRANSLATOR
    if _TRANSLATOR is None:
        from transformers import MarianMTModel, MarianTokenizer
        name = os.environ.get("MT_MODEL", "Helsinki-NLP/opus-mt-ru-en")
        tok = MarianTokenizer.from_pretrained(name)
        mdl = MarianMTModel.from_pretrained(name)
        mdl.eval()
        _TRANSLATOR = (tok, mdl)
    tok, mdl = _TRANSLATOR
    import torch
    batch = tok([text], return_tensors="pt", padding=True)
    with torch.no_grad():
        gen = mdl.generate(**batch, max_length=256, num_beams=4, early_stopping=True)
    out = tok.decode(gen[0], skip_special_tokens=True)
    print(f"[ru->en] {text!r} -> {out!r}", file=sys.stderr)
    return out


def cmd_text(con, args):
    import torch
    import laion_clap

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = laion_clap.CLAP_Module(enable_fusion=False, device=device, amodel="HTSAT-base")
    model.load_ckpt(args.ckpt, verbose=False)
    q = model.get_text_embedding([translate_query(args.query, enabled=not getattr(args, "no_translate", False))])[0]
    q = q / (np.linalg.norm(q) + 1e-9)

    keys, embs, _ = load(con, "clap_tracks", "clap_emb")
    sims = embs @ q
    order = np.argsort(sims)[::-1]
    for i in order[: args.top]:
        root, relpath = keys[i]
        row = con.execute(
            "SELECT root,relpath,artist,title,bpm,key_key,key_scale,genre_top "
            "FROM tracks WHERE relpath=? AND root=?", (relpath, root)
        ).fetchone()
        if row is None:
            row = (root, relpath, "", "", None, None, None, None)
        show(row, float(sims[i]))
    return 0


def cmd_info(con, args):
    rows = con.execute(
        "SELECT root,relpath,artist,title,bpm,key_key,key_scale,genre_top "
        "FROM tracks WHERE relpath LIKE ?",
        (f"%{args.track}%",),
    ).fetchall()
    for row in rows:
        show(row)
    if not rows:
        print("no matches", file=sys.stderr)
        return 1
    return 0


def cmd_filter(con, args):
    q = "SELECT root,relpath,artist,title,bpm,key_key,key_scale,genre_top FROM tracks WHERE 1=1"
    params = []
    if args.bpm:
        lo, hi = args.bpm
        q += " AND bpm BETWEEN ? AND ?"
        params += [lo, hi]
    if args.key:
        q += " AND key_key = ?"
        params.append(args.key)
    if args.genre:
        q += " AND genre_top LIKE ?"
        params.append(f"%{args.genre}%")
    if args.artist:
        q += " AND artist LIKE ?"
        params.append(f"%{args.artist}%")
    q += " ORDER BY artist, relpath LIMIT ?"
    params.append(args.top)
    for row in con.execute(q, params):
        show(row)
    return 0


# ---------------------------------------------------------------------------
# hybrid (spec §1)
# ---------------------------------------------------------------------------

def parse_range(s):
    lo, hi = s.split("-", 1)
    return float(lo), float(hi)


def key_match(row, want):
    """--key minor|major|<note like C>: scale match or case-insensitive note match."""
    key_key, key_scale = row[5], row[6]
    w = want.strip().lower()
    if w in ("minor", "major"):
        return (key_scale or "").lower() == w
    return (key_key or "").lower() == w


def cmd_hybrid(con, args):
    keys, embs, _ = load(con, "clap_tracks", "clap_emb")
    idx, xkey = pick_track(keys, embs, args.track)
    if idx is None:
        return 1
    xrow = track_row_or_stub(con, *xkey)
    x_lufs, x_bpm = xrow[8], xrow[4]

    sims = embs @ embs[idx]
    order = np.argsort(sims)[::-1]

    # Candidates = top-200 cosine neighbors of X (excluding X itself).
    cand = []
    for i in order:
        if i == idx:
            continue
        if len(cand) >= 200:
            break
        cand.append((i, float(sims[i])))

    bpm_lo = bpm_hi = None
    if args.bpm:
        bpm_lo, bpm_hi = parse_range(args.bpm)
    dan_lo = dan_hi = None
    if args.danceability:
        dan_lo, dan_hi = parse_range(args.danceability)
    ex_genre = args.exclude_genre.lower() if args.exclude_genre else None
    ex_artist = args.exclude_artist.lower() if args.exclude_artist else None

    out = []
    for i, cos in cand:
        row = track_row_or_stub(con, *keys[i])
        _root, _relpath, artist, _title, bpm, _kk, _ks, genre, lufs, dance, _dur = row
        if bpm_lo is not None and (bpm is None or not (bpm_lo <= bpm <= bpm_hi)):
            continue
        if args.lufs is not None and (lufs is None or lufs > args.lufs):
            continue
        if dan_lo is not None and (dance is None or not (dan_lo <= dance <= dan_hi)):
            continue
        if args.key and not key_match(row, args.key):
            continue
        if ex_genre and ex_genre in (genre or "").lower():
            continue
        if ex_artist and ex_artist in (artist or "").lower():
            continue
        # --calmer interpretation note: spec §1 says "lufs ниже медианы X" -
        # interpreted here as "below X's OWN loudness_lufs" (the track's own
        # value stands in for the median of its neighborhood).
        if args.calmer:
            if lufs is None or x_lufs is None or bpm is None or x_bpm is None:
                continue
            if not (lufs < x_lufs and bpm < x_bpm - 10):
                continue
        if args.harder:
            if lufs is None or x_lufs is None or bpm is None or x_bpm is None:
                continue
            if not (lufs > x_lufs and bpm > x_bpm + 10):
                continue
        out.append((row, cos))
        if len(out) >= args.top:
            break

    if not out:
        print("no candidates after filters", file=sys.stderr)
        return 1
    for row, cos in out:
        show_pct(row, cos)
    return 0


# ---------------------------------------------------------------------------
# playlist (spec §2)
# ---------------------------------------------------------------------------

_ffprobe_cache = {}


def ffprobe_duration(path):
    """ffprobe duration, cached in-memory for the run; never writes to the DB."""
    if path in _ffprobe_cache:
        return _ffprobe_cache[path]
    dur = None
    try:
        r = subprocess.run(
            [FFPROBE, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            dur = float(r.stdout.strip().splitlines()[0])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        dur = None
    _ffprobe_cache[path] = dur
    return dur


def abs_mac_path(root, relpath):
    return f"{phys_root(root).rstrip('/')}/{relpath}"


def build_bpm_pred(lo=None, hi=None, target=None, tol=None, half_time=False):
    """BPM predicate for playlist selection.

    Either an explicit window (lo..hi) or a target cadence (target +/- tol).
    With half_time, a track at half the cadence also matches (a 160-180 steps/min
    stride also accepts 80-90 BPM half-time tracks). Returns None if unconstrained.
    """
    if lo is None and hi is None and target is None:
        return None
    lo_v = lo if lo is not None else float("-inf")
    hi_v = hi if hi is not None else float("inf")
    tol_v = tol if tol is not None else 0.0
    t = target

    def _ok(b):
        if b is None:
            return False
        if t is not None:
            if (t - tol_v) <= b <= (t + tol_v):
                return True
            if half_time and (t - tol_v) <= b * 2.0 <= (t + tol_v):
                return True
            return False
        return lo_v <= b <= hi_v

    return _ok


def _emb_key_index(keys):
    """NFC (root, relpath) -> embedding index, with lib-substring fallback."""
    exact = {}
    lib = {}
    for i, (root, relpath) in enumerate(keys):
        nroot = unicodedata.normalize("NFC", root or "")
        nrel = unicodedata.normalize("NFC", relpath or "")
        exact.setdefault((nroot, nrel), i)
        for sub in ("YandexMusic", "MusicCollection"):
            if sub in nroot:
                lib.setdefault((sub, nrel), i)
    return exact, lib


def _key_to_emb_idx(exact, lib, key):
    nroot = unicodedata.normalize("NFC", (key[0] if key else "") or "")
    nrel = unicodedata.normalize("NFC", (key[1] if key else "") or "")
    if (nroot, nrel) in exact:
        return exact[(nroot, nrel)]
    sub = lib_sub(nroot)
    if sub is not None:
        return lib.get((sub, nrel))
    return None


def _anchor_emb_indices(anchor, keys):
    """Map an anchor's NFC track keys onto indices in the embedding arrays.

    Uses the same exact-then-lib-substring fallback as build_track_index, since
    anchor keys come from `tracks` while keys/embs come from `clap_tracks`.
    """
    exact, lib = _emb_key_index(keys)
    out = []
    for k in anchor.get("matched_keys") or []:
        idx = _key_to_emb_idx(exact, lib, k)
        if idx is not None and idx not in out:
            out.append(idx)
    return out


def select_playlist(con, keys, embs, q, *, minutes=None, max_per_artist=None,
                    bpm_pred=None, lufs_max=None, exclude_genre=None,
                    exclude_artist=None, year_pred=None, anchor=None, warn=None):
    """Greedy diversity playlist from a normalized text-query embedding.

    Returns (selected, notes): selected is [(idx, cos, row, dur_s)] and notes
    flags caveats ("ru_rap_heuristic", "assumed_default_dur"). This is the
    single implementation shared by the CLI (`playlist`) and the HTTP API.

    year_pred: optional year-window predicate (build_year_pred). When set, a
    candidate is dropped if its year is unknown or outside the window. When
    None (default), behavior is EXACTLY as before.

    anchor: optional dict from resolve_anchor. When set, candidates are ranked
    by similarity to the anchor (its embedding for a track, the centroid of the
    artist's tracks for an artist) instead of cos(text query); the anchor artist
    gets same_artist_boost and a raised per-artist limit. None => unchanged.
    """
    if minutes is None:
        minutes = CONFIG["playlist"]["default_minutes"]
    if max_per_artist is None:
        max_per_artist = CONFIG["playlist"]["max_per_artist"]
    sims = embs @ q if q is not None else np.zeros(len(keys), dtype=embs.dtype)
    order = np.argsort(sims)[::-1]

    # Prefetch every track row once; the candidate loop below resolves each
    # (root, relpath) from this index instead of one LIKE-scan per candidate.
    track_exact, track_lib = build_track_index(con)

    # The optional year index is a SEPARATE read-only pass (year is not in
    # feat_cols). Only built when a year filter is actually active.
    year_exact = year_lib = None
    if year_pred is not None:
        year_exact, year_lib = build_year_index(con)

    # Optional artist/track anchor: rank by similarity to the anchor instead of
    # the text query. Disabled -> base_scores stays None (exact old behavior).
    acfg = _anchor_cfg()
    base_scores = None
    anchor_skip = set()
    anchor_artist_norm = None
    anchor_boost = 0.0
    anchor_max = max_per_artist
    if anchor and acfg.get("enabled", True):
        a_idxs = _anchor_emb_indices(anchor, keys)
        if a_idxs:
            vec = embs[a_idxs].mean(axis=0)
            vec = vec / (np.linalg.norm(vec) + 1e-9)
            base_scores = embs @ vec
            order = np.argsort(base_scores)[::-1]
            anchor_boost = float(acfg.get("same_artist_boost", 0.0))
            anchor_max = max(int(acfg.get("max_per_artist", max_per_artist)),
                             max_per_artist)
            if anchor.get("type") == "artist":
                anchor_artist_norm = anchor.get("value")
            else:
                # track anchor: exclude the anchor and its near-duplicate rips.
                anchor_artist_norm = anchor.get("artist_norm")
                dup = CONFIG["playlist"]["dup_cosine"]
                anchor_skip = set(int(j) for j in np.where(base_scores > dup)[0])
                anchor_skip.update(a_idxs)

    # Special case: excluding "русский рэп"/"russian rap" is a HEURISTIC
    # (genre_top in {Cloud Rap, Trap, Gangsta, Grime} AND Cyrillic in artist) -
    # warn honestly, it WILL have false positives/negatives.
    ru_rap = False
    excludes = []
    for ex in (exclude_genre, exclude_artist):
        if not ex:
            continue
        # NB: compare norm() vs norm() - NFKD decomposes й into и+U+0306,
        # so a raw literal "русскийрэп" would NEVER match norm("русский рэп").
        if norm(ex) in (norm("русский рэп"), norm("russian rap")):
            ru_rap = True
        else:
            excludes.append(ex.lower())
    notes = {"ru_rap_heuristic": ru_rap, "assumed_default_dur": False}
    if ru_rap and warn:
        warn("WARNING: 'русский рэп' exclusion is a HEURISTIC: drops genre_top in "
             f"{sorted(RUSSIAN_RAP_GENRES)} when the artist name contains Cyrillic. "
             "Expect false positives/negatives.")

    cands = []
    for i in order:
        if anchor_skip and int(i) in anchor_skip:
            continue
        row = track_row_from_index(track_exact, track_lib, *keys[i])
        _root, _relpath, artist, _title, bpm, _kk, _ks, genre, lufs, _dance, _dur = row
        # genre_top is Discogs400 "Main---Sub" (e.g. "Hip Hop---Trap"); the
        # rap set holds bare subgenre names, so match on the Sub part.
        if ru_rap and (genre or "").split("---")[-1].strip() in RUSSIAN_RAP_GENRES \
                and CYRILLIC_RE.search(artist or ""):
            continue
        if any(ex in (genre or "").lower() or ex in (artist or "").lower() for ex in excludes):
            continue
        if bpm_pred is not None and not bpm_pred(bpm):
            continue
        if lufs_max is not None and (lufs is None or lufs > lufs_max):
            continue
        # Year (era) filter: unknown years are dropped when a filter is active.
        if year_pred is not None and not year_pred(
                year_from_index(year_exact, year_lib, *keys[i])):
            continue
        cos = float(base_scores[i]) if base_scores is not None else float(sims[i])
        score = cos
        if anchor_artist_norm and normalize_text(artist) == anchor_artist_norm:
            score += anchor_boost
        cands.append((i, score, cos, row))
    if base_scores is not None:
        cands.sort(key=lambda t: t[1], reverse=True)

    # Greedy diversity selection: cap per-artist, and reject candidates too
    # close (cosine > 0.92) to anything already selected.
    artist_count = {}
    selected = []  # (idx, cos, row, dur_s)
    # Preallocated selected-embedding matrix: avoids np.stack() every iteration.
    # Same values/order as the old list-then-stack, so dup results are identical.
    sel_mat = np.empty((len(cands), embs.shape[1]), dtype=embs.dtype)
    sel_n = 0
    total = 0.0
    target = minutes * 60.0
    for i, _score, cos, row in cands:
        if total >= target:
            break
        artist = row[2] or "?"
        # Anchor artist gets a raised per-artist cap so its playlist dominates.
        limit = (anchor_max
                 if (anchor_artist_norm
                     and normalize_text(artist) == anchor_artist_norm)
                 else max_per_artist)
        if artist_count.get(artist, 0) >= limit:
            continue
        if sel_n and float(np.max(sel_mat[:sel_n] @ embs[i])) > CONFIG["playlist"]["dup_cosine"]:
            continue
        dur = row[10]
        if dur is None:
            dur = ffprobe_duration(abs_mac_path(keys[i][0], keys[i][1]))
            if dur is None:
                dur = DEFAULT_DURATION_S
                notes["assumed_default_dur"] = True
        selected.append((i, cos, row, float(dur)))
        sel_mat[sel_n] = embs[i]
        sel_n += 1
        artist_count[artist] = artist_count.get(artist, 0) + 1
        total += float(dur)
    return selected, notes


def cmd_playlist(con, args):
    import torch
    import laion_clap

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = laion_clap.CLAP_Module(enable_fusion=False, device=device, amodel="HTSAT-base")
    model.load_ckpt(args.ckpt, verbose=False)
    q = model.get_text_embedding([translate_query(args.query, enabled=not getattr(args, "no_translate", False))])[0]
    q = q / (np.linalg.norm(q) + 1e-9)

    keys, embs, _ = load(con, "clap_tracks", "clap_emb")

    bpm_pred = None
    if args.bpm:
        bpm_lo, bpm_hi = parse_range(args.bpm)
        bpm_pred = build_bpm_pred(lo=bpm_lo, hi=bpm_hi)

    selected, notes = select_playlist(
        con, keys, embs, q,
        minutes=args.minutes, max_per_artist=args.max_per_artist,
        bpm_pred=bpm_pred, lufs_max=args.lufs,
        exclude_genre=args.exclude_genre, exclude_artist=args.exclude_artist,
        warn=lambda m: print(m, file=sys.stderr),
    )
    if notes.get("assumed_default_dur"):
        print(f"NOTE: duration unavailable for some tracks - assuming "
              f"{DEFAULT_DURATION_S:.0f}s each.", file=sys.stderr)
    if not selected:
        print("nothing selected after filters", file=sys.stderr)
        return 1

    total = sum(dur for _i, _cos, _row, dur in selected)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("#EXTM3U\n")
            for i, cos, row, dur in selected:
                f.write(f"#EXTINF:{int(round(dur))},"
                        f"{row[2] or '?'} - {row[3] or os.path.basename(row[1])}\n")
                f.write(abs_mac_path(keys[i][0], keys[i][1]) + "\n")
        print(f"wrote {args.out} ({len(selected)} tracks, {total / 60.0:.1f} min)")

    print(f"{'#':>3}  {'artist - title':<50}  {'genre':<14}  {'bpm':>6}  {'cos%':>6}  {'cum min':>8}")
    cum = 0.0
    for n, (i, cos, row, dur) in enumerate(selected, 1):
        cum += dur
        name = f"{row[2] or '?'} - {row[3] or os.path.basename(row[1])}"
        print(f"{n:>3}  {name[:50]:<50}  {(row[7] or '?')[:14]:<14}  "
              f"{row[4] if row[4] is not None else '?':>6}  {cos * 100:>5.1f}%  {cum / 60.0:>8.1f}")
    return 0


# ---------------------------------------------------------------------------
# bridge (spec §3)
# ---------------------------------------------------------------------------

def cmd_bridge(con, args):
    if args.steps < 2:
        print("--steps must be >= 2", file=sys.stderr)
        return 1
    keys, embs, _ = load(con, "clap_tracks", "clap_emb")
    ia, ka = pick_track(keys, embs, args.trackA)
    if ia is None:
        return 1
    ib, kb = pick_track(keys, embs, args.trackB)
    if ib is None:
        return 1
    eA, eB = embs[ia], embs[ib]

    used = set()
    prev = None
    print(f"bridge: {ka[1]}  ->  {kb[1]}  ({args.steps} steps)")
    for step in range(args.steps):
        t = step / (args.steps - 1)
        e = (1.0 - t) * eA + t * eB
        e = e / (np.linalg.norm(e) + 1e-9)
        cos_e = embs @ e
        order = np.argsort(cos_e)[::-1]
        # Endpoints are always A and B; intermediate steps take the nearest
        # unused track that is NOT a near-duplicate (cos > 0.97) of anything
        # already played - otherwise the bridge collapses onto several rips
        # of the same song (YM single vs MusicCollection album rip).
        if step == 0:
            pick = ia
        elif step == args.steps - 1:
            pick = ib if ib not in used else next(
                int(j) for j in order if int(j) not in used)
        else:
            pick = None
            for j in order:
                j = int(j)
                if j in used:
                    continue
                if used and float(np.max(embs[list(used)] @ embs[j])) > 0.97:
                    continue
                pick = j
                break
            if pick is None:
                pick = next(int(j) for j in order if int(j) not in used)
        used.add(pick)
        row = track_row_or_stub(con, *keys[pick])
        step_cos = float(cos_e[pick])
        line = f"{step:>2}  t={t:.2f}  {step_cos * 100:5.1f}%  {os.path.basename(keys[pick][1])}"
        if prev is not None:
            cc = float(embs[pick] @ embs[prev])
            mark = "" if cc > 0.7 else "  <-- JUMP (<0.7)"
            line += f"   [step-to-step {cc * 100:5.1f}%{mark}]"
        print(line)
        print(f"      artist={row[2] or '?'} | genre={row[7] or '?'} | bpm={row[4] if row[4] is not None else '?'}")
        prev = pick
    return 0


# ---------------------------------------------------------------------------
# dupes (spec §4)
# ---------------------------------------------------------------------------

def cmd_dupes(con, args):
    keys, embs, _ = load(con, "clap_tracks", "clap_emb")
    n = len(keys)
    print(f"scanning {n} embeddings (chunked cosine, threshold={args.threshold})")

    # Titles from tracks by (root, relpath) - via fetch_track (JOIN quirk safe);
    # fall back to relpath stem when no tracks row exists.
    titles = []
    for root, relpath in keys:
        row = fetch_track(con, root, relpath)
        titles.append(title_of_row(row if row is not None
                                   else (root, relpath, "", "", None, None, None, None,
                                         None, None, None)))
    nt = [norm_title(t) for t in titles]

    CHUNK = 500
    pairs = []
    for i0 in range(0, n, CHUNK):
        chunk = embs[i0:i0 + CHUNK]
        sims = chunk @ embs.T  # (chunk, n)
        for li in range(chunk.shape[0]):
            gi = i0 + li
            # vectorized scan of the upper-triangle part of this row
            row = sims[li, gi + 1:]
            above = np.nonzero(row > args.threshold)[0]
            for off in above:
                gj = gi + 1 + int(off)
                if nt[gi] and nt[gi] == nt[gj]:
                    pairs.append((gi, gj, float(row[off])))

    pairs.sort(key=lambda p: -p[2])
    if not pairs:
        print("no duplicate pairs found")
        return 0
    print(f"{len(pairs)} pairs above threshold with matching normalized titles:")
    for gi, gj, c in pairs[: args.top]:
        la, lb = label_of(track_row_or_stub(con, *keys[gi])), label_of(track_row_or_stub(con, *keys[gj]))
        print(f"{c * 100:6.2f}%  {os.path.basename(keys[gi][1])}"
              + (f"  [{la}]" if la else ""))
        print(f"        {os.path.basename(keys[gj][1])}"
              + (f"  [{lb}]" if lb else ""))
    if len(pairs) > args.top:
        print(f"... {len(pairs) - args.top} more pairs (use --top to raise the limit)")
    return 0


# ---------------------------------------------------------------------------
# anomalies (spec §5)
# ---------------------------------------------------------------------------

def cmd_anomalies(con, args):
    from collections import Counter
    from sklearn.cluster import KMeans

    keys, embs, _ = load(con, "clap_tracks", "clap_emb")  # Xn: 512-d, L2-normalized
    n = len(keys)
    print(f"k-means k=20 on {n} embeddings (random_state=42, as in make_html_map.py)")
    km = KMeans(n_clusters=20, n_init=10, random_state=42).fit(embs)
    labels = km.labels_
    centroids = km.cluster_centers_

    # One pass over the library for genres (JOIN-quirk-safe fetch_track),
    # then per-cluster dominant genre via Counter - no per-cluster SQL scans.
    genres = []
    for root, relpath in keys:
        row = fetch_track(con, root, relpath)
        genres.append(row[7] if row is not None else None)
    per_cluster = [Counter() for _ in range(20)]
    for g, lab in zip(genres, labels):
        if g:
            per_cluster[int(lab)][g] += 1
    dominant = [c.most_common(1)[0][0] if c else None for c in per_cluster]

    # Cosine of every track to its own centroid, vectorized.
    cent_n = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9)
    cos_all = np.einsum("ij,ij->i", embs, cent_n[labels])

    # Tracks whose genre differs from the cluster dominant AND that sit far
    # from the cluster centroid: hybrid candidates / possible tag issues -
    # NOT errors (e.g. Nirvana "Something In The Way" in an indie cluster).
    hits = []
    for i in range(n):
        g = genres[i]
        dom = dominant[int(labels[i])]
        if not g or dom is None or g == dom:
            continue
        cos = float(cos_all[i])
        if cos < args.min_cos:
            hits.append((i, g, dom, cos))

    hits.sort(key=lambda h: h[3])
    if not hits:
        print("no anomalies found")
        return 0
    shown = hits[: args.top]
    print(f"{len(hits)} tracks: genre differs from cluster dominant AND "
          f"cosine-to-centroid < {args.min_cos} - hybrid candidates / possible tag issues:")
    print(f"{'track':<60}  {'its genre':<14}  {'cluster genre':<14}  {'cos':>6}")
    for i, g, dom, cos in shown:
        name = os.path.basename(keys[i][1])
        print(f"{name[:60]:<60}  {(g or '?')[:14]:<14}  {dom[:14]:<14}  {cos:>6.3f}")
    if len(hits) > len(shown):
        print(f"... {len(hits) - len(shown)} more (use --top to raise the limit)")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="/data/music_things/reco/reco.db")
    ap.add_argument("--ckpt", default="/home/user/clap-ckpt/music_audioset_epoch_15_esc_90.14.pt")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("similar")
    p.add_argument("track")
    p.add_argument("--top", type=int, default=20)

    p = sub.add_parser("text")
    p.add_argument("query")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--no-translate", dest="no_translate", action="store_true",
                   help="do not auto-translate Cyrillic queries to English")

    p = sub.add_parser("info")
    p.add_argument("track")

    p = sub.add_parser("filter")
    p.add_argument("--bpm", nargs=2, type=float, metavar=("LO", "HI"))
    p.add_argument("--key")
    p.add_argument("--genre")
    p.add_argument("--artist")
    p.add_argument("--top", type=int, default=50)

    p = sub.add_parser("hybrid")
    p.add_argument("track")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--bpm", metavar="A-B")
    p.add_argument("--lufs", type=float, metavar="MAX")
    p.add_argument("--danceability", metavar="A-B")
    p.add_argument("--key", metavar="minor|major|NOTE")
    p.add_argument("--calmer", action="store_true")
    p.add_argument("--harder", action="store_true")
    p.add_argument("--exclude-genre", dest="exclude_genre")
    p.add_argument("--exclude-artist", dest="exclude_artist")

    p = sub.add_parser("playlist")
    p.add_argument("query")
    p.add_argument("--minutes", type=float,
                   default=CONFIG["playlist"]["default_minutes"])
    p.add_argument("--no-translate", dest="no_translate", action="store_true",
                   help="do not auto-translate Cyrillic queries to English")
    p.add_argument("--max-per-artist", dest="max_per_artist", type=int,
                   default=int(CONFIG["playlist"]["max_per_artist"]))
    p.add_argument("--exclude-genre", dest="exclude_genre")
    p.add_argument("--exclude-artist", dest="exclude_artist")
    p.add_argument("--bpm", metavar="A-B")
    p.add_argument("--lufs", type=float, metavar="MAX")
    p.add_argument("--out", metavar="PATH")

    p = sub.add_parser("bridge")
    p.add_argument("trackA")
    p.add_argument("trackB")
    p.add_argument("--steps", type=int, default=12)

    p = sub.add_parser("dupes")
    p.add_argument("--threshold", type=float, default=0.95)
    p.add_argument("--top", type=int, default=100)

    p = sub.add_parser("anomalies")
    p.add_argument("--min-cos", dest="min_cos", type=float, default=0.5)
    p.add_argument("--top", type=int, default=100)

    args = ap.parse_args()
    con = sqlite3.connect(args.db)
    rc = {"similar": cmd_similar, "text": cmd_text, "info": cmd_info, "filter": cmd_filter,
          "hybrid": cmd_hybrid, "playlist": cmd_playlist, "bridge": cmd_bridge,
          "dupes": cmd_dupes, "anomalies": cmd_anomalies}[args.cmd](con, args)
    sys.exit(rc)


if __name__ == "__main__":
    main()