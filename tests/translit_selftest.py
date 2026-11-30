#!/usr/bin/env python3
"""translit_selftest.py — pure self-check for query2 cross-script matching.

Covers the transliteration helpers (translit_ru_to_lat / translit_lat_to_ru /
translit_norm), the query-variant generator, and cross-script anchor resolution
over an in-memory SQLite mini-library. query2 imports numpy at module import;
if numpy is absent locally we stub it (query2 only uses numpy inside functions,
never at import time), so the PURE logic runs without installing torch/numpy/
fastapi.

Run:  python tests/translit_selftest.py
Exit: 0 on success, 1 on failure.
"""
import importlib.util
import os
import sqlite3
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
# Repo layout: <root>/engine/query2.py ; Pi flat deploy: <root>/query2.py.
_QUERY2_CANDIDATES = [
    os.path.join(ROOT, "engine", "query2.py"),
    os.path.join(ROOT, "query2.py"),
]
QUERY2_PATH = next((p for p in _QUERY2_CANDIDATES if os.path.exists(p)),
                   _QUERY2_CANDIDATES[0])
PI = os.path.dirname(QUERY2_PATH)
ROOT_LABEL = "/Volumes/MUSIC/YandexMusic"

# Mini-library mirroring the real "автофлешка/Дискотека Авария/" case: the
# artist is tagged in LATIN while the query will be Cyrillic (and vice versa).
LIBRARY = [
    ("Diskoteka Avariya", "Танцуй за меня"),
    ("Diskoteka Avariya", "Ty Zvoni"),
    ("Nirvana", "Smells Like Teen Spirit"),
    ("Ласковый Май", "Белые розы"),
]

# Live case: the tags are MOJIBAKE (UTF-8 bytes decoded as cp1251) but the
# RELPATH is still correct Cyrillic. Anchor resolution sees only artist/title,
# so this row is invisible to it; the literal (artist/title/path) matcher must
# catch it via the relpath. The second row proves a clean Latin basename works.
MOJIBAKE_ARTIST = "Äèñêîòåêà Àâàðèÿ"
MOJIBAKE_TITLE = "Òðóáà çîâ¸ò!"
SPECIAL = [
    ("автофлешка/Дискотека Авария/Diskoteka Avariya - Truba Zovet.mp3",
     MOJIBAKE_ARTIST, MOJIBAKE_TITLE),
    ("music/Diskoteka Avariya - Truba Zovet.mp3",
     "Some Artist", "Truba Zovet"),
]
MOJIBAKE_RELPATH = SPECIAL[0][0]
CLEAN_LATIN_RELPATH = SPECIAL[1][0]

RU_TO_LAT_CASES = [
    ("авария", "avariya"),
    ("Дискотека Авария", "Diskoteka Avariya"),
    ("ёлка", "elka"),
    ("щука", "shchuka"),
    ("юля", "yulya"),
    ("hello авария", "hello avariya"),
    ("", ""),
]

LAT_TO_RU_CASES = [
    ("avariya", "авария"),                 # "ya" digraph -> я, not й+а
    ("Diskoteka Avariya", "Дискотека Авария"),
    ("shchuka", "щука"),
    ("yulya", "юля"),
    ("hello", "хелло"),
    ("", ""),
]

TRANSLIT_NORM_CASES = [
    ("авария", "avariya"),                 # Cyrillic -> norm(ru->lat)
    ("Avariya", "авария"),                 # Latin -> norm(lat->ru)
    ("Дискотека Авария", "diskotekaavariya"),
    ("Diskoteka Avariya", "дискотекаавария"),
]

# (query, subset of normalized forms that MUST appear)
VARIANT_CASES = [
    ("авария", {"авария", "avariya"}),
    ("avariya", {"avariya", "авария"}),
    ("дискотека авария", {"дискотека авария", "diskoteka avariya"}),
]

# (query, expected type, relpaths that MUST be in matched_keys)
CROSS_SCRIPT_POSITIVES = [
    ("авария", "artist", ["lib/000.flac", "lib/001.flac"]),
    ("avariya", "artist", ["lib/000.flac", "lib/001.flac"]),
    ("дискотека авария", "artist", ["lib/000.flac", "lib/001.flac"]),
    ("diskoteka avariya", "artist", ["lib/000.flac", "lib/001.flac"]),
    ("laskovyy may", "artist", ["lib/003.flac"]),
    ("Ласковый Май", "artist", ["lib/003.flac"]),
    ("Nirvana - Smells Like Teen Spirit", "track", ["lib/002.flac"]),
]

NEGATIVES = [
    "trap music",
    "classical music",
    "музыка для бега",
    "2000s russian pop",
]

# (query, relpaths that MUST be present in the literal union)
LITERAL_CASES = [
    ("авария", [MOJIBAKE_RELPATH]),
    ("avariya", [MOJIBAKE_RELPATH]),
    ("авария", [CLEAN_LATIN_RELPATH]),
    ("avariya", [CLEAN_LATIN_RELPATH]),
    ("дискотека авария", [MOJIBAKE_RELPATH, CLEAN_LATIN_RELPATH]),
]


def _load_query2():
    """Import query2 normally, else via source isolation with a numpy stub."""
    if PI not in sys.path:
        sys.path.insert(0, PI)
    try:
        import query2  # noqa: F401
        return query2, "normal import"
    except Exception as exc:  # noqa: BLE001 - likely missing numpy
        first = repr(exc)
        sys.modules.pop("query2", None)
        if "numpy" not in sys.modules:
            try:
                import numpy  # noqa: F401
            except Exception:
                sys.modules["numpy"] = types.ModuleType("numpy")
        spec = importlib.util.spec_from_file_location("query2", QUERY2_PATH)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["query2"] = mod
        spec.loader.exec_module(mod)
        return mod, f"source isolation (first import failed: {first})"


def _build_library():
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE tracks (root TEXT, relpath TEXT, artist TEXT, title TEXT)")
    rows = [(ROOT_LABEL, f"lib/{i:03d}.flac", a, t)
            for i, (a, t) in enumerate(LIBRARY)]
    rows += [(ROOT_LABEL, rel, a, t) for rel, a, t in SPECIAL]
    con.executemany(
        "INSERT INTO tracks (root, relpath, artist, title) VALUES (?,?,?,?)",
        rows,
    )
    return con


def _relpaths(index, res):
    return [k[1] for k in (res or {}).get("matched_keys") or []]


def main():
    # Mojibake/label text may contain characters the Windows console codepage
    # cannot encode; never let diagnostics crash the test run.
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except Exception:
        pass
    query2, how = _load_query2()
    print(f"[translit_selftest] loaded query2 via: {how}")
    failures = []
    total = 0

    def check(label, ok, detail=""):
        nonlocal total
        total += 1
        if not ok:
            failures.append(f"{label}: {detail}")
        print(f"  {'ok ' if ok else 'FAIL'} {label}")

    # 1) translit_ru_to_lat
    for src, want in RU_TO_LAT_CASES:
        got = query2.translit_ru_to_lat(src)
        check(f"ru->lat {src!r}", got == want, f"got {got!r} != {want!r}")

    # 2) translit_lat_to_ru
    for src, want in LAT_TO_RU_CASES:
        got = query2.translit_lat_to_ru(src)
        check(f"lat->ru {src!r}", got == want, f"got {got!r} != {want!r}")

    # 3) translit_norm
    for src, want in TRANSLIT_NORM_CASES:
        got = query2.translit_norm(src)
        check(f"translit_norm {src!r}", got == want, f"got {got!r} != {want!r}")

    # 4) query variants
    for src, must in VARIANT_CASES:
        got = set(query2.anchor_query_variants(src))
        ok = must <= got
        check(f"variants {src!r}", ok, f"missing {must - got!r} in {sorted(got)!r}")

    # 5) build_anchor_index keeps literal index, adds cross-script search
    con = _build_library()
    index = query2.build_anchor_index(con)
    check("literal artist_index intact",
          "diskoteka avariya" in index["artist_index"],
          f"keys={sorted(index['artist_index'])!r}")
    check("translit artist_search populated",
          any("\u0400" <= c <= "\u04ff" for k in index["artist_search"] for c in k),
          f"keys={sorted(index['artist_search'])!r}")

    # 6) cross-script resolution
    for text, expected_type, rels in CROSS_SCRIPT_POSITIVES:
        res = query2.resolve_anchor(text, index=index)
        ok = (res is not None and res.get("type") == expected_type
              and all(r in _relpaths(index, res) for r in rels))
        check(f"resolve {text!r}", ok,
              f"got {None if res is None else (res['type'], res['value'], _relpaths(index, res))!r}, "
              f"want type={expected_type} with {rels!r}")

    # 7) negatives stay unresolved (genre/mood/era phrases)
    for text in NEGATIVES:
        res = query2.resolve_anchor(text, index=index)
        check(f"negative {text!r}", res is None, f"got {res!r}")

    # 8) literal (artist/title/path) matching: mojibake tags + correct relpath
    lit = query2.build_literal_index(con)
    lit_relpaths = {k[0][1] for k in lit}
    check("literal index has special rows",
          {MOJIBAKE_RELPATH, CLEAN_LATIN_RELPATH} <= lit_relpaths,
          f"keys={sorted(lit_relpaths)!r}")
    for text, rels in LITERAL_CASES:
        got = [k[1] for k in query2.literal_match_keys(text, lit)]
        ok = all(r in got for r in rels)
        check(f"literal {text!r}", ok, f"got {got!r}, want {rels!r}")

    # the mojibake track must be in the union for BOTH scripts
    for text in ("авария", "avariya"):
        got = [k[1] for k in query2.literal_match_keys(text, lit)]
        check(f"literal union {text!r} includes mojibake track",
              MOJIBAKE_RELPATH in got, f"got {got!r}")

    # backward-compat: a non-literal phrase yields an empty literal set
    check("literal no-match 'trap music'",
          query2.literal_match_keys("trap music", lit) == [],
          f"got {query2.literal_match_keys('trap music', lit)!r}")

    con.close()
    if failures:
        print(f"[translit_selftest] FAILED {len(failures)}/{total}")
        for f in failures:
            print("  -", f)
        return 1
    print(f"[translit_selftest] PASSED {total}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
