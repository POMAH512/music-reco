#!/usr/bin/env python3
"""anchor_selftest.py - local self-check for query2 anchor resolution.

Builds an in-memory SQLite mini-library and exercises normalize_text() and
resolve_anchor(). query2 imports numpy at module import; if numpy is absent
locally we stub it (query2 only uses numpy inside functions, never at import
time), so the PURE anchor logic runs without pip-installing anything.

Run:  python tests/anchor_selftest.py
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

# Mini-library. Deliberately includes artist/title names that collide with
# genre/mood/era words (Музыка, Ретро, Trap) to prove the negative cases hold.
LIBRARY = [
    ("Сергей Шнуров", "Мобильник"),
    ("Nirvana", "Smells Like Teen Spirit"),
    ("Нирвана", "Сердце"),
    ("50 Cent", "Wanksta"),
    ("Ласковый Май", "Белые розы"),
    ("Музыка", "Настроение"),
    ("Ретро", "Ностальгия"),
    ("Trap", "Hits"),
]

POSITIVES = [
    ("Сергей Шнуров - Мобильник", "track"),
    ("нирвана", "artist"),
    ("Nirvana", "artist"),
    ("50 Cent - Wanksta", "track"),
    ("ласковый май", "artist"),
]

NEGATIVES = [
    "classical music",
    "trap music",
    "музыка для бега",
    "2000s russian pop",
    "ретро хиты",
    "170 bpm бег",
]

NORMALIZE_CASES = [
    ("  Похожее на  Nirvana!! ", "nirvana"),
    ("как Nirvana", "nirvana"),
    ("Similar to 50 Cent", "50 cent"),
    ("Ёлка - Прованс", "елка прованс"),
    ("  ---  ", ""),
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
    con.executemany(
        "INSERT INTO tracks (root, relpath, artist, title) VALUES (?,?,?,?)",
        [(ROOT_LABEL, f"lib/{i:03d}.flac", a, t)
         for i, (a, t) in enumerate(LIBRARY)],
    )
    return con


def main():
    query2, how = _load_query2()
    print(f"[anchor_selftest] loaded query2 via: {how}")
    con = _build_library()
    index = query2.build_anchor_index(con)
    print(f"[anchor_selftest] anchor index: {len(index['artist_index'])} artists, "
          f"{len(index['title_index'])} titles")

    failures = []
    total = 0

    for text, expected in NORMALIZE_CASES:
        total += 1
        got = query2.normalize_text(text)
        ok = got == expected
        if not ok:
            failures.append(f"normalize_text({text!r}) -> {got!r} != {expected!r}")
        print(f"  {'ok ' if ok else 'FAIL'} normalize {text!r} -> {got!r}")

    for text, expected_type in POSITIVES:
        total += 1
        res = query2.resolve_anchor(text, index=index)
        ok = res is not None and res.get("type") == expected_type
        if not ok:
            failures.append(f"positive {text!r} -> {res!r} (want type={expected_type})")
        print(f"  {'ok ' if ok else 'FAIL'} positive {text!r} -> "
              f"{None if res is None else (res['type'], res['value'])}")

    for text in NEGATIVES:
        total += 1
        res = query2.resolve_anchor(text, index=index)
        ok = res is None
        if not ok:
            failures.append(f"negative {text!r} -> {res!r} (want None)")
        print(f"  {'ok ' if ok else 'FAIL'} negative {text!r} -> {res!r}")

    con.close()
    if failures:
        print(f"[anchor_selftest] FAILED {len(failures)}/{total}")
        for f in failures:
            print("  -", f)
        return 1
    print(f"[anchor_selftest] PASSED {total}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
