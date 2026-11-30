#!/usr/bin/env python3
"""era_selftest.py — local self-check for query2.parse_era (no heavy deps).

Loads pi/query2.py, validating parse_era against the spec table. query2 imports
numpy at module import; if numpy is unavailable locally we stub it (query2 only
uses numpy inside functions, never at import time), so the PURE parse_era logic
can still be exercised without pip-installing anything.

Run:  python tests/era_selftest.py
Exit: 0 on success, 1 on any failed assertion.
"""
import importlib.util
import os
import sqlite3
import sys
import types
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PI = os.path.join(ROOT, "engine")
QUERY2_PATH = os.path.join(PI, "query2.py")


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


CASES = [
    ("дай на два часа песен для вечеринки 50+", (1975, 1995)),
    ("музыка 90-х", (1990, 1999)),
    ("2000s russian pop", (2000, 2009)),
    ("ретро хиты", (1975, 1999)),
    ("новинки 2024", (2020, 2100)),
    ("трэп 2015-2020", (2015, 2020)),
    ("170 bpm бег", (None, None)),
    # extra edge cases
    ("1985–1995 disco", (1985, 1995)),
    ("1985—1995 disco", (1985, 1995)),
    ("1985 - 1995 disco", (1985, 1995)),
    ("2000-х хиты", (2000, 2009)),
    ("80-х", (1980, 1989)),
    ("70-е", (1970, 1979)),
    ("nineties", (1990, 1999)),
    ("восьмидесятые", (1980, 1989)),
    ("для старшего поколения", (1975, 1995)),
    ("oldies", (1975, 1999)),
    ("renew the playlist", (None, None)),
    ("за 5000 треков", (None, None)),
]


def check_year_index(query2):
    """build_year_index / year_from_index / build_year_pred on an in-memory DB."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE tracks (root TEXT, relpath TEXT, year)")
    # exact key (NFC), NULL-year row, and a row whose relpath is NFD-decomposed
    nfc_rel = unicodedata.normalize("NFC", "A/й.flac")
    nfd_rel = unicodedata.normalize("NFD", "A/й.flac")
    con.executemany(
        "INSERT INTO tracks (root, relpath, year) VALUES (?,?,?)",
        [
            ("/Volumes/MUSIC/YandexMusic", "a/b.flac", 1995),
            ("/Volumes/MUSIC/YandexMusic", "a/none.flac", None),
            ("/data/Music/YandexMusic", nfd_rel, 2003),
        ],
    )
    exact, lib = query2.build_year_index(con)

    def y(root, rel):
        return query2.year_from_index(exact, lib, root, rel)

    # exact lookup
    assert y("/Volumes/MUSIC/YandexMusic", "a/b.flac") == 1995
    # NULL year skipped -> unknown
    assert y("/Volumes/MUSIC/YandexMusic", "a/none.flac") is None
    # library-substring fallback across differing roots + NFC normalization
    assert y("/data/Music/YandexMusic", nfc_rel) == 2003
    # unknown relpath -> None
    assert y("/Volumes/MUSIC/YandexMusic", "nope.flac") is None
    # predicate integration
    p = query2.build_year_pred(*query2.parse_era("90-х"))
    assert p and p(y("/Volumes/MUSIC/YandexMusic", "a/b.flac"))
    assert not p(y("/data/Music/YandexMusic", nfc_rel))
    assert not p(None)
    con.close()
    print("  ok  build_year_index/year_from_index/pred integration")


def main():
    query2, how = _load_query2()
    print(f"[era_selftest] loaded query2 via: {how}")
    print(f"[era_selftest] CONFIG era block present: "
          f"{isinstance(query2.CONFIG.get('era'), dict)}")
    parse_era = query2.parse_era

    failed = 0
    for text, expected in CASES:
        got = parse_era(text)
        ok = got == expected
        if not ok:
            failed += 1
        print(f"  {'ok ' if ok else 'FAIL'} {text!r} -> {got} "
              f"(expected {expected})")

    # build_year_pred contract (pure, no DB).
    p = query2.build_year_pred(1990, 1999)
    assert p is not None and p(1990) and p(1999) and not p(1989) and not p(None)
    assert query2.build_year_pred(None, None) is None
    print("  ok  build_year_pred window + None contract")

    try:
        check_year_index(query2)
    except Exception as exc:  # noqa: BLE001
        failed += 1
        print(f"  FAIL year index check: {exc!r}")

    if failed:
        print(f"[era_selftest] FAILED: {failed} case(s)")
        return 1
    print(f"[era_selftest] PASSED: {len(CASES)} case(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
