#!/usr/bin/env python3
"""tag_encoding_selftest.py — pure stdlib unit test for tag_encoding.repair_tag.

Covers the two exact live mojibake examples (cp1251 bytes mis-decoded as
Latin-1) plus the false-positive negatives that must never change:
genuine Latin, accented Latin (``Björk``), and already-correct Cyrillic.

Pure stdlib only. Run with system python3:
    python3 pi/scripts/tag_encoding_selftest.py
Exit code 0 on success, 1 on failure.
"""
import os
import sys
import unittest

# Locate tag_encoding.py in repo layout (<root>/pi) or flat Pi deploy.
_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.exists(os.path.join(_d, "tag_encoding.py")):
        if _d not in sys.path:
            sys.path.insert(0, _d)
        break
from tag_encoding import repair_tag  # noqa: E402

# Exact live cases (also present in scripts/translit_selftest.py).
MOJIBAKE_ARTIST = "Äèñêîòåêà Àâàðèÿ"      # Дискотека Авария
MOJIBAKE_TITLE = "Òðóáà çîâ¸ò!"           # Труба зовёт!


class RepairTagTest(unittest.TestCase):
    # --- positive: mojibake must be repaired -------------------------------
    def test_artist_mojibake_is_repaired(self):
        self.assertEqual(repair_tag(MOJIBAKE_ARTIST), "Дискотека Авария")

    def test_title_mojibake_is_repaired(self):
        self.assertEqual(repair_tag(MOJIBAKE_TITLE), "Труба зовёт!")

    def test_roundtrip_cp1251_as_latin1(self):
        for ru in ("Дискотека Авария", "Труба зовёт!", "Ласковый Май", "Ёлка"):
            broken = ru.encode("cp1251").decode("latin-1")
            # sanity: the synthetic mojibake differs from the Cyrillic original
            self.assertNotEqual(broken, ru)
            self.assertEqual(repair_tag(broken), ru)

    # --- negative: genuine text must be untouched --------------------------
    def test_genuine_latin_unchanged(self):
        self.assertEqual(repair_tag("Diskoteka Avariya"), "Diskoteka Avariya")

    def test_accented_latin_bjork_unchanged(self):
        self.assertEqual(repair_tag("Björk"), "Björk")

    def test_accented_latin_cafe_unchanged(self):
        # é -> 0xE9 -> cp1251 'й' gives "Cafй" (25% Cyrillic) -> must be rejected
        self.assertEqual(repair_tag("Café"), "Café")

    def test_already_correct_cyrillic_unchanged(self):
        self.assertEqual(repair_tag("Дискотека Авария"), "Дискотека Авария")
        self.assertEqual(repair_tag("Труба зовёт!"), "Труба зовёт!")

    # --- edge cases --------------------------------------------------------
    def test_empty_and_none_unchanged(self):
        self.assertEqual(repair_tag(""), "")
        self.assertIsNone(repair_tag(None))

    def test_mixed_cyrillic_unchanged(self):
        # already contains Cyrillic -> never re-encode
        self.assertEqual(repair_tag("Дискотека Avariya"), "Дискотека Avariya")


if __name__ == "__main__":
    unittest.main(verbosity=2)
