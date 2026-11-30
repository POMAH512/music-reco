#!/usr/bin/env python3
"""repair_mojibake.py — one-time repair of cp1251-as-Latin-1 mojibake in reco.db.

Scans ``tracks.artist`` / ``tracks.title`` / ``tracks.album`` and applies the
guarded ``repair_tag`` transform from ``tag_encoding.py`` (the same helper used
by ``extract_features.py`` at extraction time).

  * default is ``--dry-run``: report only, no writes;
  * ``--apply`` writes the repaired values and, unless ``--no-backup`` is given,
    first makes a timestamped copy of the DB and prints the equivalent cp
    command.

Only artist/title/album are ever touched. ``relpath``, ``clap_tracks`` and all
other tables/columns are left untouched. Pure stdlib (no mutagen/essentia),
so it runs with the system python3 or the Pi venv python.

Usage (on the Pi):
  /opt/music-reco/venv/bin/python repair_mojibake.py \
      --db /data/music_things/reco/reco.db            # dry-run
  /opt/music-reco/venv/bin/python repair_mojibake.py \
      --db /data/music_things/reco/reco.db --apply
"""
import argparse
import datetime as _dt
import os
import shutil
import sqlite3
import sys

# Locate the shared pure module in both repo layout (<root>/pi/tag_encoding.py
# next to <root>/pi/scripts/) and flat Pi deploy (all files in reco_query/).
_HERE = os.path.dirname(os.path.abspath(__file__))
for _d in (_HERE, os.path.dirname(_HERE), os.path.dirname(os.path.dirname(_HERE))):
    if os.path.exists(os.path.join(_d, "tag_encoding.py")):
        if _d not in sys.path:
            sys.path.insert(0, _d)
        break
from tag_encoding import repair_tag  # noqa: E402

DEFAULT_DB = "/data/music_things/reco/reco.db"
FIELDS = ("artist", "title", "album")
SAMPLE_LIMIT = 20


def make_backup(db_path):
    """Copy the DB to ``<db>.bak-YYYYmmdd-HHMMSS``; return the backup path."""
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = f"{db_path}.bak-{stamp}"
    shutil.copy2(db_path, backup)
    return backup


def scan(con):
    """Return (scanned, updates) where updates is [(id, {field: new_value}), ...]."""
    rows = con.execute(
        "SELECT id, artist, title, album FROM tracks"
    ).fetchall()
    updates = []
    for tid, artist, title, album in rows:
        new = {}
        for field, value in zip(FIELDS, (artist, title, album)):
            repaired = repair_tag(value)
            if repaired != value:
                new[field] = repaired
        if new:
            updates.append((tid, new))
    return len(rows), updates


def main():
    ap = argparse.ArgumentParser(
        description="One-time repair of cp1251-as-Latin-1 mojibake in reco.db tracks."
    )
    ap.add_argument("--db", default=DEFAULT_DB, help=f"reco.db path (default: {DEFAULT_DB})")
    ap.add_argument("--dry-run", action="store_true", help="report only (default)")
    ap.add_argument("--apply", action="store_true", help="write repaired values")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the automatic DB backup when using --apply")
    args = ap.parse_args()

    if args.apply and args.dry_run:
        ap.error("--apply and --dry-run are mutually exclusive")
    apply_changes = args.apply and not args.dry_run

    if not os.path.exists(args.db):
        print(f"ERROR: DB not found: {args.db}", flush=True)
        return 2

    if apply_changes and not args.no_backup:
        backup = make_backup(args.db)
        print(f"BACKUP {backup}", flush=True)
        print(f"       (equivalent: cp -- {args.db} {backup})", flush=True)

    con = sqlite3.connect(args.db)
    try:
        scanned, updates = scan(con)
        changed = len(updates)
        skipped = scanned - changed

        for tid, new in updates[:SAMPLE_LIMIT]:
            pretty = ", ".join(f"{k}={v!r}" for k, v in new.items())
            print(f"  id={tid}: {pretty}", flush=True)
        if changed > SAMPLE_LIMIT:
            print(f"  ... and {changed - SAMPLE_LIMIT} more", flush=True)

        if apply_changes:
            for tid, new in updates:
                assignments = ", ".join(f"{k}=?" for k in new)
                con.execute(
                    f"UPDATE tracks SET {assignments} WHERE id=?",
                    (*new.values(), tid),
                )
            con.commit()

        mode = "APPLY" if apply_changes else "DRY-RUN"
        print(
            f"{mode} scanned={scanned} changed={changed} skipped={skipped}",
            flush=True,
        )
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
