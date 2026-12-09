#!/usr/bin/env python
"""
extract_clap.py - walk music library, compute LAION CLAP music 512-d embeddings,
store in SQLite (table clap_tracks).

Uses music_audioset_epoch_15_esc_90.14.pt checkpoint (non-fusion, HTSAT-base).
Deterministic: instead of the library's random 10s crop, extracts up to 3 fixed
windows (start / middle / end, exactly 480000 samples @48kHz) and averages the
embeddings.

Idempotent: skips tracks already embedded with same size+mtime.
"""
import argparse
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import unicodedata
from datetime import datetime, timezone

import numpy as np
import librosa
import torch

# Pi/Linux: ffmpeg is at /usr/bin/ffmpeg; allow override via $FFMPEG.
FFMPEG = os.environ.get("FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"

AUDIO_EXTS = {".flac", ".mp3", ".m4a", ".ogg", ".wav", ".aiff", ".opus"}
SR = 48000
WIN = 480000  # 10 s @ 48 kHz


def make_db(db_path):
    con = sqlite3.connect(db_path)
    con.execute("""CREATE TABLE IF NOT EXISTS clap_tracks(
        root TEXT,
        relpath TEXT,
        size INTEGER,
        mtime REAL,
        clap_emb BLOB,
        analyzed_at TEXT,
        PRIMARY KEY(root, relpath)
    )""")
    con.execute("""CREATE TABLE IF NOT EXISTS errors(
        relpath TEXT, stage TEXT, error TEXT, at TEXT
    )""")
    con.commit()
    return con


def pick_windows(audio):
    """Deterministic 10s windows: start, middle, end (deduped)."""
    n = len(audio)
    if n <= WIN:
        return [audio]
    windows = []
    starts = [0, (n - WIN) // 2, n - WIN]
    for s in sorted(set(starts)):
        w = audio[s : s + WIN]
        if len(w) == WIN and (not windows or not np.array_equal(w, windows[-1])):
            windows.append(w)
    return windows


def quantize(audio):
    """int16 roundtrip, matching laion_clap's filelist path."""
    i16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    return i16.astype(np.float32) / 32767.0


def load_audio(path):
    """librosa first; ffmpeg fallback (mp3s with >64KB ID3 tags break mpg123)."""
    try:
        audio, _ = librosa.load(path, sr=SR, mono=True)
        if len(audio) >= SR:
            return audio
    except Exception:
        pass
    fd, tmppath = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(
            [FFMPEG, "-y", "-loglevel", "error", "-i", path,
             "-ac", "1", "-ar", str(SR), "-f", "wav", tmppath],
            check=True, capture_output=True,
        )
        audio, _ = librosa.load(tmppath, sr=SR, mono=True)
        return audio
    finally:
        os.unlink(tmppath)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--logical-roots", nargs="+", default=None,
                    help="optional parallel list of root labels to store in DB")
    ap.add_argument("--ckpt", required=True, help="path to music_audioset ckpt .pt")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--progress-every", type=int, default=20)
    ap.add_argument("--exclude-dirs", nargs="*", default=[],
                    help="directory prefixes pruned during os.walk")
    ap.add_argument("--force", action="store_true",
                    help="ignore size-based skip and recompute every file")
    args = ap.parse_args()

    if args.device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        device = args.device
    print(f"device={device}", flush=True)

    import laion_clap
    model = laion_clap.CLAP_Module(enable_fusion=False, device=device, amodel="HTSAT-base")
    model.load_ckpt(args.ckpt)
    model.model.eval()

    con = make_db(args.db)

    files = []
    excl = [os.path.abspath(e) for e in args.exclude_dirs]

    def _excluded(root, fp):
        # An exclude only applies when it lies inside the walk root; otherwise
        # (e.g. an ancestor of a library root) it must not prune that root's
        # own subdirectories.
        rab = os.path.abspath(root)
        for e in excl:
            if e == rab or e.startswith(rab + os.sep):
                if fp == e or fp.startswith(e + os.sep):
                    return True
        return False

    label_for = {}
    if args.logical_roots:
        if len(args.logical_roots) != len(args.roots):
            print("ERROR: --logical-roots must parallel --roots", flush=True)
            raise SystemExit(2)
        label_for = {p: l for p, l in zip(args.roots, args.logical_roots)}
    for root in args.roots:
        rlabel = label_for.get(root, root)
        for dirpath, dirs, names in os.walk(root):
            if excl:
                dirs[:] = [
                    d for d in dirs
                    if not _excluded(root, os.path.abspath(os.path.join(dirpath, d)))
                ]
            for n in names:
                if os.path.splitext(n)[1].lower() in AUDIO_EXTS:
                    p = os.path.join(dirpath, n)
                    rel = unicodedata.normalize("NFC", os.path.relpath(p, root))
                    files.append((p, rel, rlabel))
    files.sort()
    print(f"FOUND {len(files)} audio files", flush=True)

    done = skipped = failed = 0
    t0 = time.time()
    for path, relpath, root in files:
        try:
            st_size, st_mtime = os.path.getsize(path), os.path.getmtime(path)
        except OSError:
            continue
        row = con.execute(
            "SELECT size FROM clap_tracks WHERE relpath=? AND root=?",
            (relpath, root),
        ).fetchone()
        if not args.force and row and row[0] == st_size:
            skipped += 1
            continue
        if args.limit and done + failed >= args.limit:
            break
        try:
            audio = load_audio(path)
            if len(audio) < SR:  # < 1 sec
                raise ValueError("too short")
            windows = [quantize(w) for w in pick_windows(audio)]
            with torch.no_grad():
                emb = model.get_audio_embedding_from_data(x=windows, use_tensor=False)
            mean_emb = emb.mean(axis=0).astype(np.float32)
            con.execute(
                """INSERT INTO clap_tracks(root,relpath,size,mtime,clap_emb,analyzed_at)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(root, relpath) DO UPDATE SET
                     size=excluded.size, mtime=excluded.mtime,
                     clap_emb=excluded.clap_emb, analyzed_at=excluded.analyzed_at""",
                (root, relpath, st_size, st_mtime, mean_emb.tobytes(),
                 datetime.now(timezone.utc).isoformat()),
            )
            con.commit()
            done += 1
        except Exception as e:
            failed += 1
            con.execute(
                "INSERT INTO errors VALUES(?,?,?,?)",
                (relpath, "clap", f"{e}", datetime.now(timezone.utc).isoformat()),
            )
            con.commit()
            print(f"ERR {relpath}: {e}", flush=True)
        if done and done % args.progress_every == 0:
            rate = (time.time() - t0) / done
            print(
                f"progress: done={done} skipped={skipped} failed={failed} "
                f"rate={rate:.1f}s/track eta={rate * (len(files) - done - skipped) / 3600:.1f}h",
                flush=True,
            )
    print(
        f"FINISH done={done} skipped={skipped} failed={failed} "
        f"elapsed={(time.time() - t0) / 60:.1f}min",
        flush=True,
    )


if __name__ == "__main__":
    main()
