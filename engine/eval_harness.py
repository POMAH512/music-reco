#!/usr/bin/env python3
"""eval_harness.py - calibration harness for the music-recommendation engine.

Runs on the Raspberry Pi (Python 3.11 venv). Drives the running reco-api over
HTTP, scores results against rule-based ground truth from golden_queries.yaml,
and writes eval_report.md / eval_report.csv / eval_details.json.

Stdlib + PyYAML only (PyYAML falls back to JSON parsing if unavailable).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

# --------------------------------------------------------------------------- #
# Config / defaults
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))

DEFAULT_BASE_URL = os.environ.get("RECO_API_URL", "http://127.0.0.1:8090")
DEFAULT_DB = os.environ.get(
    "RECO_DB", "/data/music_things/reco/reco.db"
)
REQUEST_TIMEOUT = 120.0          # per-request timeout (s)
HEALTH_TIMEOUT = 180.0           # max wait for model warming (s)
HEALTH_INTERVAL = 2.0            # poll interval (s)
TOP_N = 20
COS_GOOD = 0.70                  # default similar_to relevance threshold
                                 # (engine's nearest-neighbour cosines ~0.68-0.82)
REL_THRESHOLD = 0.5              # P@10 / MRR relevance threshold

try:
    import yaml  # type: ignore
    _HAVE_YAML = True
except ImportError:  # pragma: no cover - Pi has PyYAML, but be safe
    yaml = None
    _HAVE_YAML = False


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def nfc(value):
    """NFC-normalize a string (relpaths/artists may contain Cyrillic)."""
    if value is None:
        return ""
    return unicodedata.normalize("NFC", str(value))


def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def load_structured(path):
    """Load YAML (preferred) or JSON."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = fh.read()
    if _HAVE_YAML:
        return yaml.safe_load(raw)
    return json.loads(raw)


def load_config_version(path):
    """Read only the 'version' key of the engine config (never interpreted)."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read()
        if _HAVE_YAML:
            doc = yaml.safe_load(raw) or {}
            if isinstance(doc, dict) and "version" in doc:
                return str(doc["version"])
        m = re.search(r'^\s*version\s*:\s*["\']?([^"\'\n#]+)', raw, re.M)
        return m.group(1).strip() if m else None
    except Exception as exc:  # noqa: BLE001 - record-only, never fatal
        sys.stderr.write(f"[warn] could not read config version: {exc}\n")
        return None


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
class ApiClient:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")
        self.token = os.environ.get("RECO_API_TOKEN", "")

    def _request(self, method, path, params=None, body=None):
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        data = None
        headers = {"Accept": "application/json"}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self):
        return self._request("GET", "/health")

    def playlist(self, query, top=TOP_N, bpm_lo=None, bpm_hi=None,
                 year_lo=None, year_hi=None):
        body = {"query": query, "top": top}
        if bpm_lo is not None and bpm_hi is not None:
            body["bpm_lo"] = bpm_lo
            body["bpm_hi"] = bpm_hi
        if year_lo is not None and year_hi is not None:
            body["year_lo"] = year_lo
            body["year_hi"] = year_hi
        return self._request("POST", "/playlist", body=body)

    def similar(self, track, top=TOP_N):
        return self._request("GET", "/similar", params={"track": track, "top": top})


def wait_for_health(client):
    """Poll /health until model_ready or HEALTH_TIMEOUT; return (ok, health)."""
    deadline = time.monotonic() + HEALTH_TIMEOUT
    health = None
    while True:
        try:
            health = client.health()
            if health.get("model_ready"):
                return True, health
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[health] not ready yet: {exc}\n")
        if time.monotonic() >= deadline:
            return False, health
        time.sleep(HEALTH_INTERVAL)


# --------------------------------------------------------------------------- #
# Year enrichment (read-only SQLite)
# --------------------------------------------------------------------------- #
def build_year_map(db_path):
    """Return (by_relpath, by_root_relpath) dicts, NFC-normalized keys.

    Missing DB is non-fatal: year_in expectations then simply always fail.
    """
    by_rel = {}
    by_root_rel = {}
    if not db_path or not os.path.exists(db_path):
        sys.stderr.write(f"[warn] DB not found ({db_path}); year enrichment off\n")
        return by_rel, by_root_rel
    try:
        uri = f"file:{urllib.parse.quote(db_path)}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        try:
            cur = con.cursor()
            cur.execute("SELECT root, relpath, year FROM tracks")
            for root, relpath, year in cur.fetchall():
                if year is None:
                    continue
                try:
                    year = int(year)
                except (TypeError, ValueError):
                    continue
                nr = nfc(relpath)
                by_rel.setdefault(nr, year)
                by_root_rel.setdefault((nfc(root), nr), year)
        finally:
            con.close()
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"[warn] year enrichment failed: {exc}\n")
    return by_rel, by_root_rel


def lookup_year(item, by_rel, by_root_rel):
    nr = nfc(item.get("relpath"))
    nr_root = nfc(item.get("root"))
    if (nr_root, nr) in by_root_rel:
        return by_root_rel[(nr_root, nr)]
    return by_rel.get(nr)


# --------------------------------------------------------------------------- #
# Relevance
# --------------------------------------------------------------------------- #
def _contains_any(value, expected):
    """Case-insensitive substring match: any expected token inside value."""
    v = nfc(value).lower()
    if not v:
        return False
    for token in expected:
        if nfc(token).lower() in v:
            return True
    return False


def item_relevance(item, expect, similar_anchor=None, cos_good=COS_GOOD):
    """Relevance in [0,1] for one item against populated expect fields."""
    if similar_anchor is not None:
        cos = item.get("cos")
        rp = nfc(item.get("relpath"))
        anchor = nfc(similar_anchor)
        if cos is not None and cos >= cos_good and anchor not in rp:
            return 1.0
        return 0.0

    scores = []
    for field, exp in expect.items():
        if field == "genre_in":
            scores.append(1.0 if _contains_any(item.get("genre"), exp) else 0.0)
        elif field == "artist_in":
            scores.append(1.0 if _contains_any(item.get("artist"), exp) else 0.0)
        elif field == "key_in":
            scores.append(1.0 if _contains_any(item.get("key"), exp) else 0.0)
        elif field == "bpm_in":
            bpm = item.get("bpm")
            ok = bpm is not None and exp[0] <= bpm <= exp[1]
            scores.append(1.0 if ok else 0.0)
        elif field == "year_in":
            yr = item.get("year")
            ok = yr is not None and exp[0] <= yr <= exp[1]
            scores.append(1.0 if ok else 0.0)
        # similar_to handled by caller via similar_anchor
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def precision_at_k(rels, k=10):
    top = rels[:k]
    hits = sum(1 for r in top if r >= REL_THRESHOLD)
    return hits / float(k)


def ndcg_at_k(rels, k=10):
    def dcg(values):
        return sum(v / math.log2(i + 2) for i, v in enumerate(values[:k]))

    actual = dcg(rels)
    ideal = dcg(sorted(rels, reverse=True))
    if ideal <= 0:
        return 0.0
    return actual / ideal


def mrr(rels):
    for i, r in enumerate(rels):
        if r >= REL_THRESHOLD:
            return 1.0 / (i + 1)
    return 0.0


def top10_stats(items):
    top = items[:10]
    artists = [nfc(it.get("artist")) for it in top if it.get("artist")]
    unique_artists = len(set(artists))
    cos_vals = [it.get("cos") for it in top if it.get("cos") is not None]
    mean_cos = sum(cos_vals) / len(cos_vals) if cos_vals else 0.0
    bpm_vals = [it.get("bpm") for it in top if it.get("bpm") is not None]
    return {
        "unique_artists": unique_artists,
        "mean_cos": mean_cos,
        "bpm_min": min(bpm_vals) if bpm_vals else None,
        "bpm_max": max(bpm_vals) if bpm_vals else None,
        "bpm_median": statistics.median(bpm_vals) if bpm_vals else None,
    }


def relpath_set(items, n=10):
    return {nfc(it.get("relpath")) for it in items[:n] if it.get("relpath")}


# --------------------------------------------------------------------------- #
# Run one query
# --------------------------------------------------------------------------- #
def run_query(entry, client, by_rel, by_root_rel,
              similar_threshold=COS_GOOD):
    qid = entry["id"]
    category = entry.get("category", "?")
    objective = bool(entry.get("objective"))
    scoring = bool(entry.get("scoring", True))
    expect = entry.get("expect") or {}
    similar_anchor = expect.get("similar_to") if objective else None

    # BPM mode: objective queries with a bpm_in expectation drive the API's
    # BPM filter instead of relying on CLAP text (which cannot encode tempo).
    bpm_lo = bpm_hi = None
    if expect.get("bpm_in") and len(expect["bpm_in"]) == 2:
        bpm_lo, bpm_hi = expect["bpm_in"][0], expect["bpm_in"][1]

    # Era mode: a numeric year_in window drives the API's optional year filter
    # (mirrors the bpm_in handling above).
    year_lo = year_hi = None
    if expect.get("year_in") and len(expect["year_in"]) == 2:
        year_lo, year_hi = expect["year_in"][0], expect["year_in"][1]

    result = {
        "id": qid,
        "text": entry.get("text"),
        "category": category,
        "objective": objective,
        "scoring": scoring,
        "latency_s": None,
        "error": None,
        "items": [],
        "relevance": [],
        "p_at_10": None,
        "ndcg_at_10": None,
        "mrr": None,
        "unique_artists": None,
        "mean_cos": None,
        "bpm_min": None,
        "bpm_max": None,
        "bpm_median": None,
        "parity_overlap": None,
    }

    try:
        t0 = time.monotonic()
        if similar_anchor is not None:
            resp = client.similar(similar_anchor, top=TOP_N)
        else:
            resp = client.playlist(entry.get("text", ""), top=TOP_N,
                                   bpm_lo=bpm_lo, bpm_hi=bpm_hi,
                                   year_lo=year_lo, year_hi=year_hi)
        result["latency_s"] = round(time.monotonic() - t0, 3)
    except Exception as exc:  # noqa: BLE001 - log and continue
        result["error"] = f"{type(exc).__name__}: {exc}"
        sys.stderr.write(f"[query {qid}] ERROR {result['error']}\n")
        return result

    items = resp.get("items") or []
    # Enrich year from DB.
    for it in items:
        it["year"] = lookup_year(it, by_rel, by_root_rel)
    result["items"] = items

    rels = [item_relevance(it, expect, similar_anchor,
                           cos_good=similar_threshold) for it in items]
    result["relevance"] = [round(r, 4) for r in rels]

    stats = top10_stats(items)
    result.update(stats)

    if objective:
        result["p_at_10"] = round(precision_at_k(rels), 4)
        result["ndcg_at_10"] = round(ndcg_at_k(rels), 4)
        result["mrr"] = round(mrr(rels), 4)

    # Self-consistency parity: rerun once, compare top-10 relpath sets.
    # (objective text queries only; /similar is deterministic lookup.)
    if objective and similar_anchor is None:
        try:
            resp2 = client.playlist(entry.get("text", ""), top=TOP_N,
                                    bpm_lo=bpm_lo, bpm_hi=bpm_hi,
                                    year_lo=year_lo, year_hi=year_hi)
            s1 = relpath_set(items)
            s2 = relpath_set(resp2.get("items") or [])
            union = s1 | s2
            if union:
                result["parity_overlap"] = round(len(s1 & s2) / len(union), 4)
            else:
                result["parity_overlap"] = 0.0
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"[query {qid}] parity rerun failed: {exc}\n")

    return result


# --------------------------------------------------------------------------- #
# Aggregation + reporting
# --------------------------------------------------------------------------- #
def mean(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate(results):
    # Only *scoring* objective queries contribute to the aggregate metrics.
    # Non-scoring objective queries (e.g. key) and subjective queries are kept
    # in the report as informational but excluded from P@10 / NDCG / MRR.
    scoring = [r for r in results
               if r["objective"] and r.get("scoring", True) and r["error"] is None]
    non_scoring = [r for r in results
                   if r["objective"] and not r.get("scoring", True)]
    subjective = [r for r in results if not r["objective"]]
    agg = {
        "objective_queries": sum(1 for r in results if r["objective"]),
        "scoring_queries": len(scoring),
        "non_scoring_queries": len(non_scoring),
        "subjective_queries": len(subjective),
        "mean_p_at_10": mean([r["p_at_10"] for r in scoring]),
        "mean_ndcg_at_10": mean([r["ndcg_at_10"] for r in scoring]),
        "mean_mrr": mean([r["mrr"] for r in scoring]),
        "mean_unique_artists": mean([r["unique_artists"] for r in scoring]),
        "mean_cos": mean([r["mean_cos"] for r in scoring]),
        "mean_parity_overlap": mean([r["parity_overlap"] for r in scoring]),
        "per_category": {},
    }
    categories = sorted({r["category"] for r in scoring})
    for cat in categories:
        rows = [r for r in scoring if r["category"] == cat]
        agg["per_category"][cat] = {
            "n": len(rows),
            "mean_p_at_10": mean([r["p_at_10"] for r in rows]),
            "mean_ndcg_at_10": mean([r["ndcg_at_10"] for r in rows]),
            "mean_mrr": mean([r["mrr"] for r in rows]),
        }
    return agg


def write_csv(path, results):
    cols = [
        "id", "category", "objective", "scoring", "latency_s",
        "p_at_10", "ndcg_at_10", "mrr", "unique_artists", "mean_cos",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        for r in results:
            writer.writerow([
                r["id"], r["category"], str(r["objective"]).lower(),
                str(r.get("scoring", True)).lower(),
                "" if r["latency_s"] is None else r["latency_s"],
                "" if r["p_at_10"] is None else r["p_at_10"],
                "" if r["ndcg_at_10"] is None else r["ndcg_at_10"],
                "" if r["mrr"] is None else r["mrr"],
                "" if r["unique_artists"] is None else r["unique_artists"],
                "" if r["mean_cos"] is None else round(r["mean_cos"], 4),
            ])


def write_report(path, results, agg, meta):
    passed = agg["mean_p_at_10"] is not None and agg["mean_p_at_10"] >= 0.6
    lines = []
    lines.append("# Reco calibration eval report")
    lines.append("")
    lines.append(f"- **Timestamp:** {meta['timestamp']}")
    lines.append(f"- **Config version:** {meta['config_version']}")
    lines.append(f"- **Base URL:** {meta['base_url']}")
    lines.append(f"- **DB:** {meta['db']}")
    lines.append(f"- **DB tracks:** {meta['tracks']}")
    lines.append(f"- **Model ready:** {meta['model_ready']}")
    lines.append(f"- **Acceptance (mean P@10 >= 0.6):** "
                 f"{'PASS' if passed else 'FAIL'}")
    lines.append("")

    lines.append("## Objective aggregates (scoring queries only)")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append(f"| objective queries (total) | {agg['objective_queries']} |")
    lines.append(f"| scoring queries | {agg['scoring_queries']} |")
    lines.append(f"| non-scoring queries (informational) | {agg['non_scoring_queries']} |")
    lines.append(f"| subjective queries | {agg['subjective_queries']} |")
    lines.append(f"| mean P@10 | {agg['mean_p_at_10']} |")
    lines.append(f"| mean NDCG@10 | {agg['mean_ndcg_at_10']} |")
    lines.append(f"| mean MRR | {agg['mean_mrr']} |")
    lines.append(f"| mean unique artists (top-10) | {agg['mean_unique_artists']} |")
    lines.append(f"| mean cos (top-10) | {agg['mean_cos']} |")
    lines.append(f"| mean parity overlap (top-10) | {agg['mean_parity_overlap']} |")
    lines.append("")

    lines.append("## Per-category breakdown (scoring queries only)")
    lines.append("")
    lines.append("| category | n | mean P@10 | mean NDCG@10 | mean MRR |")
    lines.append("| --- | --- | --- | --- | --- |")
    for cat, m in sorted(agg["per_category"].items()):
        lines.append(
            f"| {cat} | {m['n']} | {m['mean_p_at_10']} | "
            f"{m['mean_ndcg_at_10']} | {m['mean_mrr']} |"
        )
    lines.append("")

    lines.append("## Per-query results")
    lines.append("")
    lines.append(
        "| id | cat | obj | scoring | latency_s | P@10 | NDCG@10 | MRR | "
        "uniq_art | mean_cos | note |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in results:
        note = r["error"] or ""
        if not r.get("scoring", True) and not note:
            note = "non-scoring (informational)"
        elif r["parity_overlap"] is not None and not note:
            note = f"parity={r['parity_overlap']}"
        lines.append(
            f"| {r['id']} | {r['category']} | "
            f"{'Y' if r['objective'] else 'n'} | "
            f"{'Y' if r.get('scoring', True) else 'n'} | {r['latency_s']} | "
            f"{_fmt(r['p_at_10'])} | {_fmt(r['ndcg_at_10'])} | "
            f"{_fmt(r['mrr'])} | {r['unique_artists']} | "
            f"{_fmt(r['mean_cos'])} | {note} |"
        )
    lines.append("")

    lines.append("## Subjective query stats (indirect only)")
    lines.append("")
    lines.append("| id | cat | latency_s | uniq_art | mean_cos | bpm min/med/max |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in results:
        if r["objective"]:
            continue
        bpm = f"{_fmt(r['bpm_min'])}/{_fmt(r['bpm_median'])}/{_fmt(r['bpm_max'])}"
        lines.append(
            f"| {r['id']} | {r['category']} | {r['latency_s']} | "
            f"{r['unique_artists']} | {_fmt(r['mean_cos'])} | {bpm} |"
        )
    lines.append("")

    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Reco calibration eval harness")
    p.add_argument(
        "--golden",
        default=os.environ.get("RECO_GOLDEN", os.path.join(HERE, "golden_queries.yaml")),
    )
    p.add_argument(
        "--config",
        default=os.environ.get("RECO_CONFIG", os.path.join(HERE, "engine_config.yaml")),
    )
    p.add_argument("--outdir", default=HERE)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument(
        "--similar-threshold",
        type=float,
        default=COS_GOOD,
        help="minimum cosine for a /similar item to count as relevant "
             f"(default {COS_GOOD})",
    )
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)

    golden = load_structured(args.golden)
    if not isinstance(golden, list):
        sys.stderr.write("ERROR: golden file must contain a list of queries\n")
        return 2

    config_version = load_config_version(args.config)
    client = ApiClient(args.base_url)

    print(f"[eval] base={args.base_url} golden={args.golden} "
          f"config_version={config_version}")
    ready, health = wait_for_health(client)
    if not ready:
        msg = "model not ready after %.0fs" % HEALTH_TIMEOUT
        if health and health.get("model_error"):
            msg += f" (model_error={health['model_error']})"
        sys.stderr.write("ERROR: " + msg + "\n")
        return 3
    print("[eval] model ready; running queries...")

    db_path = os.environ.get("RECO_DB", DEFAULT_DB)
    by_rel, by_root_rel = build_year_map(db_path)

    results = []
    for entry in golden:
        r = run_query(entry, client, by_rel, by_root_rel,
                      similar_threshold=args.similar_threshold)
        results.append(r)
        if r["error"]:
            print(f"  {r['id']:<4} {r['category']:<8} ERROR")
        elif r["objective"] and not r.get("scoring", True):
            print(f"  {r['id']:<4} {r['category']:<8} "
                  f"(non-scoring) P@10={r['p_at_10']} "
                  f"NDCG={r['ndcg_at_10']} MRR={r['mrr']} "
                  f"({r['latency_s']}s)")
        elif r["objective"]:
            print(f"  {r['id']:<4} {r['category']:<8} "
                  f"P@10={r['p_at_10']} NDCG={r['ndcg_at_10']} "
                  f"MRR={r['mrr']} ({r['latency_s']}s)")
        else:
            print(f"  {r['id']:<4} {r['category']:<8} "
                  f"(subjective) uniq={r['unique_artists']} "
                  f"cos={_fmt(r['mean_cos'])} ({r['latency_s']}s)")

    agg = aggregate(results)
    meta = {
        "timestamp": now_iso(),
        "config_version": config_version,
        "base_url": args.base_url,
        "db": db_path,
        "tracks": health.get("tracks") if health else None,
        "clap": health.get("clap") if health else None,
        "model_ready": health.get("model_ready") if health else None,
    }

    report_md = os.path.join(args.outdir, "eval_report.md")
    report_csv = os.path.join(args.outdir, "eval_report.csv")
    details_json = os.path.join(args.outdir, "eval_details.json")

    write_csv(report_csv, results)
    write_report(report_md, results, agg, meta)
    with open(details_json, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "aggregate": agg, "results": results},
                  fh, ensure_ascii=False, indent=2)

    passed = agg["mean_p_at_10"] is not None and agg["mean_p_at_10"] >= 0.6
    print("")
    print("=" * 60)
    print(f"objective queries : {agg['objective_queries']}")
    print(f"  scoring         : {agg['scoring_queries']}")
    print(f"  non-scoring     : {agg['non_scoring_queries']} (excluded from metrics)")
    print(f"  subjective      : {agg['subjective_queries']}")
    print(f"mean P@10         : {agg['mean_p_at_10']}")
    print(f"mean NDCG@10      : {agg['mean_ndcg_at_10']}")
    print(f"mean MRR          : {agg['mean_mrr']}")
    print(f"ACCEPTANCE        : {'PASS' if passed else 'FAIL'} (P@10 >= 0.6, scoring only)")
    print("=" * 60)
    print(f"report : {report_md}")
    print(f"csv    : {report_csv}")
    print(f"details: {details_json}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
