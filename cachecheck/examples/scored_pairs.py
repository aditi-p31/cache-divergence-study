"""Summarize one existing paired evaluation. Reads scores only and does not infer cache use."""
import argparse
import csv
import json
from pathlib import Path
import sys

FIELDS = ("run", "item_idx", "recompute_correct", "cache_hit_correct", "texts_identical",
          "recompute_truncated", "cache_hit_truncated")


def summarize(rows, expected):
    """Each row describes the same item and scorer on both paths."""
    seen = set()
    run = None
    gains = losses = changes = both = cold_trunc = warm_trunc = 0
    if expected < 1:
        raise ValueError("expected count must be positive")
    for row in rows:
        if set(row) != set(FIELDS) or any(not row[k] for k in FIELDS):
            raise ValueError("missing or extra fields")
        if not row["run"].strip() or (run is not None and run != row["run"]):
            raise ValueError("use a single named run")
        run = row["run"]
        item = row["item_idx"]
        if not item.isascii() or not item.isdecimal() or int(item) in seen:
            raise ValueError("expected unique nonnegative item indices")
        seen.add(int(item))
        if any(row[k] not in ("0", "1") for k in FIELDS[2:]):
            raise ValueError("scores and indicators must be 0 or 1")
        cold, warm, same, ct, wt = (int(row[k]) for k in FIELDS[2:])
        if same and cold != warm:
            raise ValueError("different scores for identical text under a fixed scorer")
        changes += 1 - same
        gains += warm > cold
        losses += cold > warm
        both += warm and cold
        cold_trunc += ct
        warm_trunc += wt
    n = len(seen)
    if n != expected:
        raise ValueError("row count does not match the planned evaluation")
    return {"schema_version": 1, "source": "recorded_scores", "exposure_verified_by_importer": False,
            "items": n, "text_changes": changes, "score_changes": gains + losses,
            "cache_hit_only_correct": gains, "recompute_only_correct": losses,
            "both_correct": both, "neither_correct": n - both - gains - losses,
            "recompute_correct": both + losses, "cache_hit_correct": both + gains,
            "hit_minus_recompute_percentage_points": round(100 * (gains - losses) / n, 6),
            "recompute_truncated": cold_trunc, "cache_hit_truncated": warm_trunc}


def load(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream, strict=True)
        if rows.fieldnames != list(FIELDS):
            raise ValueError("expected the scored-pairs CSV header")
        return summarize(rows, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--expected", required=True, type=int, help="number of planned paired items")
    args = parser.parse_args(argv)
    try:
        result = load(args.csv, args.expected)
    except (OSError, ValueError, csv.Error):
        sys.exit("Cannot use this file. Check the header, one run, unique items, binary scores and planned count.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
