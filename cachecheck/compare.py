"""Compare two CacheCheck runs, for example before and after an upgrade, and find the new differences."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from . import MANIFEST_VERSION, MIN_VALID_SHARE, engine_build, manifest_digest
else:
    from cachecheck import MANIFEST_VERSION, MIN_VALID_SHARE, engine_build, manifest_digest


MODEL_FIELDS = ("requested_model", "reported_model", "reported_model_file")


class InvalidEvidence(ValueError):
    """Only fixed reason codes may appear in public output."""


def require(test, code="invalid_evidence"):
    if not test:
        raise InvalidEvidence(code)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate_field")
    return data


def checked(report_path, manifest_path, *, expected_sha256=None, mismatch="manifest_changed"):
    """Reject partial runs, stale summaries and malformed private evidence."""
    # The embedded checksum travels with the manifest. A trusted digest from
    # collection binds the exact bytes to the intended side of the comparison.
    private = Path(manifest_path).read_bytes()
    if expected_sha256 is not None:
        require(hashlib.sha256(private).hexdigest() == expected_sha256, mismatch)
    manifest = json.loads(private, object_pairs_hook=unique)
    raw = Path(report_path).read_bytes()
    report = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(report, dict) and isinstance(manifest, dict))
    require(manifest.pop("manifest_sha256") == manifest_digest(manifest), "manifest_digest_mismatch")
    require(manifest["summary_sha256"] == hashlib.sha256(raw).hexdigest(), "report_digest_mismatch")
    require(report["tool"] == "llm-cachecheck" and
            report["tool_version"] == manifest["tool_version"] and
            isinstance(report["tool_version"], str) and report["tool_version"])
    require(type(report["schema_version"]) is int and report["schema_version"] == 1,
            "unsupported_schema")
    version = manifest["manifest_version"]
    require(type(version) is int, "unsupported_schema")
    require(version != 1, "legacy_manifest_requires_recapture")
    require(version == MANIFEST_VERSION, "unsupported_schema")
    ids = manifest.get("identity_sha256")
    require(isinstance(ids, dict) and set(ids) == {*MODEL_FIELDS, "system_fingerprint"}
            and all(v is None or isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
                    for v in ids.values()), "invalid_serving_identity")
    for key in ("model_sha256_supplied", "workload_sha256", "tool_source_sha256"):
        require(re.fullmatch("[a-f0-9]{64}", manifest[key]))
    require(re.fullmatch("[a-f0-9]{32}", manifest["run_id"]))
    label = manifest.get("environment_id_supplied")
    require(isinstance(label, str) and re.fullmatch("[a-zA-Z0-9._-]{1,64}", label),
            "environment_label_required")
    supplied, reported = manifest["engine_build_supplied"], manifest["engine_build_reported"]
    require((supplied or reported) and all(v is None or engine_build(v) for v in (supplied, reported)),
            "missing_engine_build")
    require(not (reported and supplied) or reported == supplied, "conflicting_engine_builds")
    s, settings = report["summary"], manifest["settings"]
    require(settings["mode"] in ("llamacpp", "one-server", "two-servers"))
    require(settings["probe_set"] in ("built-in", "custom"))
    for k in ("mode", "probe_set", "hit_tolerance"):
        require(settings[k] == report[k], "manifest_settings_mismatch")
    for k in ("max_tokens", "seed", "temperature", "hit_tolerance", "probes_planned"):
        require(type(settings[k]) is int)
    timeout = settings["timeout_seconds"]
    require(type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0)
    require(settings["max_tokens"] > 0 and settings["hit_tolerance"] >= 0 and settings["temperature"] == 0)
    require(settings["hit_check"] == s["hit_check"] == "on" and report["issues"] == [],
            "unverified_run")
    n = settings["probes_planned"]
    require(n > 0)
    for k in ("probes_planned", "probes_verified", "probes_valid", "probes_diverged",
              "probes_failed", "probes_recompute_reuse", "probes_inconclusive",
              "probes_telemetry_unknown", "probes_truncated"):
        require(type(s[k]) is int and 0 <= s[k] <= n)
    require(n == s["probes_planned"] == s["probes_valid"] == s["probes_verified"]
            and s["valid_coverage_percent"] == s["verified_coverage_percent"] == 100
            and not any(s[k] for k in ("probes_failed", "probes_inconclusive",
                                       "probes_recompute_reuse", "probes_telemetry_unknown")),
            "full_verified_coverage_required")
    if settings["mode"] == "llamacpp":
        require(s["multiple_slots"] is False, "one_reported_slot_required")
    else:
        require(s["multiple_slots"] is None)
    results = manifest["probe_results"]
    require(isinstance(results, list) and len(results) == n
            and all(v in ("same", "different") for v in results)
            and results.count("different") == s["probes_diverged"], "probe_counts_mismatch")
    require(report["outcome"] == ("divergence" if s["probes_diverged"] else "no_difference_detected"))
    return manifest, s


def compare(baseline, candidate, allow_engine_change=False, *,
            baseline_manifest_sha256=None, candidate_manifest_sha256=None):
    """Use paired transitions instead of subtracting unrelated totals."""
    require((baseline_manifest_sha256 is None) == (candidate_manifest_sha256 is None),
            "missing_manifest_digest")
    for digest in (baseline_manifest_sha256, candidate_manifest_sha256):
        require(digest is None or isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest),
                "invalid_manifest_digest")
    left, a = checked(*baseline, expected_sha256=baseline_manifest_sha256,
                      mismatch="baseline_manifest_changed")
    right, b = checked(*candidate, expected_sha256=candidate_manifest_sha256,
                       mismatch="candidate_manifest_changed")
    require(left["run_id"] != right["run_id"], "same_run")
    for key, reason in (("model_sha256_supplied", "model_mismatch"),
                        ("environment_id_supplied", "environment_mismatch"),
                        ("workload_sha256", "workload_mismatch"),
                        ("tool_source_sha256", "tool_mismatch"),
                        ("tool_version", "tool_mismatch"), ("settings", "settings_mismatch")):
        require(left[key] == right[key], reason)
    def identity(record):
        return record["engine_build_reported"] or record["engine_build_supplied"]

    changed = identity(left) != identity(right)
    require(not changed or allow_engine_change, "engine_mismatch")
    before, after = left["identity_sha256"], right["identity_sha256"]
    for key in MODEL_FIELDS:
        require(before[key] == after[key], key + "_mismatch")
    first, second = before["system_fingerprint"], after["system_fingerprint"]
    require((first is None) == (second is None), "fingerprint_coverage_mismatch")
    # An intentional build change can change the serving fingerprint. A
    # blanket --allow-engine-change must not mask drift within one build.
    require(first == second or changed, "fingerprint_mismatch")
    pairs = list(zip(left["probe_results"], right["probe_results"]))
    new = pairs.count(("same", "different"))
    return {"schema_version": 1, "status": "new_divergence" if new else "no_new_divergence",
            "engine_changed": changed, "probes_compared": len(pairs),
            "reported_model_observed": before["reported_model"] is not None,
            "fingerprint_observed": first is not None, "fingerprint_changed": first != second,
            "baseline_diverged": a["probes_diverged"], "candidate_diverged": b["probes_diverged"],
            "newly_divergent": new, "no_longer_divergent": pairs.count(("different", "same")),
            "divergent_both": pairs.count(("different", "different")),
            "same_both": pairs.count(("same", "same")),
            "baseline_truncated": a["probes_truncated"], "candidate_truncated": b["probes_truncated"],
            "task_scores_evaluated": False}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise InvalidEvidence("invalid_arguments")


class ManifestDigest(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        require(getattr(namespace, self.dest) is None, "repeated_manifest_digest")
        setattr(namespace, self.dest, values)


# ---- Two full reports, as llm-cachecheck and llm-cachecheck-local write them ----

class NotComparable(ValueError):
    """The text is for the screen and names no conversation."""


def load_report(path):
    try:
        with open(path, encoding="utf-8") as fh:
            report = json.load(fh)
        rows = {int(r["probe"]): r for r in report["probes"]}
        if not str(report["tool"]).startswith("llm-cachecheck ") or len(rows) != len(report["probes"]):
            raise ValueError
        for row in rows.values():
            state(row, report)
        planned = report["summary"]["probes_planned"]
        report["summary"]["probes_valid"] + planned
    except OSError as exc:
        raise NotComparable("cannot read %s: %s" % (path, exc.strerror))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, RecursionError):
        raise NotComparable("%s is not a full report of llm-cachecheck or llm-cachecheck-local" % path)
    if report["summary"].get("serving_identity_changed") or report.get("setup_change"):
        raise NotComparable("the server or model changed during the run of %s" % path)
    if not any(state(row, report) for row in rows.values()):
        raise NotComparable("%s has no conversation with a result" % path)
    return report, rows, planned


def state(row, report):
    """"different", "same", or None if this conversation has no result."""
    if not row["valid"] or 0 in [r["cached_tokens"] for r in row["cache_path"]]:
        return None
    if not row["paths_differ"]:
        return "same"
    second = (row.get("second_test") or {}).get("status")
    return "different" if not report.get("confirm") or second == "confirmed" else None


def setup(report):
    """What must be equal in both runs, so that only the server or model is new."""
    settings = report.get("settings") or report
    found = {"command": report.get("command", "llm-cachecheck"), "mode": report.get("mode") or report.get("runtime"),
             "--probes file": report.get("probe_file_sha256"), "--max-tokens": settings.get("max_tokens"),
             "--seed": settings.get("seed"), "--temperature": settings.get("temperature") or 0,
             "--completions": report.get("endpoint")}
    return found


def changes(before, after):
    """Counts and probe numbers. No text, no id and no address."""
    (old, old_rows, _), (new, new_rows, planned) = before, after
    a, b = setup(old), setup(new)
    for name in a:
        if a[name] != b[name]:
            raise NotComparable("the two runs used another %s. Make a new report with the same settings" % name)
    lost = [n for n in range(1, planned + 1) if n not in old_rows]
    if lost and before[2] < planned:
        raise NotComparable("the earlier report has only %d of the %d conversations" % (before[2], planned))
    found = {"new": [], "known": [], "gone": [], "no_result": [], "answer_without_cache_moved": []}
    compared = 0
    for n in range(1, planned + 1):
        was = state(old_rows[n], old) if n in old_rows else None
        now = state(new_rows[n], new) if n in new_rows else None
        if now is None:
            found["no_result"].append(n)
        elif now == "different":
            found["known" if was == "different" else "new"].append(n)
        elif was == "different":
            found["gone"].append(n)
        texts = [r[n]["recompute_path"][0].get("content") for r in (old_rows, new_rows)
                 if n in r and r[n]["valid"]]
        if len(texts) == 2 and None not in texts:
            compared += 1
            if texts[0] != texts[1]:
                found["answer_without_cache_moved"].append(n)
    valid = planned - len(found["no_result"])
    code = 1 if found["new"] else 2 if valid < MIN_VALID_SHARE * planned else 0
    return dict({"schema_version": 1, "status": ("no_new_difference", "new_difference", "inconclusive")[code],
                 "exit_code": code, "conversations": planned, "answers_compared": compared}, **found)


def show_changes(result):
    def line(words, key):
        numbers = result[key]
        listed = ", ".join(map(str, numbers[:12])) + (", ..." if len(numbers) > 12 else "")
        return "  %-22s %3d%s" % (words, len(numbers), "   (probe%s %s)" % ("s" * (len(numbers) > 1), listed) if numbers else "")
    print("Compared with the earlier report, %d conversations:" % result["conversations"])
    print(line("new differences", "new"))
    print(line("known differences", "known"))
    print(line("no longer different", "gone"))
    print(line("no result now", "no_result"))
    moved, compared = len(result["answer_without_cache_moved"]), result["answers_compared"]
    if compared:
        print("Without the cache, %d of %d answers are not the same as in the earlier report.%s" % (
            moved, compared, " The new setup changed them, not the cache." if moved else ""))
    print({0: "No new difference.", 1: "The cache now changes answers that it did not change before.",
           2: "Too few conversations have a result, so there is no verdict."}[result["exit_code"]])


def compare_reports(argv):
    parser = argparse.ArgumentParser(prog="llm-cachecheck compare", allow_abbrev=False, description=
                                     "Compare two full reports of llm-cachecheck or llm-cachecheck-local.")
    parser.add_argument("before", help="report from before the upgrade, or your list of known differences")
    parser.add_argument("after", help="report from after it")
    parser.add_argument("--json", action="store_true", help="print the counts and probe numbers as JSON")
    args = parser.parse_args(argv)
    try:
        result = changes(load_report(args.before), load_report(args.after))
    except NotComparable as exc:
        sys.stderr.write("No verdict: %s.\n" % exc)
        return 2
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        show_changes(result)
    return result["exit_code"]


USAGE = """See what changed between two runs. Give it two files:

  llm-cachecheck compare before.json after.json          two reports of llm-cachecheck check
  llm-cachecheck compare cache-on.eval cache-off.eval    two logs of Inspect AI

Add --json for a script. Exit code: 0 nothing new, 1 something changed, 2 no result.
For Inspect logs this is about the grades. A change in the wording is shown too.

For Inspect logs there is more: --again, --scorer and --skip-hit-check. See
  llm-cachecheck compare a.eval b.eval --help

For two runs saved with --share-only, give four files: the first report and its
manifest, then the second report and its manifest."""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv in (["--help"], ["-h"]):
        print(USAGE)
        return 0
    if __package__:
        from . import inspect_compare
    else:
        import inspect_compare
    if any(inspect_compare.is_log(a) for a in argv if not a.startswith("-")) or any(
            a.endswith(".eval") for a in argv):
        return inspect_compare.main(argv)
    if len([a for a in argv if not a.startswith("-")]) == 2 and not {a for a in argv if a.startswith("-")} - {"--json"}:
        return compare_reports(argv)
    parser = Parser(prog="llm-cachecheck compare", description=__doc__, allow_abbrev=False,
                    epilog="With two full reports, give just the two files: llm-cachecheck compare before.json "
                           "after.json. The four files are for --share-only runs.")
    for name in ("baseline_report", "baseline_manifest", "candidate_report", "candidate_manifest"):
        parser.add_argument(name)
    for side in ("baseline", "candidate"):
        parser.add_argument("--" + side + "-manifest-sha256", action=ManifestDigest, metavar="HASH",
                            help="trusted SHA-256 of the entire " + side + " manifest file (supply both)")
    parser.add_argument("--allow-engine-change", action="store_true",
                        help="only when intentionally testing two builds with the same setup")
    try:
        args = parser.parse_args(argv)
        result = compare((args.baseline_report, args.baseline_manifest),
                         (args.candidate_report, args.candidate_manifest), args.allow_engine_change,
                         baseline_manifest_sha256=args.baseline_manifest_sha256,
                         candidate_manifest_sha256=args.candidate_manifest_sha256)
        code = int(result["newly_divergent"] > 0)
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        result = {"schema_version": 1, "status": "inconclusive",
                  "reason": str(exc) if isinstance(exc, InvalidEvidence) else "invalid_evidence"}
        code = 2
    print(json.dumps(result, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
