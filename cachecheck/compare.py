"""Compare two aggregate CacheCheck runs, counting newly divergent probes by position."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

if __package__:
    from . import MANIFEST_VERSION, engine_build, manifest_digest
else:
    from cachecheck import MANIFEST_VERSION, engine_build, manifest_digest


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


def main(argv=None):
    parser = Parser(prog="llm-cachecheck-compare", description=__doc__, allow_abbrev=False)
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
