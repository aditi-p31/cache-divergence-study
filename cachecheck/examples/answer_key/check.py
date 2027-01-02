"""Compare saved replies using an exact key or recorded grades."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


def check(ok, reason):
    if not ok:
        raise BadInput(reason)


class BadInput(Exception):
    """Only fixed messages can appear in the public summary."""


def settings(path, cc, graded):
    check(path.is_file(), "missing_settings")
    with path.open("rb") as f:
        data = f.read(16385)
    check(len(data) <= 16384, "settings_too_large")
    cfg = cc.strict_json(data.decode("utf8"))
    required = {"cases", "minimum", "plan_sha256", "baseline_sha256", "candidate_sha256"}
    if isinstance(cfg, dict) and "minimum_both" in cfg:
        required.add("minimum_both")
    pins = {"baseline_fingerprint", "candidate_fingerprint"}
    if graded:
        check(isinstance(cfg, dict) and set(cfg) == required, "bad_settings")
    else:
        required.update(("baseline_build", "candidate_build"))
        check(isinstance(cfg, dict) and set(cfg) in (required, required | pins), "bad_settings")
        if pins <= set(cfg):
            for field in pins:
                value = cfg[field]
                check(type(value) is str and value.isprintable() and value and value == value.strip(),
                      "invalid_fingerprint_pin")
            check(cfg["baseline_fingerprint"] != cfg["candidate_fingerprint"],
                  "indistinguishable_fingerprint_pins")
        for role in ("baseline", "candidate"):
            tag = cfg[role + "_build"]
            check(type(tag) is str and tag.isprintable() and tag and tag == tag.strip(),
                  "invalid_build_id")
        check(cfg["baseline_build"] != cfg["candidate_build"], "same_build_id")
    n, minimum = cfg["cases"], cfg["minimum"]
    check(type(n) is type(minimum) is int and 1 <= minimum <= n, "bad_floor")
    if "minimum_both" in cfg:
        value = cfg["minimum_both"]
        check(type(value) is int and 1 <= value <= n, "bad_minimum_both")
    for key in ("plan_sha256", "baseline_sha256", "candidate_sha256"):
        check(type(cfg[key]) is str and re.fullmatch("[0-9a-f]{64}", cfg[key]),
              "bad_digest")
    return cfg


def prepare(source, target, role, cfg, key, reader, graded):
    """Bind the source bytes to a role. Preserve recorded grades in graded mode."""
    incoming, outgoing = hashlib.sha256(), hashlib.sha256()
    count = 0
    required = cfg["cases"] * (1 if role == "plan" else 4)
    expected_fp = cfg.get(role + "_fingerprint")
    with target.open("xb") as private:
        for row in reader.lines(source, incoming):
            count += 1
            check(count <= required, role + "_count")
            if graded:
                # Keep the complete original records for validation by the installed comparator.
                if role == "plan":
                    key[row["id"]] = None
            elif role == "plan":
                check(set(row) == {"id", "question", "request", "expected"}
                      and reader.label(row["id"]) and row["id"] not in key
                      and reader.label(row["expected"]), "invalid_key")
                key[row["id"]] = row.pop("expected")
            else:
                check(set(row) == {"build", "id", "run", "request", "response"},
                      role + "_format")
                check(row.pop("build") == cfg[role + "_build"], role + "_wrong_build")
                check(row["id"] in key, role + "_unknown_case")
                if expected_fp is not None:
                    check(isinstance(row["response"], dict)
                          and row["response"].get("system_fingerprint") == expected_fp,
                          role + "_fingerprint_mismatch")
                # No whitespace normalization or implicit pass for truncated output.
                answer = row["response"]["choices"][0]
                text = answer["message"]["content"]
                check(type(text) is str, role + "_missing_text")
                row["correct"] = answer["finish_reason"] == "stop" and text == key[row["id"]]
            line = (json.dumps(row, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")) + "\n").encode("utf8")
            private.write(line)
            outgoing.update(line)
    check(count == required, role + "_count")
    check(incoming.hexdigest() == cfg[role + "_sha256"], role + "_changed")
    return outgoing.hexdigest()


def apply_joint_floor(summary, minimum):
    """Count distinct candidate cases correct on both paths after a completed check."""
    counts = summary["counts"]
    warm, cold = counts["candidate_warm_correct"], counts["candidate_cold_correct"]
    # A current split contributes one correct path. A resolved split has no split now.
    single = counts["new_splits"] + counts["unchanged_splits"] + counts["reversed_splits"]
    both, remainder = divmod(warm + cold - single, 2)
    check(not remainder and max(0, warm + cold - summary["questions"]) <= both <= min(warm, cold),
          "review_count_mismatch")
    summary.update(minimum_both=minimum, candidate_both_correct=both)
    if both < minimum:
        summary["reasons"].append("candidate_both_below_minimum")
        summary.update(exit_code=1, status="review_required")


def changes(paths, key, reader, summary):
    """Find the changed plan lines only after the gate has verified stable repeats."""
    grades = []
    for path in paths[1:]:
        grades.append({(row["id"], row["run"]): row["correct"]
                       for row in reader.lines(Path(path)) if row["run"] in ("A1", "B1")})
    old, new = grades
    result, floors = {}, {}
    for arm, name in (("A1", "warm"), ("B1", "cold")):
        result[name + "_losses"] = [n for n, q in enumerate(key, 1)
                                   if old[q, arm] and not new[q, arm]]
        result[name + "_gains"] = [n for n, q in enumerate(key, 1)
                                  if not old[q, arm] and new[q, arm]]
        if "candidate_" + name + "_below_min_correct" in summary["reasons"]:
            floors[name] = [n for n, q in enumerate(key, 1) if not new[q, arm]]
            check(len(floors[name]) == len(key) - summary["counts"]["candidate_" + name + "_correct"],
                  "review_count_mismatch")
    result["new_splits"] = [n for n, q in enumerate(key, 1)
                            if old[q, "A1"] == old[q, "B1"] and new[q, "A1"] != new[q, "B1"]]
    if "candidate_both_below_minimum" in summary["reasons"]:
        floors["both"] = [n for n, q in enumerate(key, 1) if not (new[q, "A1"] and new[q, "B1"])]
        check(len(floors["both"]) == len(key) - summary["candidate_both_correct"],
              "review_count_mismatch")
    return result, floors


def compare_traced(config, plan, baseline, candidate, xml, *, trial, template,
                   baseline_build, candidate_build, baseline_records, candidate_records,
                   queued, graded):
    """Check both streams against the score inputs. See COLLECT.md for the joined fields."""
    try:
        check(type(graded) is bool and type(queued) is bool, "missing_mode")
        args = (["--graded"] if graded else []) + [config, plan, baseline, candidate, xml]
        controls = dict(trial=trial, template=template, queued=queued,
                        baseline_build=baseline_build, candidate_build=candidate_build,
                        baseline_records=baseline_records, candidate_records=candidate_records)
        return run(args, trace_controls=controls)
    except Exception:
        # A collector can fail at any point, including after the last event.
        # Service and client errors can contain prompts, paths or identities.
        print(json.dumps({"exit_code": 2, "status": "invalid_input",
                          "reasons": ["comparison_or_trace_check_incomplete"]}))
        return 2


def run(args, *, trace_controls=None):
    graded = args[:1] in (["--graded"], ["--locate-graded"])
    locate = args[:1] in (["--locate"], ["--locate-graded"])
    if locate or graded:
        args = args[1:]
    check(len(args) == 5, "expected_settings_plan_baseline_candidate_new_xml")
    try:
        import llm_cachecheck as cc
        from llm_cachecheck import recorded_chat as reader, score_gate
    except ImportError:
        raise BadInput("install_llm_cachecheck_0_18_1")
    check(getattr(cc, "__version__", None) in ("0.5.1", "0.6.0", "0.7.0", "0.8.0", "0.9.0", "0.10.0", "0.11.0", "0.12.0", "0.13.0", "0.14.0", "0.17.0", "0.17.1", "0.18.0", "0.18.1"), "install_llm_cachecheck_0_18_1")
    config, plan, base, proposed, xml = map(Path, args)
    cfg = settings(config, cc, graded)
    check(not xml.exists() and not xml.is_symlink() and xml.parent.is_dir(), "need_new_report")
    key = {}
    with TemporaryDirectory(dir=str(xml.parent.resolve())) as folder:
        paths, hashes = [], []
        for role, source in (("plan", plan), ("baseline", base), ("candidate", proposed)):
            target = Path(folder) / (role + ".jsonl")
            paths.append(str(target))
            hashes.append(prepare(source, target, role, cfg, key, reader, graded))
        if trace_controls is not None:
            # These private copies are bound to the original role digests in
            # prepare(). The comparator below checks their digests again.
            from verify_traces import verify_pair
            verify_pair(reader.lines(Path(paths[1])), reader.lines(Path(paths[2])),
                        cfg, **trace_controls)
        # CacheCheck checks the full requests, responses, IDs, counts and repetitions.
        compare = ["compare", *paths, "--expected=" + str(cfg["cases"]),
                   "--min-correct=" + str(cfg["minimum"]),
                   "--cases-sha256=" + hashes[0], "--baseline-sha256=" + hashes[1],
                   "--candidate-sha256=" + hashes[2]]
        if "minimum_both" not in cfg:
            compare.append("--junit=" + str(xml))
        with redirect_stdout(StringIO()) as output:
            code = reader.main(compare)
        summary = json.loads(output.getvalue())
        if "minimum_both" in cfg:
            # Never publish a passing XML before the additional policy has run.
            if code in (0, 1):
                apply_joint_floor(summary, cfg["minimum_both"])
                code = summary["exit_code"]
            score_gate.write_junit(xml, summary)
        if not graded:
            summary["reported_fingerprints_pinned"] = "baseline_fingerprint" in cfg
        if trace_controls is not None and code in (0, 1, 3):
            summary["both_traces_checked"] = True
        if locate and code == 1:
            indices, floors = changes(paths, key, reader, summary)
            check(all(len(rows) == summary["counts"][name] for name, rows in indices.items()),
                  "review_count_mismatch")
            summary["private_plan_lines"] = indices
            if floors:
                summary["private_floor_lines"] = floors
        print(json.dumps(summary, sort_keys=True))
        return code


if __name__ == "__main__":
    os.umask(0o077)
    try:
        sys.exit(run(sys.argv[1:]))
    except (BadInput, OSError, ValueError, IndexError, KeyError, TypeError,
            OverflowError, RecursionError) as error:
        reason = str(error) if isinstance(error, BadInput) else "invalid_or_unreadable_input"
        print(json.dumps({"exit_code": 2, "status": "invalid_input", "reasons": [reason]}))
        sys.exit(2)
