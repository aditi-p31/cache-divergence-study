"""Report files for CI, made from the JSON reports of the hosted and the local command.

junit() gives JUnit XML and local_markdown() a short summary of a local run. Neither
holds text of a prompt, of an answer or of a server message. See CI.md.

Standard library only. Python 3.8 or newer.
"""

import re
import xml.etree.ElementTree as ElementTree

# Everything that XML 1.0 does not allow, half of a character pair included.
NOT_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def cell(value):
    """Text for one cell of a Markdown table."""
    text = "" if value is None else str(value)
    text = "".join("&#%d;" % ord(c) if c in "|`<>&*_[]\\" else c for c in text)
    return " ".join(text.split())


def plain(value):
    return NOT_XML.sub("?", str(value))


def names(report):
    """One name for each probe. GitLab ignores a second test with the same name."""
    out = {}
    entries = report["probes"] + report.get("failed_probes", [])
    for entry in sorted(entries, key=lambda e: e["probe"]):
        name = "probe %d" % entry["probe"]
        if entry["probe_id"] is not None:
            name += ": %s" % plain(entry["probe_id"])
        out[entry["probe"]] = name
    return out


def counted(entry, report):
    """True if this probe is one of those that make the run a divergence."""
    again = entry.get("second_test") or {}
    return (report["outcome"] == "divergence" and entry["valid"] and entry["paths_differ"]
            and (not report.get("confirm") or again.get("status") == "confirmed"))


def skip_reason(entry, report):
    """Why this probe says nothing, or None. Server messages stay in the JSON report."""
    if entry.get("result") == "failed":
        return "A call of this probe failed. The JSON report has the message."
    if not entry["valid"]:
        return "Not valid: %s." % "; ".join(entry["problems"])
    if not entry["paths_differ"]:
        if report["outcome"] != "inconclusive":
            return None
        # A run without a verdict must not look like a list of passed tests.
        return "The answers did not differ, but the run has no verdict. %s" % (
            report.get("reason") or "The JSON report has the reason.")
    again = entry.get("second_test")
    if again:
        return "A difference was seen once and was not confirmed. Second test: %s." % (
            again["status"].replace("_", " "))
    return "The answers differed, but the run has no verdict. This is no finding."


def junit(report):
    """JUnit XML with one test case for each planned probe.

    failure: a valid probe that differs, in a run whose outcome is divergence. With a second
    test only if that confirmed it. passed: a valid probe that does not differ, in a run with a
    verdict. skipped: the rest, so a run without a verdict has no passed test."""
    summary, shown = report["summary"], names(report)
    kind = "cachecheck.%s" % (("hosted." + report["provider"]) if "provider" in report
                              else "local." + report["runtime"])
    entries = {e["probe"]: e for e in report["probes"]}
    lost = {e["probe"] for e in report.get("failed_probes", [])}
    cases, failures, skipped, seconds, timed = [], 0, 0, 0.0, False
    for number in range(1, summary["probes_planned"] + 1):
        case = ElementTree.Element("testcase", {
            "classname": kind, "name": shown.get(number, "probe %d" % number)})
        cases.append(case)
        entry = entries.get(number)
        if entry:
            calls = entry.get("calls", []) + ((entry.get("second_test") or {}).get("calls", []))
            times = [c["seconds"] for c in calls if c.get("seconds") is not None]
            if times:
                case.set("time", "%.3f" % sum(times))
                seconds, timed = seconds + sum(times), True
        if entry and counted(entry, report):
            place = entry["first_difference_char"]
            text = "The answer with the cache differs from the answer without it, %s.%s" % (
                "in the reasoning text" if place is None else "from character %d" % place,
                " A second test gave the same two answers again." if report.get("confirm") else "")
            failure = ElementTree.SubElement(case, "failure", {
                "type": "divergence", "message": text})
            failure.text = text + " The JSON report has the numbers of each call."
            failures += 1
            continue
        reason = (skip_reason(entry, report) if entry else
                  "A request of this probe failed. The log of the command has the message."
                  if number in lost else "Not run. The run stopped early.")
        if reason:
            ElementTree.SubElement(case, "skipped", {"message": plain(reason)}).text = plain(reason)
            skipped += 1
    totals = {"tests": str(len(cases)), "failures": str(failures), "errors": "0"}
    if timed:
        totals["time"] = "%.3f" % seconds
    root = ElementTree.Element("testsuites", totals)
    suite = ElementTree.SubElement(root, "testsuite", dict(
        {"name": kind, "timestamp": report["date_utc"].rstrip("Z"), "skipped": str(skipped)},
        **totals))
    properties = ElementTree.SubElement(suite, "properties")
    tool, _, version = report["tool"].partition(" ")
    values = [("outcome", report["outcome"]), ("exit_code", report["exit_code"]), ("tool", tool),
              ("tool_version", version), ("command", report["command"])]
    if "confirm" in report:
        values.append(("second_test", "on" if report["confirm"] else "off"))
    values += [(key, value) for key, value in sorted(summary.items())
               if key.startswith("probes_") and type(value) is int]
    for name, value in values:
        ElementTree.SubElement(properties, "property", {"name": name, "value": plain(value)})
    suite.extend(cases)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            + ElementTree.tostring(root, encoding="unicode").replace("><", ">\n<") + "\n")


def local_markdown(report):
    """A short summary of a local run, for a job summary."""
    s = report["summary"]
    lines = ["# CacheCheck on a local runtime", "",
             "**%s** (exit %d)" % (report["verdict"].replace("_", " "), report["exit_code"]), ""]
    if report["exit_code"] == 2:
        lines += ["No verdict. This is no finding and no pass.", ""]
    lines += ["| | |", "|---|---|",
              "| Runtime | %s |" % cell(report["server"]["build_info"] or report["runtime"]),
              "| Model | %s |" % cell(report["model"]),
              "| Date (UTC) | %s |" % report["date_utc"],
              "| Probes | %d planned, %d valid, %d different, %d failed |" % (
                  s["probes_planned"], s["probes_valid"], s["probes_diverged"],
                  s["probes_failed"]),
              "", "| Probe | Result | Note |", "|---|---|---|"]
    rows = {e["probe"]: ("different" if e["valid"] and e["paths_differ"] else
                         "same" if e["valid"] else "inconclusive", "; ".join(e["problems"]), e)
            for e in report["probes"]}
    rows.update({e["probe"]: ("failed", "a request failed", e) for e in report["failed_probes"]})
    for number in sorted(rows):
        result, note, entry = rows[number]
        if result == "different" and entry["first_difference_char"] is not None:
            note = "first difference at character %d" % entry["first_difference_char"]
        lines.append("| %s | %s | %s |" % (
            cell(number if entry["probe_id"] is None else entry["probe_id"]), result, cell(note)))
    lines += ["", "A difference shows that warm and cold requests disagree. It does not prove that "
              "the cache is the only cause.", "", "Method: " + report["method"], ""]
    return "\n".join(lines)
