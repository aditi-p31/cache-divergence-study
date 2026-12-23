"""Report files for CI, made from the JSON reports of the hosted and the local command.

junit() gives JUnit XML and local_markdown() a short summary of a local run. Neither
holds text of a prompt, of an answer or of a server message. See reference/CI.md. keep_files() and
write_files() are the rules for every file that the two commands write: an earlier report stays
until the new one is complete, and no other file is replaced.

Standard library only. Python 3.8 or newer.
"""

import argparse
from collections import Counter
import json
import os
import re
import stat
import sys
import textwrap
import time
import urllib.parse
import xml.etree.ElementTree as ElementTree

# The first line of the Markdown file of each command.
HEADS = {"llm-cachecheck-local": "# CacheCheck on a local runtime\n",
         "llm-cachecheck-hosted": "# CacheCheck on a hosted model\n"}
# Everything that XML 1.0 does not allow, half of a character pair included.
NOT_XML = re.compile("[^\t\n\r\u0020-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")


def cell(value):
    """Text for one cell of a Markdown table."""
    text = "" if value is None else str(value)
    text = "".join("&#%d;" % ord(c) if c in "|`<>&*_[]\\" else c for c in text)
    return " ".join(text.split())


def plain(value):
    return NOT_XML.sub("?", str(value))


class Help(argparse.HelpFormatter):
    """Leaves the address of the guide in one piece."""

    def _fill_text(self, text, width, indent):
        return textwrap.fill(" ".join(text.split()), width, initial_indent=indent,
                             subsequent_indent=indent, break_long_words=False,
                             break_on_hyphens=False)


def one_line(value, most=100):
    """A name that a server or a file gave, as one short line."""
    return " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())[:most]


# A path of a computer names folders, and often a user. Of a path only the file name is shown.
PATH_WORDS = "(from a path, only the file name is kept)"
# The start of a path in the text of a server message. Not an address, and not /v1/ or /api/.
PATH_START = (r"(?:file:|~[^\s/\\\"'`]*[/\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]|\\\\"
              r"|/(?!/|v[0-9]+/|api/)(?=[^\s/\\\"'`]*[/\\]))")
PATH_IN_TEXT = re.compile(
    r"([\"'`])%s(?:(?!\1).)*"          # in quotes: up to the closing one
    r"|(?<![\w./~-])%s[^\s\"'`]*"    # else to the next space, and on if a later word has a slash
    r"(?:(?: [^\s/\\\"'`]+){0,3} [^\s/\\\"'`]*[/\\][^\s\"'`]*)*" % (PATH_START, PATH_START), re.S)


def is_path(name):
    """True if a model name is a path. org/name and name:tag are none."""
    name = name.strip(" \t\r\n\"'")
    return "\\" in name or bool(re.match(r"/|~|\.{1,2}/|[A-Za-z]:/|file:", name, re.I))


def file_name(name):
    """The last part of a path. Any other name comes back as it is."""
    if not is_path(name):
        return name
    name = name.strip(" \t\r\n\"'")
    text = re.sub("^file:", "", name, flags=re.I)
    parts = [urllib.parse.unquote(p) if text != name else p
             for p in re.split(r"(?:[/\\]|%2f|%5c)+", text, flags=re.I) if p.strip()]
    network = re.match(r"\\\\|//[^/]", text)       # the first two parts are a computer and a share
    if (len(parts) < (3 if network else 1) or parts[-1] in (".", "..")
            or len(parts) == 1 and re.match("~|[A-Za-z]:$", parts[0])):
        return "(no file name)"
    return one_line(parts[-1], None)


def with_words(name, was_path):
    return "%s %s" % (name, PATH_WORDS) if was_path else name


def short_name(name):
    """A model name for one line of text, without the folders of a path."""
    return with_words(one_line(file_name(name)), is_path(name))


def fits(name, model):
    """True if a server's name for a model is the one asked for, or the file name of that path."""
    if is_path(name) and is_path(model):
        name, model = (re.sub(r"[/\\]+", "/", n.strip()).rstrip("/") for n in (name, model))
    else:
        name, model = file_name(name), file_name(model)
    return name in (model, model + ":latest")


def hide_paths(text, known=()):
    """The text of a server message without the folders of a path.

    known: names that can be a path. Of these the file name stays, any other path is removed."""
    forms = {}
    for name in known:
        if is_path(name) and len(name.strip()) > 3:
            for form in (name, json.dumps(name)[1:-1], json.dumps(name, ensure_ascii=False)[1:-1],
                         name.replace("/", "\\/")):
                forms[form] = short_name(name)
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, forms[form])
    return PATH_IN_TEXT.sub(lambda m: (m.group(1) or "") + "[path removed]", text)


def report_date(path):
    """The date that a report file carries, or the time the file was last changed. UTC."""
    date = None
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        found = re.search(r"^\| (?:Date|Checked) \(UTC\) \| (\S+) \|$", text, re.M)
        date = found.group(1) if found else json.loads(text)["date_utc"]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    if not (isinstance(date, str)
            and re.fullmatch(r"[0-9]{4}(-[0-9]{2}){2}T[0-9]{2}(:[0-9]{2}){2}Z", date)):
        date = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(path)))
    return date.replace(":", "")


def keep_earlier(path):
    """Move the file at this path to a free name with its own date. Returns that name."""
    stem, end = os.path.splitext(path)
    stem, number = "%s.%s" % (stem, report_date(path)), 1
    while True:
        new = stem + (".%d" % number if number > 1 else "") + end
        try:
            open(new, "x").close()      # takes the name, and never one that exists
            break
        except FileExistsError:
            number += 1
    try:
        os.replace(path, new)
    except OSError:
        os.remove(new)
        raise
    return new


class NotAReport(OSError):
    """The report would replace a file that is not an earlier report."""


def new_name(path):
    """A free name beside the report. The new report is written there first."""
    return "%s.%s.new" % (os.path.realpath(path), os.urandom(4).hex())


def check_out(path):
    """Raise OSError if the report cannot be written. Leave no new file."""
    if os.path.dirname(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        open(path, "a").close()
    if is_screen(path) or is_open_file(path):
        return
    new = new_name(path)
    try:
        open(new, "x").close()
    except OSError as exc:      # name the place that the user gave
        raise OSError(exc.errno, exc.strerror, os.path.dirname(path) or ".") from None
    os.remove(new)


def is_report(path, command):
    """True if the file holds one report of this command, in one of the three forms, and no more."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        if text.startswith(HEADS[command]):
            return (text.count(HEADS[command]) == 1
                    and text.rstrip("\n").rpartition("\n")[2].startswith("Method: "))
        if text.startswith("<?xml"):
            return (text.count("<testsuite ") == 1 and text.endswith("</testsuites>\n")
                    and '<property name="command" value="%s" />' % command in text)
        report = json.loads(text)
    except (ValueError, RecursionError):
        return False
    return (isinstance(report, dict) and report.get("command") == command
            and {"tool", "probes"} <= set(report) and bool({"verdict", "outcome"} & set(report)))


def is_screen(path):
    """True for the file that this command prints to, for example with --out /dev/stdout > FILE."""
    if not os.path.exists(path):
        return False
    try:
        with open(path, "a") as fh:     # os.stat gives /dev/stdout another device number
            # Python sets sys.stdout to None if number 1 is closed at the start. Then a file that
            # is opened later, also the report itself, can get this number.
            return (sys.stdout is not None
                    and os.path.samestat(os.fstat(fh.fileno()), os.fstat(1)))
    except OSError:
        return False


def keep_files(option, out, command, probes):
    """Raise OSError if a report in `out` would replace anything but an earlier report."""
    # NEW/../FILE is found only once the folder NEW is made. realpath gives FILE before that.
    path = out if os.path.exists(out) else os.path.realpath(out)
    if not os.path.exists(path):
        return
    if probes and os.path.exists(probes) and os.path.samefile(path, probes):
        raise NotAReport("%s is the same file as --probes: %s. It was not changed" % (option, out))
    if (os.path.isfile(path) and os.path.getsize(path) and not is_screen(path)
            and not is_report(path, command)):
        raise NotAReport("%s exists and is not an earlier report of this command. "
                         "It was not changed" % out)


def is_open_file(path):
    """True for a place that cannot be replaced: /dev/null, a named pipe, or /dev/stderr 2> FILE."""
    return os.path.exists(path) and (not os.path.isfile(path) or os.path.abspath(path).startswith(
        ("/dev/std", "/dev/fd/")))


def create(path):
    # A server can send half of a character pair. That must not cost a run its report.
    return open(path, "x", encoding="utf-8", errors="backslashreplace", newline="\n")


def write_files(files, command, probes):
    """Write every file in full beside its place first, so that an earlier one is not lost.

    files: (option, path, True if the user gave the name, a function that writes to a file).
    An earlier report under a name that the user gave is replaced. One under a default name is
    kept under a name with its own date.
    Returns (lines that say where earlier reports went, the paths that were replaced)."""
    ready, done, moved, replaced = [], [], [], []
    try:
        for option, path, given, write in files:
            if is_screen(path):         # a second way into the same file would write over the first
                write(sys.stdout)
                sys.stdout.flush()
            elif is_open_file(path):
                with open(path, "a", encoding="utf-8", errors="backslashreplace") as fh:
                    write(fh)
            else:
                new = new_name(path)
                with create(new) as fh:
                    ready.append((option, path, given, new))
                    write(fh)
                    fh.flush()
    except BaseException:
        for _, _, _, new in ready:
            os.remove(new)
        raise
    while ready:
        option, path, given, new = ready[0]
        target = os.path.realpath(path)
        try:
            keep_files(option, path, command, probes)       # look again, because a run takes its time
            if os.path.exists(target):
                if any(os.path.samefile(target, other) for other in done):
                    raise NotAReport("%s is the same file as another output of this run" % path)
                os.chmod(new, stat.S_IMODE(os.stat(target).st_mode))
            size = os.path.getsize(target) if os.path.exists(target) else None
            if size is not None and (given or not size):
                os.replace(new, target)
                replaced += [path] if size else []
            else:
                if size:
                    earlier = target if os.path.islink(path) else path
                    moved.append("The earlier file %s was kept as %s." % (path, keep_earlier(earlier)))
                settle(new, target)
        except OSError as exc:
            raise NotAReport("%s. The new report is complete, in %s" % (
                exc, " and ".join(name for _, _, _, name in ready))) from None
        done.append(target)
        del ready[0]
    return moved, replaced


def settle(new, target):
    """Give the file its name, but not in place of a file that has got this name since."""
    try:
        os.link(new, target)
    except FileExistsError:
        raise NotAReport("%s appeared during the run. It was not changed" % target) from None
    except OSError:             # no hard links in this folder
        os.rename(new, target)
    else:
        os.remove(new)


def reported_model(server, model):
    """The model name of the replies, if it is not the one that was asked for. One line."""
    value = server.get("model_reported_not_checked")
    other = server.get("model_reported_other_path")
    if value is None or value in (model, model + ":latest") and not other:
        return None
    return "%s (reported by the server, not checked%s)" % (
        with_words(one_line(value), server.get("model_reported_was_path")),
        ". It is another path than --model" if other else "")


def second_left(results):
    """(second tests that were not run, second tests that were needed)."""
    needed = [r["second_test"]["status"] for r in results if r.get("second_test")]
    return needed.count("not_run"), len(needed)


def cut_note(summary):
    """The sentence of a local run on answers that were cut, or None."""
    cut = summary["probes_truncated"]
    return ("%d of %d probes had answers that were cut, at --max-tokens or at the context length. "
            "Only the text up to the cut was compared." % (cut, summary["probes_planned"])
            ) if cut else None


def fingerprint(server):
    """The fingerprint that the replies of a local server carried, or None. One line."""
    value = server.get("fingerprint_reported_not_checked")
    if value is None:
        return None
    return "%s (reported by the server, not checked%s)" % (
        one_line(value), "" if server["reported_fingerprint_constant"] else ", and it changed during the run")


def names(report, planned):
    """One name for each probe. GitLab ignores a second test with the same name.

    planned: the ids of all planned probes, for those that are not in the report."""
    out = {k: "probe %d: %s" % (k, plain(name)) for k, name in enumerate(planned, 1)
           if name is not None}
    entries = (report["probes"] + report.get("failed_probes", [])
               + report.get("not_run_probes", []))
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


def not_confirmed(results):
    """The words for a run in which no difference came back, for both commands."""
    valid = [r for r in results if r["valid"]]
    found = Counter(r["second_test"]["status"] for r in valid if r["paths_differ"])
    n = sum(found.values())
    return "%s%d of %d valid probes differed in the first test. In the second test: %s.%s" % (
        "A difference was seen once and did not come back. " if set(found) == {"no_difference"}
        else "A difference was seen once and was not confirmed. ", n, len(valid),
        ", ".join("%d %s" % (found[key], words) for key, words in (
            ("no_difference", "without a difference"),
            ("other_answers", "with other answers than before"),
            ("not_valid", "not valid"), ("failed", "with a failed call"),
            ("not_run", "not run")) if found[key]), " This is no finding and no pass.")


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


def junit(report, planned=()):
    """JUnit XML with one test case for each planned probe.

    failure: a valid probe that differs, in a run whose outcome is divergence. With a second
    test only if that confirmed it. passed: a valid probe that does not differ, in a run with a
    verdict. skipped: the rest, so a run without a verdict has no passed test."""
    summary, shown = report["summary"], names(report, planned)
    kind = "cachecheck.%s" % (("hosted." + report["provider"]) if "provider" in report
                              else "local." + report["runtime"])
    entries = {e["probe"]: e for e in report["probes"]}
    lost = {e["probe"] for e in report.get("failed_probes", [])}
    not_run = {e["probe"] for e in report.get("not_run_probes", [])}
    cases, failures, skipped, seconds, timed = [], 0, 0, 0.0, False
    for number in range(1, summary["probes_planned"] + 1):
        case = ElementTree.Element("testcase", {
            "classname": kind, "name": shown.get(number, "probe %d" % number)})
        cases.append(case)
        entry = entries.get(number)
        # The folder of saved calls, where the name of the case does not show it.
        folder = (entry or {}).get("folder")
        place_of = (" Folder of the saved calls: %s." % plain(folder)
                    if folder and folder != entry["probe_id"] else "")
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
            failure.text = text + " The JSON report has the numbers of each call." + place_of
            failures += 1
            continue
        reason = (skip_reason(entry, report) if entry else
                  "A request of this probe failed. The log of the command has the message."
                  if number in lost else "Not run. " + (report.get("stopped") or report["reason"])
                  if number in not_run else "Not run. The run stopped early.")
        if reason:
            reason += place_of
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
    for text in (report["reason"], report["next_step"]):
        lines += [cell(text), ""] if text else []
    for text in (report["stopped"], cut_note(s)):
        lines += ["Note: " + cell(text), ""] if text else []
    lines += ["| | |", "|---|---|",
              "| Runtime | %s |" % cell(report["server"]["build_info"] or report["runtime"]),
              "| Model | %s |" % cell(with_words(report["model"], report["model_was_path"]))]
    shown = reported_model(report["server"], report["model"])
    lines += ["| Model in the replies | %s |" % cell(shown)] if shown else []
    shown = fingerprint(report["server"])
    lines += ["| Fingerprint | %s |" % cell(shown)] if shown else []
    lines += [
              "| Date (UTC) | %s |" % report["date_utc"],
              "| Probes | %d planned, %d valid, %d different, %d failed |" % (
                  s["probes_planned"], s["probes_valid"], s["probes_diverged"],
                  s["probes_failed"])]
    lines += ["| Not run | %d probes |" % s["probes_not_run"]] if s["probes_not_run"] else []
    lines += [
              "| Second test | %s |" % (
                  "off" if not report["confirm"] else
                  "%d of %d probes that differed were confirmed" % (
                      s["probes_confirmed"], s["probes_differed_first"])
                  if s["probes_differed_first"] else "not needed, no valid probe differed")]
    first = report["preflight"]
    lines.append("| First check | %s |" % (
        "off" if first is None else {
            "yes": "a verdict is possible", "no": "a verdict is not possible",
            "not clear": "not clear if a verdict is possible"}[first["outcome"]]))

    def shown(entry, path):
        return ", ".join("unknown" if x["cached_tokens"] is None else str(x["cached_tokens"])
                         for x in entry.get(path, [])) or "none"

    lines += ["", "| Probe | Result | Reused, warm | Reused, cold | Note |",
              "|---|---|---|---|---|"]
    rows = {e["probe"]: (("different" if counted(e, report) else "different once, not confirmed")
                         if e["valid"] and e["paths_differ"] else
                         "same" if e["valid"] else "inconclusive", "; ".join(e["problems"]), e)
            for e in report["probes"]}
    rows.update({e["probe"]: ("failed", "a request failed", e) for e in report["failed_probes"]})
    if report["stopped"]:
        rows.update({e["probe"]: ("not run", "", e) for e in report["not_run_probes"]})
    for number in sorted(rows):
        result, note, entry = rows[number]
        if result == "different" and entry["first_difference_char"] is not None:
            note = "first difference at character %d" % entry["first_difference_char"]
        lines.append("| %s | %s | %s | %s | %s |" % (
            cell(number if entry["probe_id"] is None else entry["probe_id"]), result,
            shown(entry, "cache_path"), shown(entry, "recompute_path"), cell(note)))
    twice = [e for e in report["probes"] if e["second_test"]]
    if twice:
        lines += ["", "| Probe, second test | Result | Reused, warm | Reused, cold | Note |",
                  "|---|---|---|---|---|"]
    for entry in twice:
        again = entry["second_test"]
        lines.append("| %s | %s | %s | %s | %s |" % (
            cell(entry["probe"] if entry["probe_id"] is None else entry["probe_id"]),
            again["status"].replace("_", " "), shown(again, "cache_path"),
            shown(again, "recompute_path"), cell("; ".join(again["problems"]))))
    lines += ["", "A difference shows that warm and cold requests disagree. It does not prove that "
              "the cache is the only cause.", "", "Method: " + report["method"], ""]
    return "\n".join(lines)
