"""Local servers with an OpenAI-compatible API, for llm-cachecheck-local.

A reply counts only by the numbers that the server puts in it. A cold request needs a way to
make the server drop its state: a documented call of the server, or a program of the user.
Whether that worked is read from the next reply, never from the time it took.

Every path, port and field name of a server is from its own pages. reference/LOCAL.md has the
addresses and the date they were read, and the list of real runs. The presets lemonade and
tabbyapi were run only against stand-ins that were written from these pages, in
test_local_servers.py.

Standard library only. Python 3.8 or newer.
"""

import hashlib
import http.client
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

if __package__:
    import llm_cachecheck as cc
    from llm_cachecheck import ci_report, hosted
    from llm_cachecheck.log_convert import reply_identity
else:
    import cachecheck as cc
    import ci_report
    import hosted
    from log_convert import reply_identity


SHORTEST_KEY = 8
# Documented calls that end a loaded model: (path, body, must it succeed). {model} is --model.
# An unload call may fail, because the model may not be loaded. The next reply shows the truth.
UNLOAD_CALLS = {
    "lemonade": [("/v1/unload", {"model_name": "{model}"}, False)],
    "lmstudio": [("/api/v1/models/unload", {"instance_id": "{model}"}, False)],
    # A chat request does not load a model here, unless inline loading is on.
    "tabbyapi": [("/v1/model/unload", None, False),
                 ("/v1/model/load", {"model_name": "{model}"}, True)],
}
# Fields that this command sets itself, or that would change the form of the reply.
FIXED_FIELDS = {"model", "messages", "temperature", "max_tokens", "max_completion_tokens", "seed",
                "stream", "stream_options", "n", "tools", "tool_choice"}


class ColdError(cc.RequestError):
    """The cold state could not be reached. It will most likely fail again."""


class GoneError(ColdError):
    """The server did not answer again after the cold command."""


def timed_out(exc):
    """True if a request ended because no reply came within --timeout."""
    return any(isinstance(getattr(e, "reason", None) or e, (socket.timeout, TimeoutError))
               for e in causes_of(exc))


def causes_of(exc):
    """The error and those that led to it. The commands put their own words around an error."""
    found = []
    while exc is not None and exc not in found:
        found.append(exc)
        exc = exc.__cause__ or exc.__context__
    return found


def unanswered(exc):
    """True if a request timed out or could not connect. An answer with an error is an answer."""
    for e in causes_of(exc):
        reason = getattr(e, "reason", None)
        if isinstance(e, (GoneError, ConnectionRefusedError)) or (
                isinstance(reason, OSError)
                and not isinstance(reason, (ConnectionResetError, BrokenPipeError))):
            return True
    return timed_out(exc)


def context_refusal(text):
    """(prompt tokens, context length) if a server refused a prompt that is too long, else None.

    Knows two texts, both seen on 2026-12-22: the one of Ollama 0.40.25, which has no numbers,
    and the one of llama-server b10434. Another server's text is not recognised."""
    if not re.match("HTTP 400", text):
        return None
    if "the prompt is longer than the context length currently available to the model" in text:
        return None, None
    if ("exceed_context_size_error" not in text
            and "exceeds the available context size" not in text):
        return None
    found = re.search(r"request \(([0-9]{1,9}) tokens\) exceeds the available context size "
                      r"\(([0-9]{1,9}) tokens\)", text)
    return (int(found.group(1)), int(found.group(2))) if found else (None, None)


class Key(hosted.Secrets):
    """Keeps the key out of all text, also a key that is shorter than a hosted one."""

    def __init__(self, key=None):
        super().__init__(key)
        if key and not self.forms:
            self.forms = [key]


def base_url(value, allow_remote, key):
    """The server root. Raises ValueError with a sentence for the user."""
    try:
        parts = urllib.parse.urlsplit(value)
        host = parts.hostname
        parts.port
    except ValueError:
        raise ValueError("--base-url is not a valid address") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("--base-url must start with http:// or https:// and name a host")
    if parts.username is not None or parts.query or parts.fragment:
        raise ValueError("--base-url must not hold a user name, a query or a fragment")
    if not hosted.loopback(host):
        if not allow_remote:
            raise ValueError("--base-url is not on this computer. The command unloads the model "
                             "many times and is meant for a server that only you use. Add "
                             "--allow-remote if that is true for this one")
        if key and parts.scheme == "http":
            raise ValueError("plain http to another computer is refused with --key-env, because "
                             "the key would travel unprotected. Use https")
    root = value.rstrip("/")
    return root[:-3].rstrip("/") if root.endswith("/v1") else root


def split_command(text):
    """The program and its arguments, split as a shell would. Nothing is expanded."""
    windows = os.name == "nt"
    words = shlex.split(text, posix=not windows)
    if windows:         # keep each backslash, and drop the quotes around a word
        words = [w[1:-1] if len(w) > 1 and w[0] == w[-1] and w[0] in "\"'" else w for w in words]
    if not words or not words[0]:
        raise ValueError("no program")
    return words


def stop_program(child):
    """End a program that took too long, with the programs it started."""
    try:
        if os.name == "posix":
            os.killpg(child.pid, signal.SIGKILL)
        else:
            child.kill()
    except OSError:
        pass
    child.wait()


def run_program(words, timeout):
    """Run it without a shell. Its output can hold secrets, so it is never read or shown."""
    try:
        child = subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
    except (OSError, ValueError) as exc:
        raise ColdError("the cold command could not be started (%s)" % type(exc).__name__) from None
    try:
        code = child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_program(child)
        raise ColdError("the cold command did not end in time and was stopped. "
                        "See --cold-timeout") from None
    except BaseException:
        stop_program(child)
        raise
    if code:
        raise ColdError("the cold command failed with exit status %d. Its output is not shown. "
                        "Run it by hand to see it" % code)


def reuse_fields(data):
    """What the reply has in the fields for reused prompt tokens, without the empty ones."""
    found = [hosted.sub(hosted.sub(data, "usage"), "prompt_tokens_details").get("cached_tokens"),
             hosted.sub(data, "timings").get("cache_n"),
             hosted.sub(data, "x_lemonade_context").get("cached_prompt_tokens")]
    return [value for value in found if value is not None]


def reported_reuse(data):
    """Reused prompt tokens by the reply. None if it has no count, or two that disagree."""
    counts = {cc.token_count(value) for value in reuse_fields(data)}
    return counts.pop() if len(counts) == 1 else None


def without_folders(name):
    """A name that the server gave, or None. Of a path only the file name, and words that say so."""
    return name and ci_report.with_words(ci_report.file_name(name), ci_report.is_path(name))


def listed_models(raw):
    """The names in a reply of /v1/models. Empty if it is not a list in the usual form."""
    try:
        data = cc.strict_json(raw.decode("utf-8"))
        names = [m["id"] for m in data["data"]]
    except (ValueError, KeyError, TypeError, RecursionError):
        return []
    return names if all(isinstance(name, str) and name.strip() for name in names) else []


class OpenAICompatible:
    """A server that answers POST /v1/chat/completions."""

    default_url = None
    signal = ("usage.prompt_tokens_details.cached_tokens, timings.cache_n or "
              "x_lemonade_context.cached_prompt_tokens")
    signal_note = None
    unload_call = None
    placement = None            # nothing that every server says
    checks_first = True
    setup_words = "The reported model or server fingerprint"
    setup_problem = "reported model or server fingerprint changed during run"

    def __init__(self, args):
        self.args, self.url = args, args.base_url
        self.setup_change = None
        self.identity = {}
        self.listed = []                # the names under /v1/models, if the server gives a list
        self.fingerprints = []          # each different value, in the order of the replies
        self.other_models = []          # names in replies that are not the model asked for
        self.answered = {}              # the replies with each id
        self.unload_note = None
        # A redirect or a proxy could take the text or the key away.
        self.opener = urllib.request.build_opener(hosted.NoRedirect, urllib.request.ProxyHandler({}))
        self.calls = UNLOAD_CALLS.get(args.unload_call or self.unload_call)
        if args.cold_words:
            self.calls = None

    @property
    def cold_path(self):
        """command, call or none, for the report."""
        return ("command" if self.args.cold_words else
                "call: " + (self.args.unload_call or self.unload_call) if self.calls else "none")

    @property
    def start_note(self):
        """What the user must know before the first request, or None."""
        if self.calls is not UNLOAD_CALLS["tabbyapi"]:
            return None
        return ("TabbyAPI: the model is loaded again through its API. By its guide, config.yml "
                "options do not apply to such a load, except those named in use_as_default. The "
                "server keeps the changed settings after the run. See LOCAL.md.")

    @property
    def cold_name(self):
        return "runs of your cold command" if self.args.cold_words else "model loads"

    def _call(self, path, body=None, timeout=None, post=False):
        """One request. Returns (status, body). Raises RequestError without a full reply."""
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body or {}).encode("ascii") if post else None,
            headers={"Content-Type": "application/json",
                     "User-Agent": "llm-cachecheck/" + cc.__version__})
        if self.args.key:
            request.add_unredirected_header("Authorization", "Bearer " + self.args.key)
        try:
            with self.opener.open(request, timeout=timeout or self.args.timeout) as reply:
                raw = reply.read(hosted.REPLY_BYTES + 1)
                if len(raw) > hosted.REPLY_BYTES:
                    raise cc.RequestError("the reply is too large")
                return reply.status, raw
        except urllib.error.HTTPError as exc:
            with exc:
                try:
                    return exc.code, exc.read(64 * 1024)
                except (OSError, http.client.HTTPException):
                    return exc.code, b""
        except (OSError, http.client.HTTPException) as exc:
            cause = getattr(exc, "reason", None) or exc
            raise cc.RequestError("no complete reply from %s (%s)" % (
                path, type(cause).__name__ if not isinstance(cause, str) else "failed")) from exc

    def _refused(self, status, raw, path):
        names = [self.args.model, self.identity.get("model") or ""] + self.listed
        text = self.args.secrets.key(raw.decode("utf-8", "replace"))    # first: it can hold a slash
        text = " ".join(ci_report.hide_paths(text, names).split())[:300]     # before it is cut
        return "HTTP %d from %s: %s" % (status, path, "".join(
            c if c.isprintable() else " " for c in text))

    def _answers(self, timeout):
        """True if the server answers. 502, 503 and 504 mean that it is not ready."""
        try:
            return self._call("/v1/models", timeout=timeout)[0] not in (502, 503, 504)
        except cc.RequestError:
            return False

    def describe(self):
        try:
            status, raw = self._call("/v1/models")
        except cc.RequestError as exc:
            raise cc.RequestError("%s. Is the server running at this address? If it is starting, "
                                  "wait until it answers" % exc) from None
        if status in (401, 403):
            raise cc.RequestError("%s. The server wants a key. Name its variable in --key-env"
                                  % self._refused(status, raw, "/v1/models"))
        self.listed = listed_models(raw) if status == 200 else []
        return {"build_info": None, "model_digest": None}

    def _documented_call(self):
        self.unload_note = None
        for path, body, needed in self.calls:
            body = body and {k: v.replace("{model}", self.args.model) for k, v in body.items()}
            status, raw = self._call(path, body, post=True)
            if status == 200 and needed:
                # TabbyAPI answers a load call with a stream of events, and errors come in it.
                events = [line[5:] for line in raw.decode("utf-8", "replace").splitlines()
                          if line.startswith("data:")]
                if any('"error"' in e for e in events) or not any('"finished"' in e
                                                                  for e in events):
                    raise ColdError("the server did not report that %s finished" % path)
            elif status != 200:
                if needed or status in (401, 403):
                    raise ColdError(self._refused(status, raw, path))
                self.unload_note = "The call to %s was answered with HTTP %d." % (path, status)

    def _own_command(self):
        """Returns the time until which the server may still refuse because it is starting."""
        end = time.monotonic() + self.args.cold_timeout
        run_program(self.args.cold_words, self.args.cold_timeout)
        while not self._answers(max(0.1, min(5.0, end - time.monotonic()))):
            if time.monotonic() > end:
                raise GoneError("the server did not answer again after the cold command. "
                                "See --cold-timeout")
            time.sleep(0.1)
        return end

    def make_cold(self):
        if self.args.cold_words:
            return self._own_command()
        if self.calls:
            self._documented_call()
        return None

    def check_warm(self):
        """Nothing to ask here. The reply says what was reused."""

    def after_reply(self):
        pass

    def check_version(self):
        """Nothing to ask here. Each reply is compared with the first one."""

    def is_model(self, name):
        """True if a name in a reply is the model asked for."""
        return ci_report.fits(name, self.args.model)

    def send(self, messages, cold):
        args = self.args
        end = None
        if cold:
            end = self.make_cold()
        else:
            self.check_warm()
        body = dict({"model": args.model, "messages": messages, "stream": False, "temperature": 0,
                     "seed": args.seed, "max_tokens": args.max_tokens}, **(args.extra_body or {}))
        path = "/v1/chat/completions"
        while True:
            # A server that starts can still refuse. Then nothing was computed, so ask again.
            starting = end is not None and time.monotonic() < end
            try:
                status, raw = self._call(path, body, post=True)
            except cc.RequestError as exc:
                refused = isinstance(getattr(exc.__cause__, "reason", None), ConnectionRefusedError)
                if not (starting and refused):
                    raise
            else:
                if status != 503 or not starting:
                    break
            time.sleep(0.2)
        if status != 200:
            raise cc.RequestError(self._refused(status, raw, path))
        try:
            data = cc.strict_json(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise cc.RequestError("the reply is not valid JSON") from None
        choice = cc.text_choice(data)
        self._check_repeated(data)
        self._check_identity(data)
        self.after_reply()
        message, usage = choice["message"], hosted.sub(data, "usage")
        prompt, cached = cc.token_count(usage.get("prompt_tokens")), reported_reuse(data)
        if cached is not None and (prompt is None or cached > prompt):
            cached = None
        rejected = {}
        if cached is None and reuse_fields(data):
            rejected["rejected_cached_tokens"] = reuse_fields(data)[0]
        finish = choice.get("finish_reason")
        return {"content": message.get("content") or "",
                "reasoning": message.get("reasoning_content") or message.get("reasoning") or "",
                "finish_reason": finish if isinstance(finish, str) else None,
                "prompt_tokens": prompt,
                "completion_tokens": cc.token_count(usage.get("completion_tokens")),
                "cached_tokens": cached,
                "system_fingerprint": without_folders(data.get("system_fingerprint")),
                "prompt_eval_duration_ns": None, "load_duration_ns": None, **rejected}

    def _check_repeated(self, data):
        """A stored reply that is sent again belongs to an earlier request.

        This needs ids that differ. A server can also give every reply the same one."""
        if data.get("id") is None:
            return
        try:
            name = json.dumps(data["id"], sort_keys=True)
            text = hashlib.sha256(reply_identity(data).encode("utf-8", "surrogatepass")).digest()
        except (TypeError, ValueError, RecursionError):
            raise cc.RequestError("the id of the reply cannot be read") from None
        seen = self.answered.setdefault(name, set())
        if seen == {text}:
            raise cc.RequestError("the server sent the reply to an earlier request again")
        seen.add(text)

    def _check_identity(self, data):
        """The server's names for the model and for itself must stay the same."""
        now = {k: data.get(k) for k in ("model", "system_fingerprint")}
        if any(v is not None and not isinstance(v, str) for v in now.values()):
            raise cc.RequestError("malformed model name or server fingerprint")
        if now["model"] and not self.is_model(now["model"]):
            self.other_models.append(now["model"])
        if now["system_fingerprint"] not in self.fingerprints:
            self.fingerprints.append(now["system_fingerprint"])
        self.identity = self.identity or now
        if now != self.identity:
            first, changed = ({k: without_folders(v) for k, v in names.items()}
                              for names in (self.identity, now))
            if first == changed:
                changed["model"] = "%s, another path" % changed["model"]
            self.setup_change = self.setup_change or {"first": first, "changed": changed}
            self.args.serving_identity_changed = True

    def finish(self):
        """Leave the server as the last request left it. A model may stay loaded."""

    def reported(self):
        """The model name and the fingerprint that the replies carried. Not checked."""
        names = [name for name in self.fingerprints if name]
        model = self.identity.get("model")
        out = {"model_reported_not_checked": ci_report.file_name(model)} if model else {}
        if model and ci_report.is_path(model):
            out["model_reported_was_path"] = True
            wanted = self.args.model
            if (not ci_report.fits(model, wanted)
                    and ci_report.fits(ci_report.file_name(model), wanted)):
                out["model_reported_other_path"] = True
        return dict(out, **{"fingerprint_reported_not_checked": without_folders(names[0]),
                            "reported_fingerprint_constant": len(self.fingerprints) == 1}
                    if names else {})

    def settings(self):
        """What was sent and done, so that the run can be repeated from the report."""
        args = self.args
        body = args.extra_body or {}
        return {"extra_body": sorted(body) if args.no_text else body,
                "key_used": bool(args.key), "cold_timeout": args.cold_timeout,
                "cold_command_sha256": hashlib.sha256(args.cold_command.encode(
                    "utf-8", "backslashreplace")).hexdigest() if args.cold_command else None}


class Lemonade(OpenAICompatible):
    default_url = "http://127.0.0.1:13305"
    unload_call = "lemonade"


class TabbyAPI(OpenAICompatible):
    default_url = "http://127.0.0.1:5000"
    unload_call = "tabbyapi"
