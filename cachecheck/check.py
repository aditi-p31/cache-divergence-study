#!/usr/bin/env python3
"""Find your model server, pick the right test and run it.

  llm-cachecheck check                        look for a server on this computer
  llm-cachecheck check http://127.0.0.1:8000  test this server
  llm-cachecheck check 8000                   the same, by its port

Works with llama.cpp, vLLM, SGLang and Ollama. Another server that answers
/v1/chat/completions gets a first check, which says if a result is possible.
It asks 20 short conversations with the cache and without it, one at a time.
"""

import argparse
import http.client
import ipaddress
import os
import re
import sys
import urllib.parse

if __package__:
    from importlib import import_module
    cc = import_module(__package__)
    from . import local_runtime
else:
    import cachecheck as cc
    import local_runtime

# The usual address of each server. Only this computer is searched.
PORTS = ((8080, "llama.cpp"), (8000, "vLLM"), (30000, "SGLang"), (11434, "Ollama"), (1234, "LM Studio"))
OWNERS = {"vllm": "vLLM", "sglang": "SGLang", "llamacpp": "llama.cpp"}
ONE_SERVER = ("vLLM", "SGLang")
KEYED = "a server that asks for a key"
SELF_HOSTED = ("llama.cpp",) + ONE_SERVER
START = """No model server answers on this computer. Start yours, then run llm-cachecheck check again.

  llama.cpp   llama-server -m model.gguf -np 1 --cache-ram 0
  vLLM        vllm serve MODEL --generation-config vllm --enable-prompt-tokens-details
  SGLang      python -m sglang.launch_server --model-path MODEL --enable-cache-report
  Ollama      open the app, or run ollama serve

Does it use another address?  llm-cachecheck check http://127.0.0.1:9000
No server at hand?            llm-cachecheck demo"""


class Stop(Exception):
    """A plain sentence for the person at the screen."""


def address(text):
    """Accept a port, a host or any address of the API that people copy."""
    if os.path.isfile(text):
        raise Stop("This is a file, not a server address. To see what changed between two reports:  "
                   "llm-cachecheck compare BEFORE AFTER")
    if text.isascii() and text.isdecimal():
        text = "127.0.0.1:" + text
    if "://" not in text:
        text = "http://" + text
    try:
        parts = urllib.parse.urlsplit(text)
        parts.port
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
        raise Stop("This is not a server address. Example: http://127.0.0.1:8000")
    if parts.username is not None or parts.query or parts.fragment:
        raise Stop("Give the plain address of the server, without a name, a password or a question mark.")
    # Servers print 0.0.0.0 or [::] at their start. Both mean this computer.
    place = re.sub(r"^(0\.0\.0\.0|\[::\])(?=:|$)", "127.0.0.1", parts.netloc)
    path = re.sub(r"/v1(/chat/completions|/completions|/models)?/?$", "", parts.path).rstrip("/")
    return "%s://%s%s" % (parts.scheme, place, path)


def on_this_computer(url):
    host = urllib.parse.urlsplit(url).hostname
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def ask(url, path, key=None, timeout=3):
    """One GET. None if there is no usable JSON object at this address."""
    get = local_runtime.http_json if on_this_computer(url) else cc.http_json
    try:
        data = get(url + path, None, key, timeout)
    except cc.RequestError as exc:
        if str(exc).startswith(("HTTP 401", "HTTP 403")):
            raise Stop("%s asks for a key. Add --api-key KEY, or set CACHECHECK_API_KEY." % url)
        return None
    except (http.client.HTTPException, OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def rows(data, field):
    found = data.get(field) if data else None
    return [m for m in found if isinstance(m, dict)] if isinstance(found, list) else []


def text(value):
    return value if isinstance(value, str) and value else None


def identify(url, key=None):
    """What runs here: name, version and models. None if nothing answers."""
    listed = ask(url, "/v1/models", key)
    models = rows(listed, "data")
    names = [m["id"] for m in models if text(m.get("id"))]
    owner = next((OWNERS[m["owned_by"]] for m in models if m.get("owned_by") in OWNERS), None)
    if owner in ONE_SERVER:
        return dict(name=owner, version=text((ask(url, "/version", key) or {}).get("version")), models=names)
    if owner is None:
        version = text((ask(url, "/api/version", key) or {}).get("version"))
        tags = ask(url, "/api/tags", key) if version else None
        if tags is not None:
            # Embedding models cannot answer a question.
            names = [m["name"] for m in rows(tags, "models") if text(m.get("name")) and "embed" not in m["name"]]
            return dict(name="Ollama", version=version, models=names)
    props = ask(url, "/props", key) or {}
    if owner or "total_slots" in props or "default_generation_settings" in props:
        return dict(name="llama.cpp", version=text(props.get("build_info")), models=names)
    if listed is None:
        return None
    if ask(url, "/api/v0/models", key) and rows(ask(url, "/api/v0/models", key), "data"):
        return dict(name="LM Studio", version=None,
                    models=[n for n in names if "embed" not in n])
    return dict(name="a server with an OpenAI-style API", version=None, models=names)


def search():
    """Look at the usual ports of this computer. No key is ever sent here."""
    found = []
    for port, _ in PORTS:
        url = "http://127.0.0.1:%d" % port
        try:
            server = identify(url)
        except Stop:
            server = dict(name=KEYED, version=None, models=[])
        if server:
            found.append((url, server))
    return found


def label(server):
    return server["name"] + (" " + server["version"] if server["version"] else "")


def choose(server, model):
    """The model to test. A person decides if there is more than one."""
    if model or server["name"] == "llama.cpp":
        return model
    names = server["models"]
    if len(names) == 1:
        return names[0]
    if not names:
        raise Stop("%s has no model yet. Load one first, or name it with --model NAME." % label(server))
    more = "\n  and %d more" % (len(names) - 12) if len(names) > 12 else ""
    raise Stop("%s has %d models. Pick one with --model:\n\n  %s%s" % (
        label(server), len(names), "\n  ".join("--model " + n for n in names[:12]), more))


def command(url, server, model):
    """The full command for this server. Everything that check does can be done with it."""
    name = server["name"]
    if name == "llama.cpp":
        return [], ["--base-url", url] + (["--model", model] if model else [])
    if name in ONE_SERVER:
        return [], ["--mode", "one-server", "--base-url", url, "--model", model]
    if name == "Ollama":
        return ["local"], ["--base-url", url, "--model", model]
    return ["local"], ["--runtime", "openai-compatible", "--base-url", url, "--model", model] + (
        ["--unload-call", "lmstudio"] if name == "LM Studio" else [])


def shown(word):
    return word if re.fullmatch(r"[\w@%+=:,./-]+", word) else "'%s'" % word.replace("'", "'\\''")


class Options(argparse.ArgumentParser):
    """One line for a mistake, in place of every option of the test."""

    def error(self, message):
        self.exit(2, "%s\nHow it works: llm-cachecheck check --help\n" % (message[:1].upper() + message[1:]))


def parser():
    ap = Options(
        prog="llm-cachecheck check", description=__doc__, allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        usage="llm-cachecheck check [ADDRESS] [--model NAME] [options]",
        epilog="ADDRESS is an address or a port. Put it first. Without it, the usual ports of this computer are\n"
               "searched: 8080, 8000, 30000, 11434 and 1234.\n\n"
               "Exit code: 0 no answer changed, 1 at least one changed, 2 no result.\n"
               "More options for special cases: llm-cachecheck check --all-options")
    ap.add_argument("--model", metavar="NAME", help="needed only if the server has more than one")
    ap.add_argument("--probes", metavar="FILE", help="your own two-turn conversations")
    ap.add_argument("--n", metavar="N", help="number of conversations (default: all 20)")
    ap.add_argument("--baseline", metavar="REPORT", help="an earlier report, to see only what is new")
    ap.add_argument("--out", metavar="FILE", help="where to save the report")
    ap.add_argument("--api-key", metavar="KEY", help="key of your own server (or set CACHECHECK_API_KEY)")
    ap.add_argument("--dry-run", action="store_true", help="find the server, show the full command and stop")
    ap.add_argument("--all-options", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--port", "--base-url", dest="server", help=argparse.SUPPRESS)
    return ap


def split_address(rest):
    """Take the address out of the words that argparse did not know. The value of an option is not an address."""
    for i, word in enumerate(rest):
        if not word.startswith("-") and (i == 0 or "://" in word and not rest[i - 1].startswith("-")):
            return word, rest[:i] + rest[i + 1:]
    return None, rest


def plan(args, rest):
    key = args.api_key or os.environ.get("CACHECHECK_API_KEY")
    if args.address:
        url = address(args.address)
        if re.search(r"(^|\.)(openai|anthropic|googleapis|amazonaws|deepseek|together|fireworks|groq|mistral|"
                     r"openrouter)\.(com|ai|xyz|azure\.com)$", urllib.parse.urlsplit(url).hostname):
            raise Stop("This is a paid API. See the cost first:  llm-cachecheck hosted --help")
        server = identify(url, key)
        if server is None:
            raise Stop("Nothing that looks like a model server answers at %s.\nTo search this computer, leave the "
                       "address out:  llm-cachecheck check" % url)
    else:
        found = search()
        if not found:
            raise Stop(START)
        if len(found) > 1:
            raise Stop("There is more than one server here. Pick one:\n\n" + "\n".join(
                "  llm-cachecheck check %-23s %s" % (u, label(s)) for u, s in found))
        url, server = found[0]
        if server["name"] == KEYED:
            # The key goes only to a server that the person named.
            raise Stop("The server at %s asks for a key. Name it to send yours:\n\n  llm-cachecheck check %s "
                       "--api-key KEY" % (url, url))
    if not on_this_computer(url) and server["name"] not in SELF_HOSTED:
        raise Stop("%s is not on this computer. For a paid API, see the cost first:  llm-cachecheck hosted --help\n"
                   "For your own machine:  llm-cachecheck local --help  (option --allow-remote)" % url)
    model = choose(server, args.model)
    first, options = command(url, server, model)
    for name in ("probes", "n", "baseline", "out"):
        value = getattr(args, name)
        if value is not None:
            if name == "baseline" and first:
                raise Stop("With %s, save both reports first. Then:  llm-cachecheck compare BEFORE AFTER" % label(server))
            options += ["--" + name, value]
    return server, url, model, first, options + rest, key


def main(argv=None):
    ap = parser()
    args, rest = ap.parse_known_args(argv)
    if args.all_options:
        print("These options work with llama.cpp, vLLM and SGLang. check fills in --base-url, --mode and --model.\n"
              "For Ollama and other servers see  llm-cachecheck local --help\n")
        return cc.run_cli(["--help"], argparse.ArgumentParser)
    args.address, rest = split_address(rest)
    if args.server:
        if args.address:
            ap.error("give one address")
        args.address = args.server
    if rest and not rest[0].startswith("-"):
        ap.error("give one address")
    if any(w.startswith("--a") for w in rest):
        ap.error("write --api-key in full")      # its value must never be shown as another option
    private = any(w.startswith("--sh") for w in rest)
    try:
        server, url, model, first, options, key = plan(args, rest)
    except Stop as exc:
        # A shared run must not show an address or a model name, also not in the log of a CI job.
        print("Cannot start. Run it once without --share-only to see why." if private else exc, file=sys.stderr)
        return 2
    if args.dry_run or not private:
        out = sys.stdout if args.dry_run else sys.stderr
        print("Found %s at %s%s." % (label(server), url, ", model " + model if model else ""), file=out)
        if first:
            print("The test unloads and reloads the model many times. Nobody else should use it now.", file=out)
        print("Full command: llm-cachecheck %s\n" % " ".join(map(shown, first + options)), file=out)
    if args.dry_run:
        return 0
    if first:
        if key and "--key-env" not in options:
            os.environ["CACHECHECK_API_KEY"] = key
            options += ["--key-env", "CACHECHECK_API_KEY"] if server["name"] != "Ollama" else []
        return local_runtime.main(options)
    code = cc.main(options + (["--api-key", key] if key else []), argparse.ArgumentParser if private else Options)
    if not private and code != 2:
        report = args.out or "cachecheck_report.json"
        print("\nNext:")
        if args.n and not args.probes and args.n != "20":
            print("  Ask all 20 conversations   llm-cachecheck check")
        print("  Use your own prompts       llm-cachecheck check --probes FILE")
        if not args.baseline:
            print("  After an upgrade           llm-cachecheck check --out new.json --baseline %s" % shown(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
