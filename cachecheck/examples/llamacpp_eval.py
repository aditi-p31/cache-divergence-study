"""Record one paired numeric evaluation on a dedicated localhost llama.cpp server."""
import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import sys

if __package__ and __package__.startswith("llm_cachecheck"):
    import llm_cachecheck as cachecheck
    from llm_cachecheck import evaluation
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import cachecheck
    import evaluation


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def number(text):
    """Strict answer format. Never use Python eval on generated text."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if not re.fullmatch(r"\$?-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", value):
        return None
    return Decimal(value.lstrip("$").replace(",", ""))


def read_questions(path, expected):
    items = []
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = cachecheck.strict_json(line)
            question = record["question"]
            gold = number(record["answer"].rsplit("####", 1)[-1])
            if (not isinstance(question, str) or not question.strip()
                    or question in seen or gold is None):
                raise ValueError("invalid item")
            seen.add(question)
            items.append((question, gold))
    if len(items) != expected or not items:
        raise ValueError("unexpected count")
    return items


def collect(items, request, worked=False):
    """Two fresh primes, two warm reads and two cold controls per question."""
    props = request("/props", None)
    slots = props.get("total_slots")
    if props.get("error") is not None or type(slots) is not int or slots != 1:
        raise ValueError("expected one llama.cpp slot")
    identities = set()
    response_ids = cachecheck.ResponseIDs()
    rows = []

    def chat(messages, warm, limit):
        response = request("/v1/chat/completions", {
            "messages": messages, "cache_prompt": warm, "temperature": 0,
            "seed": 42, "max_tokens": limit, "stream": False,
        })
        identity = (response.get("model"), response.get("system_fingerprint"))
        if any(not isinstance(v, str) or not v.strip() for v in identity):
            raise ValueError("server did not identify the build and model")
        identities.add(identity)
        if len(identities) != 1:
            raise ValueError("server changed")
        choice = cachecheck.text_choice(response)
        response_ids.check(response)
        if choice.get("finish_reason") not in ("stop", "length", "max_tokens"):
            raise ValueError("unexpected finish reason")
        msg = choice["message"]
        if msg.get("reasoning_content") or msg.get("reasoning") or msg.get("audio") is not None:
            raise ValueError("expected a plain response")
        # An unscored one-token prime can contain only whitespace.
        if not isinstance(msg.get("content"), str) or (limit > 1 and not msg["content"].strip()):
            raise ValueError("empty scoreable response")
        usage = response["usage"]
        if (not isinstance(usage, dict) or not cachecheck.token_count(usage.get("prompt_tokens"))
                or not cachecheck.token_count(usage.get("completion_tokens"))
                or usage["completion_tokens"] > limit):
            raise ValueError("invalid completion count")
        # The numeric protocol uses plain text for both primes and scored calls.
        for field, keys in (("prompt_tokens_details", ("audio_tokens",)),
                            ("completion_tokens_details", ("audio_tokens", "reasoning_tokens"))):
            details = usage.get(field)
            if details is None:
                continue
            if not isinstance(details, dict) or any(
                    details.get(k) is not None and cachecheck.token_count(details[k]) != 0 for k in keys):
                raise ValueError("unexpected token details for a plain response")
        return response

    for index, (question, gold) in enumerate(items, 1):
        instruction = ("Show a short calculation. End on a separate line with #### followed by "
                       "the final number only." if worked else
                       "Respond with only the final numeric answer. No explanation.")
        messages = [{"role": "user", "content": question + "\n" + instruction}]
        prompt = digest(json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
        runs = {}
        for run in evaluation.RUNS:
            warm = run.startswith("A")
            if warm:
                prime = chat(messages, False, 1)
                if cachecheck.cached_tokens(prime) != 0:
                    raise ValueError("prime was not cold")
            result = chat(messages, warm, 256 if worked else 32)
            choice = result["choices"][0]
            tokens = result["usage"]["prompt_tokens"]
            cached = cachecheck.cached_tokens(result)
            if warm and (not cached or cached < tokens - 1 or prime["usage"]["prompt_tokens"] != tokens):
                raise ValueError("incomplete hit")
            answer = choice["message"]["content"]
            # Preserve the original scoring rule. In worked mode a bare number
            # also parses. We do not enforce presence or position of the marker.
            candidate = answer.rsplit("####", 1)[-1] if worked else answer
            runs[run] = evaluation.observation(prompt, tokens, cached, digest(answer),
                                              choice["finish_reason"], number(candidate) == gold)
        rows.append(evaluation.paired_row(index, digest(question), runs))
    return rows


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally quotes malformed arguments, including private paths.
        self.exit(2, "Invalid options, port or evidence path. See --help.\n")


def main(argv=None):
    p = _Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("questions", type=Path, help="JSON Lines with question and answer strings")
    p.add_argument("--expected", type=int, required=True, help="number of planned questions")
    p.add_argument("--evidence", type=Path, required=True, help="new private CSV path")
    p.add_argument("--worked", action="store_true",
                   help="score text after the last ####, or the entire response if absent "
                        "(256-token cap instead of 32)")
    p.add_argument("--port", type=int, default=8080, help="server on 127.0.0.1 (default 8080)")
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535 or os.path.lexists(args.evidence):
        p.error("use a valid port and a new evidence path")

    def request(route, body):
        return cachecheck.http_json("http://127.0.0.1:%d%s" % (args.port, route),
                                    body, os.environ.get("CACHECHECK_API_KEY"), 120)

    try:
        rows = collect(read_questions(args.questions, args.expected), request, worked=args.worked)
        result = evaluation.analyze(rows, args.expected, min_hit_percent=100)
        evaluation.write_csv(args.evidence, rows)
    except KeyboardInterrupt:
        print("Collection interrupted. Discard any incomplete evidence file.", file=sys.stderr)
        return 2
    except cachecheck.ResponseIDError:
        print("Check for missing, invalid or repeated response IDs. Verify fresh requests.", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, RecursionError, cachecheck.RequestError):
        print("Could not collect complete pairs. Check the input, single slot, model identity, "
              "explicit hit and miss counts, and evidence path.", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
