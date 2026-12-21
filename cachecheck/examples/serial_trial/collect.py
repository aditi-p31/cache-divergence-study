"""Optional local collector for a fixed-order trial. Install the matching wheel first."""

import http.client
import json
import os
import sys

from llm_cachecheck import RequestError, __version__, controls, replay, serial_trial as trial
from llm_cachecheck import stability as st


def prepare(job):
    st._require(set(job) == {"schema_version", "passes", "settings", "pairs", "order", "requests"}
                and type(job["requests"]) is dict and type(job["settings"]) is dict
                and job["settings"] and type(job["pairs"]) is list, "invalid_job")
    bodies = job["requests"]
    models = set()
    for body in bodies.values():
        trial.validate_request(body)
        models.add(body["model"])
    st._require(len(models) == 1, "mixed_models")
    pairs = []
    for pair in job["pairs"]:
        st._require(type(pair) is dict and set(pair) == set(controls.GROUPS), "invalid_pair")
        item = {}
        for group, probe in pair.items():
            st._require(type(probe) is dict and "request_sha256" not in probe
                        and type(probe.get("id")) is str and probe["id"] in bodies, "invalid_probe")
            item[group] = dict(probe, request_sha256=trial.digest(bodies[probe["id"]]))
        pairs.append(item)
    plan = dict(schema_version=job["schema_version"], passes=job["passes"], order=job["order"],
                settings_sha256=trial.digest(job["settings"]), pairs=pairs)
    _, domains = trial._prepare(plan)
    st._require(bodies.keys() == domains.keys(), "unplanned_requests")
    return plan, domains


def parse(text, domain):
    kind, choices = domain
    text = text.strip()
    if kind == "label":
        return {"label": text} if text in choices else {"invalid": True}
    try:
        ranking = json.loads(text)
    except (ValueError, RecursionError):
        return {"invalid": True}
    if (type(ranking) is list and len(ranking) == len(choices)
            and all(type(v) is str for v in ranking) and set(ranking) == choices.keys()):
        return {"ranking": ranking}
    return {"invalid": True}


def collect(job, plan, domains, arm, endpoint, output):
    count = invalid = 0
    for number in range(1, plan["passes"] + 1):
        for key in plan["order"]:
            body = job["requests"][key]
            response = replay._post(endpoint, body)
            row = trial.from_chat(probe_id=key, pass_number=number, condition=arm,
                                  settings=job["settings"], request=body, response=response,
                                  outcome={"invalid": True})
            outcome = parse(response["choices"][0]["message"]["content"], domains[key])
            del row["invalid"]
            row.update(outcome)
            output.write(replay._encode(row) + b"\n")
            count += 1
            invalid += int("invalid" in outcome)
    return controls._report("inconclusive" if invalid else "recorded", 2 if invalid else 0,
                            observations=count, invalid=invalid)


def run(argv):
    parser = st._Parser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(required=True, dest="command")
    for name, args in (("prepare", ("job", "out")),
                       ("collect", ("job", "plan", "arm", "base_url", "out"))):
        sub = commands.add_parser(name, allow_abbrev=False)
        for field in args:
            sub.add_argument(field, choices=("on", "off") if field == "arm" else None)
    args = parser.parse_args(argv)
    st._require(__version__ == "0.6.0.dev1", "wrong_version")
    job = replay._read(args.job, replay.PLAN_BYTES)
    plan, domains = prepare(job)
    if args.command == "collect":
        frozen = st._read_plan(args.plan)
        trial._prepare(frozen)
        st._require(plan == frozen, "plan_changed")
        endpoint = replay._endpoint(args.base_url)
    with open(args.out, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as out:
        if args.command == "prepare":
            out.write(replay._encode(plan) + b"\n")
            return controls._report("prepared", 0, passes=plan["passes"], probes=len(domains))
        return collect(job, plan, domains, args.arm, endpoint, out)


def main(argv=None):
    try:
        result = run(argv)
    except (st.InvalidInput, replay.InvalidReplay) as exc:
        result = controls._report("inconclusive", 2, reasons=[str(exc)])
    except (RequestError, ValueError, TypeError, OverflowError, RecursionError,
            OSError, http.client.HTTPException):
        result = controls._report("inconclusive", 2, reasons=["invalid_input_or_transport"])
    print(json.dumps(result, sort_keys=True))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
