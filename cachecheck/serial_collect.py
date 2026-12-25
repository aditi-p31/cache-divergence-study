"""Private jobs for a fixed-order trial. Only collect contacts a local endpoint."""

from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets

if __package__:
    from . import controls, replay, serial_trial as trial, stability as st
else:
    import controls
    import replay
    import serial_trial as trial
    import stability as st


def _conversation(messages):
    """Compare validated histories only. Hash and send the untouched request."""
    turns = []
    positions = {}
    for msg in messages:
        role = msg["role"]
        if role == "assistant":
            ids, (name, content, reasoning, functions) = replay._assistant(msg)
            # A generated call ID only links a result to a call within this turn.
            # The function name and exact argument string stay in call order.
            positions = {key: index for index, key in enumerate(ids)}
            turns.append((role, name, content, reasoning, tuple(functions)))
        elif role == "tool":
            # Validation already checked the optional name against the call.
            turns.append((role, positions[msg["tool_call_id"]], msg["content"]))
        else:
            turns.append((role, msg.get("name"), msg["content"]))
    return tuple(turns)


def prepare(job, *, trial_id=None):
    fields = {"schema_version", "passes", "settings", "pairs", "order", "requests"}
    st._require(type(job) is dict and set(job) == fields
                and type(job["requests"]) is dict and type(job["settings"]) is dict
                and job["settings"] and type(job["pairs"]) is list, "invalid_job")
    st._require(type(job["schema_version"]) is int and job["schema_version"] == 1, "invalid_job")
    bodies = job["requests"]
    models = set()
    unique = set()
    for body in bodies.values():
        trial.validate_request(body)
        models.add(body["model"])
        if trial_id is not None:
            signature = body["model"], _conversation(body["messages"])
            st._require(signature not in unique, "duplicate_request")
            unique.add(signature)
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
    if trial_id is not None:
        plan.update(schema_version=2, trial_id=trial_id)
    _, domains = trial._prepare(plan)
    st._require(bodies.keys() == domains.keys(), "unplanned_requests")
    if trial_id is not None:
        # A caller editing its job must not also edit the frozen order or choices.
        plan = deepcopy(plan)
    return plan, domains


def verify_job(job, frozen):
    """Check a private job against a plan before sending any requests."""
    trial._prepare(frozen)
    plan, domains = prepare(job, trial_id=frozen.get("trial_id"))
    # The key is a separate input to prepare and study, never part of the job.
    if "answer_map_sha256" in frozen:
        plan["answer_map_sha256"] = frozen["answer_map_sha256"]
    st._require(plan == frozen, "plan_changed")
    return domains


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
    """Verify direct calls just as the CLI does before opening its output file."""
    if plan["schema_version"] == 2:
        st._require(verify_job(job, plan) == domains, "plan_changed")
    return _collect(job, plan, domains, arm, endpoint, output)


def _collect(job, plan, domains, arm, endpoint, output):
    st._require(arm in controls.ARMS, "invalid_condition")
    count = invalid = size = 0
    metadata = {}
    if plan["schema_version"] == 2:
        metadata = dict(plan_sha256=trial._plan_digest(plan), session_id=secrets.token_hex(32))
    for number in range(1, plan["passes"] + 1):
        for key in plan["order"]:
            body = job["requests"][key]
            response = replay._post(endpoint, body)
            row = trial.from_chat(probe_id=key, pass_number=number, condition=arm,
                                  settings=job["settings"], request=body, response=response,
                                  outcome={"invalid": True}, **metadata)
            outcome = parse(response["choices"][0]["message"]["content"], domains[key])
            del row["invalid"]
            row.update(outcome)
            encoded = replay._encode(row) + b"\n"
            size += len(encoded)
            st._require(len(encoded) <= st._LINE_LIMIT and size <= st._OBSERVATION_LIMIT,
                        "observations_too_large")
            output.write(encoded)
            count += 1
            invalid += int("invalid" in outcome)
    return controls._report("inconclusive" if invalid else "recorded", 2 if invalid else 0,
                            observations=count, invalid=invalid)


def _example(kind, passes):
    # The two cases are examples of paired roles, not previously observed failures.
    st._require(2 <= passes <= 128, "invalid_pass_count")
    if kind == "prices":
        source = Path(__file__).parent / ("serial_job.json" if __package__ else "examples/serial_trial/job.json")
        job = st._decode(source.read_bytes())
        job["passes"] = passes
        return job, {"a1": list("BCA"), "c1": list("BAC")}
    if kind == "routing":
        common = ("Choose a support queue. Reply with only one letter: A for billing, "
                  "B for delivery or C for returns. Ticket: ")
        items = ("I was charged twice for my order.", "Where is my parcel? It is five days late.")
        choices = dict(labels=list("ABC"))
        answers = {"a1": "A", "c1": "B"}
    else:
        common = ('Rank the articles from most to least relevant. Output only a JSON array of IDs, '
                  'e.g. ["A","B","C"]. A: password reset, B: updating email, C: shipping rates. Query: ')
        items = ("I forgot my password and cannot sign in.", "I am signed in and need to change my account email.")
        choices = dict(candidates=list("ABC"))
        answers = {"a1": list("ABC"), "c1": list("BAC")}
    order = ["a1", "c1"]
    pairs = [dict(affected=dict(id="a1", **choices), control=dict(id="c1", **choices))]
    requests = {key: dict(model="local-model", temperature=0, max_tokens=64,
                          messages=[dict(role="user", content=common + text)])
                for key, text in zip(order, items)}
    settings = dict(server_build="replace-with-build", model_revision="replace-with-revision",
                    parser="json-list-or-exact-label-v1")
    return dict(schema_version=1, passes=passes, order=order, pairs=pairs,
                requests=requests, settings=settings), answers


def _new(path):
    return open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600))


def _initialize(args):
    job, answers = _example(args.example, args.passes)
    root = Path(args.directory)
    root.mkdir(mode=0o700)
    for name, obj in (("job.json", job), ("answers.json", answers)):
        with _new(root / name) as dest:
            dest.write((json.dumps(obj, indent=2) + "\n").encode("utf-8"))
    return controls._report("initialized", 0, example=args.example, passes=args.passes,
                            requests_per_session=len(job["order"]) * args.passes,
                            next_step="Review job.json and answers.json before prepare.")


def add_commands(commands, pin):
    init = commands.add_parser("init", help="Create a private example directory", allow_abbrev=False)
    init.add_argument("directory")
    init.add_argument("--example", choices=("prices", "routing", "search"), action=replay._Once)
    init.add_argument("--passes", type=int, action=replay._Once)
    make = commands.add_parser("prepare", help="Freeze a new trial from a private job", allow_abbrev=False)
    make.add_argument("job")
    make.add_argument("out")
    make.add_argument("--answers", action=replay._Once, help="Validate and freeze one answer per probe")
    live = commands.add_parser("collect", help="Send one serial session to a fresh loopback server",
                               allow_abbrev=False)
    live.add_argument("job")
    live.add_argument("plan")
    live.add_argument("arm", choices=("on", "off"))
    live.add_argument("base_url", help="explicit http://127.0.0.1:PORT/v1 or IPv6 loopback URL")
    live.add_argument("out")
    pin(live)


def run(args, *, legacy=False):
    if args.command == "init":
        args.example = args.example or "prices"
        if args.passes is None:
            args.passes = 5
        return _initialize(args)
    job = replay._read(args.job, replay.PLAN_BYTES)
    if args.command == "prepare":
        plan, domains = prepare(job, trial_id=None if legacy else secrets.token_hex(32))
        fields = {}
        if args.answers is not None:
            st._require(not legacy, "unexpected_plan_version")
            answers, fields["answers_sha256"] = trial._read_answers(args.answers)
            plan["answer_map_sha256"] = trial._answer_map_digest(answers, domains)
        raw = replay._encode(plan) + b"\n"
        st._require(len(raw) <= st._PLAN_LIMIT, "plan_too_large")
        with _new(args.out) as out:
            out.write(raw)
        if not legacy:
            fields["plan_sha256"] = sha256(raw).hexdigest()
        return controls._report("prepared", 0, passes=plan["passes"], probes=len(domains), **fields)
    frozen = trial._read_plan(args.plan, args.plan_sha256)
    st._require(frozen["schema_version"] == (1 if legacy else 2), "unexpected_plan_version")
    domains = verify_job(job, frozen)
    endpoint = replay._endpoint(args.base_url)
    with _new(args.out) as out:
        return _collect(job, frozen, domains, args.arm, endpoint, out)
