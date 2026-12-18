# CacheCheck | 100-question Inspect pilot

Can a difference between two spellings of the cache setting change an evaluation score? This kit applies the original Inspect Evals GSM8K scorer to the first 100 test questions in four fresh processes. It targets [Inspect issue #6483](https://github.com/UKGovernmentBEIS/inspect_ai/issues/6483). A local simulation checked the software. The GPU outcome is open.

**Run this on a dedicated host.** Read the [protocol](PROTOCOL.md) before opening any model results. The [setup guide](setup/README.md) installs pinned dependencies and verifies the 100 questions, ten examples, scorer, model and tokenizer. The launcher does not rent a machine or manage billing.

## 1. Keep an independent record

Ask a team that owns an evaluation to choose its operator and run this kit on its own hardware or account. Agree on a time and spending limit, preserve the exact kit and record the decision under consideration. Keep unsuccessful attempts. A run performed by the software author or their agent is an engineering validation. An independent operator should control execution, interpretation and any outside publication.

Record kit integrity before installing dependencies, from the extracted directory.

```sh
sha256sum -c SHA256SUMS
```

Use the same shell throughout. Complete [setup](setup/README.md) first. It sets `PILOT_WORK` and `HF_HOME`, activates the virtual environment and tests offline access. The runner requires Python 3.12, Linux x86-64 and one visible NVIDIA GPU with native BF16 support. Allow disk space for the GPU libraries as well as model weights. Keep the GPU free of other inference traffic. Use an empty private output directory for each stage by choosing a path that does not yet exist.

## 2. Check the measurement before the study

```sh
python -B -m unittest test_pilot
python -B -m unittest discover -s adapter
python -B -m unittest discover -s telemetry
preflight_rc=0
python -B pilot.py preflight --out "$PILOT_WORK/preflight" --minutes 20 || preflight_rc=$?
printf 'Preflight exit %s, private output %s/preflight\n' "$preflight_rc" "$PILOT_WORK"
```

**Proceed only if preflight returned 0, `preflight/completed.json` exists and the logs confirm the intended conditions.** The status capture keeps the operator session open even when the shell has `set -e` enabled.

The time limits here are examples. They cover the launcher’s verification and model subprocesses. Installation, log review and local analysis time are separate. Set them before starting. Keep a separate provider spending limit. A process timeout cannot stop provider billing. The non-study preflight launches each spelling in its own process and checks two simple requests per process. The first request must be cold. A must reuse a prefix on its second request and B must report an explicit zero. Stop if any count is missing. Inspect is asked to enable vLLM startup logs. Keep the debug console private and record the observed engine setting. If the log omits the effective setting, mark it unknown. The launch record proves only the arguments. Inspect the private launch and server logs and confirm that an unrelated client did not use the server. Some archive installations warn about an unrelated evaluation's missing data during global discovery. The launcher explicitly registers the pinned GSM8K task. A missing task, completion or counter still stops the run.

## 3. Run the study

```sh
study_rc=0
python -B pilot.py study --preflight "$PILOT_WORK/preflight" \
  --out "$PILOT_WORK/study" --minutes 90 || study_rc=$?
printf 'Study exit %s, private output %s/study\n' "$study_rc" "$PILOT_WORK"
if [ -s "$PILOT_WORK/study/completed.json" ]; then
    cat "$PILOT_WORK/study/completed.json"
else
    printf 'Incomplete attempt. Preserve the logs and investigate.\n'
fi
```

The order is A1, B1, B2, A2. Each pass has 100 single-request generations in dataset order. A passes `enable_prefix_caching=false` to Inspect. B uses `no_enable_prefix_caching=true`. Both request cache-off behavior. The [collector](telemetry/README.md) verifies the actual local launch arguments. It captures per-request counts before client-side conversion. The [importer](adapter/README.md) joins the HTTP response IDs to the original scored samples, including when the JSON log is sorted by sample ID.

| Exit | What to do |
|---|---|
| 0 | For preflight, proceed after reviewing the logs. For the study, report no repeated grade changes under the stated conditions. |
| 1 | Review the repeated changes in each direction and confirm each grade against the private logs. A pair of changes can cancel in overall accuracy. |
| 2 | Correct command-line usage before starting a new attempt. |
| 3 | Treat the run as inconclusive. Preserve partial files and diagnose the failure before deciding whether a new attempt is justified. |

The analysis requires at least 90 stable exposed items. A coverage failure, reused B tokens, mismatch or missing telemetry prevents an affirmative conclusion. A successful analysis creates `study/aggregate.json` and a private index of positions in `study/review-private.json`. A stopped pass may have no analysis file. A completed run requires `study/completed.json` with the matching exit code. A missing or contradictory receipt is inconclusive. An automation should propagate `study_rc` after recording the result. The automated checks cannot prove the history of the host or authenticate logs.

## 4. Review and share only approved material

Review all discordant grades using the original numeric scorer. Keep format failures and length stops. The primary analysis never regrades a sample. Compare both direction counts, both per-run accuracy differences and any instability. Complete [the outcome record](OUTCOME.md), including null or inconclusive results.

The environment file, model outputs, task-level grades, raw logs, checksums of possible answers and any generated private CSV stay with the operator. Review `aggregate.json` before sharing. Release only information you have permission to disclose. Record an outside deployment decision separately from a benchmark result.
