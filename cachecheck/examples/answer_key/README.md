# Find a lost answer when the total score stays flat

A warehouse assistant looks up which bin holds each of ten parts. Both releases get **9/10 with a warm cache** and **10/10 on the cold control**. One previously correct lookup breaks and a different one recovers. The example finds both changes.

This is an optional local workflow for [CacheCheck 0.14.0](https://pypi.org/project/llm-cachecheck/0.14.0/). The responses are invented. Running the example needs no GPU, credentials, network or live service. Use Python 3.8+ and a POSIX shell from this example directory.

**For a release with service records**, [check both builds and score the matching exports in one collector job](COLLECT.md#require-both-trace-checks-in-one-job). Require the trusted collector to exit 0 and emit one current JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else.

## One-command trial

Run from this directory with Python 3.8 or newer. No installation is required. The demo stages the four required modules from this checkout in a temporary directory.

~~~sh
python3 -IB demo.py
~~~

The self-test checks the two counter directions, verifies the comparison and deletes its temporary report. Expect exit 0 because the example correctly held the update. Use standalone `check.py` for score-only review. Neither command verifies service traces or approves a release.

## Rehearse the trusted collector

Before wiring in your logs, try the [two-build collector](COLLECT.md#require-both-trace-checks-in-one-job) offline. Run this from the same directory. It needs no install and accepts no inputs.

~~~sh
python3 -IB rehearse.py
~~~

Each job calls `compare_traced` in a fresh process with 40 invented service records per build. The rehearsal checks the process exit, JSON result and private JUnit report, then removes its temporary files.

| Synthetic job | What changes | Exit | `both_traces_checked` | JUnit |
|---|---|---:|---|---|
| fixed | Both warm brush replies now give the correct bin | 0 | true | pass |
| original | A warm loss offsets a warm gain | 1 | true | failure |
| conflict | Same files as fixed, but the service reports a cache hit on a cold attempt | 2 | absent | absent |

The conflict shows why passing scores alone cannot clear a release. The original job shows why verified traces alone cannot clear it either. **The rehearsal exits 0 only when all three outcomes match.** Never use its exit status as a deployment check.

## Review scores and inspect the report

For your own inputs install the matching package in a clean, trusted environment. The source trial does not install it for you.

~~~sh
umask 077
python3 -m venv .venv
. .venv/bin/activate
python -m pip install llm-cachecheck==0.14.0
python -IB check.py example/settings.json example/plan.jsonl example/baseline.jsonl example/candidate.jsonl decision.xml
~~~

The last command **deliberately returns 1**. Look for `review_required`, `warm_losses` and `warm_gains`. The private JUnit file contains a single failed comparison. Keep the command's exit status with this score report. A successful installation alone says nothing about the results.

To see which questions changed, rerun locally with a **new** report filename. Keep this option out of shared logs.

~~~sh
python -IB check.py --locate example/settings.json example/plan.jsonl example/baseline.jsonl example/candidate.jsonl local.xml
~~~

Look at `private_plan_lines`. **Line 3** of the plan is the lost brush lookup. **Line 7** is the recovered hinge lookup. These one-based positions refer to the question plan. The 40 rows in each export include four attempts per case. JUnit always stays aggregate.

The example pins the two expected service fingerprints. In a completed comparison, `reported_fingerprints_pinned` tells you whether those optional settings were used. A shared alias can hide a routing mistake even when every request body matches. Follow the [routing checks](COLLECT.md#verify-where-each-request-ran) before acting on a pass or loss.

| Exit | Operator action |
|---|---|
| 0 | No new loss, new split or missed score floor. Review warnings and existing failures. A score-only pass leaves service checks outstanding. |
| 1 | Inspect changed answers and per-path floors. The reasons list can be empty when individual losses drive the decision. |
| 2 | Correct the setup, evidence or report path. An error before comparison may produce no XML. Never reuse a previous result. |
| 3 | Investigate unavailable telemetry, failed cache controls or unstable repeats. Withhold judgment until the run is interpretable. |

## Require the same questions to pass both paths

The required `minimum` applies separately to warm and cold. Both paths can meet it on different questions. The two repeats on each path check stability. Each question counts once per path.

Suppose a 12-question support pilot needs 10 correct answers. The baseline and candidate make the same mistakes, so there are no new losses or splits.

| Candidate misses | Warm correct | Cold correct | Correct on both |
|---|---:|---:|---:|
| Questions 1 and 2 on both paths | 10 | 10 | 10 |
| Questions 9 and 10 warm, 11 and 12 cold | 10 | 10 | 8 |

If your policy requires 10 of the **same** questions to pass on both paths, add `"minimum_both": 10` to the protected settings before the run. Use an integer from 1 through `cases`. The first example still passes. The second triggers exit 1 and a failed JUnit check with reason `candidate_both_below_minimum`. For completed comparisons the JSON and JUnit summaries include `candidate_both_correct` and `minimum_both`. The extra rule cannot waive an existing hold. Omit it to retain the original per-path policy.

For service records use the [combined collector](COLLECT.md#require-both-trace-checks-in-one-job) with `graded=False` for exact answers or `graded=True` for recorded grades. For score-only review of recorded grades use `python -IB check.py --graded settings.json cases.jsonl baseline.jsonl candidate.jsonl decision.xml` with the five fields in [the graded example](#replay-existing-grades) and the optional `minimum_both`. Both modes require all three protected digests. The installed `llm-cachecheck-chat compare` command has no joint minimum.

**Protect important groups separately.** A pooled score of 10/12 can still mean only 2/4 critical incidents passed. If those require 3/4, preselect a separate four-question suite with its own controls, settings, files and report. Require both jobs to pass. Keep groups fixed before collection. Do not split the results after seeing failures.

## Review a hold privately

Two plans can produce identical counts even if the loss moves from line 2 to line 3. Keep a protected record linking the release and job attempt to the approved settings, original files, scoring rules and role-specific collector digests. Have the reviewer retrieve those settings independently of the files under review. Without that link, hold. Matching counts cannot identify a run.

Use a private terminal and a fresh XML path. Run `--locate` above for an exact key or `--locate-graded` below for existing grades. Keep both options out of shared jobs. For exit 1 only, inspect the following in local stdout.

- `private_plan_lines` identifies losses, recoveries and new splits. Match each one-based line in the verified plan to the corresponding case ID. Find that ID in both original exports to inspect all four attempts. Export line numbers may differ.
- `private_floor_lines` appears when a minimum is missed. The warm and cold lists include unchanged errors on those paths. For a missed joint minimum, `both` lists each question that failed on **either** path, once. A floor can fail with no new losses.

Use the same read-only plan throughout review. Keep line numbers and any corresponding details private. JUnit contains aggregate results only. Treat exits 2 and 3 as unresolved and ignore earlier reports.

### Replay existing grades

This optional review uses the original binary grades accepted by `llm-cachecheck-chat compare`. From the folder containing `check.py`, use the active 0.14.0 environment and a **new** demo folder. These fixed digests apply only to the synthetic demo.

~~~sh
(
  umask 077
  llm-cachecheck-chat demo --keep graded-demo || exit 2
  cat > graded-demo/review.json <<'JSON'
{
  "cases": 3,
  "minimum": 2,
  "plan_sha256": "f5d33f05039fc34542eb95355543991c2732e4f04566ead9a14701a3f4ec92ff",
  "baseline_sha256": "8ed97b32a6052d9ee6b2ca2e68227f113e94ae84337caa61d5baad20fdcd5f5c",
  "candidate_sha256": "5689b5310251f92dca81f779abca7f7bb58fb27ab6dd193f6811fff0a534b034"
}
JSON
  python -IB check.py --locate-graded graded-demo/review.json graded-demo/cases.jsonl \
    graded-demo/baseline.jsonl graded-demo/regression.jsonl graded-demo/local.xml
)
~~~

Expect exit 1, a warm loss on plan line 2 (delivery) and a recovery on line 1 (billing). For your own run use the same five fields from the protected comparison. Preserve `minimum_both` only when the original job used it. `cases` is the expected question count. `minimum` is the per-path floor. `plan_sha256` is the original `--cases-sha256`. Both export digests are required. This format has no build fields. Verify the external scorer independently. For a release, supply both approved builds and service records to the [combined collector](COLLECT.md#require-both-trace-checks-in-one-job). Never compute the trusted digests from the files delivered for review.

## Try your own release

Collect the [execution evidence](COLLECT.md#verify-the-scored-attempts) for both builds. A well-formed export can still contain a reply from another attempt. Run `python3 -ISB test_traces.py` here to exercise the optional collector helper with synthetic records. Neither this test nor the score comparison inspects your service logs automatically.

If requests can be in flight together, [check the actual service intervals](COLLECT.md#queued-requests). A queue can process cold B1 before warm A1 even when dispatch numbers increase.

1. Start small with the [two-response counter check](pair/README.md). Use the installed environment if you already followed the steps above. The command `python -IB pair/check_pair.py pair/warm.json pair/cold.json` uses the two synthetic responses. Confirm actual cache state and control isolation independently on your service.
2. If the workload has a single, exact, plain-text answer for each task, use the [collection guide](COLLECT.md). Replace the example files only in a fresh private workspace. This check grades the original answers and does not accept pre-filled grades. For other grading rules use the [pre-graded adapter](https://github.com/aditi-p31/cache-divergence-study/tree/32c878a68f2a4db417539729eba07fb2d9637845/cachecheck/examples/recorded_chat).
3. For either grading method, run the [combined collector](COLLECT.md#require-both-trace-checks-in-one-job) on the matching service records. Require the trusted collector to exit 0 and emit one current JSON result with `exit_code` 0 and `both_traces_checked` equal to boolean `true`. Hold on anything else.
4. Keep your normal decision process in charge. Use the optional [decision note](Decision-note.md) in your own system. Results, identifiers and notes can remain private. No return or endorsement is requested.

For a local installation check run `python -IB test_job.py` from this folder. It creates temporary copies and checks all four exits. Re-run the example using fresh XML filenames every time.
