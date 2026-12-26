# CacheCheck in a pipeline: reference

New here? Start with the [short guide](../CI.md).

This page puts `llm-cachecheck hosted` and `llm-cachecheck local` into a CI system. The ways to run them:

| You have | Use | Needs |
|---|---|---|
| A hosted model and a key | mode `hosted` | A key. Each run sends paid calls |
| Saved requests and responses | mode `offline` | Nothing. No key and no network |
| Ollama on a runner of your own | mode `local` | Ollama 0.33.3 or newer, and the model |
| Another OpenAI-compatible server of your own | mode `local` with `runtime`, or [gate.sh](#a-server-of-your-own) | A server that reports reused tokens, see [LOCAL.md](LOCAL.md#other-local-servers) |

Every file named here is in [examples/ci/](../examples/ci/README.md). **No example has run on GitHub, on GitLab or in
Jenkins, and no real provider was called.** `test_ci.py` runs parts of them on one computer against
made-up servers. [What the tests run](#what-the-tests-run) says which parts. What the pages of these
systems say was read on 2026-12-22 and is cited by number.

A server log such as an export from llama.cpp or vLLM is another case. For that see
[Aggregate reports for CI](README.md#aggregate-reports-for-ci).

## What the exit codes mean for a pipeline

| Exit | Outcome | What to do |
|---|---|---|
| 0 | `no_difference_detected` | Go on. These probes showed nothing |
| 1 | `divergence` | Fail. A probe gave another answer with the cache |
| 2 | `inconclusive` | Show it. It is no finding and no pass. Do not count it as a success |

Exit 2 also comes from a missing key, a plan over a limit and a wrong option. Then there may be no
report file. Exit 1 means that a second test gave the same two answers again, unless it was switched off.

**An exit code counts only with a report.** `--dry-run`, `--version` and `--help` exit 0 and check
nothing. A broken install can exit 1. None of them writes a report. So a step of your own must move
an old report away first and then check that a new one is there. The action, `gate.sh` and
`cachecheck_gate.py` do this.

## What the recommended gate costs

`--n 5 --repeats 3`, with the second test that is on by default:

| | No probe differs | Every probe differs |
|---|---|---|
| Calls, for Anthropic, OpenAI, Azure and Bedrock with Claude | 40 | 75 |
| Input tokens of the plan for Anthropic, with the built-in probes | about 326,000 | more, up to the limit in the plan |

If the answers vary only by chance, and each call independently of the others, exit 1 comes in at most
0.098% of runs, or about 1 in 1,000. This is the cheapest of the compared settings that stays under 1%.
The table is in [HOSTED.md](HOSTED.md#the-gate).

**That number is for 5 probes.** With more prompts of your own the share grows, by up to 0.05% for each
prompt whose answer can vary, with `--repeats 3`. The largest share is 0.244% for 20 prompts, 0.536% for
50 and 1.020% for 100. See [the table](HOSTED.md#more-than-10-probes).

`--max-calls 80` leaves room for five retries.
`--dry-run` prints the numbers for your provider and your prompts, and sends nothing.

`--repeats 3` is not possible where no miss can be proven: with `gemini`, with `compatible` without
`--isolation-field`, and with `bedrock` and a model that is not Claude. There is no verdict there, so
there is no gate. The action uses 3 if `repeats` is empty, and the command then refuses to run. To get
observations for these providers, set `repeats: 2`. The outcome is always `inconclusive`.

## GitHub Actions

The action is the folder `cachecheck/action` of this repository. It needs `python3` on the runner and
installs nothing. A step with a hosted model:

```yaml
      - id: cachecheck
        uses: aditi-p31/cache-divergence-study/cachecheck/action@cachecheck-v0.16.0
        with:
          mode: hosted
          provider: anthropic
          model: MODEL
          n: 5
          repeats: 3
          max-calls: 80
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

For a step that can never change, put the full commit in place of the tag. GitHub recommends that for
every action [1]. The example files do this for the other actions they use.

Complete workflows, to copy into `.github/workflows/`:

- [github-hosted.yml](../examples/ci/github-hosted.yml): once a week and by hand, with a key
- [github-offline.yml](../examples/ci/github-offline.yml): on each pull request, with saved calls and
  without a key. It also fails when there is no verdict
- [github-local.yml](../examples/ci/github-local.yml): on a runner of your own, with Ollama

**Inputs**

| Input | Modes | Meaning |
|---|---|---|
| `mode` | | `hosted`, `offline` or `local`. Always needed |
| `provider` | hosted, offline | As `--provider`. Needed |
| `model` | hosted, local, offline | The model. Needed for hosted and local |
| `runtime` | local | As `--runtime` of the local command. Empty: `ollama` |
| `unload-call` | local | As `--unload-call`, for the runtime `openai-compatible` |
| `preflight` | local | `true` or `false`. Empty: `true`, the run starts with the first check, which stops it only if its outcome is "no". `false` is `--no-preflight`. The runtime `ollama` has no first check before a run |
| `base-url` | hosted, local | Address of the API or of the local server |
| `key-env` | hosted, local | Name of the variable that holds the key. Not the key: inputs can show in the log |
| `isolation-field` | hosted, offline | As `--isolation-field`, for `compatible` |
| `probes` | hosted, local | File with your own conversations |
| `n` | hosted, local | Number of probes. Empty: as the command |
| `repeats` | hosted, offline | Misses and hits for each probe. Empty: 3 in mode hosted. Set 2 for a provider without a provable miss, see above |
| `confirm` | all | `true` or `false`. Empty: as the command, which is true |
| `max-calls`, `max-output-tokens` | hosted | Hard limits of the run |
| `responses` | offline | Folder with the saved calls. Needed |
| `args` | all | More options for the command. They can show in the log, so no key here |
| `fail-on` | all | `divergence` (default), `divergence-or-no-verdict` or `never` |

An input that the mode does not use is an error, and so is a wrong `mode` or `fail-on`. The step then fails.

**There is no input for `--cold-command`, and `args` cannot give it.** That option names a program to run.
Inputs often come from a form, a matrix or an earlier step. With such an input, whoever sets that value could
run any program on your runner, next to your secrets. So the action switches the option off for its command. To use it,
write the line in a step of your own, as in [A server of your own](#a-server-of-your-own).

**Never fill `base-url`, `key-env` or `args` from a form, a matrix or an earlier step.** They decide which
variable of the job is sent to which address as the key. In mode `local`, `args` can hold `--allow-remote`, and
then the address can be on any computer. The action does not stop that. Write these inputs as fixed text in
the workflow, and give the step only the secret that it needs.

**Outputs:** `outcome`, `exit-code`, `probes`, `valid`, `differing`, and the paths `report`, `markdown`
and `junit`. If the command wrote no report, `outcome` is `inconclusive`, `exit-code` is 2 and the
others are empty.

**What the step does with a result**

| Result | `divergence` | `divergence-or-no-verdict` | `never` |
|---|---|---|---|
| No difference | passes | passes | passes |
| Divergence | fails, with an error note | the same | passes, with a warning note |
| No verdict | passes, with a warning note and a warning at the top of the job summary | fails with exit 2, with an error note and the same warning in the summary | as `divergence` |

By default a run without a verdict does not fail the step, because it is no finding. To make it fail, set
`fail-on` as `github-offline.yml` does:

```yaml
          mode: offline
          provider: anthropic
          responses: tests/cachecheck-calls
          fail-on: divergence-or-no-verdict
```

A pull request from a fork gets no secrets [2]. In mode `hosted` the key is then missing, and the step
shows the warning. Use mode `offline` for such pull requests. Do not use `pull_request_target` to get
around this.

To try the action on your own computer, with a made-up provider and a made-up key:

```sh
python3 examples/ci/run_action_locally.py --stand-in differs mode=hosted provider=anthropic model=made-up n=1
```

[run_action_locally.py](../examples/ci/run_action_locally.py) starts the driver of the action with the
inputs of `action.yml`. It prints the log, the outputs and the job summary. The tests use the same
script. It does not test GitHub's own part.

**In the pull request.** To show each probe as a test, give the path in `junit` to an action that reads JUnit
XML, such as `mikepenz/action-junit-report` [3] or `dorny/test-reporter` [4]. This was not run. To make a
check run, both need the permission `checks: write`, which a pull request from a fork does not get.
By their README files both also work without it. The first then needs `annotate_only: true` and writes
annotations and a job summary, with no check run. The second writes to the job summary, which is its default.

## GitLab CI

[gitlab-ci.yml](../examples/ci/gitlab-ci.yml) has the job. The parts that matter:

```yaml
  # Exit 1 fails the job. Exit 2 is no verdict: the job then has a warning and the pipeline goes on.
  allow_failure:
    exit_codes: 2
```

`allow_failure:exit_codes` names the codes that are allowed to fail [5]. `artifacts:reports:junit` shows
the probes in the merge request [6]. A test report alone does not change the status of a job there, so
the exit code stays the gate. Set the key as a masked and protected variable [7].

## Any other system

[gate.sh](../examples/ci/gate.sh) is a plain shell step. It passes its arguments to the command, fails on
exit 1 and prints a warning on exit 2:

```sh
sh gate.sh --provider anthropic --model MODEL --n 5 --repeats 3 --max-calls 80 --yes
```

With `CACHECHECK_STRICT=1` it also fails on exit 2. If the command exits 0 or 1 without a report, the
script always fails with exit 2, because nothing was checked. A `--dry-run` that was left in is such a case.

`CACHECHECK_COMMAND` names the command to run. It is `llm-cachecheck-hosted` if it is not set.

### Chance in the local command

The numbers in [What the recommended gate costs](#what-the-recommended-gate-costs) are for the hosted command. The local
command has no `--repeats`. If the answers of the server vary by themselves, chance alone gives exit 1 in up to
3.8% of runs with 5 probes and 14.5% with the 20 built-in ones, also with the second test. For a gate give
`--n 5` or the input `n`, and run it again before you act on exit 1. See [Chance](LOCAL.md#chance).

One probe that is not valid already brings a run of 5 to the 80% line, 4 of 5. One more, without a confirmed
difference, gives no verdict (exit 2), and `fail-on: divergence-or-no-verdict` turns that into a failed step. In the
[real runs](LOCAL.md#what-was-run) of 2026-12-22 one of the first 5 probes was not valid each time.

### A server of your own

For an internal server with an OpenAI-compatible API, and a script of yours that restarts it:

```sh
CACHECHECK_COMMAND=llm-cachecheck-local CACHECHECK_STRICT=1 sh gate.sh \
  --runtime openai-compatible --base-url http://127.0.0.1:8000 --model MODEL --key-env NAME \
  --cold-command "sh restart.sh" --probes my_probes.jsonl --n 5
```

This fails on a difference that a second test confirmed, and also if there is no verdict. The log and the
three files hold no prompt, no answer, no key and nothing that your script prints. Use a server that nobody
else uses at that time. If it is on another computer, add `--allow-remote`. `test_ci.py` runs such a command with a made-up
server and a made-up script. The local command itself was run by hand on Ollama and on `llama-server` of
llama.cpp, see [What was run](LOCAL.md#what-was-run). `gate.sh` was not used in those runs.

**The name in `--model` must be the one in the replies.** A reply that names another model gives no verdict (exit 2). If your
server uses a name of its own, use that name, or start the server with the name you want.

**`gate.sh` first moves away any `cachecheck.json`, `cachecheck.md` and `cachecheck-junit.xml` in its folder.** It deletes
none of them. Each gets a name with the date, such as `cachecheck.json.2026-12-22T101500Z.4711.old`, and the log says so.
These files stay until you delete them. Do not give your `--probes` file one of the three names, because the command then does not find it.
The commands themselves never replace a file that is not an earlier report of the same command.

The run starts with the [first check](LOCAL.md#the-first-check). If its outcome is "no", the run ends after at most 9
requests with exit 2. If it is "not clear", the log has one warning line, and the full run goes on and decides.
If the server stops answering, the run ends early and marks the rest of the probes as not run, see
[Run it](LOCAL.md#run-it).
In a script of your own, read the first line of `--preflight`: `First check: yes.`, `First check: not clear.`
or `First check: no.` The exit code is 0, 0 and 2.

### Jenkins

In Jenkins, run it in a `sh` step and read the result with `junit 'cachecheck-junit.xml'`. The plugin
marks a build as unstable if a test failed, and fails it if the file is missing, unless you allow
that [8]. This was not run.

## In a test suite

- [cachecheck_gate.py](../examples/ci/cachecheck_gate.py) calls the command and reads the JSON report.
- [example_pytest.py](../examples/ci/example_pytest.py) and
  [example_unittest.py](../examples/ci/example_unittest.py) use it. A divergence fails the test and names the
  probes. No verdict skips the test with the reason, so it does not count as passed. The same holds if
  there is no report or if it does not agree with the exit code.

Copy `cachecheck_gate.py` and one of the two next to your tests, and give the example a name that your
tool finds, such as `test_cache.py`. Without a setting they check the saved calls in
`tests/cachecheck-calls`. For a live check put the options in `CACHECHECK_ARGS`.

## A gate without a key

1. Once, with your key, save the calls of a run. Use prompts that may be stored in the repository:

   ```sh
   llm-cachecheck hosted --provider anthropic --model MODEL --probes my_probes.jsonl --repeats 3 \
     --save tests/cachecheck-calls --yes
   ```

2. In the pipeline, check them. This needs no key and sends nothing:

   ```sh
   sh gate.sh --provider anthropic --from-responses tests/cachecheck-calls
   ```

This checks only what was saved. It gives the same result until someone saves new calls. It is useful to
keep the proof of a result next to the code, and to have a reviewer see new calls in a pull request. It does
not notice when the provider changes the model. For that run mode `hosted` on a schedule.

## Keep the key and the prompts out of the log

- Give the key only through the environment. No option, no input of the action and no example takes the key
  itself. In GitHub use a secret, in GitLab a masked variable.
- Use `--no-text`. The report then holds no text of an answer and no message of the server. The action
  always sets it, and `args` cannot turn it off.
- Without `--no-text` the JSON, the Markdown and the log of the hosted command can hold an error message
  of the provider, and such a message can quote a prompt. The JSON and the log also show a piece of
  each answer that differs. Only the JUnit file never holds text of a prompt, of an answer or of a server.
- The `id` of a probe is in all reports. Put nothing private in it.
- `--save` writes the full text of prompts and answers. Do not upload that folder as an artifact of a
  public repository.
- The action passes its inputs to a Python file through the environment, not inside a shell command, as
  GitHub recommends [1]. It also stops workflow commands while the output of the command is printed [9].

`test_ci.py` puts a made-up key, marked prompts and marked answers into runs of the action in the modes
`hosted` and `local`, and looks for them in the log, the summary and the outputs, and also in the report
files, except for the runtime `ollama`. In the output of the other examples it looks for the key.

## The files

**JSON.** Both commands write `schema`, `schema_version`, `outcome`, `exit_code` and `summary` with
`probes_planned`, `probes_valid`, `probes_diverged`, `probes_failed` and `probes_truncated`. The schemas are
[hosted-report.schema.json](../examples/ci/hosted-report.schema.json) and
[local-report.schema.json](../examples/ci/local-report.schema.json), in JSON Schema 2020-12. New fields can come
without a new version number. A field is not removed or changed without one.

**JUnit.** `--junit FILE` writes one test suite with one test case for each planned probe:

| Test case | When |
|---|---|
| `failure` | A valid probe differs, and the run ends as a divergence. With the second test: it was confirmed |
| `skipped`, with the reason | The probe was not valid, failed or was not run. Also if it differed but was not confirmed. In a run without a verdict (exit 2) every probe is skipped, also a valid one that does not differ |
| passed | The probe is valid and does not differ, and the run has a verdict |

A probe that differed once is skipped and not passed, because the run gives no verdict on it. The names
start with the number of the probe, because GitLab keeps only the first of two tests with one name [6]. After it
comes the `id` of the probe, if it has one. The names are the same in every outcome, also for a probe that was not run,
and for saved calls that have the ids of the live run. The text of a failure or a skip then also names the folder.
The suite has the properties `outcome`, `exit_code`, `tool`, `tool_version` and the counts. GitLab does not read
them. A report without a failure can still be exit 2, so do not use the JUnit file alone as the gate.

The form follows the JUnit XSD of the Jenkins xUnit plugin [10] and the elements that the pages of
GitLab [6] and Jenkins [8] name. Files of both commands, one for each outcome, were validated against that
XSD with `xmllint` on 2026-12-22, for the local command also with a second test. The tests parse every file with Python and compare its elements and
attributes with the list in the XSD. No CI system has read one yet.

## What the tests run

`test_ci.py` runs this against made-up servers. Nothing of it runs on GitHub or GitLab:

| File | What is run | What is not run |
|---|---|---|
| `github-hosted.yml`, `github-offline.yml`, `github-local.yml` | The driver of the action, with the inputs of the CacheCheck step | Every other step: the checkout, the upload and the start of Ollama |
| `gitlab-ci.yml` | The line that runs the command | The `pip install` line and the settings of the job |
| `gate.sh` | The whole script, with the hosted and the local command | |
| `run_action_locally.py` | The whole script | |
| `cachecheck_gate.py`, `example_unittest.py` | As a test, with saved and with live calls | |
| `example_pytest.py` | The same, if pytest is installed. If not, the test is shown as skipped | |
| `hosted-report.schema.json`, `local-report.schema.json` | Reports of both commands are checked against them, by a small validator in `test_ci.py` | |

The tests need a POSIX shell for `gate.sh`, the GitLab line, the workflow inputs and the two test
frameworks. Without one they are skipped.

## Pages

1. https://docs.github.com/en/actions/reference/security/secure-use
2. https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/use-secrets
3. https://github.com/mikepenz/action-junit-report
4. https://github.com/dorny/test-reporter
5. https://docs.gitlab.com/ci/yaml/#allow_failureexit_codes
6. https://docs.gitlab.com/ci/testing/unit_test_reports/
7. https://docs.gitlab.com/ci/variables/
8. https://plugins.jenkins.io/junit/ and https://www.jenkins.io/doc/pipeline/steps/junit/
9. https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands and, for the
   form of the action,
   https://docs.github.com/en/actions/reference/workflows-and-actions/metadata-syntax
10. https://github.com/jenkinsci/xunit-plugin/blob/master/src/main/resources/org/jenkinsci/plugins/xunit/types/model/xsd/junit-10.xsd
