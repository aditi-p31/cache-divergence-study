# CacheCheck in a pipeline

This guide puts `llm-cachecheck-hosted` and `llm-cachecheck-local` into a CI system. There are three
ways to run them:

| You have | Use | Needs |
|---|---|---|
| A hosted model and a key | mode `hosted` | A key. Each run sends paid calls |
| Saved requests and responses | mode `offline` | Nothing. No key and no network |
| Ollama on a runner of your own | mode `local` | Ollama 0.33.3 or newer, and the model |

Every file named here is in [examples/ci/](examples/ci/). **No example has run on GitHub, on GitLab or in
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
report file. Exit 1 of the hosted command means that a second test gave the same two answers again.

**An exit code counts only with a report.** `--dry-run`, `--version` and `--help` exit 0 and check
nothing. A broken install can exit 1. None of them writes a report. So a step of your own must remove
an old report first and then check that a new one is there. The action, `gate.sh` and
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
        uses: aditi-p31/cache-divergence-study/cachecheck/action@REF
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

Put the full commit of the version you want in place of `REF`. GitHub recommends a full commit for
every action [1]. The example files do this for the other actions they use.

Complete workflows, to copy into `.github/workflows/`:

- [github-hosted.yml](examples/ci/github-hosted.yml): once a week and by hand, with a key
- [github-offline.yml](examples/ci/github-offline.yml): on each pull request, with saved calls and
  without a key
- [github-local.yml](examples/ci/github-local.yml): on a runner of your own, with Ollama

**Inputs**

| Input | Modes | Meaning |
|---|---|---|
| `mode` | | `hosted`, `offline` or `local`. Always needed |
| `provider` | hosted, offline | As `--provider`. Needed |
| `model` | hosted, local, offline | The model. Needed for hosted and local |
| `base-url` | hosted, local | Address of the API or of the Ollama server |
| `key-env` | hosted | Name of the variable that holds the key. Not the key: inputs can show in the log |
| `isolation-field` | hosted, offline | As `--isolation-field`, for `compatible` |
| `probes` | hosted, local | File with your own conversations |
| `n` | hosted, local | Number of probes. Empty: as the command |
| `repeats` | hosted, offline | Misses and hits for each probe. Empty: 3 in mode hosted. Set 2 for a provider without a provable miss, see above |
| `confirm` | hosted, offline | `true` or `false`. Empty: as the command, which is true |
| `max-calls`, `max-output-tokens` | hosted | Hard limits of the run |
| `responses` | offline | Folder with the saved calls. Needed |
| `args` | all | More options for the command. They can show in the log, so no key here |
| `fail-on` | all | `divergence` (default) or `never` |

An input that the mode does not use is an error, and so is a wrong `mode` or `fail-on`. The step then fails.

**Outputs:** `outcome`, `exit-code`, `probes`, `valid`, `differing`, and the paths `report`, `markdown`
and `junit`. If the command wrote no report, `outcome` is `inconclusive`, `exit-code` is 2 and the
others are empty.

**What the step does with a result**

| Result | `fail-on: divergence` | `fail-on: never` |
|---|---|---|
| No difference | passes | passes |
| Divergence | fails, with an error note | passes, with a warning note |
| No verdict | passes, with a warning note and a warning at the top of the job summary | the same |

A run without a verdict does not fail the step, because it is no finding. To make it fail the job, add a
step as in `github-offline.yml`:

```yaml
      - if: steps.cachecheck.outputs.outcome == 'inconclusive'
        run: exit 1
```

A pull request from a fork gets no secrets [2]. In mode `hosted` the key is then missing, and the step
shows the warning. Use mode `offline` for such pull requests. Do not use `pull_request_target` to get
around this.

To try the action on your own computer, with a made-up provider and a made-up key:

```sh
python3 examples/ci/run_action_locally.py --stand-in differs mode=hosted provider=anthropic model=made-up n=1
```

[run_action_locally.py](examples/ci/run_action_locally.py) starts the driver of the action with the
inputs of `action.yml`. It prints the log, the outputs and the job summary. The tests use the same
script. It does not test GitHub's own part.

**In the pull request.** To show each probe as a test, give the path in `junit` to an action that reads JUnit
XML, such as `mikepenz/action-junit-report` [3] or `dorny/test-reporter` [4]. This was not run. To make a
check run, both need the permission `checks: write`, which a pull request from a fork does not get.
By their README files both also work without it. The first then needs `annotate_only: true` and writes
annotations and a job summary, with no check run. The second writes to the job summary, which is its default.

## GitLab CI

[gitlab-ci.yml](examples/ci/gitlab-ci.yml) has the job. The parts that matter:

```yaml
  # Exit 1 fails the job. Exit 2 is no verdict: the job then has a warning and the pipeline goes on.
  allow_failure:
    exit_codes: 2
```

`allow_failure:exit_codes` names the codes that are allowed to fail [5]. `artifacts:reports:junit` shows
the probes in the merge request [6]. A test report alone does not change the status of a job there, so
the exit code stays the gate. Set the key as a masked and protected variable [7].

## Any other system

[gate.sh](examples/ci/gate.sh) is a plain shell step. It passes its arguments to the command, fails on
exit 1 and prints a warning on exit 2:

```sh
sh gate.sh --provider anthropic --model MODEL --n 5 --repeats 3 --max-calls 80 --yes
```

With `CACHECHECK_STRICT=1` it also fails on exit 2. If the command exits 0 or 1 without a report, the
script always fails with exit 2, because nothing was checked. A `--dry-run` that was left in is such a case.

In Jenkins, run it in a `sh` step and read the result with `junit 'cachecheck-junit.xml'`. The plugin
marks a build as unstable if a test failed, and fails it if the file is missing, unless you allow
that [8]. This was not run.

## In a test suite

- [cachecheck_gate.py](examples/ci/cachecheck_gate.py) calls the command and reads the JSON report.
- [example_pytest.py](examples/ci/example_pytest.py) and
  [example_unittest.py](examples/ci/example_unittest.py) use it. A divergence fails the test and names the
  probes. No verdict skips the test with the reason, so it does not count as passed. The same holds if
  there is no report or if it does not agree with the exit code.

Copy `cachecheck_gate.py` and one of the two next to your tests, and give the example a name that your
tool finds, such as `test_cache.py`. Without a setting they check the saved calls in
`tests/cachecheck-calls`. For a live check put the options in `CACHECHECK_ARGS`.

## A gate without a key

1. Once, with your key, save the calls of a run. Use prompts that may be stored in the repository:

   ```sh
   llm-cachecheck-hosted --provider anthropic --model MODEL --probes my_probes.jsonl --repeats 3 \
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
`hosted` and `local`, and looks for them in the log, the summary and the outputs, and for `hosted` also in
the report files. In the output of the other examples it looks for the key.

## The files

**JSON.** Both commands write `schema`, `schema_version`, `outcome`, `exit_code` and `summary` with
`probes_planned`, `probes_valid`, `probes_diverged`, `probes_failed` and `probes_truncated`. The schemas are
[hosted-report.schema.json](examples/ci/hosted-report.schema.json) and
[local-report.schema.json](examples/ci/local-report.schema.json), in JSON Schema 2020-12. New fields can come
without a new version number. A field is not removed or changed without one.

**JUnit.** `--junit FILE` writes one test suite with one test case for each planned probe:

| Test case | When |
|---|---|
| `failure` | A valid probe differs, and the run ends as a divergence. With the second test: it was confirmed |
| `skipped`, with the reason | The probe was not valid, failed or was not run. Also if it differed but was not confirmed. In a run without a verdict (exit 2) every probe is skipped, also a valid one that does not differ |
| passed | The probe is valid and does not differ, and the run has a verdict |

A probe that differed once is skipped and not passed, because the run gives no verdict on it. The names
start with the number of the probe, because GitLab keeps only the first of two tests with one name [6].
The suite has the properties `outcome`, `exit_code`, `tool`, `tool_version` and the counts. GitLab does not read
them. A report without a failure can still be exit 2, so do not use the JUnit file alone as the gate.

The form follows the JUnit XSD of the Jenkins xUnit plugin [10] and the elements that the pages of
GitLab [6] and Jenkins [8] name. Files of both commands, one for each outcome, were validated against that
XSD with `xmllint` on 2026-12-22. The tests parse every file with Python and compare its elements and
attributes with the list in the XSD. No CI system has read one yet.

## What the tests run

`test_ci.py` runs this against made-up servers. Nothing of it runs on GitHub or GitLab:

| File | What is run | What is not run |
|---|---|---|
| `github-hosted.yml`, `github-offline.yml`, `github-local.yml` | The driver of the action, with the inputs of the CacheCheck step | Every other step: the checkout, the upload, the start of Ollama and the line `exit 1` |
| `gitlab-ci.yml` | The line that runs the command | The `pip install` line and the settings of the job |
| `gate.sh` | The whole script | |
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
