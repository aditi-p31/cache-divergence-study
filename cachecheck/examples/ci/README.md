# Files for a pipeline

[CI.md](../../CI.md) is the short guide, and [reference/CI.md](../../reference/CI.md) explains each file. None has run on GitHub or GitLab, and no provider was called.
`test_ci.py` runs the scripts against made-up servers. Of the workflows it runs only the inputs of the CacheCheck
step, and of the GitLab job only the line with the command. The pytest example runs only if pytest is
installed. The list is in [What the tests run](../../reference/CI.md#what-the-tests-run).

| File | What it is |
|---|---|
| `github-hosted.yml`, `github-offline.yml`, `github-local.yml` | Workflows for the three modes of the action |
| `run_action_locally.py` | Runs the action's driver on your computer |
| `gitlab-ci.yml` | A job for GitLab CI |
| `gate.sh` | A step for any system with a shell, for the hosted and the local command |
| `cachecheck_gate.py`, `example_pytest.py`, `example_unittest.py` | A check inside a test suite |
| `hosted-report.schema.json`, `local-report.schema.json` | JSON Schemas of the two reports |
