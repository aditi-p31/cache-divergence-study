# Prepare the independent GPU host

This setup targets CPython 3.12 on x86-64 Linux with glibc 2.35 or newer, one available NVIDIA GPU with native BF16 support and a CUDA 13 compatible driver. Use a fresh, dedicated environment. The full install downloads large CUDA libraries and approximately 6 GB of [model weights](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). These commands do not provision a GPU or start an evaluation.

Run from the pilot directory. Store the environment, caches and manifests outside the immutable pilot files. Choose a private work volume **before downloading anything**. On a pod the home directory may be a small container layer. Set `PILOT_PARENT` to a short, absolute path on a local volume with room for the environment, wheel downloads, model and logs. The default below uses home only if you have verified its capacity. A working allowance of 60 GB free is a planning estimate. Verify actual space on the host. The filesystem must allow execution, symlinks and hard links.

Run the following blocks in the same dedicated Bash session. The first checks the volume without installing anything.

```bash
set -eu
umask 077
PILOT_PARENT="${PILOT_PARENT:-$HOME}"
df -h "$PILOT_PARENT"
test "${PILOT_PARENT#/}" != "$PILOT_PARENT"
PILOT_WORK="$(mktemp -d "$PILOT_PARENT/cc.XXXXXXXX")"
export PILOT_WORK
printf 'Work directory %s\n' "$PILOT_WORK"
mkdir "$PILOT_WORK/tmp"
export TMPDIR="$PILOT_WORK/tmp"
printf '#!/bin/sh\nexit 0\n' > "$PILOT_WORK/probe"
chmod 700 "$PILOT_WORK/probe"
ln "$PILOT_WORK/probe" "$PILOT_WORK/hardlink"
ln -s probe "$PILOT_WORK/symlink"
"$PILOT_WORK/symlink"
"$PILOT_WORK/hardlink"
```

Review free space and check the path above. Stop on any error. Leave the tiny probes with the attempt record. Keep the full environment and temporary files on the same volume.

```bash
export PIP_CACHE_DIR="$PILOT_WORK/pip-cache"
export HF_HOME="$PILOT_WORK/hf"
export XDG_CACHE_HOME="$PILOT_WORK/cache"
unset HF_DATASETS_CACHE HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE
unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE
python3.12 -m venv "$PILOT_WORK/venv"
. "$PILOT_WORK/venv/bin/activate"
python -m pip install -r setup/requirements.txt
python -m pip check
python -m pip freeze --all > "$PILOT_WORK/installed.txt"
python setup/check_inputs.py --plan paired.csv --prepare > "$PILOT_WORK/prepared.json"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python setup/check_inputs.py --plan paired.csv > "$PILOT_WORK/offline.json"
cmp "$PILOT_WORK/prepared.json" "$PILOT_WORK/offline.json"
```

Keep the same environment and paths through all four passes. The full manifest must have `scope` equal to `full_inputs`. Do not continue after a failed comparison or substitute a newer package to force the checks through. Set aside the attempt, document any necessary change and freeze a fresh plan before viewing study responses.

## What is verified

- The two [Inspect](https://github.com/UKGovernmentBEIS/inspect_ai/tree/0faeb24835dff5859402a97dada507f39a7d198d) and [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals/tree/4a585c76ec67397e99b6331ef4aad1dd2060bb74) source archives have explicit SHA-256 pins. Archive installs can report fallback version strings. The verifier also checks source provenance and six individual files, including the actual server argument handler and GSM8K task.
- The [GSM8K split files](https://huggingface.co/datasets/openai/gsm8k/tree/cc7b047b6e5bb11b4f1af84efc572db110a51b3c/main) must match both pinned digests. All cached training and test rows must equal their Parquet originals. The first 100 task inputs and numeric targets must agree in order, the template must be blank, and the exact ten-example system message must match the seeded digest.
- The pinned `datasets` version looks up a different configuration name offline. After validating every row, the script creates the missing relative symlink `default-data_dir=main` within the dedicated GSM8K dataset cache. It refuses unrelated revisions and conflicting aliases. No library code changes.
- Model and tokenizer files are checked against [published repository object IDs](https://huggingface.co/api/models/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1). The model shards use LFS SHA-256. The smaller files use Git blob IDs.
- Runtime packages were resolved from metadata with uv 0.13.7 for the target platform. The two source projects use their own isolated build dependencies. These pins cover runtime versions. Individual wheel hashes and isolated build dependencies are outside their scope. Preserve the observed package list, driver and hardware details.

## CPU checks

With only Python and PyArrow, use `python setup/check_inputs.py --plan paired.csv --test-file /path/to/test-00000-of-00001.parquet` to verify the test split against the blank template. With the pinned Inspect packages and dataset dependencies, add `--task-only` to both preparation and offline checks to exercise real task selection without fetching the model. Both limited modes identify their scope in JSON.

The CPU checks were exercised locally. The Linux GPU install, weight loading, actual cache telemetry and scored GPU passes remain to be verified by the runner.
