"""Freeze a pilot manifest. Network/model downloads happen only with --prepare."""
import argparse
import contextlib
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
DATA_REV = "cc7b047b6e5bb11b4f1af84efc572db110a51b3c"
MODEL = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
SOURCE_PINS = {
    "inspect-ai": "0faeb24835dff5859402a97dada507f39a7d198d",
    "inspect-evals": "4a585c76ec67397e99b6331ef4aad1dd2060bb74",
}
ARCHIVES = {
    "inspect-ai": "0db67168b9a60e42be84d521a356f682eb19561a03cfeca0ecacda07eff5bc20",
    "inspect-evals": "fc1860bbbbd57f67e1a791520a0d694862332ca3b2fd237344c90270775902bf",
}
FEWSHOT = "588566f0f639c921fe0fb2d15b08cf81323ff9edd2a54b888aa69949b597e2e2"
SOURCE_FILES = {
    "inspect_ai/_util/local_server.py": "671ce49f131189a2152c8794604caa0b3ec7436e65803806027a2184aea5333e",
    "inspect_ai/model/_providers/vllm.py": "c3c32e4d1115d48ecbb1403d0ece3c70775d1378ce825e01994afe9eff581693",
    "inspect_ai/model/_openai.py": "f07cd002d6d6244dc7b8f83bb71b1fae8d4d29fba6e2bcb5d3187fa103ccf3e4",
    "inspect_ai/scorer/_match.py": "2d5be9cabed42ad2a2b4e9ac27b00561728cc405194bf3c2cacc08ca229fb209",
    "inspect_ai/_cli/eval.py": "7fa0ce6dcb1c4fefc5b2756a6ac1aea378c42d89bac48cd3272661c524f103fa",
    "inspect_evals/gsm8k/gsm8k.py": "c496ac3563095b1b7522fa7b14f24e3853f182e962177c76a77083dc679a49e1",
}
TEST = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
TRAIN = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"
ORDER = "a70cd04f1cda589d8109d9141101d3ea22e7d48cc0bcadb6a33be20b741b9461"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_digest(path, git_blob=False):
    # Ordinary Hub files use Git blob IDs. The two weight shards use LFS SHA-256.
    hasher = hashlib.sha1(usedforsecurity=False) if git_blob else hashlib.sha256()
    if git_blob:
        hasher.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def questions(plan, test_file):
    import pyarrow.parquet as pq
    require(file_digest(test_file) == TEST, "test file checksum mismatch")
    data = pq.read_table(test_file, columns=["question", "answer"])
    require(len(data) == 1319, "unexpected test split size")
    rows = data.slice(0, 100).to_pylist()
    keys = [sha(r["question"]) for r in rows]
    require(sha("\n".join(keys)) == ORDER, "unexpected question order")
    with plan.open(encoding="utf-8", newline="") as f:
        headers = ["position", "question_sha256"] + [
            f"{obs}_{suffix}" for obs in ("A1", "B1", "B2", "A2")
            for suffix in ("prompt_sha256", "prompt_tokens", "cached_tokens",
                           "answer_sha256", "finish", "correct")
        ]
        reader = csv.reader(f)
        require(next(reader, None) == headers, "unexpected template columns")
        require(list(reader) == [[str(i), h] + [""] * 24 for i, h in enumerate(keys, 1)],
                "plan must be the 100 unchanged, ordered, unfilled rows")
    return rows


def verify_environment(task_only):
    require(sys.version_info[:2] == (3, 12), "CPython 3.12 required for this package set")
    for line in (HERE / "requirements.txt").read_text().splitlines():
        if "==" in line and not line.startswith("#"):
            name, version = line.split("==")
            if task_only and name not in {"inspect-evals-utils", "datasets", "huggingface-hub"}:
                continue
            require(metadata.version(name) == version, f"{name} differs from pinned version")
    for name, rev in SOURCE_PINS.items():
        dist = metadata.distribution(name)
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        url = direct.get("url", "").split("#", 1)[0]
        slug = name.replace("-", "_")
        prefix = f"https://github.com/UKGovernmentBEIS/{slug}"
        require((url.startswith("file:///") and
                 file_digest(Path(unquote(urlparse(url).path))) == ARCHIVES[name]) or
                url == f"{prefix}/archive/{rev}.tar.gz" or
                url == f"https://codeload.github.com/UKGovernmentBEIS/{slug}/tar.gz/{rev}" or
                (url.removesuffix(".git") == prefix and
                 direct.get("vcs_info", {}).get("commit_id") == rev),
                f"{name} direct install does not identify the pinned commit")
        for rel, expected in SOURCE_FILES.items():
            if rel.startswith(slug + "/"):
                require(file_digest(Path(dist.locate_file(rel))) == expected,
                        f"source differs from pinned file {rel}")


def offline_cache(files):
    # datasets 5.2 uses a different lookup key when offline. Expose only the
    # one prepared revision, after comparing all cached rows to the originals.
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.config import HF_DATASETS_CACHE
    root = Path(HF_DATASETS_CACHE) / "openai___gsm8k"
    require(root.parent.resolve() == (Path(os.environ["HF_HOME"]) / "datasets").resolve(),
            "unset HF_DATASETS_CACHE and use a dedicated HF_HOME")
    alias = root / "default-data_dir=main"
    sources = [p for p in root.glob("*/*/*") if p.is_dir() and p.parents[1] != alias]
    require(len(sources) == 1 and sources[0].name == DATA_REV,
            "expected only the prepared revision in this dedicated HF_HOME")
    source = sources[0]
    for split, parquet in files.items():
        with pa.ipc.open_stream(str(source / f"gsm8k-{split}.arrow")) as stream:
            observed = stream.read_all()
        require(observed.equals(pq.read_table(parquet), check_metadata=False),
                f"cached {split} data differs from original Parquet")
    parent = source.parents[1]
    if not alias.exists() and not alias.is_symlink():
        alias.symlink_to(parent.name, target_is_directory=True)
    require(alias.is_symlink() and alias.resolve() == parent.resolve(),
            "unexpected existing offline cache alias")


def check(plan, prepare, test_file, task_only):
    summary = dict(dataset_revision=DATA_REV, test_sha256=TEST, count=100,
                   plan_sha256=ORDER, template_sha256=file_digest(plan))
    if test_file:
        questions(plan, test_file)
        return dict(summary, scope="test_split_only")
    require(bool(os.getenv("HF_HOME")), "use a dedicated HF_HOME directory")
    if not prepare:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    verify_environment(task_only)
    from huggingface_hub import hf_hub_download
    from inspect_evals.gsm8k.gsm8k import gsm8k
    def fetch(split):
        return Path(hf_hub_download("openai/gsm8k", f"main/{split}-00000-of-00001.parquet",
                                    repo_type="dataset", revision=DATA_REV,
                                    local_files_only=not prepare))
    files = {s: fetch(s) for s in ("test", "train")}
    rows = questions(plan, files["test"])
    require(file_digest(files["train"]) == TRAIN, "train file checksum mismatch")
    if not prepare:
        offline_cache(files)
    # Exercise the actual task reader, including dataset-cache population. No inference.
    task = gsm8k(fewshot=10, fewshot_seed=42, shuffle_fewshot=True)
    if prepare:
        offline_cache(files)
    system = list(task.solver)[0].__registry_params__["template"]
    require(sha(system) == FEWSHOT, "seeded ten-example system message changed")
    for i, row in enumerate(rows):
        sample = task.dataset[i]
        require(sample.input == row["question"] and
                sample.target == row["answer"].rsplit("####", 1)[-1].strip(),
                f"Inspect sample mismatch at position {i + 1}")
    summary.update(train_sha256=TRAIN, fewshot_sha256=FEWSHOT, source_pins=SOURCE_PINS)
    if task_only:
        return dict(summary, scope="task_only")
    model_files = json.loads((HERE / "model-files.json").read_text())
    for filename, expected in model_files.items():
        path = Path(hf_hub_download(MODEL, filename, revision=MODEL_REV,
                                    local_files_only=not prepare))
        require(file_digest(path, git_blob=len(expected) == 40) == expected,
                f"model file differs from published object {filename}")
    return dict(summary, scope="full_inputs", train_sha256=TRAIN,
                model_revision=MODEL_REV, model_files=model_files, source_pins=SOURCE_PINS,
                package_pins_sha256=file_digest(HERE / "requirements.txt"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--task-only", action="store_true",
                        help="check the actual Inspect task without vLLM or model downloads")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prepare", action="store_true",
                       help="download public datasets and ~6 GB of weights")
    group.add_argument("--test-file", type=Path,
                       help="only verify local test Parquet and blank template")
    args = parser.parse_args()
    if args.task_only and args.test_file:
        parser.error("--task-only and --test-file describe different checks")
    with contextlib.redirect_stdout(sys.stderr):
        result = check(args.plan, args.prepare, args.test_file, args.task_only)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
