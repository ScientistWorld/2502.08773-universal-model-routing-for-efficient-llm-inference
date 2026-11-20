#!/usr/bin/env python3
"""Fetch one Hugging Face model or dataset file set at a pinned revision (stdlib only).

Used by scripts/download.sh (and eval/test/download.sh) so a fresh clone can
re-fetch every public artifact without extra Python packages:

    python3 scripts/fetch_hf.py model  REPO REVISION DEST_DIR
    python3 scripts/fetch_hf.py file   REPO REVISION PATH_IN_REPO DEST_FILE [--dataset]

For a model, only what transformers needs is fetched: top-level config /
tokenizer / generation files and the weights (safetensors if the repo has
them, otherwise pytorch_model*.bin).  Existing complete files are skipped, so
the command is idempotent.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
META_SUFFIXES = (".json", ".txt", ".model", ".jinja", ".tiktoken")
SKIP_META = {"all_results.json", "eval_results.json", "train_results.json", "trainer_state.json"}


def _api(kind: str, repo: str, revision: str) -> dict:
    url = f"{HF}/api/{kind}s/{repo}/revision/{revision}?blobs=true"
    with urllib.request.urlopen(url, timeout=120) as resp:
        return json.load(resp)


def _curl(url: str, dest: Path, size: int | None) -> None:
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    subprocess.run(
        ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "5", "-s", "-S", "-C", "-", "-o", str(tmp), url],
        check=True,
    )
    if size is not None and tmp.stat().st_size != size:
        raise RuntimeError(f"{url}: got {tmp.stat().st_size} bytes, expected {size}")
    tmp.rename(dest)


def fetch_model(repo: str, revision: str, dest: Path) -> None:
    info = _api("model", repo, revision)
    files = {s["rfilename"]: s.get("size") for s in info["siblings"]}
    top = [f for f in files if "/" not in f]
    weights = [f for f in top if f.endswith(".safetensors")]
    if not weights:
        weights = [f for f in top if f.startswith("pytorch_model") and f.endswith(".bin")]
    index = [f for f in top if f.endswith(".index.json") and ("safetensors" in f) == weights[0].endswith(".safetensors")]
    meta = [f for f in top if f.endswith(META_SUFFIXES) and not f.endswith(".index.json") and f not in SKIP_META]
    for name in sorted(set(meta + index + weights)):
        _curl(f"{HF}/{repo}/resolve/{revision}/{name}", dest / name, files.get(name))
    (dest / ".hf_source.json").write_text(json.dumps({"repo": repo, "revision": revision}), encoding="utf-8")
    print(f"[fetch_hf] {repo}@{revision[:10]} -> {dest} ({len(weights)} weight files)", flush=True)


def fetch_file(repo: str, revision: str, path: str, dest: Path, dataset: bool) -> None:
    kind = "datasets/" if dataset else ""
    _curl(f"{HF}/{kind}{repo}/resolve/{revision}/{path}", dest, None)
    print(f"[fetch_hf] {repo}/{path}@{revision[:10]} -> {dest}", flush=True)


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == "model":
        fetch_model(args[1], args[2], Path(args[3]))
    elif len(args) in (5, 6) and args[0] == "file":
        fetch_file(args[1], args[2], args[3], Path(args[4]), dataset="--dataset" in args)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
