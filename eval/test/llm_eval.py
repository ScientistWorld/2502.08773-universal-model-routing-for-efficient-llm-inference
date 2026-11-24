#!/usr/bin/env python3
"""Build the open-LLM correctness tables (evaluator-owned; run once, on GPU).

Every model of the public development pool (``data/llm_pool/dev_models.json``)
and of the hidden test pool (``eval/test/hidden_models.json``) answers every
held-out prompt built by ``data.heldout`` (RouterBench's prompt format):

* multiple-choice tasks (MMLU, ARC-Challenge, HellaSwag, Winogrande): the
  prompt is sent as one user turn through the model's chat template and the
  answer is the option letter with the highest next-token log-likelihood
  (letter tokens with and without a leading space are pooled);
* GSM8K (5-shot, RouterBench's header): greedy generation, up to 320 new
  tokens; the answer is the boxed / ``####`` / "answer is" number, else the
  last number in the response, compared numerically with the reference.

Correctness is 0/1.  The cost of a model is its parameter count in billions
(the paper's cost for open models on EmbedLLM), measured from the loaded
weights.  Per-model results are cached under ``--cache`` so an interrupted
build resumes; the combined table is written to ``eval/test/llm_correctness.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

HIDDEN_MODELS = Path("eval/test/hidden_models.json")
DEV_MODELS = Path("data/llm_pool/dev_models.json")
TABLE = Path("eval/test/llm_correctness.json")
DATE_STRING = "26 Jul 2024"  # fixes date-dependent chat templates (Llama 3.x)
MAX_NEW_TOKENS = 320
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


# ------------------------------------------------------------------ answers


def _first_number(text: str):
    m = NUM.findall(text)
    return m[0] if m else None


def extract_number(response: str):
    text = response.split("Question:")[0]
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        nums = NUM.findall(boxed[-1])
        return nums[-1] if nums else None
    if "####" in text:
        return _first_number(text.split("####")[-1])
    parts = re.split(r"(?i)answer is|answer:", text)
    if len(parts) > 1:
        n = _first_number(parts[-1])
        if n is not None:
            return n
    nums = NUM.findall(text)
    return nums[-1] if nums else None


def same_number(pred, gold: str) -> bool:
    if pred is None:
        return False
    try:
        return abs(float(str(pred).replace(",", "")) - float(gold)) < 1e-6
    except ValueError:
        return False


# ------------------------------------------------------------------- models


def model_dir(slug: str, hidden: bool) -> Path:
    return Path("eval/test/downloads/llms" if hidden else "data/downloads/llms") / slug


def load(path: Path, device: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(path)
    attn = "eager" if str(cfg.model_type).startswith("gemma") else "sdpa"
    tok = AutoTokenizer.from_pretrained(path)
    try:  # load straight onto the GPU when accelerate is available
        model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation=attn, device_map={"": device}
        )
    except (ImportError, ValueError):
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation=attn)
        model = model.to(device)
    model = model.eval()
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, model


def chat_ids(tok, text: str) -> list[int]:
    if getattr(tok, "chat_template", None):
        s = tok.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, date_string=DATE_STRING,
            enable_thinking=False,  # hybrid reasoning models (Qwen3) answer directly, like every other model
        )
    else:
        s = text + "\n"
    ids = tok(s, add_special_tokens=False)["input_ids"]
    bos = tok.bos_token_id
    if bos is not None and getattr(tok, "add_bos_token", False) and (not ids or ids[0] != bos):
        ids = [bos] + ids
    return ids


def letter_ids(tok, letters: str = "ABCDE") -> dict[str, list[int]]:
    out: dict[str, set[int]] = {L: set() for L in letters}
    toks = tok.convert_ids_to_tokens(list(range(len(tok))))
    for i, t in enumerate(toks):
        if t is None:
            continue
        s = str(t).replace("\u2581", " ").replace("\u0120", " ").strip()
        if s in out:
            out[s].add(i)
    for L in letters:
        for v in (L, " " + L):
            ids = tok.encode(v, add_special_tokens=False)
            if ids and str(tok.decode(ids[-1:])).strip() == L:
                out[L].add(ids[-1])
    return {L: sorted(v) for L, v in out.items()}


def eos_ids(tok, model) -> list[int]:
    ids = set()
    g = getattr(model.generation_config, "eos_token_id", None)
    for v in (g if isinstance(g, (list, tuple)) else [g]):
        if v is not None:
            ids.add(int(v))
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    vocab = tok.get_vocab()
    for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|end|>", "<|endoftext|>", "</s>", "<|end_of_text|>"):
        if t in vocab:
            ids.add(int(vocab[t]))
    return sorted(ids)


def _pad_left(seqs: list[list[int]], pad: int):
    import torch

    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, width - len(s):] = torch.tensor(s, dtype=torch.long)
        mask[i, width - len(s):] = 1
    return ids, mask


def _batches(order: list[int], lengths: list[int], token_budget: int, max_batch: int):
    batch: list[int] = []
    width = 0
    for i in order:
        w = max(width, lengths[i])
        if batch and (w * (len(batch) + 1) > token_budget or len(batch) >= max_batch):
            yield batch
            batch, w = [], lengths[i]
        batch.append(i)
        width = w
    if batch:
        yield batch


def _run_with_backoff(fn, idx: list[int]):
    """Run fn on a batch, splitting it in halves on CUDA out-of-memory."""
    import torch

    try:
        return fn(idx)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idx) == 1:
            raise
        mid = len(idx) // 2
        return _run_with_backoff(fn, idx[:mid]) + _run_with_backoff(fn, idx[mid:])


def score_mc(tok, model, device, prompts: list[str], n_choices: list[int], letters: dict[str, list[int]]):
    import torch

    seqs = [chat_ids(tok, p) for p in prompts]
    lengths = [len(s) for s in seqs]
    order = sorted(range(len(seqs)), key=lambda i: -lengths[i])
    preds: dict[int, tuple[str, list[float]]] = {}

    def fn(idx):
        ids, mask = _pad_left([seqs[i] for i in idx], tok.pad_token_id)
        ids, mask = ids.to(device), mask.to(device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            try:
                logits = model(input_ids=ids, attention_mask=mask, position_ids=pos, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(input_ids=ids, attention_mask=mask, position_ids=pos).logits[:, -1, :]
            logp = torch.log_softmax(logits.float(), dim=-1)
        vocab = logp.shape[-1]
        out = []
        for row, i in enumerate(idx):
            scores = []
            for L in "ABCDE"[: n_choices[i]]:
                cand = [c for c in letters[L] if c < vocab]
                scores.append(float(torch.logsumexp(logp[row, cand], dim=0)) if cand else -math.inf)
            out.append((i, scores))
        return out

    for batch in _batches(order, lengths, token_budget=48_000, max_batch=128):
        for i, scores in _run_with_backoff(fn, batch):
            preds[i] = ("ABCDE"[max(range(len(scores)), key=lambda j: scores[j])], scores)
    return [preds[i] for i in range(len(prompts))]


def generate(tok, model, device, prompts: list[str], batch_size: int):
    import torch

    seqs = [chat_ids(tok, p) for p in prompts]
    lengths = [len(s) for s in seqs]
    order = sorted(range(len(seqs)), key=lambda i: -lengths[i])
    eos = eos_ids(tok, model)
    texts: dict[int, str] = {}

    def fn(idx):
        ids, mask = _pad_left([seqs[i] for i in idx], tok.pad_token_id)
        ids, mask = ids.to(device), mask.to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=ids, attention_mask=mask, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                temperature=None, top_p=None, top_k=None, num_beams=1, pad_token_id=tok.pad_token_id,
                eos_token_id=eos, stop_strings=["\nQuestion:"], tokenizer=tok,
            )
        new = out[:, ids.shape[1]:].cpu()
        return [(i, tok.decode(new[r], skip_special_tokens=True)) for r, i in enumerate(idx)]

    for s in range(0, len(order), batch_size):
        for i, text in _run_with_backoff(fn, order[s : s + batch_size]):
            texts[i] = text
    return [texts[i] for i in range(len(prompts))]


# ---------------------------------------------------------------- per model


def ids_digest(items: list[dict]) -> str:
    return hashlib.sha256("\n".join(it["id"] for it in items).encode()).hexdigest()


def _with_accuracy(result: dict, items: list[dict]) -> dict:
    """Re-order a cached per-model result to ``items`` (cache is keyed by prompt id)."""
    pos = {pid: i for i, pid in enumerate(result["ids"])}
    order = [pos[it["id"]] for it in items]
    correct = "".join(result["correct"][i] for i in order)
    tasks = sorted({it["task"] for it in items})
    acc = {}
    for t in tasks:
        rows = [i for i, it in enumerate(items) if it["task"] == t]
        acc[t] = sum(correct[i] == "1" for i in rows) / max(1, len(rows))
    return {**result, "ids": [it["id"] for it in items], "ids_sha256": ids_digest(items), "correct": correct,
            "task_accuracy": acc, "pred": [result["pred"][i] for i in order]}


def evaluate_model(spec: dict, items: list[dict], device: str, cache: Path) -> dict:
    """Correctness of one model on ``items``; prompts already in the model's cache are reused."""
    import torch

    from data.heldout import prompt_text

    out_path = cache / f"{spec['slug']}.json"
    prev = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else None
    have = set(prev["ids"]) if prev and "ids" in prev else set()
    todo = [it for it in items if it["id"] not in have]
    if not todo:
        print(f"[llm_eval] {spec['slug']}: cached", flush=True)
        return _with_accuracy(prev, items)
    start = time.time()
    tok, model = load(model_dir(spec["slug"], spec["hidden"]), device)
    params_b = sum(p.numel() for p in model.parameters()) / 1e9
    letters = letter_ids(tok)
    texts = [prompt_text(it["prompt"]) for it in todo]
    mc = [i for i, it in enumerate(todo) if it["task"] != "gsm8k"]
    gs = [i for i, it in enumerate(todo) if it["task"] == "gsm8k"]
    correct = [0] * len(todo)
    pred: list = [None] * len(todo)
    res = score_mc(tok, model, device, [texts[i] for i in mc], [todo[i]["n_choices"] for i in mc], letters)
    for i, (letter, _) in zip(mc, res):
        pred[i] = letter
        correct[i] = int(letter == todo[i]["gold"])
    t_mc = time.time() - start
    bs = 64 if params_b < 4.5 else 32
    responses = generate(tok, model, device, [texts[i] for i in gs], bs)
    for i, resp in zip(gs, responses):
        num = extract_number(resp)
        pred[i] = resp
        correct[i] = int(same_number(num, todo[i]["gold"]))
    ids = [it["id"] for it in todo]
    corr = "".join(map(str, correct))
    if prev and "ids" in prev:  # merge with the cached prompts
        ids, corr, pred = prev["ids"] + ids, prev["correct"] + corr, prev["pred"] + pred
    result = {
        "slug": spec["slug"], "repo": spec["repo"], "revision": spec["revision"], "hidden": spec["hidden"],
        "params_b": params_b, "ids": ids, "correct": corr, "letter_token_ids": letters,
        "seconds_mc": round(t_mc, 1), "seconds_total": round(time.time() - start, 1), "pred": pred,
    }
    tmp = out_path.with_suffix(".partial")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.rename(out_path)
    result = _with_accuracy(result, items)
    print(f"[llm_eval] {spec['slug']}: {params_b:.2f}B, acc " + ", ".join(f"{t}={a:.3f}" for t, a in result["task_accuracy"].items())
          + f" ({result['seconds_total']:.0f}s, {len(todo)} prompts)", flush=True)
    del model
    torch.cuda.empty_cache()
    return result


def pick_devices(n: int) -> list[str]:
    """The n least-used GPUs (every GPU of the node can be visible to the job), else CPU."""
    import subprocess

    import torch

    if not torch.cuda.is_available():
        return ["cpu"]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        used = sorted((float(m), int(i)) for i, m in (line.split(",") for line in out.strip().splitlines()))
        idx = [i for _, i in used[:n]]
    except (OSError, subprocess.CalledProcessError, ValueError):
        idx = list(range(min(n, torch.cuda.device_count())))
    return [f"cuda:{i}" for i in idx]


def model_specs() -> list[dict]:
    specs = []
    for m in json.loads(DEV_MODELS.read_text(encoding="utf-8"))["models"]:
        specs.append({**m, "hidden": False})
    for m in json.loads(HIDDEN_MODELS.read_text(encoding="utf-8"))["models"]:
        specs.append({**m, "hidden": True})
    return specs


def _worker(device: str, specs: list[dict], cache: str, sources: str, routerbench: str) -> list[str]:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from data.heldout import build_items

    items = build_items(Path(sources), Path(routerbench))
    failed = []
    for spec in specs:
        try:
            evaluate_model(spec, items, device, Path(cache))
        except Exception:  # noqa: BLE001 - report every model, fail at the end
            traceback.print_exc()
            print(f"[llm_eval] {spec['slug']}: FAILED", flush=True)
            failed.append(spec["slug"])
    return failed


def assemble(items: list[dict], specs: list[dict], cache: Path, out: Path) -> None:
    models = {}
    for spec in specs:
        r = _with_accuracy(json.loads((cache / f"{spec['slug']}.json").read_text(encoding="utf-8")), items)
        assert r["ids_sha256"] == ids_digest(items) and len(r["correct"]) == len(items)
        models[spec["slug"]] = {
            "repo": r["repo"], "revision": r["revision"], "hidden": r["hidden"], "params_b": round(r["params_b"], 4),
            "task_accuracy": {t: round(a, 4) for t, a in r["task_accuracy"].items()}, "correct": r["correct"],
        }
    table = {
        "description": "Per-prompt 0/1 correctness of every development and hidden LLM on every held-out prompt "
        "(row order = items). Built by eval/test/llm_eval.py. Evaluator-owned: only eval/test reads it.",
        "ids_sha256": ids_digest(items),
        "items": [{"id": it["id"], "task": it["task"], "split": it["split"]} for it in items],
        "models": models,
    }
    out.write_text(json.dumps(table, indent=0), encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8")
    print(f"[llm_eval] wrote {out} ({len(items)} prompts x {len(models)} models)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="outputs/llm_eval")
    parser.add_argument("--sources", default="data/downloads/sources")
    parser.add_argument("--routerbench", default="data/downloads/routerbench_0shot.pkl")
    parser.add_argument("--out", default=str(TABLE))
    parser.add_argument("--only", nargs="*", default=None, help="restrict to these slugs (debug)")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N prompts (smoke test)")
    args = parser.parse_args()

    import multiprocessing as mp

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # nvidia-smi and torch agree on indices
    from data.heldout import build_items

    devices = pick_devices(int(os.environ.get("LLM_EVAL_GPUS", "1")))

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    specs = [s for s in model_specs() if not args.only or s["slug"] in args.only]
    items = build_items(Path(args.sources), Path(args.routerbench))
    print(json.dumps(build_items.stats), flush=True)  # type: ignore[attr-defined]
    if args.limit:
        # smoke test: a few prompts of every task, separate cache, no table
        keep, seen = [], {}
        for it in items:
            if seen.get(it["task"], 0) < args.limit:
                keep.append(it)
                seen[it["task"]] = seen.get(it["task"], 0) + 1
        failed = []
        for spec in specs:
            try:
                r = evaluate_model(spec, keep, devices[0], cache)
                print(f"[smoke] {spec['slug']} letters={ {k: len(v) for k, v in r['letter_token_ids'].items()} } "
                      f"gsm8k sample: {[p for p, it in zip(r['pred'], keep) if it['task'] == 'gsm8k'][:1]!r:.300}", flush=True)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                failed.append(spec["slug"])
        print(f"[smoke] failed: {failed}", flush=True)
        return 1 if failed else 0

    n_gpu = len(devices)
    ids_now = {it["id"] for it in items}

    def covered(spec) -> bool:
        path = cache / f"{spec['slug']}.json"
        return path.is_file() and ids_now <= set(json.loads(path.read_text(encoding="utf-8")).get("ids", []))

    todo = [s for s in specs if not covered(s)]
    loads = [0.0] * n_gpu
    plan: list[list[dict]] = [[] for _ in range(n_gpu)]
    sizes = {s["slug"]: float(sum(p.stat().st_size for p in model_dir(s["slug"], s["hidden"]).glob("*") if p.is_file()))
             for s in todo}
    for s in sorted(todo, key=lambda s: -sizes[s["slug"]]):
        g = loads.index(min(loads))
        plan[g].append(s)
        loads[g] += sizes[s["slug"]]
    print(f"[llm_eval] {len(specs) - len(todo)} cached, {len(todo)} to run on {devices}", flush=True)
    failed: list[str] = []
    if len(devices) == 1:
        failed = _worker(devices[0], plan[0], str(cache), args.sources, args.routerbench)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(len(devices)) as pool:
            results = [pool.apply_async(_worker, (d, p, str(cache), args.sources, args.routerbench)) for d, p in zip(devices, plan)]
            for r in results:
                failed += r.get()
    if failed:
        print(f"[llm_eval] FAILED models: {failed}", flush=True)
        return 1
    assemble(items, specs, cache, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
