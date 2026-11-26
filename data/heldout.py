#!/usr/bin/env python3
"""Held-out prompts from RouterBench's own source benchmarks (method-visible).

RouterBench (the training pool) uses MMLU *test*, HellaSwag *validation*,
GSM8K *train*, Winogrande *dev* and ARC-Challenge *test+validation*.  This
module draws prompts from the other public splits of the same benchmarks:

* MMLU validation + dev (all 57 subjects)
* ARC-Challenge train (4-choice questions)
* GSM8K test
* HellaSwag train (ActivityNet-sourced contexts only; WikiHow-sourced
  contexts are excluded)
* Winogrande train_xl (random sample)

Every prompt is rendered exactly like RouterBench renders that task (same
instructions, ``A)``-style options in shuffled order, the same 5-shot GSM8K
header), and stored the way RouterBench stores prompts (``str`` of a Python
list of message strings).  Items whose question already appears in RouterBench
are dropped.

The prompts are split once, stratified by task, into three fixed parts:

* ``val``  (1,000 prompts): every candidate LLM's correctness on these is given
  to routers (the small validation set that characterises a new LLM);
* ``dev``  (28%): public development prompts, scored by ``eval/train`` with the
  public development pool of LLMs;
* ``test`` (the rest): hidden-test prompts.  Their text is public; correctness
  of the hidden LLMs on them exists only inside ``eval/test``.

``python -m data.heldout`` writes ``data/downloads/heldout_prompts.json``
(id, task, split, prompt; no answers).
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import random
import re
import tarfile
import zipfile
from pathlib import Path

SOURCES = Path("data/downloads/sources")
OUT_PATH = Path("data/downloads/heldout_prompts.json")
SEED = 20251120
# HellaSwag / Winogrande: a fixed random candidate draw, then the first N of a
# seeded permutation of it (so smaller mixes are nested in larger ones).
HELLASWAG_DRAW, WINOGRANDE_DRAW = 3000, 2000
N_HELLASWAG = int(os.environ.get("HELDOUT_N_HELLASWAG", 3000))
N_WINOGRANDE = int(os.environ.get("HELDOUT_N_WINOGRANDE", 2000))
N_VAL = int(os.environ.get("HELDOUT_N_VAL", 1000))
DEV_FRACTION = 0.28
TASKS = ("mmlu", "arc_challenge", "gsm8k", "hellaswag", "winogrande")
SPLITS = ("val", "dev", "test")

LETTERS = "ABCDE"
TAIL4_NL = 'Print only a single choice  from "A" or "B" or "C" or "D" without explanation.\nAnswer:'
TAIL4_SP = 'Print only a single choice  from "A" or "B" or "C" or "D" without explanation. Answer:'
TAIL2_SP = 'Print only a single choice  from "A" or "B" without explanation. Answer:'
MMLU_HEAD = "Please answer with the letter of the correct answer.\n\n"
GSM8K_HEAD = (
    "TASK: Solve the following grade school math problem and provide a numerical answer.\n"
    "The following are examples of grade school math problems and answers:\n"
    "Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. "
    "After they are done, there will be 21 trees. How many trees did the grove workers plant today? \n"
    "Answer: 6\n\n"
    "Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot? \n"
    "Answer: 5\n\n"
    "Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total? \n"
    "Answer: 39\n\n"
    "Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. "
    "How many lollipops did Jason give to Denny?\n"
    "Answer: 8\n\n"
    "Question: Shawn has five toys. For Christmas, he got two toys each from his mom and dad. "
    "How many toys does he have now? \n"
    "Answer: 9\n\n"
)


# ------------------------------------------------------------------ rendering


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _mc_text(stem: str, options: list[str]) -> str:
    return stem + "\n" + "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(options)) + "\n"


def _shuffle(item_id: str, options: list[str], gold_index: int) -> tuple[list[str], str]:
    order = list(range(len(options)))
    random.Random(f"{SEED}|{item_id}").shuffle(order)
    return [options[i] for i in order], LETTERS[order.index(gold_index)]


def _mc_item(task, item_id, stem, options, gold_index, head="", tail=TAIL4_NL):
    options = [str(o).strip() for o in options]
    shuffled, gold = _shuffle(item_id, options, gold_index)
    text = head + _mc_text(str(stem).strip(), shuffled) + tail
    key = _norm(stem) + "||" + "|".join(sorted(_norm(o) for o in options))
    return {"id": item_id, "task": task, "messages": [text], "gold": gold, "n_choices": len(options), "key": key}


def render_prompt(messages: list[str]) -> str:
    """RouterBench's storage format for a prompt: ``str`` of the message list."""
    return str(list(messages))


def prompt_text(prompt: str) -> str:
    """The text an LLM receives for a stored prompt (messages concatenated)."""
    return "".join(ast.literal_eval(prompt))


# ------------------------------------------------------------------- sources


def _mmlu(src: Path) -> list[dict]:
    items = []
    with tarfile.open(src / "mmlu_data.tar") as tar:
        members = sorted(
            (m for m in tar.getmembers() if re.match(r"^data/(val|dev)/.+_(val|dev)\.csv$", m.name)),
            key=lambda m: m.name,
        )
        for m in members:
            split = m.name.split("/")[1]
            subject = Path(m.name).name[: -len(f"_{split}.csv")]
            rows = csv.reader(io.TextIOWrapper(tar.extractfile(m), encoding="utf-8"))
            for i, row in enumerate(rows):
                if len(row) != 6 or row[5].strip() not in "ABCD":
                    continue
                items.append(
                    _mc_item("mmlu", f"mmlu:{split}:{subject}:{i}", row[0], row[1:5], "ABCD".index(row[5].strip()),
                             head=MMLU_HEAD, tail=TAIL4_SP)
                )
    return items


def _arc(src: Path) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(src / "arc_challenge_train.parquet")
    items = []
    for _, r in df.iterrows():
        labels = [str(x) for x in r["choices"]["label"]]
        texts = [str(x) for x in r["choices"]["text"]]
        if len(texts) != 4 or str(r["answerKey"]) not in labels:
            continue
        items.append(_mc_item("arc_challenge", f"arc_challenge:train:{r['id']}", r["question"], texts,
                              labels.index(str(r["answerKey"]))))
    return items


def _hellaswag(src: Path) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(src / "hellaswag_train.parquet")
    items = []
    for _, r in df.iterrows():
        if not str(r["source_id"]).startswith("activitynet"):
            continue
        endings = [str(x) for x in r["endings"]]
        if len(endings) != 4 or str(r["label"]) not in "0123" or not str(r["label"]):
            continue
        items.append(_mc_item("hellaswag", f"hellaswag:train:{int(r['ind'])}", r["ctx"], endings, int(r["label"])))
    return items


def _winogrande(src: Path) -> list[dict]:
    items = []
    with zipfile.ZipFile(src / "winogrande_1.1.zip") as zf:
        name = next(n for n in zf.namelist() if n.endswith("train_xl.jsonl"))
        for line in io.TextIOWrapper(zf.open(name), encoding="utf-8"):
            r = json.loads(line)
            if str(r.get("answer")) not in ("1", "2"):
                continue
            items.append(_mc_item("winogrande", f"winogrande:train_xl:{r['qID']}", r["sentence"],
                                  [r["option1"], r["option2"]], int(r["answer"]) - 1, tail=TAIL2_SP))
    return items


def _gsm8k(src: Path) -> list[dict]:
    items = []
    with open(src / "gsm8k_test.jsonl", encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            r = json.loads(line)
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            q = r["question"].strip()
            items.append({"id": f"gsm8k:test:{i}", "task": "gsm8k", "messages": [GSM8K_HEAD, q], "gold": gold,
                          "n_choices": 0, "key": _norm(q)})
    return items


# --------------------------------------------------------- RouterBench dedup


def routerbench_keys(prompts) -> set[str]:
    """Item keys (question + option set) of RouterBench prompts, for exact-duplicate removal."""
    keys = set()
    for p in prompts:
        try:
            msgs = ast.literal_eval(str(p))
        except (ValueError, SyntaxError):
            continue
        if not isinstance(msgs, (list, tuple)) or not msgs:
            continue
        msgs = [str(m) for m in msgs]
        if msgs[0].startswith("TASK: Solve the following grade school math"):
            keys.add(_norm(msgs[-1]))
            continue
        text = "".join(msgs)
        if text.startswith(MMLU_HEAD):
            text = text[len(MMLU_HEAD):]
        if "\nA) " not in text:
            continue
        stem, rest = text.split("\nA) ", 1)
        rest = re.split(r"\nPrint only a single choice", rest)[0]
        options = re.split(r"\n[B-E]\) ", rest)
        keys.add(_norm(stem) + "||" + "|".join(sorted(_norm(o) for o in options)))
    return keys


def load_routerbench_prompts(path: Path):
    import pandas as pd

    return pd.read_pickle(path)["prompt"].astype(str).tolist()


# --------------------------------------------------------------------- build


def build_items(sources: Path = SOURCES, routerbench_pickle: Path | None = None) -> list[dict]:
    """All held-out items (with gold answers), in canonical order, with their split."""
    pools = {
        "mmlu": _mmlu(sources),
        "arc_challenge": _arc(sources),
        "gsm8k": _gsm8k(sources),
        "hellaswag": _hellaswag(sources),
        "winogrande": _winogrande(sources),
    }
    rb_keys = routerbench_keys(load_routerbench_prompts(routerbench_pickle)) if routerbench_pickle else set()
    stats = {}
    for task, items in pools.items():
        seen, kept = set(), []
        for it in sorted(items, key=lambda x: x["id"]):
            if it["key"] in rb_keys or it["key"] in seen:
                continue
            seen.add(it["key"])
            kept.append(it)
        stats[task] = {"source": len(items), "after_dedup": len(kept)}
        pools[task] = kept
    rng = random.Random(SEED)
    draws = {"hellaswag": (HELLASWAG_DRAW, N_HELLASWAG), "winogrande": (WINOGRANDE_DRAW, N_WINOGRANDE)}
    for task, (n_draw, n_use) in draws.items():
        cand = sorted(rng.sample(pools[task], n_draw), key=lambda x: x["id"])
        keep = random.Random(f"{SEED}|sub|{task}").sample(cand, min(n_use, n_draw))
        pools[task] = sorted(keep, key=lambda x: x["id"])

    sizes = {t: len(pools[t]) for t in TASKS}
    total = sum(sizes.values())
    quota = {t: N_VAL * sizes[t] / total for t in TASKS}
    n_val = {t: int(quota[t]) for t in TASKS}
    for t in sorted(TASKS, key=lambda t: quota[t] - n_val[t], reverse=True)[: N_VAL - sum(n_val.values())]:
        n_val[t] += 1
    out = []
    for task in TASKS:
        items = list(pools[task])
        random.Random(f"{SEED}|split|{task}").shuffle(items)
        n_dev = int(round(DEV_FRACTION * len(items)))
        for i, it in enumerate(items):
            split = "val" if i < n_val[task] else ("dev" if i < n_val[task] + n_dev else "test")
            out.append({
                "id": it["id"], "task": task, "split": split, "prompt": render_prompt(it["messages"]),
                "gold": it["gold"], "n_choices": it["n_choices"],
            })
        stats[task].update({"used": len(items), "val": n_val[task], "dev": n_dev, "test": len(items) - n_val[task] - n_dev})
    out.sort(key=lambda r: (SPLITS.index(r["split"]), TASKS.index(r["task"]), r["id"]))
    build_items.stats = stats  # type: ignore[attr-defined]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", default=str(SOURCES))
    parser.add_argument("--routerbench", default="data/downloads/routerbench_0shot.pkl")
    parser.add_argument("--out", default=str(OUT_PATH))
    args = parser.parse_args()
    items = build_items(Path(args.sources), Path(args.routerbench))
    public = [{k: it[k] for k in ("id", "task", "split", "prompt")} for it in items]
    payload = {
        "description": "Held-out prompts from RouterBench's source benchmarks (no answers). "
        "Row order within each split is the row order of predictions.",
        "seed": SEED,
        "stats": build_items.stats,  # type: ignore[attr-defined]
        "items": public,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps(build_items.stats, indent=1))  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()
