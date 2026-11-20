#!/usr/bin/env python3
"""Compute frozen prompt embeddings shared by every routing method.

The paper embeds prompts with Gecko 1B, which is not publicly available.  This
gym uses the public BAAI/bge-m3 dense embedding (CLS pooling, L2-normalised,
first 512 tokens) as the frozen text embedder.  Every prompt is embedded in
the stored RouterBench format (``str`` of the message list).  Output rows:
the RouterBench table's rows first, then the held-out prompts in
``data/downloads/heldout_prompts.json`` order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", default="data/downloads")
    parser.add_argument("--model-dir", default="data/downloads/bge-m3")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    import pandas as pd
    import torch
    from transformers import AutoModel, AutoTokenizer

    downloads = Path(args.downloads)
    out = downloads / "prompt_embeddings_bge-m3.npy"
    rb = pd.read_pickle(downloads / "routerbench_0shot.pkl")["prompt"].astype(str).tolist()
    held = json.loads((downloads / "heldout_prompts.json").read_text(encoding="utf-8"))["items"]
    texts = rb + [it["prompt"] for it in held]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir)
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()

    order = np.argsort([-len(t) for t in texts], kind="stable")
    emb = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    start = time.time()
    with torch.no_grad():
        for b in range(0, len(order), args.batch_size):
            idx = order[b : b + args.batch_size]
            enc = tokenizer(
                [texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            cls = model(**enc).last_hidden_state[:, 0].float()
            cls = torch.nn.functional.normalize(cls, dim=-1)
            emb[idx] = cls.cpu().numpy()
            if (b // args.batch_size) % 100 == 0:
                print(f"[embed] {b + len(idx)}/{len(texts)} ({time.time() - start:.0f}s)", flush=True)
    if not np.all(np.isfinite(emb)):
        raise RuntimeError("non-finite embeddings")
    np.save(out, emb)
    meta = {
        "model": "BAAI/bge-m3 (dense CLS, L2-normalised)",
        "max_length": args.max_length,
        "device": device,
        "n_routerbench": len(rb),
        "n_heldout": len(held),
        "heldout_ids_sha256": hashlib.sha256("\n".join(it["id"] for it in held).encode()).hexdigest(),
        "dim": int(emb.shape[1]),
        "seconds": round(time.time() - start, 1),
    }
    (downloads / "prompt_embeddings_bge-m3.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
