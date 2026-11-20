#!/bin/bash
# Build the method-visible files. Run in the container after scripts/download.sh.
#  1. held-out prompt table (deterministic, CPU);
#  2. open-LLM correctness tables: committed in eval/test/ and data/llm_pool/;
#     REBUILD_LLM_TABLES=1 re-runs every LLM (GPU, needs FETCH_LLMS=1 downloads);
#  3. frozen bge-m3 prompt embeddings (GPU recommended; reused when up to date).
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

python -m data.heldout
if [ -f eval/test/llm_eval.py ]; then
  if [ "${REBUILD_LLM_TABLES:-0}" = 1 ] || [ ! -e eval/test/llm_correctness.json ]; then
    python -m eval.test.llm_eval
  fi
  python -m eval.test.prepare
fi
python - <<'PY' || python -m data.embed_prompts
import hashlib, json, sys
meta = json.load(open("data/downloads/prompt_embeddings_bge-m3.json"))
items = json.load(open("data/downloads/heldout_prompts.json"))["items"]
digest = hashlib.sha256("\n".join(it["id"] for it in items).encode()).hexdigest()
sys.exit(0 if meta.get("heldout_ids_sha256") == digest else 1)
PY
