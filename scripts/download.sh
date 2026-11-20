#!/bin/bash
# Fetch every external artifact (idempotent; needs internet, no GPU).
#
#   bash scripts/download.sh                  # RouterBench, benchmark sources, bge-m3 (~2.6 GB)
#   FETCH_LLMS=1 bash scripts/download.sh     # + open-LLM weights (~65 GB public dev pool,
#                                             #   ~95 GB hidden pool via eval/test/download.sh);
#                                             #   only needed to rebuild the correctness tables
#
# Then run `bash scripts/prepare_data.sh` inside the container (GPU job) to build
# the held-out prompt table and the frozen prompt embeddings under data/downloads/.
set -e

cd /home/user
mkdir -p data/downloads/sources

# 1. RouterBench 0-shot table: the training pool (11 API LLMs, every label public).
if [ ! -e data/downloads/routerbench_0shot.pkl ]; then
  curl -L --fail --retry 3 -o data/downloads/routerbench_0shot.pkl \
    https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
fi

# 2. Public splits of RouterBench's source benchmarks that RouterBench does not use
#    (held-out prompts; see data/heldout.py).
S=data/downloads/sources
python3 scripts/fetch_hf.py file Rowan/hellaswag 218ec52e09a7e7462a5400043bb9a69a41d06b76 \
  data/train-00000-of-00001.parquet $S/hellaswag_train.parquet --dataset
python3 scripts/fetch_hf.py file allenai/ai2_arc 210d026faf9955653af8916fad021475a3f00453 \
  ARC-Challenge/train-00000-of-00001.parquet $S/arc_challenge_train.parquet --dataset
[ -e $S/gsm8k_test.jsonl ] || curl -L --fail --retry 3 -o $S/gsm8k_test.jsonl \
  https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
[ -e $S/winogrande_1.1.zip ] || curl -L --fail --retry 3 -o $S/winogrande_1.1.zip \
  https://storage.googleapis.com/ai2-mosaic/public/winogrande/winogrande_1.1.zip
[ -e $S/mmlu_data.tar ] || curl -L --fail --retry 3 -o $S/mmlu_data.tar \
  https://people.eecs.berkeley.edu/~hendrycks/data.tar
sha256sum -c - <<SUMS
ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d  data/downloads/routerbench_0shot.pkl
cacb12587faa63d7f723a72d61d12bfa94b140446f5a6a0a2e1c6906ab88bf02  $S/hellaswag_train.parquet
e488c1587ffdcfc8443f916c53488a95cd471c5790e0746c6bfe4cecf20962cb  $S/arc_challenge_train.parquet
3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  $S/gsm8k_test.jsonl
3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318  $S/winogrande_1.1.zip
bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b  $S/mmlu_data.tar
SUMS

# 3. Frozen prompt embedder (public stand-in for the paper's Gecko 1B).
mkdir -p data/downloads/bge-m3
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model pytorch_model.bin; do
  if [ ! -e "data/downloads/bge-m3/$f" ]; then
    curl -L --fail --retry 3 -o "data/downloads/bge-m3/$f" \
      "https://huggingface.co/BAAI/bge-m3/resolve/main/$f"
  fi
done

# 4. Open-LLM weights (pinned revisions). Only needed to rebuild the committed
#    correctness tables with eval/test/llm_eval.py.
if [ "${FETCH_LLMS:-0}" = 1 ]; then
  python3 - <<'PY'
import json, subprocess, sys
for m in json.load(open("data/llm_pool/dev_models.json"))["models"]:
    subprocess.run([sys.executable, "scripts/fetch_hf.py", "model", m["repo"], m["revision"],
                    f"data/downloads/llms/{m['slug']}"], check=True)
PY
  if [ -f eval/test/download.sh ]; then bash eval/test/download.sh; fi
fi
