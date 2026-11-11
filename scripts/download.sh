#!/bin/bash
# Fetch every external artifact (idempotent; needs internet, no GPU).
# Estimated download size: ~2.4 GB (RouterBench 0-shot table 0.1 GB, BAAI/bge-m3 2.3 GB).
#
# After downloading, run `bash scripts/prepare_data.sh` inside the container
# (a GPU job) to build the public tables, trial definitions and frozen prompt
# embeddings under data/downloads/.
set -e

cd /home/user

# RouterBench 0-shot results table. This is the evaluator's ground truth: it
# lives in eval/test/downloads/ and methods must not read it.
mkdir -p eval/test/downloads
if [ ! -e eval/test/downloads/routerbench_0shot.pkl ]; then
  curl -L --fail --retry 3 \
    -o eval/test/downloads/routerbench_0shot.pkl \
    https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
fi
echo "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d  eval/test/downloads/routerbench_0shot.pkl" | sha256sum -c -

# Frozen prompt embedder (public stand-in for the paper's Gecko 1B).
mkdir -p data/downloads/bge-m3
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model pytorch_model.bin; do
  if [ ! -e "data/downloads/bge-m3/$f" ]; then
    curl -L --fail --retry 3 -o "data/downloads/bge-m3/$f" \
      "https://huggingface.co/BAAI/bge-m3/resolve/main/$f"
  fi
done
