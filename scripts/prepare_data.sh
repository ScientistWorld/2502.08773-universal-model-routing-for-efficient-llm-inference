#!/bin/bash
# Build the method-visible files. Run in the container after scripts/download.sh;
# the embedding step wants a GPU (CPU works but is slow). The split/trial tables
# are cheap and deterministic, so they are always rebuilt; embeddings are reused.
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

python -m eval.test.prepare --out-dir data/downloads
if [ ! -e data/downloads/prompt_embeddings_bge-m3.npy ]; then
  python -m data.embed_prompts --downloads data/downloads --model-dir data/downloads/bge-m3
fi
