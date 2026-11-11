#!/bin/bash
# Build the method-visible files (idempotent). Run in the container after
# scripts/download.sh; the embedding step wants a GPU (CPU works but is slow).
set -e

cd /home/user
export PYTHONPATH="/home/user${PYTHONPATH:+:$PYTHONPATH}"

if [ ! -e data/downloads/trials.json ] || [ ! -e data/downloads/routerbench_public.pkl ] \
   || [ ! -e data/downloads/routerbench_hidden_prompts.pkl ]; then
  python -m eval.test.prepare --out-dir data/downloads
fi
if [ ! -e data/downloads/prompt_embeddings_bge-m3.npy ]; then
  python -m data.embed_prompts --downloads data/downloads --model-dir data/downloads/bge-m3
fi
