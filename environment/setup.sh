#!/bin/bash
set -e

# torch 2.6.0 from PyPI is the CUDA 12.4 build (also runs on CPU); used for the
# frozen prompt embedder (bge-m3), the open-LLM correctness tables and the
# LearnedMap / probe MLPs. pyarrow reads the parquet benchmark sources.
uv pip install --system "torch==2.6.0" "transformers==4.51.3" "accelerate==1.6.0" safetensors sentencepiece \
  numpy pandas scipy scikit-learn pyarrow
