#!/bin/bash
set -e

# torch 2.6.0 from PyPI is the CUDA 12.4 build (also runs on CPU); used for the
# frozen prompt embedder (bge-m3) and the LearnedMap / probe MLPs.
uv pip install --system "torch==2.6.0" "transformers==4.51.3" safetensors numpy pandas scipy scikit-learn
