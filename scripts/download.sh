#!/bin/bash
# Estimated total download size: 0.10 GB
# Estimated disk usage after download: 0.10 GB

set -e

cd /home/user
mkdir -p data/downloads

if [ ! -e data/downloads/routerbench_0shot.pkl ]; then
  curl -L --fail --retry 3 \
    -o data/downloads/routerbench_0shot.pkl \
    https://huggingface.co/datasets/withmartian/routerbench/resolve/main/routerbench_0shot.pkl
fi
