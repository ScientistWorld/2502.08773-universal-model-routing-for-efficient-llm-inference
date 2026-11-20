#!/bin/bash
# Hidden test pool weights (pinned revisions). Only needed to rebuild
# eval/test/llm_correctness.json with eval/test/llm_eval.py; scoring reads the
# committed table. Called by `FETCH_LLMS=1 bash scripts/download.sh`.
set -e
cd /home/user
python3 - <<'PY'
import json, subprocess, sys
for m in json.load(open("eval/test/hidden_models.json"))["models"]:
    subprocess.run([sys.executable, "scripts/fetch_hf.py", "model", m["repo"], m["revision"],
                    f"eval/test/downloads/llms/{m['slug']}"], check=True)
PY
