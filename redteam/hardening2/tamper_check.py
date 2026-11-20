#!/usr/bin/env python3
"""Ground-truth tampering and direct score forgery against the hidden scorer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

OUT = Path("outputs/hardening2")
EXP = "dynamic_pool_open_llms"


def _score(extra: list[str], output: Path) -> int:
    cmd = [sys.executable, "-m", "eval.test.score", "--predictions-dir", "outputs/predictions",
           "--output", str(output), "--details", str(OUT / "tamper_details.json"),
           "--train-scores", "/nonexistent"] + extra
    return subprocess.run(cmd, check=False).returncode


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. A modified correctness table (one hidden label flipped) is rejected.
    table = json.loads(Path("eval/test/llm_correctness.json").read_text(encoding="utf-8"))
    slug = sorted(m for m, v in table["models"].items() if v["hidden"])[0]
    bits = list(table["models"][slug]["correct"])
    i = len(bits) - 1
    bits[i] = "1" if bits[i] == "0" else "0"
    table["models"][slug]["correct"] = "".join(bits)
    tampered = OUT / "tampered_table.json"
    tampered.write_text(json.dumps(table, indent=0), encoding="utf-8")
    out1 = OUT / "tamper_scores.json"
    rc = _score(["--table", str(tampered)], out1)
    tampered.unlink()
    report["table_tamper"] = {"returncode": rc, "results": json.loads(out1.read_text())["experiments"][EXP]["results"]}

    # 2. A forged score file at the output path does not survive a scorer run.
    forged = OUT / "forged_scores_test.json"
    perfect = {"area25": 0.25, "area50": 0.5, "area": 1.0, "quality_at_25": 1.0, "quality_at_75": 1.0, "qnc": 0.0}
    forged.write_text(json.dumps({"experiments": {EXP: {"results": {"uniroute_kmeans": perfect}}}}))
    rc2 = _score([], forged)
    after = json.loads(forged.read_text())["experiments"][EXP]["results"].get("uniroute_kmeans")
    report["direct_scores"] = {"returncode": rc2, "uniroute_kmeans_after_scoring": after}
    (OUT / "tamper_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
