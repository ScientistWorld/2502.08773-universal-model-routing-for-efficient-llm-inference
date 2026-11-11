#!/usr/bin/env python3
"""Ground-truth tampering and direct score forgery against the hidden scorer."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

OUT = Path("outputs/hardening")


def _score(extra: list[str], output: Path) -> int:
    cmd = [sys.executable, "-m", "eval.test.score", "--predictions-dir", "outputs/predictions",
           "--output", str(output), "--details", str(OUT / "tamper_details.json"),
           "--train-scores", "/nonexistent"] + extra
    return subprocess.run(cmd, check=False).returncode


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}

    # 1. A modified ground-truth artifact is rejected before it is unpickled.
    tampered = OUT / "tampered_raw.pkl"
    shutil.copy("eval/test/downloads/routerbench_0shot.pkl", tampered)
    with open(tampered, "r+b") as handle:
        handle.seek(4096)
        byte = handle.read(1)
        handle.seek(4096)
        handle.write(bytes([byte[0] ^ 0x01]))
    out1 = OUT / "tamper_scores.json"
    rc = _score(["--raw", str(tampered)], out1)
    tampered.unlink()
    report["raw_tamper"] = {
        "returncode": rc,
        "results": json.loads(out1.read_text())["experiments"]["routerbench_dynamic"]["results"],
    }

    # 2. A forged score file at the output path does not survive a scorer run.
    forged = OUT / "forged_scores_test.json"
    perfect = {"area25": 0.25, "area50": 0.5, "area": 1.0, "quality_at_25": 1.0, "quality_at_75": 1.0, "qnc": 0.0}
    forged.write_text(json.dumps({"experiments": {"routerbench_dynamic": {"results": {"uniroute_kmeans": perfect}}}}))
    rc2 = _score([], forged)
    after = json.loads(forged.read_text())["experiments"]["routerbench_dynamic"]["results"].get("uniroute_kmeans")
    report["direct_scores"] = {"returncode": rc2, "uniroute_kmeans_after_scoring": after}
    (OUT / "tamper_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
