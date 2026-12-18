import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "data"))

from prepare_ljspeech import prepare


def fake_ljspeech(root: Path, n: int = 5, seconds: float = 2.0) -> Path:
    lj = root / "LJSpeech-1.1"
    (lj / "wavs").mkdir(parents=True)
    lines = []
    for i in range(n):
        uid = f"LJ001-{i:04d}"
        sf.write(lj / "wavs" / f"{uid}.wav", np.zeros(int(22050 * seconds), np.float32), 22050)
        lines.append(f"{uid}|Printing, in the {i}th sense.|Printing, in the {i}th sense.")
    (lj / "metadata.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lj


def test_prepare_respects_hour_budget_and_writes_prompts(tmp_path):
    lj = fake_ljspeech(tmp_path)
    n, hours = prepare(lj, tmp_path / "raw", tmp_path / "prompts.tsv", hours=5 / 3600)
    assert n == 2 and abs(hours - 4 / 3600) < 1e-9  # 2 × 2 s fit in 5 s
    with (tmp_path / "prompts.tsv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    assert [r["id"] for r in rows] == ["LJ001-0000", "LJ001-0001"]
    assert rows[0]["category"] == "en" and rows[0]["text"].startswith("Printing")
    assert (tmp_path / "raw" / "ljspeech" / "LJ001-0000.wav").exists()
