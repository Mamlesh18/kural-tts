"""Turn LJSpeech (public-domain English, 24 h) into Kural's raw-recordings layout.

Use it to dry-run the whole pipeline (dataset build, training, export) on a real GPU before
Sahithi's recordings exist. LJSpeech is English only, so this proves the machinery works. It does
not produce a Tamil voice.

    python scripts/data/prepare_ljspeech.py --ljspeech /content/LJSpeech-1.1 \\
        --raw /content/raw_lj --prompts /content/prompts_lj.tsv --hours 3

Output: <raw>/ljspeech/<id>.wav (links or copies of the selected files) and a prompts TSV
(id, category=en, text) ready for ``python -m training.data_pipeline.build``.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

import soundfile as sf


def read_metadata(ljspeech_dir: Path) -> list[tuple[str, str]]:
    """metadata.csv lines: id|raw transcription|normalized transcription (no header)."""
    rows = []
    for line in (ljspeech_dir / "metadata.csv").read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) >= 2 and parts[1].strip():
            rows.append((parts[0], parts[1].strip()))  # raw text: Kural's frontend normalizes
    return rows


def prepare(
    ljspeech_dir: Path, raw_dir: Path, prompts_path: Path, hours: float
) -> tuple[int, float]:
    out = raw_dir / "ljspeech"
    out.mkdir(parents=True, exist_ok=True)
    budget = hours * 3600
    total = 0.0
    chosen: list[tuple[str, str]] = []
    for utt_id, text in read_metadata(ljspeech_dir):
        src = ljspeech_dir / "wavs" / f"{utt_id}.wav"
        if not src.exists():
            continue
        dur = sf.info(src).duration
        if total + dur > budget:
            break
        dst = out / src.name
        if not dst.exists():
            try:
                os.symlink(src.resolve(), dst)  # no extra disk on Colab
            except OSError:
                shutil.copy(src, dst)  # Windows without symlink rights
        chosen.append((utt_id, text))
        total += dur
    with prompts_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(["id", "category", "text"])
        for utt_id, text in chosen:
            w.writerow([utt_id, "en", text.replace("\t", " ")])
    return len(chosen), total / 3600


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ljspeech", type=Path, required=True, help="extracted LJSpeech-1.1 folder")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--hours", type=float, default=3.0)
    args = p.parse_args(argv)
    n, h = prepare(args.ljspeech, args.raw, args.prompts, args.hours)
    print(f"{n} utterances (~{h:.2f} h) -> {args.raw}, prompts -> {args.prompts}")


if __name__ == "__main__":
    main()
