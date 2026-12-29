"""Run the data stages on the raw TLC files: aggregate, frame, identification audit."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pricing.config import load_config  # noqa: E402
from pricing.pipeline_data import stage_aggregate, stage_frame, stage_identification  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "config" / "config.yaml"))
    parser.add_argument("--stages", default="aggregate,frame,identification")
    args = parser.parse_args()
    cfg = load_config(args.config)
    stages = set(args.stages.split(","))
    if "aggregate" in stages:
        started = time.time()
        summary = stage_aggregate(cfg, ROOT)
        print(
            f"aggregate: valid={summary['valid_trips']} sample={summary['sample_trips']} "
            f"seconds={time.time() - started:.1f}",
            flush=True,
        )
    if "frame" in stages:
        frame = stage_frame(cfg, ROOT)
        print(
            f"frame: rows={len(frame)} train={int((frame.split == 'train').sum())} "
            f"test={int((frame.split == 'test').sum())}",
            flush=True,
        )
    if "identification" in stages:
        verdict = stage_identification(cfg, ROOT)
        print(f"identification: cells={verdict['cells']} verdict={verdict['verdict']}", flush=True)


if __name__ == "__main__":
    main()
