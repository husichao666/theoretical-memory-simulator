#!/usr/bin/env python3
"""Probe actual saved tensors for operators used by MindFormers PyNative."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-id",
        type=int,
        required=True,
        help="Physical Ascend device selected after checking npu-smi",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write JSON probe results here; omit to print to stdout",
    )
    args = parser.parse_args()

    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.device_id)
    sys.path.insert(0, str(SRC))

    import mindspore as ms
    import mindformers

    from theoretical_memory_sim.capture.operator_probe import (
        build_mindspore_operator_probe_cases,
        git_commit,
        probe_saved_tensors,
    )

    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend", device_id=0)
    results = [
        probe_saved_tensors(case)
        for case in build_mindspore_operator_probe_cases()
    ]
    report = {
        "schema_version": "1.0",
        "capture_kind": "mindspore-pynative-saved-tensors-hooks",
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "mindspore": ms.__version__,
            "mindformers": getattr(mindformers, "__version__", "unknown"),
            "device_target": "Ascend",
            "physical_device_id": args.device_id,
            "mindformers_commit": git_commit(Path(mindformers.__file__).resolve().parents[1]),
        },
        "assumptions": {
            "all_floating_operands_require_grad": True,
            "mode": "PYNATIVE_MODE",
            "pack_payload": "numpy-copy",
        },
        "operators": results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {len(results)} operator probes to {args.output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
