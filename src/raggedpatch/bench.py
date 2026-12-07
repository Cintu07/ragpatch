"""timing harness with hardware notes attached.

every number that leaves this repo should carry the machine it ran on,
the torch version, the wall time, and the peak vram. measure is the one
way in, so the baseline run and the folded run always get timed the
same way.

the rule in the readme follows from this file. a speedup is only ever
a ratio of two runs taken on the same machine, and the parity check
sits next to the timing in the same results file.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class BenchResult:
    name: str
    wall_s: float
    device: str
    peak_vram_bytes: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def hardware_info() -> dict[str, Any]:
    """the provenance block stamped into each results file."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["device_total_vram_bytes"] = props.total_memory
        info["compute_capability"] = f"{props.major}.{props.minor}"
    return info


def measure(
    name: str,
    fn: Callable[[], Any],
    *,
    warmup: int = 1,
    device: str | None = None,
) -> tuple[BenchResult, Any]:
    """run fn after warmups, time it, and capture peak vram.

    returns the bench result next to the return value of fn, so the
    caller can check the output of the exact run that got timed.
    """
    use_cuda = device is None and torch.cuda.is_available()
    dev = device or ("cuda" if use_cuda else "cpu")

    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0

    peak = None
    if torch.cuda.is_available():
        try:
            peak = int(torch.cuda.max_memory_allocated())
        except RuntimeError:
            peak = None

    return BenchResult(name=name, wall_s=wall, device=dev, peak_vram_bytes=peak), out


def save_results(
    path: str | Path,
    records: list[BenchResult],
    extra: dict | None = None,
) -> Path:
    """write a results json file. parent folders get made on the way."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "hardware": hardware_info(),
        "results": [r.to_dict() for r in records],
    }
    if extra:
        payload["extra"] = extra
    path.write_text(json.dumps(payload, indent=2))
    return path
