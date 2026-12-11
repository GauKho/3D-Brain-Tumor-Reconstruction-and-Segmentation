"""Measure parameters, FLOPs, latency and peak GPU memory of LATUPNet with one tool for every model.

FLOPs come from torch.utils.flop_counter (counts 2 FLOPs per multiply-add), so GMAC = GFLOPs / 2.

Example:  python scripts/profile_model.py --size 128 --device cuda
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.model.latupnet import LATUPNet  # noqa: E402


def profile(model, size=128, in_channels=9, device="cpu", repeats=5):
    model = model.to(device).eval()
    x = torch.randn(1, in_channels, size, size, size, device=device)
    with torch.inference_mode():
        counter = FlopCounterMode(display=False)
        with counter:
            model(x)
        flops = counter.get_total_flops()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        timings = []
        for _ in range(repeats):
            started = time.perf_counter()
            model(x)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
    return {
        "params": sum(p.numel() for p in model.parameters()),
        "gflops": flops / 1e9,
        "gmac": flops / 2e9,
        "input": [1, in_channels, size, size, size],
        "latency_s_median": sorted(timings)[len(timings) // 2],
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None,
        "device": torch.cuda.get_device_name() if device.startswith("cuda") else device,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--lite", action="store_true", help="B-lite configuration")
    parser.add_argument("--in-channels", type=int, default=9, help="3 for config A")
    parser.add_argument("--sdf-head", action="store_true", help="add the SDF head (C/D/D')")
    parser.add_argument("--out", help="optional JSON output path")
    args = parser.parse_args()
    result = profile(LATUPNet(in_channels=args.in_channels, lite=args.lite, sdf_head=args.sdf_head), args.size,
                     in_channels=args.in_channels, device=args.device, repeats=args.repeats)
    print(json.dumps(result, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
