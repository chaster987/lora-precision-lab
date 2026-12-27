"""Offline replay. Does not import torch or invoke any inference backend."""

import argparse
import json

from .study import analyze


def main():
    parser = argparse.ArgumentParser(description="Rebuild LoRA decisions from Intel B390 traces.")
    parser.add_argument("--json", action="store_true", help="emit the full recomputed report")
    parser.add_argument("--sweep", action="store_true", help="show the offline budget sweep")
    args = parser.parse_args()
    report = analyze()
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print("Recorded B390 traces | 6 cases | 36 main runs + 3 exploratory runs")
    print("All routes, controls, paired noise, step totals and 12 PNG digests verified.")
    print("Denoising and pixels: 6 cases. Matched blocks and writes: first 3 cases.\n")
    print("Policy     Denoise    Wait   Blocks  Saved   Write error    MAE    SSIM")
    for arm, m in report["summary"].items():
        print(
            f"{arm:<10} {m['ms'] / 1000:6.2f}s {m['wait_ms'] / 1000:6.2f}s "
            f"{m['block_ms'] / 1000:7.3f}s {m['block_saved_pct']:5.2f}% "
            f"{m['write_pct']:10.3f}% {m['mae']:7.3f} {m['ssim']:7.4f}"
        )
    print("\nFuture write error | mean Spearman rho | overlap with lowest 14 per site")
    for arm, m in report["prediction"].items():
        print(f"{arm:<10} {m['rho']:6.3f}  {m['hits_of_14']:5.2f}/14")
    m = report["summary"]["adaptive"]
    print(
        f"\nAdaptive median saved: {m['median_saved_ms']:.0f} ms. "
        f"Median absolute BF16 repeat gap: {report['median_abs_repeat_gap_ms']:.0f} ms."
    )
    print("This replay does not benchmark the current machine.")
    if args.sweep:
        print("\nLocal write error on fixed inputs only. No image or speed prediction.")
        print("INT8 per family   Weight     Prior  Adaptive")
        for budget, row in report["offline_write_pct"].items():
            print(
                f"{budget:>2}/28          "
                + "".join(f"{row[a]:9.4f}%" for a in ("weight", "prior", "adaptive"))
            )


if __name__ == "__main__":
    main()
