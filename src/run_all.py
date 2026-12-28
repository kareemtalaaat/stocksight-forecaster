"""Run the whole StockSight pipeline in the documented order. python -m src.run_all Every step is deterministic: the generator is seeded, no model shuffles, and the fold design is fixed in src/config.py."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import time

STEPS = [
    ("generate the daily dataset", "src.generate_data"),
    ("aggregate to months and check completeness", "src.build_monthly"),
    ("group the series", "src.cluster_series"),
    ("run the backtest", "src.backtest"),
    ("score the holdout and forecast the future", "src.final_forecast"),
    ("check the residuals", "src.residual_checks"),
    ("plot three sample series", "src.sample_plot"),
]


def main() -> int:
    started = time.time()
    timings = []
    for label, module in STEPS:
        step_start = time.time()
        print(f"\n=== {label} ({module}) ===", flush=True)
        result = subprocess.run([sys.executable, "-m", module])
        if result.returncode != 0:
            print(f"step failed: {module}")
            return result.returncode
        took = time.time() - step_start
        timings.append({"step": module, "label": label, "seconds": round(took, 1)})
        print(f"--- {module} took {took:.1f}s")
    total = time.time() - started
    out = Path(__file__).resolve().parent.parent / "outputs" / "runtime.csv"
    import csv
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["step", "label", "seconds"])
        writer.writeheader()
        writer.writerows(timings)
        writer.writerow({"step": "TOTAL", "label": "all steps", "seconds": round(total, 1)})
    print(f"\nall steps finished in {total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
