"""Run the whole StockSight pipeline in the documented order.

    python -m src.run_all

Every step is deterministic: the generator is seeded, no model shuffles, and the
fold design is fixed in src/config.py.
"""

from __future__ import annotations

import subprocess
import sys
import time

STEPS = [
    ("generate the daily dataset", "src.generate_data"),
    ("aggregate to months and check completeness", "src.build_monthly"),
    ("group the series", "src.cluster_series"),
    ("run the backtest", "src.backtest"),
    ("score the holdout and forecast the future", "src.final_forecast"),
]


def main() -> int:
    started = time.time()
    for label, module in STEPS:
        step_start = time.time()
        print(f"\n=== {label} ({module}) ===", flush=True)
        result = subprocess.run([sys.executable, "-m", module])
        if result.returncode != 0:
            print(f"step failed: {module}")
            return result.returncode
        print(f"--- {module} took {time.time() - step_start:.1f}s")
    print(f"\nall steps finished in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
