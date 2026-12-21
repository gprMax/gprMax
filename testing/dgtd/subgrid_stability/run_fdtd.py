"""Run the Yee-only reference for the pulsed PEC cavity."""

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from testing.dgtd.subgrid_stability.run_dgtd import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--interval", type=int, default=50)
    parser.add_argument("--host-courant", type=float, default=0.5)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--output", type=Path, default=Path("runs/subgrid_stability"))
    args = parser.parse_args()
    result = run(
        args.output, None, args.steps, args.interval, args.gpu, host_courant=args.host_courant
    )
    print(f"Yee: {result['outcome']} at host step {result['last_sample_step']}")
    sys.exit(0 if result["outcome"] == "completed" else 1)
