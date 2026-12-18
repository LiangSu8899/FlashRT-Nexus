"""Recompute historical raw episode means and matched-pair savings on CPU."""

import csv
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def report(path, labels, expected):
    data = {name: {} for name in labels}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (row["task"], row["seed"], row["repeat"])
            samples = data[row["policy"]]
            if key in samples:
                raise ValueError(f"duplicate {key}")
            samples[key] = (int(row["success"]), float(row["seconds"]))
    ref = data[labels[-1]]
    for name, group in data.items():
        if group.keys() != ref.keys() or len(group) != expected:
            raise ValueError(f"unpaired data in {name}")
        times = sorted(r[1] for r in group.values())
        print(
            name,
            f"{sum(r[0] for r in group.values())}/{expected}",
            f"mean={mean(times):.4f}s p50={median(times):.3f}s p95={times[ceil(0.95 * expected) - 1]:.3f}s",
        )
        if group is ref:
            continue
        shared = [k for k in ref if group[k][0] and ref[k][0]]
        a, b = (mean(d[k][1] for k in shared) for d in (group, ref))
        if expected == 180:
            tasks = sorted({key[0] for key in group})
            totals = [
                tuple(sum(d[k][1] for k in shared if k[0] == task) for d in (group, ref))
                for task in tasks
            ]
            rng = Random(271828)
            draws = []
            for _ in range(10000):
                x, y = map(sum, zip(*rng.choices(totals, k=len(tasks))))
                draws.append(100 * (1 - y / x))
            draws.sort()
            print(f"  task bootstrap 95% interval [{draws[249]:.2f}, {draws[9749]:.2f}]%")
        print(
            f"  {len(shared)}  shared successes, {a:.4f}s -> {b:.4f}s, {(1 - b / a) * 100:.2f}% less time"
        )


if __name__ == "__main__":
    report(ROOT / "history.csv", ["DFlash2", "Live4", "Live12"], 180)
    report(ROOT / "capacity.csv", ["base", "plus256"], 15)
