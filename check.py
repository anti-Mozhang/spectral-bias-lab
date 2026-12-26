"""Audit Experiment 1 records and the smaller pilot using only NumPy.

From the project directory: python site/check.py
From the site directory:    python check.py --data ../records
For the pilot alone:        python check.py --pilot-only
"""
import argparse
import json
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(actual, expected, atol, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol,
                               equal_nan=False, err_msg=label)


def first_step(mask, steps, consecutive=1):
    """Return the START of the first qualifying window, NaN if censored."""
    passed = np.lib.stride_tricks.sliding_window_view(
        mask, consecutive, axis=0).all(axis=-1)
    return np.where(passed.any(axis=0), steps[passed.argmax(axis=0)], np.nan)


def measurements(pred, seed, steps, k, amps):
    """Validate each trajectory and independently project onto sine/cosine."""
    n = pred.shape[-1]
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(k))
    angle = 2 * np.pi * np.outer(np.arange(n) / n, k)
    target = np.sin(angle + phase) @ amps
    # Under the negative-exponent DFT, the phase of a sine is shifted by -pi/2.
    truth = -1j * amps * np.exp(1j * phase)
    close(2 * np.fft.rfft(target)[k] / n, truth, 1e-12, "Target spectrum")
    close(np.mean(target**2), np.sum(amps**2) / 2, 1e-12, "Target energy")
    coeff = 2 * np.fft.rfft(pred, axis=-1)[:, k] / n
    direct = (pred @ np.cos(angle) - 1j * (pred @ np.sin(angle))) * (2 / n)
    close(coeff, direct, 1e-10, "FFT vs direct projection")
    ratio = np.abs(coeff) / amps
    error = np.abs(coeff - truth) / amps
    mse = ((pred - target)**2).mean(axis=-1)
    require(np.isfinite(mse).all(), "Invalid MSE")
    # Error at selected frequencies cannot exceed total residual energy.
    require(np.all((np.abs(coeff - truth)**2).sum(axis=1) / 2 <= mse + 1e-10),
            "Selected error energy exceeds total MSE")
    return dict(target=target, mse=mse, ratio=ratio, error=error,
                first=first_step(ratio >= 0.8, steps),
                stable=first_step(error <= 0.2, steps, 5))


def summarize(name, runs, k):
    print(f"\n{name}: {len(runs)} runs, mean final MSE "
          f"{np.mean([r['mse'][-1] for r in runs]):.7f}")
    print("   k    R_final   E_final     R>=0.8: n median   E<=0.2 x5: n median")
    for j, freq in enumerate(k):
        r = np.mean([x["ratio"][-1, j] for x in runs])
        e = np.mean([x["error"][-1, j] for x in runs])
        cells = []
        for metric in ("first", "stable"):
            times = [x[metric][j] for x in runs if np.isfinite(x[metric][j])]
            median = f"{np.median(times):g}" if times else "-"
            cells.append(f"{len(times):>3} {median:>7}")
        print(f"{freq:4} {r:10.5f} {e:9.5f} {cells[0]:>19} {cells[1]:>18}")


def check_pilot():
    prefix = "const runs="
    text = Path(__file__).with_name("runs.js").read_text(encoding="utf-8")
    require(text.startswith(prefix), "Unrecognized runs.js")
    runs = json.loads(text[len(prefix):])
    seeds = [11, 22, 33]
    expected = [(b, s) for b in (1, 2) for s in seeds]
    require([(r["boost"], r["seed"]) for r in runs] == expected,
            "Pilot seed, condition or display order mismatch")
    steps = np.arange(0, 6001, 50)
    k = np.array([2, 4, 8, 16])
    initial = {}
    groups = {1: [], 2: []}
    for run in runs:
        b, seed = run["boost"], run["seed"]
        t, mse, ratio, pred = map(np.asarray, zip(*run["f"]))
        require(np.array_equal(t, steps) and pred.shape == (121, 128)
                and ratio.shape == (121, 4), "Pilot record shape or time grid")
        close(pred[0], initial.setdefault(seed, pred[0]), 0, "Pilot pairing")
        result = measurements(pred, seed, steps, k, np.array([1, 1, 1, b]))
        # Both the saved predictions and the ratios are rounded to five decimals.
        close(run["y"], result["target"], 5.01e-6, "Pilot target")
        close(ratio, result["ratio"], 1.51e-5, "Pilot amplitude ratio")
        bound = 1e-5 * np.sqrt(result["mse"]) + 5.1e-8
        require(np.all(np.abs(mse - result["mse"]) <= bound), "Pilot MSE")
        # The webpage computes first crossings from the serialized ratios.
        result["first"] = first_step(ratio >= 0.8, steps)
        groups[b].append(result)
    for b, group in groups.items():
        summarize(f"Pilot A16={b}", group, k)
    print("PASS: all 6 pilot runs and 726 saved predictions.")


def check_pair(data, seed):
    k = np.arange(5, 51, 5)
    steps = np.arange(0, 80001, 100)
    require(set(data.keys()) == {"seed", "k", "steps", "phases", "pred", "norms"},
            "Incomplete or unexpected fields")
    for field, expected in (("seed", seed), ("k", k), ("steps", steps)):
        require(np.array_equal(data[field], expected), f"Unexpected {field}")
    phase = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(k))
    close(data["phases"], phase, 1e-12, "Saved phases vs seed")
    pred, norms = data["pred"], data["norms"]
    require(pred.shape == (2, 801, 200) and norms.shape == (2, 801, 6),
            "Invalid prediction or norm shape")
    require(np.isfinite(pred).all() and np.isfinite(norms).all()
            and (norms > 0).all(), "Invalid predictions or layer norms")
    close(pred[0, 0], pred[1, 0], 1e-6, "Paired initial predictions")
    # Inner norms use independent random power iterations, so only the outer
    # layers have directly comparable initial norms. No weights are stored.
    close(norms[0, 0, [0, 5]], norms[1, 0, [0, 5]], 1e-6, "Initial outer norms")
    require(not np.array_equal(pred[0, -1], pred[1, -1]), "Duplicated trajectories")
    results = []
    for p, amps in zip(pred.astype(np.float64), (np.ones(10), k / 50)):
        result = measurements(p, seed, steps, k, amps)
        results.append(result)
    # No target arrays are stored. Compare both possible assignments across
    # the last 100 checkpoints; poor fits alone are not file corruption.
    ordered = sum(r["mse"][-100:].mean() for r in results)
    swapped = sum(np.mean((p[-100:] - r["target"])**2)
                  for p, r in zip(pred, reversed(results)))
    if swapped <= ordered:
        print(f"WARNING: seed {seed}: verify condition order or fit quality.")
    return results


def check_full(directory):
    seeds = range(101, 111)
    paths = [directory / f"pair-{s}.npz" for s in seeds]
    missing = [p.name for p in paths if not p.is_file()]
    require(not missing, f"Missing in {directory}: {', '.join(missing)}")
    groups = [[], []]
    for seed, path in zip(seeds, paths):
        print(f"Checking {path.name}", flush=True)
        with np.load(path, allow_pickle=False) as data:
            for group, result in zip(groups, check_pair(data, seed)):
                group.append(result)
    for name, group in zip(("Equal", "Increasing"), groups):
        summarize(name, group, np.arange(5, 51, 5))
    print("PASS: 10 complete pairs, 16,020 saved predictions, 6 norms per checkpoint.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("records"))
    parser.add_argument("--pilot-only", action="store_true")
    args = parser.parse_args()
    print("R = amplitude ratio. E = relative complex coefficient error.")
    print("Medians include hits only. x5 reports the start of five consecutive hits.")
    check_pilot()
    if not args.pilot_only:
        check_full(args.data)
