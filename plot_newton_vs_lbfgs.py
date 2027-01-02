"""Figure of the Newton pull request: which optimizer for which data? Synthetic data only.

python plot_newton_vs_lbfgs.py measure OUT.json     (GPU; with benchmarks/ of DAMN on PYTHONPATH)
python plot_newton_vs_lbfgs.py plot IN.json OUT.png
"""
import json
import os
import sys
import time

import numpy as np
import torch

UNITS, COLUMNS, SPIKES = (1, 3, 10, 30, 100, 300), (30, 100, 300, 1000), (30, 100, 300, 1000, 3000, 10000)


def measure(out):
    import newton_vs_lbfgs as bench

    bench.DEVICE = "cuda"
    methods = {"newton": bench.newton, "lbfgs": bench.lbfgs}
    for f in methods.values():
        f(*bench.simulate(1000, 5, 2, 0.1), bench.GRID[4:8])  # warm-up
    r = {"device": torch.cuda.get_device_name(), "map": [], "spikes": []}

    def error(W, best):
        return float((np.linalg.norm(W - best, axis=1) / np.linalg.norm(best, axis=1)).max())

    alphas = np.array([1e-6]) / 64  # weak enough to matter; the optimum is a Newton fit with a stricter limit
    for spikes in SPIKES:
        X, Y = bench.simulate(300_000, 90, 32, spikes / 300_000)
        best = bench.fit_poisson_glm_newton(X, Y, alphas[:, None], gradient_tol=1e-11, device="cuda")[0]
        for name, f in methods.items():
            r["spikes"].append([name, spikes, error(f(X, Y, alphas)[0], best)])
    for p in COLUMNS:
        for n in UNITS:
            X, Y = bench.simulate(100_000, p, n, 0.015)
            for grid in (bench.GRID[7:8], bench.GRID):
                for name, f in methods.items():
                    times = []
                    try:
                        while len(times) < 3 and sum(times) < 20:
                            torch.cuda.empty_cache()
                            t = time.perf_counter()
                            f(X, Y, grid / (2 * n))
                            times.append(time.perf_counter() - t)
                    except torch.cuda.OutOfMemoryError:
                        times = [float("inf")]
                    r["map"].append([name, len(grid), n, p, min(times), os.getloadavg()[0]])  # a busy CPU slows L-BFGS
                    print(*r["map"][-1], flush=True)
            json.dump(r, open(out, "w"))


NEWTON, LBFGS, SAME = "#0072B2", "#D55E00", "0.88"  # Okabe and Ito


def plot(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
                         "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.6), layout="constrained", width_ratios=(1, 1, 0.9))
    seconds = {tuple(row[:4]): row[4] for row in data["map"]}
    for axis, penalties, title in zip(axes, (11, 1), ("faster solver, 11 penalties", "faster solver, 1 penalty")):
        for i, n in enumerate(UNITS):
            for j, p in enumerate(COLUMNS):
                if ("newton", penalties, n, p) not in seconds:
                    continue
                ratio = seconds["lbfgs", penalties, n, p] / seconds["newton", penalties, n, p]
                times = max(ratio, 1 / ratio) if ratio else np.inf
                same = times < 1.25
                name, color = ("Newton", NEWTON) if ratio > 1 else ("L-BFGS", LBFGS)
                text = "same" if same else f"{name}\nonly" if np.isinf(times) else f"{name}\n{times:.{0 if times >= 9.5 else 1}f}x"
                axis.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=SAME if same else color, ec="white", lw=2.5))
                axis.text(j, i, text, ha="center", va="center", color="black" if same else "white", fontsize=12.5, linespacing=1.15)
        axis.set(xlim=(-0.5, len(COLUMNS) - 0.5), ylim=(-0.5, len(UNITS) - 0.5), xlabel="number of columns", ylabel="number of units")
        axis.set_xticks(range(len(COLUMNS)), [f"{v:,}" for v in COLUMNS])
        axis.set_yticks(range(len(UNITS)), UNITS)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(title, loc="left")
    for method, name, color, y in (("lbfgs", "L-BFGS", LBFGS, 0.9), ("newton", "Newton", NEWTON, 0.42)):
        x, error = np.array([row[1:3] for row in data["spikes"] if row[0] == method]).T
        axes[2].plot(x, 100 * error, color=color, lw=2.4, marker="o", ms=7, clip_on=False, zorder=3)
        axes[2].text(0.5, y, name, color=color, transform=axes[2].transAxes)
    axes[2].set(xscale="log", yscale="log", xlabel="spikes per unit", ylabel="largest weight error (%)")
    axes[2].set_xticks(SPIKES, [f"{v:,}" for v in SPIKES])
    axes[2].set_yticks([10, 1, 0.1, 0.01, 0.001, 0.0001, 0.00001], ["10", "1", "0.1", "0.01", "0.001", "0.0001", "0.00001"])
    axes[2].minorticks_off()
    axes[2].set_title("accuracy", loc="left")
    figure.get_layout_engine().set(wspace=0.05)
    for letter, axis in zip("abc", axes):
        axis.text(-0.14, 1.03, letter, transform=axis.transAxes, fontweight="bold", fontsize=18, va="bottom")
    figure.savefig(output, dpi=130)
    return figure


if __name__ == "__main__":
    measure(sys.argv[2]) if sys.argv[1] == "measure" else plot(json.load(open(sys.argv[2])), sys.argv[3])
