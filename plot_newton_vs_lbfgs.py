"""Figure of the Newton pull request. Synthetic data only.

python plot_newton_vs_lbfgs.py measure OUT.json     (GPU; with benchmarks/ of DAMN on PYTHONPATH)
python plot_newton_vs_lbfgs.py plot IN.json OUT.png (the "cpu" panel is from `newton_vs_lbfgs.py cpu`)
"""
import contextlib
import io
import json
import sys
import time

import numpy as np
import torch

ALPHAS, UNITS, COLUMNS, SPIKES = (1, 2, 4, 8, 11), (1, 8, 32, 100, 200), (50, 100, 200, 400, 1000), (30, 100, 300, 1000, 3000, 10000)


def measure(out):
    import newton_vs_lbfgs as bench

    def groups(size):
        """L-BFGS with several alphas in one call: a copy of every target for each alpha."""
        def fit(X, Y, alphas):
            W, b, N = [], [], Y.shape[1]
            torch.manual_seed(0)
            for i in range(0, len(alphas), size):
                a = alphas[i : i + size]
                with contextlib.redirect_stdout(io.StringIO()):  # the loss is a mean over the copies too
                    w, c = bench.fit_poisson_glm_lbfgs(X, np.tile(Y, len(a)), np.repeat(a, N) / len(a), early_stopping="train", device="cuda", seed=0)[:2]
                W.append(w.reshape(-1, len(a), N).swapaxes(0, 1))
                b.append(c.reshape(len(a), N))
            return np.concatenate(W), np.concatenate(b)
        return fit

    bench.DEVICE = "cuda"
    methods = {"newton": bench.newton, "lbfgs": bench.lbfgs, "lbfgs 2 alphas": groups(2), "lbfgs 4 alphas": groups(4)}
    for f in methods.values():
        f(*bench.simulate(1000, 5, 2, 0.1), bench.GRID[4:8])  # warm-up
    r = {"device": torch.cuda.get_device_name()}

    def run(panel, x, X, Y, alphas, names, runs=3):
        best = None
        for name in names:
            times = []
            for _ in range(runs):
                t = time.perf_counter()
                W = methods[name](X, Y, alphas)[0]
                times.append(time.perf_counter() - t)
            best = W if best is None else best
            error = float((np.linalg.norm(W - best, axis=1) / np.linalg.norm(best, axis=1)).max())
            r.setdefault(panel, []).append([name, x, float(np.median(times)), error])
            print(panel, *r[panel][-1], flush=True)
        json.dump(r, open(out, "w"))

    both = ("newton", "lbfgs")
    for n in UNITS:
        X, Y = bench.simulate(300_000, 90, n, 0.005)
        run("units", n, X, Y, bench.GRID / (2 * n), methods, 3 if n < 100 else 1)
        if n == 32:
            for k in ALPHAS:
                run("alphas", k, X, Y, np.logspace(4, -6, k) / (2 * n), both)
    for p in COLUMNS:
        X, Y = bench.simulate(50_000, p, 32, 0.005)
        run("columns", p, X, Y, bench.GRID[7:8] / 64, both)
    alphas = np.array([1e-6]) / 64  # weak enough to matter; the optimum is a Newton fit with a stricter limit
    for spikes in SPIKES:
        X, Y = bench.simulate(300_000, 90, 32, spikes / 300_000)
        best = bench.fit_poisson_glm_newton(X, Y, alphas[:, None], gradient_tol=1e-11, device="cuda")[0]
        for name in both:
            W = methods[name](X, Y, alphas)[0]
            error = float((np.linalg.norm(W - best, axis=1) / np.linalg.norm(best, axis=1)).max())
            r.setdefault("spikes", []).append([name, spikes, error])
    json.dump(r, open(out, "w"))


NEWTON, LBFGS = "#0072B2", "#D55E00"  # Okabe and Ito; color is the method, a dashed line is scikit-learn
STYLES = {
    "newton": ("Newton", NEWTON, "-", NEWTON),
    "lbfgs": ("L-BFGS", LBFGS, "-", LBFGS),
    "DAMN Newton": ("DAMN Newton", NEWTON, "-", NEWTON),
    "DAMN L-BFGS": ("DAMN L-BFGS", LBFGS, "-", LBFGS),
    "scikit-learn newton-cholesky": ("scikit-learn newton-cholesky", NEWTON, "--", "white"),
    "scikit-learn lbfgs": ("scikit-learn lbfgs", LBFGS, "--", "white"),
}


def plot(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplot_mosaic("abc;dde", figsize=(15, 9), layout="constrained")
    # key, title, x label, y label, log x, log y, and for each label: method -> (x, y, alignment) in axis fractions
    panels = [
        ("alphas", "GPU, 32 units", "number of penalties", "time (s)", False, False,
         {"lbfgs": (0.62, 0.86, "right"), "newton": (0.98, 0.26, "right")}),
        ("units", "GPU, 11 penalties", "number of units", "time (s)", True, True,
         {"lbfgs": (0.03, 0.97, "left"), "newton": (0.42, 0.2, "left")}),
        ("columns", "GPU, 32 units, 1 penalty", "number of columns", "time (s)", True, True,
         {"lbfgs": (0.2, 0.55, "left"), "newton": (0.3, 0.12, "left")}),
        ("cpu", "CPU with 4 cores, 11 penalties", "number of units", "time (s)", True, True,
         {"DAMN Newton": (0.66, 0.76, "left"), "DAMN L-BFGS": (0.66, 0.845, "left"),
          "scikit-learn newton-cholesky": (0.66, 1.0, "left"), "scikit-learn lbfgs": (0.66, 0.93, "left")}),
        ("spikes", "GPU, 32 units, 1 weak penalty", "spikes per unit", "largest relative weight error", True, True,
         {"lbfgs": (0.55, 0.84, "left"), "newton": (0.45, 0.35, "left")}),
    ]
    for letter, axis, (key, title, xlabel, ylabel, logx, logy, labels) in zip("abcde", axes.values(), panels):
        for method, (lx, ly, align) in labels.items():
            x, y = np.array([row[1:3] for row in data[key] if row[0] == method]).T
            name, color, line, face = STYLES[method]
            axis.plot(x, y, color=color, ls=line, lw=2.4, marker="o", ms=7, mfc=face, mec=color, mew=1.6, clip_on=False, zorder=3)
            axis.text(lx, ly, name, color=color, ha=align, va="center", transform=axis.transAxes)
        ticks = sorted({row[1] for row in data[key]})
        if logx:
            axis.set_xscale("log")
        if logy:
            axis.set_yscale("log")
        else:
            axis.set_ylim(0)
        if key != "spikes" and logy:
            low, high = axis.get_ylim()
            marks = [v for v in (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000) if low <= v <= high]
            axis.set_yticks(marks, [f"{v:,}" for v in marks])
        if key == "cpu":
            axis.set_xlim(0.85, 4200)  # room for the labels of the lines
            axis.spines["bottom"].set_bounds(0.85, 200)
        axis.set_xticks(ticks, [f"{v:,}" for v in ticks])
        axis.minorticks_off()
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.set_title(title, loc="left")
        axis.text(-0.16 if key != "cpu" else -0.075, 1.03, letter, transform=axis.transAxes, fontweight="bold", fontsize=18, va="bottom")
    figure.savefig(output, dpi=130)
    return figure


if __name__ == "__main__":
    measure(sys.argv[2]) if sys.argv[1] == "measure" else plot(json.load(open(sys.argv[2])), sys.argv[3])
