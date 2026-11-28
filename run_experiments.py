"""Rebuild every numerical result and scientific figure: python run_experiments.py."""
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ridge_lab import fit_ridge, fit_standardized, fit_at_cutoff, expanding_splits, simulate_series

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CONFIG = dict(seed=20261127, monte_carlo_repetitions=10000,
              series_repetitions=300, n=480, change=240, ar=0.7,
              pre_change_innovation_sd=1.0, post_change_innovation_sd=4.0,
              target_noise_sd=1.0, first_train=160, block=80, penalty=50.0,
              betas=[0.0, 0.7], scaler_ddof=0,
              loss="SSE + penalty * standardized_slope**2",
              date="2026-11-27")


def save_csv(name, rows):
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(name):
    plt.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close()


def shrinkage_experiment():
    x = np.array([-2., -1., 0., 1., 2.])
    y = 1 + 2*x + np.array([.2, -.3, .2, -.3, .2])
    grid = np.linspace(-2.5, 2.5, 100)
    plt.figure(figsize=(7, 4))
    plt.scatter(x, y, color="#202e42", label="Observed samples")
    rows = []
    for penalty in [0., 10., 30.]:
        model = fit_ridge(x, y, penalty)
        rows.append(dict(penalty=penalty, intercept=model.intercept, slope=model.slope))
        plt.plot(grid, model.predict(grid), label=f"lambda={penalty:g}; slope={model.slope:.2f}")
    plt.xlabel("x (original units)")
    plt.ylabel("y")
    plt.title("Ridge shrinks the slope; the intercept remains free")
    plt.legend()
    save_figure("01_shrinkage.png")
    save_csv("shrinkage.csv", rows)


def bias_variance_experiment():
    rng = np.random.default_rng(CONFIG["seed"])
    x = np.linspace(-2, 2, 25)
    beta, noise_sd = .7, 2.0
    lxx = float(x @ x)
    # Same noise draws for each penalty: paired comparisons.
    errors = rng.normal(0, noise_sd, (CONFIG["monte_carlo_repetitions"], len(x)))
    y = 1 + beta*x + errors
    lxy = (y - y.mean(axis=1, keepdims=True)) @ x
    rows = []
    for penalty in [0., 5., 10., 20., 40., 80., 160.]:
        slopes = lxy / (lxx + penalty)
        shrink = lxx / (lxx + penalty)
        theory_bias = (shrink - 1)*beta
        theory_variance = noise_sd**2*lxx / (lxx + penalty)**2
        rows.append(dict(penalty=penalty, empirical_mean=float(slopes.mean()),
                         theoretical_mean=shrink*beta,
                         empirical_variance=float(slopes.var(ddof=0)),
                         theoretical_variance=theory_variance,
                         empirical_mse=float(np.mean((slopes-beta)**2)),
                         theoretical_mse=theory_bias**2+theory_variance))
    save_csv("bias_variance.csv", rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    lam = [r["penalty"] for r in rows]
    axes[0].plot(lam, [r["theoretical_mean"] for r in rows], label="Theoretical mean")
    axes[0].scatter(lam, [r["empirical_mean"] for r in rows], label="Simulated mean")
    axes[0].axhline(beta, color="gray", linestyle="--", label="True slope")
    axes[0].set_ylabel("Slope estimate")
    axes[1].plot(lam, [r["theoretical_mse"] for r in rows], label="Theoretical slope MSE")
    axes[1].scatter(lam, [r["empirical_mse"] for r in rows], label="Simulated slope MSE")
    axes[1].set_ylabel("Slope estimation MSE (not forecast MSE)")
    for ax in axes:
        ax.set_xlabel("Penalty lambda (raw feature units)")
        ax.legend(fontsize=8)
    fig.suptitle("10,000 fixed-design simulations: bias and variance")
    fig.tight_layout()
    save_figure("02_bias_variance.png")
    return dict(n=25, beta=beta, intercept=1., noise_sd=noise_sd, lxx=lxx,
                repetitions=CONFIG["monte_carlo_repetitions"])


def invariance_experiment():
    x = np.arange(8., dtype=float)
    y = np.array([1., 2., 2., 5., 4., 7., 6., 8.])
    probe = np.array([-1., 1., 4., 10.])
    base = fit_ridge(x, y, 8., center=x.mean(), scale=x.std())
    reference = fit_ridge(x, y)
    cases = [
        ("ridge_center_change", base, fit_ridge(x, y, 8., center=100., scale=x.std())),
        ("ols_scale_change", reference, fit_ridge(x, y, 0., center=100., scale=9.)),
        ("ridge_penalty_compensation", base,
         fit_ridge(x, y, 8.*(x.std()/9.)**2, center=100., scale=9.)),
        ("ridge_effective_raw_penalty", base, fit_ridge(x, y, 8.*x.var())),
    ]
    rows = [dict(check=name, max_absolute_prediction_difference=float(
        np.max(np.abs(a.predict(probe)-b.predict(probe))))) for name, a, b in cases]
    # Hold training and probe unchanged; mutate only future feature observations.
    future = np.arange(8., 16.)
    altered_future = future * 10
    for name, source_a, source_b in [
        ("training_only_future_perturbation", x, x),
        ("leaked_future_perturbation", np.r_[x, future], np.r_[x, altered_future])]:
        a = fit_standardized(x, y, 8., source_a)
        b = fit_standardized(x, y, 8., source_b)
        rows.append(dict(check=name, max_absolute_prediction_difference=float(
            np.max(np.abs(a.predict(probe)-b.predict(probe))))))
    save_csv("invariance_checks.csv", rows)
    return rows


def time_series_experiment():
    rows, examples, summary = [], [], []
    for beta in CONFIG["betas"]:
        for rep in range(CONFIG["series_repetitions"]):
            seed = CONFIG["seed"] + 1000 + rep
            x, y = simulate_series(seed, beta, CONFIG["n"], CONFIG["change"],
                                   CONFIG["ar"], CONFIG["pre_change_innovation_sd"],
                                   CONFIG["post_change_innovation_sd"], CONFIG["target_noise_sd"])
            for fold, (train, test) in enumerate(expanding_splits(
                    CONFIG["n"], CONFIG["first_train"], CONFIG["block"])):
                models = {
                    "OLS": fit_ridge(x[train], y[train]),
                    "Ridge_train_only": fit_at_cutoff(x, y, int(test[0]), CONFIG["penalty"]),
                    "Ridge_leaked": fit_at_cutoff(x, y, int(test[0]), CONFIG["penalty"], leak=True),
                }
                predictions = {"Training_mean": np.full(len(test), y[train].mean())}
                predictions.update({name: model.predict(x[test]) for name, model in models.items()})
                for method, pred in predictions.items():
                    rows.append(dict(beta=beta, repetition=rep, seed=seed, fold=fold,
                                     train_rows=len(train), test_start=int(test[0]),
                                     test_end_inclusive=int(test[-1]), method=method,
                                     mse=float(np.mean((pred-y[test])**2)),
                                     slope=models[method].slope if method in models else 0.,
                                     train_feature_sd=float(x[train].std()),
                                     all_history_feature_sd=float(x.std())))
                if rep == 0:
                    for j, t in enumerate(test):
                        examples.append(dict(beta=beta, t=int(t), target_time=int(t+1),
                                             fold=fold, x=float(x[t]), target=float(y[t]),
                                             **{k: float(v[j]) for k, v in predictions.items()}))
        for method in ["Training_mean", "OLS", "Ridge_train_only", "Ridge_leaked"]:
            subset = [r for r in rows if r["beta"] == beta and r["method"] == method]
            # All folds have equal length. Aggregate within independent paths first.
            per_path = np.array([np.mean([r["mse"] for r in subset if r["repetition"] == rep])
                                 for rep in range(CONFIG["series_repetitions"])])
            summary.append(dict(beta=beta, method=method, mean_mse=float(per_path.mean()),
                                monte_carlo_standard_error=float(per_path.std(ddof=1)/np.sqrt(len(per_path)))))
    save_csv("time_series_folds.csv", rows)
    save_csv("example_predictions.csv", examples)
    save_csv("time_series_summary.csv", summary)
    paired = []
    for beta in CONFIG["betas"]:
        deltas = []
        for rep in range(CONFIG["series_repetitions"]):
            safe = [r["mse"] for r in rows if r["beta"] == beta and r["repetition"] == rep and r["method"] == "Ridge_train_only"]
            leaked = [r["mse"] for r in rows if r["beta"] == beta and r["repetition"] == rep and r["method"] == "Ridge_leaked"]
            deltas.append(float(np.mean(leaked)-np.mean(safe)))
        paired.append(dict(beta=beta, mean_leaked_minus_safe_mse=float(np.mean(deltas)),
                           monte_carlo_standard_error=float(np.std(deltas, ddof=1)/np.sqrt(len(deltas))),
                           fraction_paths_leakage_has_lower_mse=float(np.mean(np.array(deltas)<0))))
    save_csv("paired_differences.csv", paired)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, beta in zip(axes, CONFIG["betas"]):
        selected = [r for r in summary if r["beta"] == beta]
        ax.bar(np.arange(4), [r["mean_mse"] for r in selected],
               color=["#97a5b3", "#687b90", "#157a78", "#ce7652"])
        ax.set_xticks(np.arange(4), ["Mean", "OLS", "Safe ridge", "Leaked ridge"], rotation=15)
        ax.set_ylabel("Out-of-sample target MSE")
        ax.set_title(f"True beta = {beta}; 300 independent paths")
        for j, row in enumerate(selected):
            ax.text(j, row["mean_mse"], f'{row["mean_mse"]:.3f}', ha="center", va="bottom", fontsize=9)
        ax.margins(y=.18)
    fig.suptitle("Future scaling can lower OR raise measured error")
    fig.tight_layout()
    save_figure("03_time_series.png")
    return summary, paired


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .18})
    shrinkage_experiment()
    mc = bias_variance_experiment()
    checks = invariance_experiment()
    summary, paired = time_series_experiment()
    payload = dict(config=CONFIG, fixed_design=mc, invariance=checks,
                   time_series=summary, paired_differences=paired,
                   environment=dict(python=platform.python_version(), numpy=np.__version__,
                                    matplotlib=matplotlib.__version__))
    (RESULTS / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    hashes = {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(RESULTS.glob("*")) if p.name != "manifest.json"}
    hashes.update({str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(FIGURES.glob("*.png"))})
    (RESULTS / "manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(json.dumps(dict(paired_differences=paired, environment=payload["environment"]), indent=2))


if __name__ == "__main__":
    main()
