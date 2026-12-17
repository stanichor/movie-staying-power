"""Add log10 constant-2024-USD budget to the existing lambda and k BMAs."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
from scipy.integrate import dblquad
from scipy.special import logsumexp

from regress_k_bma import digest, integrate_model, inclusion_summary, weighted_quantiles, SCALES

ROOT = Path(__file__).resolve().parent
from controls import joined
def save_csv(folder, name, rows):
    with (folder / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(outcome, power=14, replicates=8):
    started = time.monotonic()
    folder = ROOT / f"refits/{outcome}_bma_budget"
    folder.mkdir(parents=True,exist_ok=True)
    rows = inputs = joined()
    input_path = ROOT / 'private/controls.csv'
    predictors = (['lambda'] if outcome == 'k' else []) + ['log2_peak','year','adjusted_imdb_rating','log10_budget']
    parent = json.loads((ROOT / f'data/modeling/{outcome}_bma_budget/results.json').read_text())
    y = np.array([float(r[outcome]) for r in inputs])
    raw = np.array([[float(r[p]) for p in predictors] for r in inputs])
    centers, sd = raw.mean(axis=0), raw.std(axis=0, ddof=1)
    x = (raw - centers) / sd
    assert np.isfinite(x).all() and np.isfinite(y).all() and (sd > 0).all()
    results = []
    for mask in itertools.product([False, True], repeat=len(predictors)):
        result = integrate_model(y, x, mask, power, replicates)
        results.append(result)
        print(json.dumps({"outcome": outcome, "completed": len(results), "total": 2**len(predictors),
                          "predictors": [n for n, v in zip(predictors, mask) if v],
                          "log_evidence": float(result["logz"][1]), **result["validation"]}), flush=True)
    weights, pip = inclusion_summary(results, 1, .5)
    assert len(weights) == 2**len(predictors) and abs(weights.sum() - 1) < 1e-12
    null = results[0]
    model, mode = null["model"], null["mode"]
    chol = np.linalg.cholesky(null["covariance"])
    anchor = float(model.logtarget(mode)[0])
    jac = float(np.log(np.diag(chol)).sum())
    def integrand(a, b):
        return float(np.exp(model.logtarget(mode + chol @ np.array([a, b]))[0] - anchor + jac))
    integral, _ = dblquad(integrand, -12, 12, lambda _: -12, lambda _: 12, epsabs=1e-9, epsrel=1e-8)
    quadrature_logz = anchor + np.log(integral)
    assert abs(quadrature_logz - null["logz"][1]) < .005
    combined_weights = np.concatenate([w * r["weights"] for w, r in zip(weights, results)])
    combined_betas = np.concatenate([r["beta"] for r in results])
    intercepts = np.concatenate([r["points"][:, 0] for r in results])
    mean_intercept = float(combined_weights @ intercepts)
    fitted = mean_intercept + x @ (combined_weights @ combined_betas)
    coefficients = []
    for j, name in enumerate(predictors):
        standardized = combined_betas[:, j]
        original_units = standardized / sd[j]
        low, median, high = weighted_quantiles(original_units, combined_weights)
        inc_values = np.concatenate([r["beta"][:, j] / sd[j] for r in results if r["mask"][j]])
        inc_weights = np.concatenate([w * r["weights"] for w, r in zip(weights, results) if r["mask"][j]])
        c_low, c_median, c_high = weighted_quantiles(inc_values, inc_weights)
        conditional_mean = float(inc_weights @ inc_values / inc_weights.sum())
        mean = float(combined_weights @ original_units)
        np.testing.assert_allclose(conditional_mean * pip[j], mean, rtol=1e-12, atol=1e-14)
        s_low, _, s_high = weighted_quantiles(standardized, combined_weights)
        coefficients.append({
            "predictor": name, "inclusion_probability": float(pip[j]),
            "model_averaged_mean": mean, "lower_90": low, "median": median, "upper_90": high,
            "conditional_on_inclusion_mean": conditional_mean, "conditional_on_inclusion_median": c_median,
            "conditional_on_inclusion_lower_90": c_low, "conditional_on_inclusion_upper_90": c_high,
            "standardized_mean": float(combined_weights @ standardized), "standardized_lower_90": s_low, "standardized_upper_90": s_high,
            "probability_positive": float(combined_weights[original_units > 0].sum()),
            "probability_negative": float(combined_weights[original_units < 0].sum()), "probability_zero": float(1 - pip[j]),
        })
    models = sorted([{
        "predictors": " + ".join(n for n, v in zip(predictors, r["mask"]) if v) or "Intercept only",
        "posterior_model_probability": float(w), "log_marginal_likelihood": float(r["logz"][1]),
        "prior_model_probability": 1 / len(results), **r["validation"],
    } for w, r in zip(weights, results)], key=lambda r: -r["posterior_model_probability"])
    sensitivity = []
    for si, scale in enumerate(SCALES):
        for prior in [.25, .5, .75]:
            _, inclusion = inclusion_summary(results, si, prior)
            sensitivity.append({"coefficient_prior_sd_per_predictor_sd": scale, "prior_inclusion_probability": prior,
                                **{name + "_inclusion": float(inclusion[j]) for j, name in enumerate(predictors)}})
    rep_weights = []
    for rep in range(replicates):
        evidence = np.array([r["replicate_logs"][rep, 1] for r in results])
        rep_weights.append(np.exp(evidence - logsumexp(evidence)))
    max_se = float(np.array(rep_weights).std(axis=0, ddof=1).max() / np.sqrt(replicates))
    assert max_se < .005
    for name, contents in [("coefficients.csv", coefficients), ("models.csv", models), ("prior_sensitivity.csv", sensitivity)]:
        save_csv(folder, name, contents)
    save_csv(folder, "fitted_values.csv", [{"movie": r["movie"], "outcome_posterior_median": float(value),
             "bma_fitted_location": float(mu), "residual": float(value - mu)} for r, value, mu in zip(rows, y, fitted)])
    result = {
        "outcome": f"{outcome} posterior medians from the selected fixed-c=1 fit, without outcome transformation",
        "outcome_name": outcome, "outcome_units": "week^-1" if outcome == "lambda" else "dimensionless",
        "movies": len(rows), "predictors": predictors, "source": str(input_path.relative_to(ROOT)), "source_sha256": digest(input_path),
        "predictor_centers": dict(zip(predictors, centers.tolist())), "predictor_standard_deviations": dict(zip(predictors, sd.tolist())),
        "predictor_correlation_matrix": np.corrcoef(raw, rowvar=False).tolist(),
        "outcome_predictor_correlations": dict(zip(predictors, np.corrcoef(np.column_stack([y, raw]), rowvar=False)[0, 1:].tolist())),
        "likelihood": f"Independent Student-t residuals, nu fixed to 4; all {len(results)} additive predictor subsets include an intercept.",
        "priors": {**parent["priors"], "models": f"Equal probability 1/{len(results)}; independent inclusion prior 1/2"},
        "models": models, "coefficients": coefficients, "prior_sensitivity": sensitivity,
        "model_averaged_intercept_at_mean_predictors": mean_intercept,
        "in_sample_r_squared_of_averaged_location": float(1 - np.sum((y - fitted)**2) / np.sum((y - y.mean())**2)),
        "validation": {"all_models_enumerated": True, "weights_sum": float(weights.sum()),
            "independent_null_quadrature_log_evidence": quadrature_logz,
            "null_quadrature_minus_importance_log_evidence": float(quadrature_logz - null["logz"][1]),
            "maximum_model_probability_numerical_standard_error": max_se,
            "scrambles_per_model": replicates, "points_per_scramble": 2**power},
        "interpretation": "Conditions on estimated movie parameters, linked peaks, fixed age-adjusted ratings and reported CPI-adjusted budgets. Their uncertainty and same-year residual dependence are not propagated. Descriptive selected-cohort associations, not causal effects. Omitted coefficients have exact zero mass.",
        "elapsed_seconds": time.monotonic() - started,
    }
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "analysis_source.py").write_bytes(Path(__file__).read_bytes())
    (folder / "integration_source.py").write_bytes((ROOT / "regress_k_bma.py").read_bytes())
    print(json.dumps({"outcome": outcome, "coefficients": coefficients, "top_models": models[:5], "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", choices=["lambda", "k", "all"], default="all")
    parser.add_argument("--power", type=int, default=14)
    parser.add_argument("--replicates", type=int, default=8)
    args = parser.parse_args()
    assert args.replicates >= 2
    for outcome in (["lambda", "k"] if args.outcome == "all" else [args.outcome]):
        fit(outcome, args.power, args.replicates)


if __name__ == "__main__":
    main()
