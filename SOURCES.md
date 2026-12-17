# Inputs and estimation

## Movies and search interest

[Box Office Mojo](https://www.boxofficemojo.com/year/) supplied the annual domestic top tens for 2004–2024. [The title list](movies_2004_2024.json) identifies the 210 movies. The analysis uses the U.S. wide-release year from [The Numbers](https://www.the-numbers.com/), which can differ from the title year. Two Christmas films, The Polar Express and The Grinch, had recurring seasonal spikes. Beauty and the Beast (2017) had anomalous zeros around release and Sherlock Holmes: A Game of Shadows returned only zeros. These exclusions leave 206 films.

Source: [Google Trends](https://trends.google.com/trends/), U.S. web searches, all categories, film topics, collected November 30–December 1, 2026. Last complete week ended November 28. [Export inventory](data/sources/trends.json) records topic queries, dates, filenames, SHA-256 and multipliers. Monthly searches informed planning. The observations used here come from weekly exports. See [Google’s attribution guidance](https://support.google.com/trends/answer/4365538).

Public replay starts with the saved overlap equations and selected weekly measurements. To audit the original exports, place the 485 unchanged CSVs under `private/` at the paths in the inventory and run `python calibration.py`. Alternatively pass a directory containing the two raw data directories as an argument. There were 70 initial and 415 refinement exports, including 37 held-out refinement checks. Reopening the recorded query URLs may return new samples. The audit deliberately rejects a different snapshot. The package excludes the original downloads, archived web pages and exploratory collection runs.

The calibration uses the archived training membership. It calculates robust log ratios for overlapping weeks, solves a weighted network of 448 batches, and selects the finest calibrated resolution for each film-week, breaking ties by batch ID. Frozen sets the common peak reference of 100. Peaks were identified from the initial release windows. The refinement targeted 208 usable weeks subject to availability and resolution. Recent movies have shorter coverage. The original clock starts at the recorded peak even if that precedes the release week. Earlier observations are excluded. Zero, below-one and unavailable readings do not become fitted zeros. The data retain missing weeks in the AR(1) sequence.

## Model and first-stage refit

The baseline is proportional to w exp(−λt) + (1−w)(1+t)^(−k). Its level is free, parameterized at week 129. Film-level parameters share population distributions. Log interest has Student-t(4) innovations with first-order autocorrelation. See [Igarashi et al.](https://www.nature.com/articles/s41598-022-25840-9) for the motivating model. This implementation fixes the power-law scale at one week.

The full run needs a CPU with 64-bit JAX support and space for intermediate checkpoints. The original sampling took about 25 minutes on the analysis machine. Use fresh output names. The initial geometry supplies proposal distributions and starting coordinates from the earlier free-scale analysis. The Metropolis correction and the density checks use the fixed-scale target. Only resume checkpoints you created yourself.

```sh
python -m pip install -r requirements-fit.txt
python sample_all_movies_blocked.py check --fixed-c-one --source initial_geometry --attempt validation --interweave
fit_movie_model() {
  python sample_all_movies_blocked.py fit --fixed-c-one --interweave --movie-steps 8 \
    --conditional-nuts-movie 'Sonic the Hedgehog 3 (2024)' \
    --conditional-nuts-movie 'Frozen (2013)' --conditional-tune 300 \
    --tune 750 --block 50 --seed 20261204 "$@"
}
fit_movie_model --source initial_geometry --attempt new_main --draws 2000
fit_movie_model --source new_main --resume-from new_main --attempt new_refined --draws 1500
```

The sampler recreates the arrays from weekly observations, checks them against inputs.npz and writes a new posterior.nc and run.json under the named attempt. Check diagnostics before interpreting a new fit. The rendering commands deliberately continue to use the original draw arrays. They never substitute a new run automatically.

## Refit the regressions

`python regress_k_bma.py` uses the included posterior medians. The additional regressions need independently obtained ratings and production budgets. These row-level inputs are excluded. To reconstruct them create `private/raw.csv` with one row per retained film and these columns.

| Column | Definition |
|---|---|
| movie | Exact title including year from [variables_by_year.csv](data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/variables_by_year.csv) |
| imdb_start_year | startYear from IMDb title.basics |
| raw_imdb_rating | averageRating from title.ratings, joined by IMDb title ID, December 1, 2026 snapshot |
| budget_nominal_usd | Reported production budget in nominal USD from The Numbers. [Alt Film Guide](https://www.altfg.com/national-treasure-book-of-secrets-box-office/) supplied National Treasure: Book of Secrets. |

Use [IMDb datasets](https://developer.imdb.com/non-commercial-datasets/) under their applicable terms. Disambiguate remakes by release year and film identity. The script subtracts the [estimated recency effect](https://emilkirkegaard.dk/en/2026/03/recency-bias-in-imdb-ratings/) at age 2026 minus startYear for ages 0–7. Older ratings stay unchanged. It inflates budgets using annual [BLS CPI-U](https://data.bls.gov/timeseries/CUUR0000SA0), 2024 divided by the wide-release year, then takes log₁₀. Source hashes and age offsets are in [the saved model results](data/modeling/k_bma_budget/results.json). Current ratings and revised budget estimates can differ.

```sh
python controls.py
python regress_k_bma.py
python regress_bma_budget.py
python regress_original_sequel.py
python verify.py --refits
```

The scripts write to ignored private and refits directories. The BMA enumerates all additive subsets, with equal prior model probabilities and standardized predictors. Each Student-t regression uses eight scrambled Sobol sets of 16,384 points. The [first-sequel inventory](data/modeling/original_sequel/pairs.csv) contains 26 candidate pairs and 25 complete ones. The paired regressions use eight sets of 32,768 points. Controls enter as uncentered differences divided by the full sample SD. The adjusted intercept extrapolates to a zero release-year gap. All second-stage estimates condition on the fitted movie medians and observed covariates. They do not identify causal effects.

Third-party materials retain their respective terms. The linked Ted Gioia illustration is external to this analysis and is excluded from the package.
