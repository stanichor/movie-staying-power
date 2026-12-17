# Results and checks

[All modeling outputs](../data/modeling/) · [All figures](../images/blog/) · [Reference hashes](published.json)

| Article section | Command and outputs | Check |
|---|---|---|
| Two forms of decay | `node export_math.cjs` → decay_comparison_linear, decay_comparison_log and decay_components | Identical one-week half-lives in the comparison. After 15 weeks the exponential retains 1/32768 and the power law 1/16. |
| Release year | `python plot_blog_figures.py` → [year data](../data/modeling/blog_figures/movie_decay_by_year.json), lambda_by_year, k_by_year | The fitted 2004 and 2024 rates are 0.558 and 0.301 per week. Hype half-life rises from 1.24 to 2.30 weeks. The power exponent rises from 0.618 to 0.796, so time to one quarter falls from 8.43 to 4.71 weeks. |
| Peak interest | Same command → [ranks](../data/modeling/blog_figures/movie_peak_rank.json), [relationships](../data/modeling/blog_figures/movie_peak_decay.json), peak_rank_linear, peak_rank_log and peak_decay | The largest peak is 106.45 times the smallest. Median correlations of log₂ peak with k and λ across joint draws are 0.303 and 0.035. |
| Predictors | Same command → [BMA](../data/modeling/blog_figures/movie_bma.json), k_bma_overview and k_and_lambda_bma, including both intuitive views | The eight-model analysis gives year and peak inclusion probabilities of 98.5% and 97.9%. The expanded analyses use 32 models for k and 16 for λ. |
| Individual curves | `python export_movie_explorer.py` → [catalog](../data/modeling/movie_explorer/catalog.json), 206 files and [Frozen fallback](../images/movie_explorer/frozen.png) | 42,673 positive observations and 37 missing weeks. Pointwise 90% intervals describe the fitted baseline. Median components need not sum to the median total. |
| First sequels | `python preview_sequel.py --blog` → [sequel data](../data/modeling/blog_figures/movie_sequels.json), original_sequel_pairs, original_sequel_pairs_unadjusted and original_sequel_curves | 19 of 25 adjusted pairs and 15 unadjusted pairs have lower λ and higher k. Adjusted median effects are −0.191 and +0.264. Applied to median rates they give the 24th and 96th percentiles respectively. |

The year lines are least squares on posterior medians with HC3 uncertainty. Counting the direction of the finite-cohort slope separately in every posterior draw gives 13,999 negative λ slopes and 14,000 positive k slopes. Peak correlations are also calculated within draws. These quantities address different sources of uncertainty.

The original four-chain fit saved 3,500 draws per chain. Maximum R-hat was 1.0063, minimum bulk ESS was 695.5, with zero divergences and zero draws at the depth limit. See [run.json](../data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/run.json). The full first stage was not rerun during packaging. Short execution tests with 20 draws per chain exercised estimation and saving. With 20 warmup iterations there were 21 divergences. With 150 there were zero divergences but 78 draws reached the depth limit. Neither run converged or supplied article estimates.

A clean replay reproduced every asset byte for byte. The original weekly files were checked separately. All three model averages and both outcomes in the adjusted and unadjusted pair models were refitted conditional on the saved movie estimates. Numerical comparisons allow 1e−9 relative and 1e−10 absolute error for floating-point variation in the deterministic integrations. These tolerances do not apply to fresh MCMC draws.
