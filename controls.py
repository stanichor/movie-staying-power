"""Join independently supplied controls to the published first-stage estimates."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent

def joined():
    with (ROOT/'private/controls.csv').open() as f:
        controls = list(csv.DictReader(f))
    by_title = {r['movie']:r for r in controls}
    assert len(controls) == len(by_title) == 206
    fit = ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined'
    with (fit/'variables_by_year.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert set(by_title) == {r['movie'] for r in rows}
    return [{'movie':r['movie'], 'k':r['k_posterior_median'],
             'lambda':r['lambda_per_week_posterior_median'],
             'year':r['us_wide_release_year'],'log2_peak':r['log2_peak_relative_to_lowest'],
             **{key:float(by_title[r['movie']][key]) for key in ('adjusted_imdb_rating','log10_budget')}}
            for r in rows]

if __name__ == '__main__':
    import json, math
    cpi = json.loads((ROOT/'data/sources/cpi_annual.json').read_text())['values_by_year']
    correction = json.loads((ROOT/'data/modeling/k_bma_budget/results.json').read_text())['ratings_correction']
    with (ROOT/'private/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({r['movie'] for r in rows})==206
    with (ROOT/'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/variables_by_year.csv').open() as f:
        years = {r['movie']:r['us_wide_release_year'] for r in csv.DictReader(f)}
    output = []
    for r in rows:
        age = 2026-int(r['imdb_start_year'])
        rating = float(r['raw_imdb_rating'])
        amount = float(r['budget_nominal_usd'])
        assert age>=0 and 1<=rating<=10 and 0<amount<math.inf
        adjusted = rating-correction['offsets_by_age'].get(str(age),0)
        budget = amount*(cpi['2024']/cpi[years[r['movie']]])
        output.append([r['movie'],adjusted,math.log10(budget)])
    with (ROOT/'private/controls.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['movie','adjusted_imdb_rating','log10_budget'])
        writer.writerows(output)
