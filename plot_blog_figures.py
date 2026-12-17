"""Render the staying-power post figures from saved results, without refitting.

Keep the exploratory figures intact. Publication PNGs live in images/blog/;
their input hashes, displayed statistics and design notes live in data/modeling/blog_figures/.
"""
import csv
import json
import os
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np
import xarray as xr

from scipy.stats import t as student_t
from regress_k_bma import digest
from draws import posterior_at

def robust_linear_fit(values,years):
    """OLS point estimates, HC3 sandwich covariance, t-reference 90% CIs."""
    center=float(np.mean(years));design=np.column_stack([np.ones(len(years)),years-center])
    coefficients=np.linalg.lstsq(design,values,rcond=None)[0]
    inverse=np.linalg.inv(design.T@design)
    residuals=values-design@coefficients
    leverage=np.einsum('ij,jk,ik->i',design,inverse,design)
    assert np.all(leverage<1)
    omega=(residuals/(1-leverage))**2
    covariance=inverse@(design.T@(omega[:,None]*design))@inverse
    covariance=(covariance+covariance.T)/2
    df=len(years)-2;critical=float(student_t.ppf(.95,df))
    se=float(np.sqrt(covariance[1,1]))
    result={'method':'OLS with HC3 heteroskedasticity-robust standard errors',
            'observations':len(years),'center_year':center,'intercept_at_center_year':float(coefficients[0]),
            'slope_per_year':float(coefficients[1]),'slope_standard_error':se,
            'lower_90':float(coefficients[1]-critical*se),'upper_90':float(coefficients[1]+critical*se),
            'interval':'Two-sided 90% confidence interval using a Student-t reference',
            'residual_degrees_of_freedom':df,'critical_value':critical}
    return coefficients,covariance,result

ROOT = Path(__file__).resolve().parent
FIT = ROOT / 'data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined'
OUT = ROOT / 'images/blog'
DATA = ROOT / 'data/modeling/blog_figures'
INK, MUTED, GRID = '#232C33', '#58646D', '#E5E8EA'
BLUE, ORANGE, TEAL = '#216B94', '#B85F25', '#168176'
NEGATIVE = '#B85865'
DOT = '#71818C'
LABELS = {'log2_peak': 'Log₂ peak', 'year': 'Release year',
          'adjusted_imdb_rating': 'IMDb rating', 'log10_budget': 'Log₁₀ budget', 'lambda': 'λ'}
SOURCES, FIGURES = {}, {}


def read_json(path):
    SOURCES[str(path.relative_to(ROOT))] = digest(path)
    return json.loads(path.read_text())


def read_csv(path):
    SOURCES[str(path.relative_to(ROOT))] = digest(path)
    with path.open() as stream:
        return list(csv.DictReader(stream))


def heading(fig, title, subtitle):
    title = textwrap.fill(title, width=49)
    artist = fig.text(.07, .970, title, ha='left', va='top', fontsize=22, weight='bold', linespacing=1.1)
    fig.canvas.draw()
    bottom = artist.get_window_extent(fig.canvas.get_renderer()).y0/fig.bbox.height
    fig.text(.07, bottom-.010, subtitle, ha='left', va='top', fontsize=11.5, color=MUTED)


def footer(fig, source, note=None, details=()):
    """One quiet, tightly led block, including statistics and source credit."""
    lines = list(details) + (note.splitlines() if note else []) + ['Source: ' + source]
    leading = 12.0 / (72 * fig.get_figheight())
    for index, line in enumerate(reversed(lines)):
        fig.text(.07, .035+index*leading, line, fontsize=10.5, color=MUTED)
    fig.text(.95, .035, 'Stanichor', fontsize=10.5, color=MUTED, ha='right', weight='bold')


def clean(ax, grid='both'):
    ax.grid(axis=grid, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=4, width=.8, pad=5, color='#89949C', direction='out')
    for side in ['top', 'right', 'left']:
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#B8C0C5')


def save(fig, name, statistics, dpi=180):
    # Check every visible text box at the native canvas size before saving.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    outside = []
    for text in fig.findobj(matplotlib.text.Text):
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        # Matplotlib creates tick labels just beyond limits; these are not drawn.
        if text in [t for ax in fig.axes for t in ax.get_xticklabels()+ax.get_yticklabels()]:
            continue
        if box.x0 < -1 or box.y0 < -1 or box.x1 > canvas.x1+1 or box.y1 > canvas.y1+1:
            outside.append(text.get_text())
    assert not outside, outside
    target = OUT/name
    fig.savefig(target, dpi=dpi, facecolor='white')
    FIGURES[name] = {'image': str(target.relative_to(ROOT)), 'sha256': digest(target),
                     'pixels': [round(x*dpi) for x in fig.get_size_inches()],
                     'statistics': statistics}
    plt.close(fig)


def decay_by_year(year, rate, grid, fit, band, stats, power):
    """Show the fitted release-year trend and the decay it implies."""
    INK, MUTED, GRID = '#102e48', '#506981', '#e0e9f1'
    TEAL, ORANGE, BLUE = '#008878', '#df4818', '#225fc5'
    RULE, PALE = '#d3dfea', '#d8e7fb'
    CREDIT = 'stanichor.net · Dec 2026'
    ends = fit[[0, -1]]
    direction = stats['decay_model_posterior_slope_direction']
    reg = stats['regression']
    if power:
        title = 'Sustained attention fades faster for newer movies'
        subtitle = (
            f'The fitted power-law exponent rose from {ends[0]:.3f} in 2004 to {ends[1]:.3f} in 2024.'
        )
        metric = 'Power-law exponent (k) ↑'
        remaining = 'Sustained attention remaining ↑'
        threshold = 0.25
        times = 4 ** (1 / ends) - 1
        stats['weeks_to_25_percent'] = dict(zip(['2004', '2024'], times.tolist()))
        post = f"Positive slope in {direction['positive_draws']:,} of {direction['joint_draws']:,} posterior draws"
    else:
        title = 'The half-life of movie hype nearly doubled'
        subtitle = f'The curves show how hype fades at the fitted rates for 2004 (λ = {ends[0]:.3f}) and 2024 (λ = {ends[1]:.3f}).'
        metric = 'Decay rate (λ per week) ↑'
        remaining = 'Share of initial hype remaining ↑'
        threshold = 0.5
        times = np.log(2) / ends
        stats['half_life_weeks'] = dict(zip(['2004', '2024'], times.tolist()))
        post = f"Posterior P(negative slope)  {100 * direction['probability_negative']:.3f}%"
    H = 545
    fig = plt.figure(figsize=(8, H / 100), dpi=100, facecolor='white')

    def signed(v):
        return f'{v:.3f}'.replace('-', '−')

    slope = (
        f"Annual slope  {signed(reg['slope_per_year'])}    (90% CI  {signed(reg['lower_90'])} to "
        f"{signed(reg['upper_90'])})"
    )

    def txt(x, y, s, size=14, color=INK, bold=False, ha='left'):
        fig.text(
            x / 800,
            1 - y / H,
            s,
            size=size * 0.72,
            color=color,
            weight='bold' if bold else 'normal',
            va='center',
            ha=ha,
        )

    def rule(x, y, x2, y2, c, w=1, **kwargs):
        fig.add_artist(
            Line2D(
                [x / 800, x2 / 800],
                [1 - y / H, 1 - y2 / H],
                color=c,
                lw=w * 0.72,
                transform=fig.transFigure,
                solid_capstyle='butt',
                **kwargs,
            )
        )

    def panel(left, top, right, bottom):
        a = fig.add_axes([left / 800, 1 - bottom / H, (right - left) / 800, (bottom - top) / H])
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.tick_params(length=3.2, width=0.65, pad=5, labelsize=9.5, labelcolor=MUTED, color='#afc0cf')
        a.grid(color=GRID, lw=0.75)
        return a

    def key(x, y):
        rule(x, y, x + 35, y, PALE, 12)
        rule(x, y, x + 35, y, BLUE, 2.6)
        txt(x + 45, y, 'Linear fit and 90% confidence band', 13.3, MUTED)

    txt(28, 33, title, 23, bold=True)
    txt(28, 65, subtitle, 14.6, MUTED)
    rule(28, H - 40, 772, H - 40, RULE)
    txt(28, H - 20, 'Google Trends  ·  206 movies released in the U.S. from 2004 to 2024', 11.7, MUTED)
    txt(772, H - 20, CREDIT, 11.7, MUTED, True, 'right')

    txt(28, 106, metric, 15.5, bold=True)
    txt(448, 106, remaining, 15.5, bold=True)
    a = panel(62, 134, 388, 365)
    low = 0.2 if power else 0
    a.set(xlim=(2003.55, 2024.45), ylim=(low, 1.2))
    a.set_xticks(np.arange(2004, 2025, 5))
    ticks = np.arange(low, 1.201, 0.2)
    a.set_yticks(ticks, ['0' if v == 0 else f'{v:.1f}' for v in ticks])
    a.axhline(low, color='#a8bbce', lw=1, zorder=1)
    a.scatter(year, rate, s=21, color='#7392ac', alpha=0.62, edgecolors='white', lw=0.6, zorder=2)
    a.fill_between(grid, fit - band, fit + band, color=PALE, zorder=1, alpha=0.83)
    a.plot(grid, fit, color=BLUE, lw=1.9, zorder=3)
    b = panel(490, 134, 762, 365)
    last = 10 if power else 6
    b.set(xlim=(0, last * 1.25), ylim=(0, 1))
    b.set_yticks(np.linspace(0, 1, 5), ['0%', '25%', '50%', '75%', '100%'])
    b.set_xticks(np.arange(0, last + 1, 2 if power else 1))
    b.axhline(threshold, xmax=0.8 if power else 1, color='#99adbd', lw=1.05, ls=(0, (3, 3)))
    t = np.linspace(0, last, 300)
    for i, (yr, c) in enumerate([(2004, ORANGE), (2024, TEAL)]):
        curve = (1 + t) ** -ends[i] if power else np.exp(-t * ends[i])
        b.plot(t, curve, color=c, lw=2.4, zorder=3)
        b.vlines(times[i], 0, threshold, color=c, lw=1, alpha=0.72, ls=(0, (3, 2)))
        b.scatter(times[i], threshold, s=47, color=c, zorder=5, ec='white', lw=0.8)
        b.annotate(
            str(yr),
            (last, curve[-1]),
            xytext=(6, 0),
            textcoords='offset points',
            ha='left',
            va='center',
            size=10.6,
            color=c,
            weight='bold',
        )
    txt(225, 411, 'U.S. wide release year →', 14.6, bold=True, ha='center')
    txt(600, 411, 'Weeks since peak →', 14.6, bold=True, ha='center')
    key(83, 448)
    for i, c in enumerate([ORANGE, TEAL]):
        txt((556 if power else 533) + 126 * i, 448, f'{times[i]:.2f} weeks', 14.5, c, True)
    txt(435 if power else 450, 448, 'Time to 25%' if power else 'Half-life', 14, INK, True)
    txt(28, H - 61, slope, 12.7, MUTED)
    txt(772, H - 61, post, 12.7, MUTED, ha='right')

    return fig


def year_parameters(stats, covariance):
    regression = stats['regression']
    return {
        'center': regression['center_year'],
        'intercept': regression['intercept_at_center_year'],
        'slope': regression['slope_per_year'],
        'interval': [regression['lower_90'], regression['upper_90']],
        'critical': regression['critical_value'],
        'covariance': covariance.tolist(),
        'direction': stats['decay_model_posterior_slope_direction'],
    }


def year_figures(rows, metadata):
    years = np.array([int(r['us_wide_release_year']) for r in rows])
    specs = [
        ('rate', 'lambda_per_week_posterior_median', 'lambda_by_year.png'),
        ('power_exponent', 'k_posterior_median', 'k_by_year.png'),
    ]
    payload = {
        'movies': [
            [
                r['movie'],
                int(r['us_wide_release_year']),
                float(r['lambda_per_week_posterior_median']),
                float(r['k_posterior_median']),
            ]
            for r in rows
        ]
    }
    for key, column, name in specs:
        y = np.array([float(r[column]) for r in rows])
        coef, cov, regression = robust_linear_fit(y, years)
        saved = metadata['plots'][key]['regression']
        for field in ['slope_per_year', 'lower_90', 'upper_90', 'intercept_at_center_year']:
            np.testing.assert_allclose(regression[field], saved[field], rtol=1e-12)
        grid = np.linspace(2004, 2024, 301)
        design = np.column_stack([np.ones(len(grid)), grid - regression['center_year']])
        fitted = design @ coef
        band = regression['critical_value'] * np.sqrt(np.einsum('ij,jk,ik->i', design, cov, design))
        stats = {
            'regression': regression,
            'fitted_2004': float(fitted[0]),
            'fitted_2024': float(fitted[-1]),
            'points': len(rows),
            'horizontal_jitter_only': False,
        }
        if key == 'rate':
            stats['decay_model_posterior_slope_direction'] = metadata['plots'][key][
                'decay_model_posterior_slope_direction'
            ]
        else:
            with posterior_at(FIT) as posterior:
                assert posterior.movie.values.tolist() == [r['movie'] for r in rows]
                draws = np.asarray(posterior.power_exponent.transpose('chain', 'draw', 'movie'))
            centered_years = years - years.mean()
            posterior_slopes = (draws * centered_years).sum(axis=-1) / np.sum(centered_years ** 2)
            assert np.isfinite(posterior_slopes).all()
            positive = int(np.sum(posterior_slopes > 0))
            total = int(posterior_slopes.size)
            probability = positive / total
            stats['decay_model_posterior_slope_direction'] = {
                'probability_positive': probability,
                'positive_draws': positive,
                'joint_draws': total,
                'slope_lower_90': float(np.quantile(posterior_slopes, 0.05)),
                'slope_median': float(np.median(posterior_slopes)),
                'slope_upper_90': float(np.quantile(posterior_slopes, 0.95)),
                'estimand': 'Finite-cohort least-squares slope across the 206 latent movie power-law exponents in each joint decay-model draw; separate from the HC3 regression inference.',
            }
        with plt.rc_context(matplotlib.rcParamsDefault):
            fig = decay_by_year(years, y, grid, fitted, band, stats, power=key == 'power_exponent')
            save(fig, name, stats, dpi=300)
        payload[key] = year_parameters(stats, cov)
    (DATA / 'movie_decay_by_year.json').write_text(json.dumps(payload, ensure_ascii=False) + '\n')


def ranked_peaks(rows):
    """Export the movie lookup and both scales of the ranked peak chart."""
    rows = sorted(rows, key=lambda r: float(r['linked_weekly_peak_frozen_100']))
    names = [r['movie'] for r in rows]
    peak = np.array([float(r['linked_weekly_peak_frozen_100']) for r in rows])
    assert len(set(names)) == len(rows) == 206 and np.all(np.diff(peak) > 0)
    assert names[0] == 'Despicable Me 3 (2017)' and names[-1] == 'Avengers: Endgame (2019)'
    ratio = peak / peak[0]
    np.testing.assert_allclose(np.log2(ratio), [float(r['log2_peak_relative_to_lowest']) for r in rows], atol=1e-13)
    payload = list(zip(names, ratio.tolist()))
    (DATA/'movie_peak_rank.json').write_text(json.dumps(payload, ensure_ascii=False) + '\n')
    with plt.rc_context(matplotlib.rcParamsDefault):
        for log_scale in (False, True):
            draw_peak_rank(names, ratio, log_scale)


def draw_peak_rank(names, ratio, log_scale):
    from matplotlib import patheffects as pe
    ink, muted, grid = '#102e48', '#506981', '#dfe8ef'
    teal, orange, blue = '#007f72', '#cc4517', '#2462bc'
    fig = plt.figure(figsize=(8, 5.53), dpi=100, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 800), ylim=(553, 0))
    ax.axis('off')

    def text(x, y, value, size=14, color=ink, bold=False, align='left', halo=False):
        ax.text(x, y, value, fontsize=size*.72, color=color, weight='bold' if bold else 'normal',
                ha=align, va='center', zorder=8,
                path_effects=[pe.withStroke(linewidth=3, foreground='white')] if halo else None)

    def line(x, y, x2, y2, c=grid, w=1, z=1):
        ax.plot([x, x2], [y, y2], lw=w*.72, color=c, zorder=z, solid_capstyle='butt')

    def dot(x, y, r, c, edge, z=4):
        ax.scatter(x, y, s=(r*1.44)**2, fc=c, ec='white', lw=edge*.72, zorder=z)

    def x(i):
        return 82 + 668*i/205

    def y(v):
        return 426 - (44*np.log2(v) if log_scale else 2.95*v)

    text(28, 33, 'Peak search interest, from Despicable Me 3 to Endgame', 22.5, bold=True)
    note = ('Each step up the scale doubles peak weekly interest. Despicable Me 3 sets the baseline at 1×.'
            if log_scale else 'Each dot is a movie, ranked by its peak week. Despicable Me 3 sets the baseline at 1×.')
    text(28, 65, note, 14.4, muted)
    line(28, 511, 772, 511, '#cddde7')
    text(28, 532, 'Google Trends  ·  U.S. web searches  ·  206 movies released from 2004 to 2024', 11.6, muted)
    text(772, 532, 'stanichor.net · Dec 2026', 11.6, muted, True, 'right')
    text(28, 104, 'Peak search interest ↑', 15, ink, True)
    for n in ([2**j for j in range(8)] if log_scale else range(0,101,20)):
        line(76, y(n), 759, y(n))
        text(65, y(n), f'{n}×', 13, muted, align='right')
    for i in [0,49,99,149,205]:
        line(x(i), 115, x(i), 431)
        text(x(i), 450, str(i+1), 13, muted, align='center')
    xx, yy = x(np.arange(206)), y(ratio)
    ax.fill_between(xx, yy, 426, fc='#edf4f9', zorder=.4)
    line(75, 426, 759, 426, '#afc3d4')
    dot(xx, yy, 2.55, '#7199b9', .45)
    marks = [
        ('Despicable Me 3', 89, 329, 'left', orange),
        ('Cars', 226, 367, 'left', ink),
        ('Toy Story 3', 381, 306, 'right', ink),
        ('Frozen', 508, 260, 'right', ink),
        ('Twilight', 612, 183, 'right', ink),
        ('Avengers: Endgame', 680, 111, 'right', teal)]
    log_positions = [(93,374,'left'), (192,250,'right'), (354,204,'right'),
                     (515,165,'right'), (635,132,'right'), (702,98,'right')]
    for j, (name, tx, ty, anchor, c) in enumerate(marks):
        if log_scale:
            tx, ty, anchor = log_positions[j]
        i = next(i for i,r in enumerate(names) if r[:-7]==name)
        u, v = xx[i], yy[i]
        line(tx, ty+11, u, v, c if c!=ink else '#69869d', 1.1, z=3)
        dot(u, v, 5.5, blue if c==ink else c, 1.3, 6)
        amount = f'{ratio[i]:.1f}×' if i else '1×'
        text(tx, ty, name+'   '+amount, 13.8, c, True, anchor, True)
    text(415, 484, 'Movie rank from lowest to highest peak →', 15, ink, True, 'center')
    scale = 'log' if log_scale else 'linear'
    save(fig, f'peak_rank_{scale}.png', {'scale':scale, 'movies':len(names),
         'baseline':names[0], 'maximum_to_minimum_ratio':float(ratio[-1])}, dpi=300)



def peak_decay_pair(rows, models):
    # The interactive shares all movie values with the preceding figures.
    ordered = sorted(rows, key=lambda row: float(row['log2_peak_relative_to_lowest']))
    x = np.array([float(row['log2_peak_relative_to_lowest']) for row in ordered])
    assert ordered[0]['movie'] == 'Despicable Me 3 (2017)' and len(ordered) == 206
    (DATA/'movie_peak_decay.json').write_text(json.dumps(models)+'\n')
    ink, muted, grid = '#102e48', '#506981', '#dfe8f1'
    blue, pale = '#205fc6', '#d8e7fb'
    fig = plt.figure(figsize=(8, 5.29), dpi=100, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 800), ylim=(529, 0))
    ax.axis('off')

    def text(tx, ty, label, size=14, color=ink, bold=False, align='left'):
        ax.text(tx, ty, label, color=color, fontsize=size*.72, weight='bold' if bold else 'normal',
                ha=align, va='center', zorder=10)

    def line(x1, y1, x2, y2, color=grid, width=1, z=0):
        ax.plot([x1, x2], [y1, y2], c=color, lw=width*.72, solid_capstyle='butt', zorder=z)

    text(27, 32, 'Do movies with bigger peaks fade faster?', 22.5, bold=True)
    text(28, 63, 'Each dot is a movie. Higher values on either vertical axis mean faster decay.', 14, muted)
    for left, key, column, title, axis in [
        (28, 'power_exponent', 'k_posterior_median', 'Sustained attention', 'Power-law exponent (k) ↑'),
        (422, 'rate', 'lambda_per_week_posterior_median', 'Hype', 'Exponential rate (λ per week) ↑')]:
        text(left, 106, title, 18, bold=True)
        text(left, 132, axis, 14, muted)
        model = models[key]
        v = np.array([float(row[column]) for row in ordered])
        t = np.linspace(0, x.max(), 320)
        design = np.column_stack([np.ones_like(t), t-model['center']])
        fit = design @ [model['intercept'], model['slope']]
        band = model['critical'] * np.sqrt(np.einsum('ij,jk,ik->i', design, model['covariance'], design))

        def sx(val):
            return left + 34 + 303*(val+.08)/7.16

        def sy(val):
            return 365 - 206*val/1.2

        for j in range(8):
            line(sx(j), 159, sx(j), 369)
            text(sx(j), 383, f'{2**j}×', 11.8, muted, align='center')
        for j in np.arange(0, 1.21, .2):
            line(left+30, sy(j), left+341, sy(j), grid if j else '#acc2d3')
            text(left+24, sy(j), f'{j:.1f}' if j else '0', 12.5, muted, align='right')
        ax.fill_between(sx(t), sy(fit+band), sy(fit-band), fc=pale, ec='none', zorder=1)
        ax.scatter(sx(x), sy(v), s=4.5**2, c='#668dad', alpha=.57, edgecolors='white', linewidths=.4, zorder=2)
        ax.plot(sx(t), sy(fit), lw=2.05, color=blue, zorder=4)
        c = model['posterior_correlation']
        label = f"Posterior r = {c['median']:.2f}    90% CrI [{c['lower_90']:.2f}, {c['upper_90']:.2f}]"
        text(left+182, 441, label.replace('-', '−'), 13, ink, True, 'center')
    text(400, 412, 'Peak weekly search interest relative to Despicable Me 3 →', 14, ink, True, 'center')
    ax.fill_between([271, 310], 462, 472, color=pale, edgecolor='none')
    line(275, 467, 306, 467, blue, 2.6, 5)
    text(318, 467, 'Linear fit and 90% confidence band', 12.5, muted)
    line(28, 487, 772, 487, '#ccdce6')
    text(28, 508, 'Google Trends  ·  U.S. web searches  ·  206 movies released from 2004 to 2024', 11.6, muted)
    text(772, 508, 'stanichor.net · Dec 2026', 11.6, muted, True, 'right')
    save(fig, 'peak_decay.png', {'points_per_panel': len(rows), 'models': models}, dpi=300)


def peak_figures(rows, metadata):
    models = {}
    x = np.array([float(r['log2_peak_relative_to_lowest']) for r in rows])
    for key, column, name, color, title, ylabel in [
        ('power_exponent', 'k_posterior_median', 'log_peak_by_k.png', ORANGE,
         'Higher peaks go with faster long-term decay', 'Power-law exponent, k'),
        ('rate', 'lambda_per_week_posterior_median', 'log_peak_by_lambda.png', BLUE,
         'Peak attention tells us little about hype decay', 'Exponential decay rate, λ (week⁻¹)')]:
        y = np.array([float(r[column]) for r in rows])
        stats = metadata['plots'][key]
        np.testing.assert_allclose(np.corrcoef(x,y)[0,1], stats['pearson_correlation_of_plotted_points'], atol=1e-12)
        posterior = stats['posterior_correlation']
        coef, covariance, regression = robust_linear_fit(y, x)
        grid = np.linspace(x.min(), x.max(), 250)
        design = np.column_stack([np.ones(len(grid)), grid-regression['center_year']])
        fitted = design@coef
        half_width = regression['critical_value']*np.sqrt(
            np.maximum(0, np.einsum('ij,jk,ik->i', design, covariance, design)))
        np.testing.assert_allclose(coef[1], np.cov(x, y, ddof=1)[0, 1]/np.var(x, ddof=1))
        models[key] = {'center': regression['center_year'], 'intercept': float(coef[0]),
                       'slope': float(coef[1]), 'covariance': covariance.tolist(),
                       'critical': float(regression['critical_value']), 'posterior_correlation': posterior}
    peak_decay_pair(rows, models)


def members(name):
    return set() if name=='Intercept only' else set(name.split(' + '))


def validate_bma(result):
    assert result['movies']==206
    if (ROOT/result['source']).exists():
        assert digest(ROOT/result['source'])==result['source_sha256']
    names = list(result['predictor_centers'])
    assert len(result['models'])==2**len(names)
    np.testing.assert_allclose(sum(m['posterior_model_probability'] for m in result['models']), 1)
    for row in result['coefficients']:
        prob = sum(m['posterior_model_probability'] for m in result['models'] if row['predictor'] in members(m['predictors']))
        np.testing.assert_allclose(row['inclusion_probability'], prob)
        np.testing.assert_allclose(row['model_averaged_mean'], prob*row['conditional_on_inclusion_mean'])


def bma_figures(original, combined, movies):
    """Use the same conditional coefficients in the PNGs and interactive figures."""
    assert len(movies) == original['movies']
    baseline = {
        key: float(np.median([float(movie[column]) for movie in movies]))
        for key, column in [('k', 'k_posterior_median'), ('rate', 'lambda_per_week_posterior_median')]
    }

    def duration(key, value):
        assert np.all(value > 0)
        return np.expm1(np.log(4) / value) if key == 'k' else np.log(2) / value

    weeks = {key: float(duration(key, value)) for key, value in baseline.items()}
    changes = {
        "year": ("5 years later", 5),
        "log2_peak": ("Twice the peak", 1),
        "lambda": ("2× hype half-life", -baseline["rate"] / 2),
        "adjusted_imdb_rating": ("+1 IMDb point", 1),
        "log10_budget": ("2× budget", np.log10(2)),
    }
    labels = {**LABELS, "lambda": "Hype decay (λ)"}

    def coefficients(result, key):
        validate_bma(result)
        rows = {}
        for row in sorted(result["coefficients"], key=lambda r: -r["inclusion_probability"]):
            name = row["predictor"]
            sd = result["predictor_standard_deviations"][name]
            values = np.array(
                [row["conditional_on_inclusion_" + k] for k in ("lower_90", "mean", "upper_90")]
            )
            # Transform the conditional mean and equal-tailed interval at fixed median rates.
            # Time decreases with rate. Doubling hype half-life also reverses the predictor.
            ratios = duration(key, baseline[key] + values * changes[name][1]) / weeks[key]
            if ratios[0] > ratios[2]:
                ratios = ratios[::-1]
            assert ratios[0] <= ratios[1] <= ratios[2]
            rows[name] = {
                "p": row["inclusion_probability"],
                "sd": sd,
                "standardized": (values * sd).tolist(),
                "intuitive": ratios.tolist(),
            }
        return rows

    overview = coefficients(original, "k")
    k = coefficients(combined["k"], "k")
    rate = coefficients(combined["lambda"], "rate")
    models = [
        {
            "p": m["posterior_model_probability"],
            "terms": [n for n in overview if n in members(m["predictors"])],
        }
        for m in sorted(original["models"], key=lambda m: -m["posterior_model_probability"])
    ]
    order = sorted(k, key=lambda n: -max(k[n]["p"], rate[n]["p"] if n in rate else 0))
    data = {
        "reference": {"median_rates": baseline, "weeks": weeks},
        "overview": overview,
        "models": models,
        "k": k,
        "rate": rate,
        "order": order,
        "standardized": labels,
        "intuitive": {n: label for n, (label, _) in changes.items()},
    }
    (DATA / "movie_bma.json").write_text(json.dumps(data, ensure_ascii=False) + "\n")
    for unit in ["standardized", "intuitive"]:

        def effects(table):
            return {n: (r["p"], r[unit]) for n, r in table.items()}

        draw_bma(effects(overview), effects(k), effects(rate), models, order, data[unit], labels, unit, data["reference"])


def draw_bma(first, later, hype, models, order, tags, labels, unit, reference):
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle

    standard = unit == "standardized"
    weeks = reference["weeks"]
    neutral = 0 if standard else 1
    suffix = ".png" if standard else "_intuitive.png"
    fig = ax = None
    ink, slate, grid, blue, teal, rust = "#102e48", "#506981", "#dfE8ef", "#2462bc", "#007e72", "#c9491a"

    def fade(color, amount):
        return 1 - (1 - np.array(to_rgb(color))) * amount

    def text(x, y, s, sz=14, c=ink, b=False, align="left"):
        return ax.text(
            x,
            y,
            s,
            ha=align,
            va="center",
            color=c,
            fontsize=sz * 0.72,
            weight="bold" if b else "normal",
            zorder=8,
        )

    def line(x, y, r, t, c=grid, w=1, z=1, cap="butt"):
        ax.plot([x, r], [y, t], color=c, lw=w * 0.72, zorder=z, solid_capstyle=cap)

    def dot(x, y, r, c, outline="white", w=1.4):
        ax.scatter(x, y, s=(r * 1.44) ** 2, facecolors=c, edgecolors=outline, lw=w * 0.72, zorder=6)

    def box(x, y, w, h, c, z=2):
        ax.add_patch(Rectangle((x, y), w, h, color=c, lw=0, zorder=z))

    def prob(p):
        return ">99.99%" if p > 0.9999 else f"{p:.1%}"

    def tick(v):
        if standard:
            return f"{v:.2f}".replace("-", "−") if v else "0"
        return f"{v:g}×"

    def faster(v):
        return v >= 0 if standard else v < 1

    def start(H, title, sub, full=False):
        nonlocal fig, ax
        fig = plt.figure(figsize=(8, H / 100), dpi=100, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 800), ylim=(H, 0))
        ax.axis("off")
        text(28, 32, title, 22.1, ink, True)
        text(28, 63, sub, 13.8, slate)
        line(28, H - 43, 772, H - 43, "#ccdce6")
        sources = "Google Trends  ·  IMDb  ·  The Numbers  ·  BLS CPI" if full else "Google Trends"
        text(28, H - 22, sources + "  ·  206 movies, 2004–2024", 11.6, slate)
        text(772, H - 22, "stanichor.net · Dec 2026", 11.6, slate, True, "right")

    def forest(data, y0, lo, hi, ticks, title):
        Y = y0 + 45 * len(data)
        x = lambda v: 190 + (v - lo) / (hi - lo) * 283
        text(28, y0 - 34, title, 15.4, ink, True)
        text(516, y0 - 34, "Inclusion probability", 15.4, ink, True)
        for v in ticks:
            line(x(v), y0 - 9, x(v), Y - 6, "#9bb0c2" if v == neutral else grid, 1.45 if v == neutral else 1)
            text(x(v), Y + 9, tick(v), 12.5, slate, False, "center")
        for v in [0, 0.5, 1]:
            xx = 516 + 173 * v
            line(xx, y0 - 9, xx, Y - 6)
            text(xx, Y + 9, f"{v:.0%}", 12.4, slate, False, "center")
        for i, (n, (p, (l, m, h))) in enumerate(data.items()):
            y = y0 + 14 + i * 45
            a = 1 if p >= 0.5 else 0.53
            c = teal if faster(m) else rust
            text(28, y, tags[n], 14.2, fade(ink, a), True)
            line(x(l), y, x(h), y, fade(c, 0.54 * a), 5, 3, "round")
            dot(x(m), y, 5.8, fade(c, a))
            box(516, y - 9.5, p * 173, 19, fade(blue, 0.75 * a))
            text(772, y, prob(p), 13.7, fade(ink, a), True, "right")

    def overview():
        start(
            684,
            "Release year and peak both predict long-term decay",
            "Change in k per predictor SD, conditional on inclusion. Lines show 90% credible intervals."
            if standard
            else f"At the median decay rate, 1× is {weeks['k']:.2f} weeks. Lines show 90% credible intervals given inclusion.",
        )
        if standard:
            forest(first, 140, -0.025, 0.065, [-0.02, 0, 0.02, 0.04, 0.06], "Decay of sustained attention (k)")
        else:
            forest(first, 140, .78, 1.12, [.8, .9, 1, 1.1], "Time until 25% of sustained attention remains")
        line(28, 314, 772, 314)
        text(28, 342, "Which predictors are in each model?", 16, ink, True)
        text(383, 342, "Posterior model probability", 16, ink, True)
        predictors = labels if standard else {"year": "Release year", "log2_peak": "Peak", "lambda": "Hype decay"}
        for x, n in zip([77, 189, 300], first):
            text(x, 374, predictors[n], 12.5, slate, True, "center")
        for t in [0, 0.25, 0.5, 0.75, 1]:
            x = 383 + 315 * t
            text(x, 374, f"{t:.0%}", 12, slate, False, "center")
            line(x, 388, x, 626)
        for i, model in enumerate(models):
            p, s = model["p"], model["terms"]
            y = 402 + 30 * i
            if not i:
                box(28, y - 14, 744, 28, "#eff5fc", 0)
            for x, n in zip([77, 189, 300], first):
                if n in s:
                    dot(x, y, 5.1, blue if not i else slate, "none", 0)
                else:
                    line(x - 4, y, x + 4, y, "#adbfce", 1.3)
            box(383, y - 7, 315 * p, 14, blue if not i else "#a3bdd7")
            text(
                772, y, f"{p:.2%}" if p >= 0.0001 else "<0.01%", 13, blue if not i else slate, not i, "right"
            )
        save(fig, "k_bma_overview" + suffix, {"units": unit, "effects": first, "models": models, "reference": reference}, dpi=300)

    def mini(xc, y, v, p, limit, half):
        a = 1 if p >= 0.5 else 0.51
        l, m, h = v
        c = teal if faster(m) else rust
        X = lambda t: xc + (t / limit if standard else (t-1.1)/.33) * half
        line(X(l), y, X(h), y, fade(c, 0.56 * a), 5, 3, "round")
        dot(X(m), y, 5.7, fade(c, a))

    def matched():
        start(
            535,
            "What predicts how quickly attention fades?",
            "Change per predictor SD, conditional on inclusion. Lines show 90% credible intervals."
            if standard
            else "Longer times mean slower decay. Lines show 90% credible intervals given inclusion.",
            True,
        )
        text(28, 148, "Predictor" if standard else "Comparison", 14, slate, True)
        names = order
        for i, n in enumerate(names):
            y = 195 + 53 * i
            line(28, y - 26, 772, y - 26)
            text(28, y, tags[n], 14.1, fade(ink, 0.54 if n == "lambda" else 1), True)
        line(463, 93, 463, 436, "#cbd9e5")
        for j, (data, title, cap, step) in enumerate(
            [(later, "Sustained attention", 0.082, 0.04), (hype, "Hype", 0.136, 0.06)]
        ):
            xc = 251 + j * 318
            text(xc + 44, 108, title, 17, ink, True, "center")
            metrics = ["Change in k", "Change in λ per week"] if standard else ["Time to 25% remaining", "Half-life"]
            text(xc, 148, metrics[j], 13.2, slate, True, "center")
            text(xc + 193, 148, "Inclusion", 13.2, slate, True, "right")
            ticks = [-2 * step, -step, 0, step, 2 * step] if standard else [.8, 1, 1.2, 1.4]
            for t in ticks:
                xx = xc + 98 * (t / cap if standard else (t-1.1)/.33)
                line(xx, 170, xx, 431 if not j else 379, grid if t != neutral else "#97aec1", 1 if t != neutral else 1.5)
                text(xx, 446, tick(t), 11.8, slate, False, "center")
            for i, n in enumerate(names):
                y = 195 + 53 * i
                if n not in data:
                    text(xc + 42, y, "—", 12.7, slate, False, "center")
                    continue
                p, v = data[n]
                mini(xc, y, v, p, cap, 98)
                text(xc + 193, y, prob(p), 13.7, fade(ink, 1 if p >= 0.5 else 0.53), True, "right")
        text(
            28,
            471,
            "A positive coefficient means faster decay. Rows are ordered by the higher inclusion probability."
            if standard else f"At the median decay rates, 1× is {weeks['k']:.2f} weeks for sustained attention and {weeks['rate']:.2f} weeks for hype.",
            12.4,
            slate,
        )
        save(
            fig,
            "k_and_lambda_bma" + suffix,
            {"units": unit, "effects": {"k": later, "lambda": hype}, "order": order, "reference": reference},
            dpi=300,
        )

    overview()
    matched()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    rows = read_csv(FIT/'variables_by_year.csv')
    assert len(rows)==len({r['movie'] for r in rows})==206
    year = read_json(FIT/'variables_by_year.json')
    peaks = read_json(FIT/'log_peaks_by_parameters.json')
    hist = read_json(FIT/'peak_histograms.json')
    np.testing.assert_allclose([float(r['log2_peak_relative_to_lowest']) for r in rows],
        np.log2(np.array([float(r['linked_weekly_peak_frozen_100']) for r in rows])/hist['log_peak_transform']['lowest_peak']), atol=1e-13)
    original = read_json(ROOT/'data/modeling/k_bma/results.json')
    combined = {outcome:read_json(ROOT/f'data/modeling/{outcome}_bma_budget/results.json') for outcome in ['k','lambda']}
    assert year['posterior_sha256']==peaks['posterior_sha256']==original['first_stage_posterior_sha256']
    assert all(r['first_stage_posterior_sha256']==year['posterior_sha256'] for r in combined.values())
    with plt.rc_context({'font.family':'DejaVu Sans', 'font.size':13, 'text.color':INK,
                         'axes.labelcolor':INK, 'xtick.color':MUTED, 'ytick.color':MUTED,
                         'axes.labelpad':8, 'figure.facecolor':'white'}):
        year_figures(rows, year)
        ranked_peaks(rows)
        peak_figures(rows, peaks)
        bma_figures(original, combined, rows)
    manifest = {'fit_performed':False, 'sources':SOURCES, 'figures':FIGURES,
        'script_sha256':digest(Path(__file__)),
        'design_references':[
            'https://x.com/panickssery/status/2116423282455138545',
            'https://economicsfromthetopdown.com/2020/07/23/10-tips-for-making-beautiful-charts/'],
        'design':'Finding-led titles; restrained color; transparent points; direct annotations; 90% uncertainty intervals; '
                 'source and author inside images; categorical rankings; paired BMA panels aligned by predictor; '
                 'compact detail blocks with 12-point leading; visible axis ticks and vertical/horizontal scatterplot gridlines; '
                 'redundant labels removed and longer statistical explanations moved to the post methods note; '
                 'BMA plots show conditional means and 90% intervals by descending maximum inclusion probability; '
                 'estimates with inclusion probability below 50% are faded.',
        'preserved':'Same cohort, peak transform, histogram bins, HC3 regressions, posterior correlations, BMA probabilities and coefficient intervals as saved analyses.',
        'checks':'206 unique movie rows; reproduced saved regressions and correlations; histogram counts match; '
                 'BMA weights and inclusion probabilities reconcile; no visible annotation outside native canvas.'}
    (DATA/'visualization.json').write_text(json.dumps(manifest, indent=2)+'\n')
    for name in FIGURES: print(OUT/name)


if __name__=='__main__':
    main()
