"""Generate Figures 1-4 (600 dpi TIFF/PNG and vector PDF) from analysis outputs.
Usage: python 04_make_figures.py --workdir ./run_v3 --swden-cache ./swden --outdir ./figures
Run after script 03 using the same --workdir. --swden-cache is read locally for 41009w2018.txt.gz (downloaded by script 01 from https://www.ndbc.noaa.gov/data/historical/swden/) for Fig. 1a. Figures are written to --outdir.
"""
import argparse
import gzip
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

TEAL = '#155E63'
BRICK = '#C4452C'
GREY = '#6E6E6E'
LGREY = '#CFCFCF'
XLGREY = '#F2F2F2'
INK = '#1F1F1F'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 8.0,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': INK,
    'ytick.color': INK,
    'axes.edgecolor': '#444444',
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.7,
    'ytick.major.width': 0.7,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

def clean_ax(ax, top=False, right=False):
    ax.spines['top'].set_visible(top)
    ax.spines['right'].set_visible(right)

def save_all(fig, out_dir, stem):
    for ext, kw in [('png', {'dpi': 600}), ('tif', {'dpi': 600, 'pil_kwargs': {'compression': 'tiff_lzw'}}), ('pdf', {})]:
        fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'), bbox_inches='tight', facecolor='white', **kw)
    plt.close(fig)

def panel_tag(ax, tag, dx=-0.12, dy=1.05):
    ax.text(dx, dy, tag, transform=ax.transAxes, fontsize=10, fontweight='bold', color=INK, va='top', ha='left')

def fig1(args, R, out_dir):
    import importlib.util
    spec = importlib.util.spec_from_file_location('m01', os.path.join(os.path.dirname(os.path.abspath(__file__)), '01_integrate_swden.py'))
    m01 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m01)

    cands = []
    pfile = os.path.join(args.swden_cache, '41009w2018.txt.gz')
    with gzip.open(pfile, 'rt') as fh:
        for ln in fh:
            tk = ln.split()
            if len(tk) != 52 or not tk[4].isdigit():
                continue
            try:
                yy, mm = int(tk[0]), int(tk[1])
                e = np.array(tk[5:], dtype=float)
            except Exception:
                continue
            if yy != 2018 or mm != 4 or e.min() < 0 or e.max() > 90:
                continue
            hs = 4.0 * math.sqrt(float(np.sum(e[1:] * m01.WPM_BW)))
            if hs > 0.2:
                cands.append((hs, e))
    assert len(cands) > 100, f'Unexpectedly few WPM spectra for 41009 2018-04: {len(cands)}'
    hs_arr = np.array([c[0] for c in cands])
    hs_med = float(np.median(hs_arr))
    rep_hs, rep_e = min(cands, key=lambda t: abs(t[0] - hs_med))

    meta = {'fig1_station': '41009', 'fig1_month': '2018-04', 'fig1_n_valid_spectra': int(len(cands)),
            'fig1_month_median_hs_m': hs_med, 'fig1_rep_hs_m': float(rep_hs)}

    fig = plt.figure(figsize=(7.2, 7.0))
    gs = GridSpec(3, 2, height_ratios=[2.30, 0.86, 2.95], width_ratios=[1.0, 1.08], hspace=0.68, wspace=0.34, figure=fig)

    ax_s = fig.add_subplot(gs[0, :])
    ax_b1 = fig.add_subplot(gs[1, :], sharex=ax_s)
    f_all = m01.WPM_F_ALL
    f_dense = np.linspace(0.02, 0.485, 900)
    e_dense = np.interp(f_dense, f_all, rep_e)
    ymax = float(rep_e.max()) * 1.26
    ax_s.axvspan(0.035, 0.395, color=TEAL, alpha=0.07, zorder=0)
    ax_s.axvline(0.035, color=TEAL, ls='--', lw=0.9, zorder=3)
    ax_s.axvline(0.395, color=TEAL, ls='--', lw=0.9, zorder=3)
    ax_s.plot(f_dense, e_dense, color=TEAL, lw=1.8, zorder=4)
    ax_s.plot(f_all, rep_e, linestyle='none', marker='o', ms=2.6, mfc='white', mec=TEAL, mew=0.8, zorder=5)
    ax_s.set_xlim(0.015, 0.50)
    ax_s.set_ylim(0, ymax)
    ax_s.text(0.215, ymax * 0.94, 'Common reference domain [0.035, 0.395] Hz', ha='center', va='top', fontsize=7.5, color=TEAL, fontweight='bold')
    ax_s.text(0.494, ymax * 0.80, 'Above-domain tail\n(0.405–0.485 Hz)\nexcluded by M3', ha='right', va='top', fontsize=6.9, color=BRICK, linespacing=1.25)
    ax_s.set_ylabel('Spectral energy (m$^2$ Hz$^{-1}$)')
    ax_s.tick_params(labelbottom=False)
    clean_ax(ax_s)
    panel_tag(ax_s, '(a)', dx=-0.08, dy=1.08)
    _pos_b1 = ax_b1.get_position()
    ax_b1.set_position([_pos_b1.x0, _pos_b1.y0 + 0.024, _pos_b1.width, _pos_b1.height])

    ax_b1.set_ylim(-0.08, 2.25)
    old_f = np.round(np.arange(0.03, 0.4001, 0.01), 4)
    ax_b1.text(0.03, 2.02, 'Legacy grid: 38 bins, 0.030–0.400 Hz (0.01 Hz spacing)', va='center', ha='left', fontsize=7.0, color=INK)
    ax_b1.vlines(old_f, 1.38, 1.76, color=GREY, lw=1.1)
    ax_b1.text(0.03, 1.10, 'WPM grid: 47 bins, 0.020–0.485 Hz (0.020 Hz noise band excluded in M1)', va='center', ha='left', fontsize=6.8, color=TEAL, fontweight='bold')
    ax_b1.vlines(f_all, 0.12, 0.55, color=TEAL, lw=1.0)
    ax_b1.set_yticks([])
    ax_b1.spines['left'].set_visible(False)
    ax_b1.spines['top'].set_visible(False)
    ax_b1.spines['right'].set_visible(False)
    ax_b1.set_xticks([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
    ax_b1.set_xticklabels([f'{v:.2f}' for v in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]], fontsize=7.0)
    ax_b1.set_xlabel('Frequency (Hz)', fontsize=8.0)

    ax_b = fig.add_subplot(gs[2, 0])
    df = pd.read_parquet(os.path.join(R, 'monthly_spectral.parquet'), columns=['year', 'frac_wpm'])
    gy = df.groupby('year')['frac_wpm'].mean()
    yrs = np.array(sorted(gy.index.values))
    ym = np.array([gy.loc[y] for y in yrs]) * 100.0
    ax_b.fill_between(yrs, 0, ym, color=TEAL, alpha=0.08, lw=0)
    ax_b.axvspan(2005, 2012, color=BRICK, alpha=0.06, lw=0)
    ax_b.plot(yrs, ym, color=TEAL, lw=2.0, zorder=4)
    ax_b.set_ylim(-4, 118)
    ax_b.set_xlim(1996, 2024)
    ax_b.set_xticks([1996, 2003, 2010, 2017, 2024])
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel('Year')
    ax_b.set_ylabel('WPM months (%)')
    ax_b.text(1999.8, 32, 'Legacy grid', ha='center', va='center', fontsize=7.0, color=GREY)
    ax_b.text(2008.5, 24, 'Phased fleet\nconversion', ha='center', va='center', fontsize=6.8, color=BRICK, linespacing=1.2)
    ax_b.text(2019.0, 82, 'Fixed WPM grid', ha='center', va='center', fontsize=7.2, color=TEAL, fontweight='bold')
    clean_ax(ax_b)
    panel_tag(ax_b, '(b)', dx=-0.21, dy=1.06)

    ax_f = fig.add_subplot(gs[2, 1])
    fl = json.load(open(os.path.join(R, 'integration_flow.json')))
    assert fl['n_hours_valid_param'] <= fl['n_hours_total']
    assert fl['sum_n_hours_in_monthly_panel'] == fl['n_hours_used_in_months']
    assert fl['n_hours_valid_param'] - fl['sum_n_hours_in_monthly_panel'] == fl['n_hours_excluded_by_month_lt10h_threshold']
    stages = [
        ('Valid-token, valid-time rows', fl['n_raw_data_rows_sum_by_token_class'], '#DCEEEF', INK),
        ('QC-pass rows', fl['n_qc_pass_rows'], '#B9DCDD', INK),
        ('Unique timestamps', fl['n_unique_ts'], '#8CC3C5', INK),
        ('Integer hours', fl['n_hours_total'], '#6BAEB0', INK),
        ('Complete-parameter hours', fl['n_hours_valid_param'], TEAL, 'white'),
        ('Panel hours (≥10 h/mo)', fl['sum_n_hours_in_monthly_panel'], '#0E484C', 'white'),
    ]
    ax_f.set_xlim(0, 1)
    ax_f.set_ylim(-0.88, 5.72)
    x_num = 0.065
    for i, (lbl, val, bgc, fgc) in enumerate(stages):
        y = 5.02 - i * 0.92
        if i < len(stages) - 1:
            ax_f.annotate('', xy=(x_num, y - 0.69), xytext=(x_num, y - 0.23),
                          arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.15, shrinkA=0, shrinkB=0), zorder=2)
        ax_f.scatter([x_num], [y], s=132, marker='o', color=bgc, edgecolors='none', zorder=3)
        ax_f.text(x_num, y, str(i + 1), ha='center', va='center', fontsize=7.3, fontweight='bold', color=fgc, zorder=4)
        ax_f.text(0.128, y, lbl, ha='left', va='center', fontsize=6.9, color=INK, fontweight='bold' if i == 5 else 'normal')
        ax_f.text(0.995, y, f'{int(val):,}', ha='right', va='center', fontsize=6.9, color=TEAL if i < 4 else INK, fontweight='bold')
    ax_f.text(0.5, -0.33, 'Stages 1–3: data rows; Stages 4–6: integer hours', ha='center', va='center', fontsize=6.5, color=GREY)
    ax_f.axis('off')
    ax_f.text(-0.03, 1.03, '(c)', transform=ax_f.transAxes, fontsize=10, fontweight='bold', color=INK, va='top', ha='left')

    meta['fig3a_display_percentiles'] = [0.5, 99.5]
    json.dump(meta, open(os.path.join(R, 'figure_meta.json'), 'w'), indent=2)
    save_all(fig, out_dir, 'Figure_1')

def fig2(R, out_dir):
    S = json.load(open(os.path.join(R, 'master_stats.json')))
    dec = S['method_operator_decomposition']
    params = [('period_t02', '$T_{m02}$'), ('steepness', 'Steepness $s$'), ('hs', '$H_s$'), ('power', 'Wave power proxy')]
    codes = ['M1', 'M2a', 'M2b', 'M3']

    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.75))
    plt.subplots_adjust(hspace=0.78, wspace=0.36, top=0.86, bottom=0.10, left=0.08, right=0.99)

    for x0, mk, col, txt in [(0.08, 'o', TEAL, 'Pure legacy level offset'),
                             (0.37, 'D', BRICK, 'Pure WPM level offset'),
                             (0.68, 'o', GREY, 'M3 reference')]:
        fig.text(x0, 0.975, '●' if mk == 'o' else '◆', color=col, fontsize=8.5, va='center', ha='left')
        fig.text(x0 + 0.022, 0.975, txt, color=INK, fontsize=7.4, va='center', ha='left')

    for j, (pk, plabel) in enumerate(params):
        ax_top = axes[0, j]
        for i, cd in enumerate(codes):
            lo = dec[cd][pk]['legacy_level_pct']
            lo_ci = dec[cd][pk]['legacy_level_ci95']
            ln = dec[cd][pk]['wpm_level_pct']
            ln_ci = dec[cd][pk]['wpm_level_ci95']
            ax_top.plot([i, i], [lo, ln], color=LGREY, lw=0.9, zorder=1)
            ax_top.errorbar(i - 0.08, lo, yerr=[[lo - lo_ci[0]], [lo_ci[1] - lo]], fmt='o', color=TEAL, ms=4.2, capsize=2, elinewidth=0.85, zorder=4)
            ax_top.errorbar(i + 0.08, ln, yerr=[[ln - ln_ci[0]], [ln_ci[1] - ln]], fmt='D', color=BRICK, ms=3.5, capsize=2, elinewidth=0.85, zorder=4)
        ax_top.axhline(0, color=GREY, ls='--', lw=0.8, zorder=2)
        ax_top.set_xticks(range(4))
        ax_top.set_xticklabels(codes, fontsize=7.5)
        ax_top.set_xlim(-0.5, 3.5)
        ax_top.set_title(plabel, fontsize=9.2, fontweight='bold', pad=7)
        clean_ax(ax_top)
        if j == 0:
            ax_top.set_ylabel('Level offset vs. M3 (%)')

        vals_hi, vals_lo = [], []
        for cd in codes:
            vals_hi.extend(dec[cd][pk]['legacy_level_ci95'])
            vals_hi.extend(dec[cd][pk]['wpm_level_ci95'])
            vals_lo.extend(dec[cd][pk]['legacy_level_ci95'])
            vals_lo.extend(dec[cd][pk]['wpm_level_ci95'])
        lo_lim, hi_lim = min(vals_lo + [0.0]), max(vals_hi + [0.0])
        span = max(hi_lim - lo_lim, 0.6)
        ax_top.set_ylim(lo_lim - 0.36 * span, hi_lim + (0.36 * span if j in (0, 1) else 0.18 * span))

        if j == 0:

            ax_top.text(0.28, lo_lim - 0.13 * span, 'WPM: M2a = M1', ha='center', va='top', fontsize=5.9, color=BRICK)
        elif j == 1:

            ax_top.text(0.5, hi_lim + 0.06 * span, 'WPM: M2a = M1', ha='center', va='bottom', fontsize=6.2, color=BRICK)
        if j in (0, 1):
            m2bl = dec['M2b'][pk]['legacy_level_pct']

            ax_top.text(2.22, lo_lim - 0.13 * span, 'M2b levels align', ha='center', va='top', fontsize=5.9, color=GREY)

    panel_tag(axes[0, 0], '(a)', dx=-0.24, dy=1.20)

    for j, (pk, plabel) in enumerate(params):
        ax = axes[1, j]
        for x, cd in zip([0, 1, 2], ['M1', 'M2a', 'M2b']):
            b = dec[cd][pk]['twfe_increment_pct']
            ci = dec[cd][pk]['twfe_ci95_pct']
            col = TEAL if cd == 'M1' else (BRICK if cd == 'M2a' else GREY)
            ax.errorbar(x, b, yerr=[[b - ci[0]], [ci[1] - b]], fmt='o', color=col,
                        ms=4.8, capsize=2.8, elinewidth=1.0, zorder=4)
        ax.axhline(0, color=GREY, ls='--', lw=0.8)
        ax.plot(3, 0, 'o', color=LGREY, ms=4.5, zorder=3)
        ax.text(3, 0.0, '0', ha='center', va='center', fontsize=6.5, color=GREY,
                bbox=dict(facecolor='white', edgecolor='none', pad=0.6), zorder=5)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(codes, fontsize=7.5)
        ax.set_xlim(-0.75, 3.6)
        clean_ax(ax)
        if j == 0:
            ax.set_ylabel('TWFE increment (%)')
        all_ci = [v for cd in ['M1', 'M2a', 'M2b'] for v in dec[cd][pk]['twfe_ci95_pct']]
        lo_lim, hi_lim = min(all_ci + [0.0]), max(all_ci + [0.0])
        span = max(hi_lim - lo_lim, 0.5)
        ax.set_ylim(lo_lim - 0.30 * span, hi_lim + 0.30 * span)
        b1 = dec['M1'][pk]['twfe_increment_pct']
        ci1 = dec['M1'][pk]['twfe_ci95_pct']
        if b1 < 0:
            ax.text(0.0, ci1[0] - 0.06 * span, f'{b1:+.2f}%', ha='center', va='top', fontsize=7.0, fontweight='bold', color=TEAL)
        else:
            ax.text(0.0, ci1[1] + 0.06 * span, f'{b1:+.2f}%', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=TEAL)
    panel_tag(axes[1, 0], '(b)', dx=-0.24, dy=1.16)

    save_all(fig, out_dir, 'Figure_2')

def fig3(R, out_dir):
    M = json.load(open(os.path.join(R, 'mechanism_stats.json')))
    pts = pd.read_csv(os.path.join(R, 'tail_identity_points_20000.csv'))
    meta_p = os.path.join(R, 'figure_meta.json')
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {'fig3a_display_percentiles': [0.5, 99.5]}

    fig = plt.figure(figsize=(7.4, 3.10))
    gs = GridSpec(1, 3, width_ratios=[1.16, 0.94, 1.12], wspace=0.44, left=0.075, right=0.992, top=0.90, bottom=0.17, figure=fig)

    ax = fig.add_subplot(gs[0, 0])
    pts = pts.dropna(subset=['phi_m2_hf', 'g_t_pct', 'x2_op', 'x0_op'])
    phi = pts['phi_m2_hf'].values * 100.0
    yb = pts['g_t_pct'].values
    x_hi = float(np.percentile(phi, 99.5))
    y_lo, y_hi = float(np.percentile(yb, 0.5)), float(np.percentile(yb, 99.5))
    msk = (phi >= 0) & (phi <= x_hi) & (yb >= y_lo) & (yb <= y_hi)
    ax.scatter(phi[msk], yb[msk], s=3.8, color=LGREY, alpha=0.5, edgecolors='none', rasterized=True, zorder=2)

    edges = np.linspace(0.0, x_hi, 13)
    mx, mym, myex = [], [], []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        mb = (phi >= b0) & (phi < b1)
        if mb.sum() < 25:
            continue
        mx.append(phi[mb].mean())
        mym.append(yb[mb].mean())
        x0m = pts['x0_op'].values[mb].mean()
        x2m = pts['x2_op'].values[mb].mean()
        myex.append(100.0 * (math.exp(0.5 * math.log((1.0 - x2m) / (1.0 - x0m))) - 1.0))
    ax.plot(mx, mym, color=TEAL, lw=1.9, marker='o', ms=3.0, zorder=5)
    ax.plot(mx, myex, color=BRICK, lw=1.3, ls='--', zorder=6)

    xr = ax.get_xlim()
    ax.set_xlim(-0.3, x_hi * 1.02)
    ax.set_ylim(y_lo - 0.05 * (y_hi - y_lo), y_hi + 0.05 * (y_hi - y_lo))
    ax.plot([0.44, 0.51], [0.95, 0.95], color=TEAL, lw=1.9, marker='o', ms=2.8, transform=ax.transAxes, clip_on=False, zorder=8)
    ax.text(0.525, 0.95, 'Binned mean', transform=ax.transAxes, va='center', ha='left', fontsize=6.4, color=INK)
    ax.plot([0.44, 0.51], [0.86, 0.86], color=BRICK, lw=1.3, ls='--', transform=ax.transAxes, clip_on=False, zorder=8)
    ax.text(0.525, 0.86, 'Exact identity', transform=ax.transAxes, va='center', ha='left', fontsize=6.4, color=INK)

    uni_r2 = M['univariate_hf_tail_regression_cluster_station_year']['r_squared']
    ax.text(0.04, 0.05, f'Full sample: N = {int(M["n_hourly_spectra"]):,} h\nTail-share regression $R^2$ = {uni_r2:.3f}',
            transform=ax.transAxes, va='bottom', ha='left', fontsize=6.4, color=INK, linespacing=1.3)
    ax.set_xlabel('Tail $m_2$ share (%)', fontsize=7.8)
    ax.set_ylabel('Native $T_{m02}$ offset vs. M3 (%)', fontsize=7.8)
    clean_ax(ax)
    panel_tag(ax, '(a)', dx=-0.21, dy=1.08)

    ax2 = fig.add_subplot(gs[0, 1])
    ch = M['chain_decomposition_of_log_period_ratio']
    vals_b = [ch['domain_component_mean_pct'], ch['quadrature_component_mean_pct'], ch['total_mean_log_correction_pct']]
    ylabs_b = ['Domain\ntruncation', 'Within-domain\nquadrature', 'Total\ncorrection']
    ypos_b = [2, 1, 0]
    ax2.axvline(0.0, color=GREY, ls='--', lw=0.8, zorder=1)
    for yp, vb, col in zip(ypos_b, vals_b, [TEAL, BRICK, INK]):
        ax2.hlines(yp, 0.0, vb, color=col, lw=2.4, zorder=3)
        ax2.plot(vb, yp, 'o', color=col, ms=7, zorder=4)

        ax2.text(max(vb, 0.0) + 0.24, yp, f'{vb:+.3f}', ha='left', va='center', fontsize=7.2, fontweight='bold', color=col)
    ax2.set_yticks(ypos_b)
    ax2.set_yticklabels(ylabs_b, fontsize=7.2)
    ax2.set_ylim(-0.6, 2.6)
    ax2.set_xlim(-0.45, 4.65)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel('Log-correction (log-% units)', fontsize=7.6)
    clean_ax(ax2)
    ax2.spines['left'].set_visible(False)
    ax2.tick_params(axis='y', length=0)
    panel_tag(ax2, '(b)', dx=-0.33, dy=1.08)

    ax3 = fig.add_subplot(gs[0, 2])
    dft = pd.read_csv(os.path.join(R, 'tail_drift_vs_operator_trend_by_station.csv'))
    xv = dft['phi_hf_pp_sl_dec'].values
    yv = dft['diff_t_sl'].values
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    ax3.scatter(xv, yv, s=12, color=GREY, alpha=0.45, edgecolors='none', zorder=3)
    from scipy import stats as sps
    lr = sps.linregress(xv, yv)
    xs = np.linspace(xv.min(), xv.max(), 100)
    yhat = lr.intercept + lr.slope * xs
    n_c = len(xv)
    xbar = xv.mean()
    s_err = np.sqrt(np.sum((yv - (lr.intercept + lr.slope * xv)) ** 2) / (n_c - 2))
    ci_band = sps.t.ppf(0.975, n_c - 2) * s_err * np.sqrt(1.0 / n_c + (xs - xbar) ** 2 / np.sum((xv - xbar) ** 2))
    ax3.fill_between(xs, yhat - ci_band, yhat + ci_band, color=TEAL, alpha=0.12, lw=0, zorder=1)
    ax3.plot(xs, yhat, color=TEAL, lw=1.8, zorder=4)
    ax3.axhline(0, color=GREY, ls=':', lw=0.8, zorder=2)
    ax3.axvline(0, color=GREY, ls=':', lw=0.8, zorder=2)
    yspan = yv.max() - yv.min()
    ax3.set_ylim(yv.min() - 0.12 * yspan, yv.max() + 0.10 * yspan)
    ax3.text(0.04, 0.05, f'n = {n_c} stations\n$r$ = {lr.rvalue:.3f} (P < 0.001)',
             transform=ax3.transAxes, va='bottom', ha='left', fontsize=6.8, color=INK, linespacing=1.35, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.8))
    ax3.set_xlabel('Tail share trend (pp per decade)', fontsize=7.6)
    ax3.set_ylabel('Δln($T_n$/$T_c$) trend (% per decade)', fontsize=7.4)
    clean_ax(ax3)
    panel_tag(ax3, '(c)', dx=-0.30, dy=1.08)

    save_all(fig, out_dir, 'Figure_3')

def fig4(R, out_dir):
    S = json.load(open(os.path.join(R, 'master_stats.json')))
    fig = plt.figure(figsize=(7.2, 5.6))
    gs = GridSpec(2, 2, hspace=0.56, wspace=0.32, top=0.95, bottom=0.10, left=0.08, right=0.99, figure=fig)

    ax = fig.add_subplot(gs[0, 0])
    hc = pd.read_csv(os.path.join(R, 'hourly_apd_crosscheck_sample.csv'))
    hcs = json.load(open(os.path.join(R, 'hourly_apd_crosscheck_summary.json')))
    styles = [
        ('52-token WPM', 'o', TEAL, '52-token WPM'),
        ('51-token WPM', '^', GREY, '51-token WPM'),
        ('43-token Legacy', 'D', BRICK, '43-token Legacy'),
    ]
    for fgrp, mk, col, _ in styles:
        sub = hc[hc['format_group'] == fgrp]
        if len(sub):
            ax.scatter(sub['ap'], sub['t02'], s=7, marker=mk, color=col, alpha=0.40, edgecolors='none', zorder=3)
    lims = [2.0, 17.5]
    ax.plot(lims, lims, color=INK, ls='--', lw=0.8, zorder=2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Official NDBC average period (s)', fontsize=7.8)
    ax.set_ylabel('Tm02 from spectra (s)', fontsize=7.8)
    y0 = 0.96
    for i, (fgrp, mk, col, lbl) in enumerate(styles):
        h0 = next((x for x in hcs if x['format_group'] == fgrp), None)
        if h0:
            ax.text(0.03, y0 - i * 0.112, f'{lbl} (n = {h0["n_matched_hours"]:,})', transform=ax.transAxes,
                    fontsize=6.4, fontweight='bold', color=col, va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.5))
            ax.text(0.03, y0 - i * 0.112 - 0.048, f'r = {h0["r"]:.5f}, MAD = {h0["median_abs_diff_s"]:.3f} s', transform=ax.transAxes,
                    fontsize=6.1, color=INK, va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=0.5))
    clean_ax(ax)
    panel_tag(ax, '(a)', dx=-0.18, dy=1.08)

    ax2 = fig.add_subplot(gs[0, 1])
    d45 = pd.read_csv(os.path.join(R, 'daily_45001_201611.csv'))
    b45 = S['official_apd_benchmark']['buoy_45001_nov2016_daily']
    mxd = int(b45['max_abs_diff_date'].split('-')[-1])
    ax2.axvline(mxd, color=LGREY, ls=':', lw=1.0, zorder=1)
    ax2.plot(d45['day'], d45['t02_integrated_s'], '-o', color=TEAL, lw=1.5, ms=2.8, zorder=4)
    ax2.plot(d45['day'], d45['ap_official_s'], '--s', color=BRICK, lw=1.3, ms=2.4, zorder=4)
    ax2.set_xlim(0, 31.5)
    ax2.set_ylim(2.5, 21.0)
    ax2.set_yticks([4, 6, 8, 10, 12, 14, 16])

    ax2.plot([0.05, 0.12], [0.955, 0.955], '-o', color=TEAL, lw=1.5, ms=2.8, transform=ax2.transAxes, clip_on=False)
    ax2.text(0.14, 0.955, 'Direct integration (solid)', transform=ax2.transAxes, va='center', ha='left', fontsize=6.8, color=INK)
    ax2.plot([0.60, 0.67], [0.955, 0.955], '--s', color=BRICK, lw=1.3, ms=2.5, transform=ax2.transAxes, clip_on=False)
    ax2.text(0.69, 0.955, 'Published APD', transform=ax2.transAxes, va='center', ha='left', fontsize=6.8, color=INK)
    ax2.text(0.05, 0.865, 'Station 45001, Nov 2016', transform=ax2.transAxes, va='center', ha='left', fontsize=7.0, fontweight='bold', color=TEAL)
    ax2.annotate(f"Max difference: {b45['max_abs_diff_s']:.2f} s\n({b45['max_abs_diff_integrated_s']:.2f} vs. {b45['max_abs_diff_official_s']:.2f} s, 8 Nov)",
                 xy=(mxd, b45['max_abs_diff_official_s']), xytext=(0.44, 0.22), textcoords='axes fraction',
                 fontsize=6.6, color=INK, ha='left', va='center', linespacing=1.3,
                 bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=1.2),
                 arrowprops=dict(arrowstyle='->', color=GREY, lw=0.8, connectionstyle='arc3,rad=-0.12'), zorder=8)
    ax2.set_xlabel('Day of November 2016', fontsize=7.8)
    ax2.set_ylabel('Mean wave period (s)', fontsize=7.8)
    clean_ax(ax2)
    panel_tag(ax2, '(b)', dx=-0.18, dy=1.08)

    ax3 = fig.add_subplot(gs[1, 0])
    eng = S['engineering_propagation']
    metrics = [
        ('Tm02 offset', 'operator_offset_pct'),
        ('Deep-water L0', 'L0_rel_err_pct'),
        ('Wavelength at 100 m', 'L_h100_rel_err_pct'),
        ('Shoaled Hs at 10 m', 'shoaled_Hs_h10_rel_err_pct'),
        ('Iribarren ξ (tan α = 0.05)', 'iribarren_xi_rel_err_pct'),
    ]
    ypos = np.arange(len(metrics))[::-1]
    cols3 = [TEAL, GREY, BRICK]
    mks3 = ['o', 's', '^']
    lbl3 = ['Median (q50)', 'Mean', 'High-tail (q05)']
    for mi, (mlbl, k) in enumerate(metrics):
        y = ypos[mi]
        vals = [e[k] for e in eng]
        ax3.plot([min(vals), max(vals)], [y, y], color=LGREY, lw=1.0, zorder=1)
        for vi, (v, c, mk) in enumerate(zip(vals, cols3, mks3)):
            ax3.scatter(v, y + (1 - vi) * 0.11, s=26 if vi == 0 else 22, marker=mk, color=c, zorder=4)
    ax3.axvline(0, color=GREY, ls='--', lw=0.8)
    ax3.set_yticks(ypos)
    ax3.set_yticklabels([m[0] for m in metrics], fontsize=7.0)
    ax3.set_xlim(-16.2, 1.2)
    ax3.set_ylim(-0.6, 4.6)
    ax3.set_xlabel('Change relative to reference conditions (%)', fontsize=7.6)
    ax3.spines['left'].set_visible(False)
    ax3.tick_params(axis='y', length=0)
    clean_ax(ax3)
    for i, (lb, c, mk) in enumerate(zip(lbl3, cols3, mks3)):
        xk = 0.04 + i * 0.32
        ax3.scatter([xk], [1.10], transform=ax3.transAxes, marker=mk, color=c, s=24, clip_on=False, zorder=6)
        ax3.text(xk + 0.035, 1.10, lb, transform=ax3.transAxes, color=INK, fontsize=6.5, va='center', ha='left')
    panel_tag(ax3, '(c)', dx=-0.34, dy=1.10)

    ax4 = fig.add_subplot(gs[1, 1])
    df_tr = pd.read_csv(os.path.join(R, 'pure_wpm_internal_trends.csv'))
    cols_plot = [('t_n_sl', '$T_{m02}$\n(native)'), ('t_c_sl', '$T_{m02}$\n(M3 ref.)'), ('s_n_sl', 'Steepness\n(native)'), ('s_c_sl', 'Steepness\n(M3 ref.)')]
    all_v = np.concatenate([df_tr[c[0]].dropna().values for c in cols_plot])
    vmin, vmax = float(np.min(all_v)), float(np.max(all_v))
    vpad = 0.06 * (vmax - vmin)
    for i, (ck, clb) in enumerate(cols_plot):
        v = df_tr[ck].dropna().values
        np.random.seed(100 + i)
        xj = i + np.random.uniform(-0.17, 0.17, size=len(v))
        ax4.scatter(xj, v, s=10, color=LGREY, alpha=0.75, edgecolors='none', zorder=2)
        med = float(np.median(v))
        mc_col = TEAL if i % 2 == 0 else BRICK
        ax4.plot([i - 0.29, i + 0.29], [med, med], color=mc_col, lw=2.4, zorder=5)
        ax4.text(i, med + 0.55, f'median\n{med:+.2f}', ha='center', va='bottom', fontsize=6.6, fontweight='bold', color=mc_col,
                 linespacing=1.15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.88, pad=0.8), zorder=6)
    ax4.axhline(0, color=GREY, ls='--', lw=0.8, zorder=1)
    ax4.set_xticks(range(4))
    ax4.set_xticklabels([c[1] for c in cols_plot], fontsize=6.8)
    ax4.set_xlim(-0.55, 3.55)
    ax4.set_ylim(vmin - vpad, vmax + vpad)
    ax4.set_ylabel('Trend (% per decade)', fontsize=7.6)
    clean_ax(ax4)
    panel_tag(ax4, '(d)', dx=-0.24, dy=1.08)

    save_all(fig, out_dir, 'Figure_4')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--swden-cache', required=True)
    ap.add_argument('--outdir', default='')
    args = ap.parse_args()
    R = os.path.join(args.workdir, 'results')
    out_dir = args.outdir or os.path.join(R, 'figures')
    os.makedirs(out_dir, exist_ok=True)
    fig1(args, R, out_dir)
    print('Figure_1 saved', flush=True)
    fig2(R, out_dir)
    print('Figure_2 saved', flush=True)
    fig3(R, out_dir)
    print('Figure_3 saved', flush=True)
    fig4(R, out_dir)
    print('Figure_4 saved', flush=True)

if __name__ == '__main__':
    main()
