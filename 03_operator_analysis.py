"""Run TWFE operator models, decomposition, sensitivities, and official APD cross-checks.
Usage: python 03_operator_analysis.py --workdir ./run_v3 --swden-cache ./swden --coords-csv stations_93_coords.csv --query-cache ./query_cache
Run after scripts 01 and 02 with the repository query_cache/ folder available via --query-cache (or at <workdir>/results/query_cache/). Missing hourly stdmet caches are fetched from https://www.ndbc.noaa.gov/data/historical/stdmet/ when online. Writes master_stats.json and all manuscript tables under <workdir>/results/.
"""
import argparse
import csv
import gzip
import importlib.util
import io
import json
import math
import os
import urllib.parse
import urllib.request
import requests

import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.path import Path as MplPath
from scipy import optimize, sparse, stats
from scipy.sparse.linalg import splu

G = 9.80665
RHO = 1025.0
CF_KWM = RHO * G * G / (64.0 * math.pi) / 1000.0

def wilx(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(stats.wilcoxon(v).pvalue) if len(v) else float('nan')

def boot_ci(v, rng, B=2000, stat='median'):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float('nan'), float('nan')]
    arr = rng.choice(v, size=(B, len(v)), replace=True)
    vals = np.median(arr, axis=1) if stat == 'median' else np.mean(arr, axis=1)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

def air_properties(T, h):
    w = 2.0 * math.pi / T
    k = optimize.brentq(lambda kk: G * kk * math.tanh(kk * h) - w * w, 1e-6, 10.0)
    L = 2.0 * math.pi / k
    n = 0.5 * (1.0 + 2.0 * k * h / math.sinh(2.0 * k * h))
    return L, n * L / T

def build_nuisance(st_codes, m_codes, Gs, Gm):
    n = len(st_codes)
    ms = st_codes > 0
    mm = m_codes > 0
    X1 = sparse.csr_matrix((np.ones(ms.sum()), (np.where(ms)[0], st_codes[ms] - 1)), shape=(n, Gs - 1))
    X2 = sparse.csr_matrix((np.ones(mm.sum()), (np.where(mm)[0], m_codes[mm] - 1)), shape=(n, Gm - 1))
    Xn = sparse.hstack([X1, X2, sparse.csr_matrix(np.ones((n, 1)))], format='csc')
    lu = splu(Xn.T @ Xn.tocsc())
    return Xn, lu

def residualize(v, Xn, lu):
    rhs = np.asarray(Xn.T @ v).ravel()
    coef = lu.solve(rhs)
    return v - Xn @ coef

def twfe_fit(d, yvals, dvals, Xn, lu, Gs, Gm):
    n = len(d)
    dt = residualize(dvals, Xn, lu)
    yt = residualize(yvals, Xn, lu)
    denom = float(dt @ dt)
    b = float((dt @ yt) / denom)
    u = yt - b * dt

    def c_meat(groups):
        df_g = pd.DataFrame({'g': groups, 'v': dt * u})
        sums = df_g.groupby('g')['v'].sum().values
        return len(sums), float(np.sum(sums ** 2))

    ns, ms_ = c_meat(d['station'].values)
    nm, mm_ = c_meat(d['m'].values)
    nu, mu_ = c_meat(np.arange(n))
    adj = lambda g: (g / (g - 1.0)) * ((n - 1.0) / max(n - Xn.shape[1] - 1, 1))
    var_two = max(adj(ns) * ms_ + adj(nm) * mm_ - adj(nu) * mu_, 1e-30) / (denom ** 2)
    se_two = float(np.sqrt(var_two))
    p_two = float(2 * stats.t.sf(abs(b / se_two), df=min(ns, nm) - 1))
    var_s = (adj(ns) * ms_) / (denom ** 2)
    se_s = float(np.sqrt(var_s))
    p_s = float(2 * stats.t.sf(abs(b / se_s), df=ns - 1))
    return {
        'beta_log': b, 'se_log_two_way': se_two,
        'effect_pct': float(100.0 * (np.exp(b) - 1.0)),
        'ci95_pct': [float(100.0 * (np.exp(b - 1.96 * se_two) - 1.0)), float(100.0 * (np.exp(b + 1.96 * se_two) - 1.0))],
        'p_two_way_cluster': p_two, 'p_station_cluster': p_s, 'n_obs': int(n),
        'n_stations': int(Gs), 'n_months': int(Gm),
    }

def twoway_cluster_mean(y, st_arr, m_arr):
    y = np.asarray(y, dtype=np.float64)
    n = len(y)
    mu = float(np.mean(y))

    def meat_sum(g_arr):
        df_g = pd.DataFrame({'g': g_arr, 'u': y - mu})
        s = df_g.groupby('g')['u'].sum().values
        return len(s), float(np.sum(s ** 2))

    gs, ms_ = meat_sum(st_arr)
    gm, mm_ = meat_sum(m_arr)
    gu, mu_ = meat_sum(np.arange(n))
    adj = lambda g: (g / (g - 1.0)) * ((n - 1.0) / max(n - 1.0, 1.0))
    var = max(adj(gs) * ms_ + adj(gm) * mm_ - adj(gu) * mu_, 1e-30) / (n ** 2)
    se = math.sqrt(var)
    tcrit = float(stats.t.ppf(0.975, df=min(gs, gm) - 1))
    return {
        'geometric_mean_offset_pct': float(100.0 * (np.exp(mu) - 1.0)),
        'ci95_pct': [float(100.0 * (np.exp(mu - tcrit * se) - 1.0)), float(100.0 * (np.exp(mu + tcrit * se) - 1.0))],
        'se_log': se, 'n_obs': int(n),
        'n_stations': int(gs), 'n_months': int(gm),
    }

def slope_hac(y_log, yr_idx, month_arr):
    X = np.column_stack([np.ones(len(y_log)), yr_idx - yr_idx.mean()] + [(month_arr == k).astype(float) for k in range(2, 13)])
    beta = np.linalg.lstsq(X, y_log, rcond=None)[0]
    u = y_log - X @ beta
    XtXi = np.linalg.pinv(X.T @ X)
    meat = (X * (u ** 2)[:, None]).T @ X
    for lag in range(1, 13):
        w = 1.0 - lag / 13.0
        gl = (X[lag:] * u[lag:, None]).T @ (X[:-lag] * u[:-lag, None])
        meat += w * (gl + gl.T)
    cov = (len(y_log) / (len(y_log) - X.shape[1])) * (XtXi @ meat @ XtXi)
    sl = float(beta[1] * 100.0 * 10.0)
    se = float(math.sqrt(max(cov[1, 1], 0.0)) * 100.0 * 10.0)
    tcrit = float(stats.t.ppf(0.975, df=len(y_log) - X.shape[1]))
    p = float(2 * stats.t.sf(abs(beta[1] / math.sqrt(max(cov[1, 1], 1e-30))), df=len(y_log) - X.shape[1]))
    ci_l = float(sl - tcrit * se)
    ci_h = float(sl + tcrit * se)
    return sl, se, p, ci_l, ci_h

def load_01(script_dir):
    spec = importlib.util.spec_from_file_location('m01', os.path.join(script_dir, '01_integrate_swden.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

GREAT_LAKES_POLYGONS = [
    [( -92.1, 46.7), (-91.8, 47.6), (-90.0, 48.2), (-87.2, 48.9), (-84.5, 47.2), (-84.3, 46.5), (-86.5, 46.3), (-88.5, 47.0), (-90.8, 46.5)],
    [(-87.8, 45.9), (-86.2, 46.1), (-84.9, 46.0), (-85.5, 45.2), (-84.8, 44.5), (-85.8, 43.6), (-86.4, 42.6), (-87.8, 41.7), (-87.6, 43.3), (-87.0, 44.8), (-86.8, 45.6)],
    [(-84.8, 45.9), (-82.5, 46.1), (-81.6, 45.5), (-82.3, 44.2), (-81.4, 43.2), (-79.8, 43.3), (-80.5, 44.2), (-81.8, 44.8), (-83.5, 45.3)],
    [(-83.4, 42.1), (-81.5, 42.8), (-79.0, 42.9), (-78.8, 42.5), (-80.5, 41.8), (-82.8, 41.4), (-83.3, 41.8)],
    [(-79.8, 43.8), (-78.0, 44.2), (-76.2, 44.1), (-76.3, 43.3), (-78.2, 43.2), (-79.6, 43.3)],
]

def in_great_lakes(lat, lon):
    pt = np.array([[lon, lat]])
    for poly in GREAT_LAKES_POLYGONS:
        if MplPath(poly).contains_point((lon, lat)):
            return True
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--swden-cache', required=True)
    ap.add_argument('--coords-csv', default='')
    ap.add_argument('--query-cache', default='')
    args = ap.parse_args()

    res_dir = os.path.join(args.workdir, 'results')
    tdir = os.path.join(res_dir, 'tables_for_manuscript')
    os.makedirs(tdir, exist_ok=True)
    df = pd.read_parquet(os.path.join(res_dir, 'monthly_spectral.parquet'))
    df['station'] = df['station'].astype(str).str.zfill(5)
    flow = json.load(open(os.path.join(res_dir, 'integration_flow.json')))
    mech = json.load(open(os.path.join(res_dir, 'mechanism_stats.json')))
    df['D'] = (df['frac_wpm'] > 0.5).astype(float)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    mod01 = load_01(script_dir)

    yr_regime = df.groupby('year').agg(
        n_months=('m', 'count'), frac_wpm_mean=('D', 'mean'),
        n_pure_wpm=('D', 'sum'), n_stations=('station', 'nunique')
    ).reset_index()
    yr_regime.to_csv(os.path.join(res_dir, 'yearly_regime_composition.csv'), index=False)

    token_table = pd.DataFrame([
        {'family_code': 'Legacy-38 (4 time fields)', 'token_count': 42, 'time_fields': 4, 'energy_bands': 38, 'frequency_range_Hz': '0.030-0.400 (0.01 Hz spacing)', 'format_class': 'Legacy (non-WPM)', 'data_rows': flow['n_r42']},
        {'family_code': 'Legacy-38 (5 time fields)', 'token_count': 43, 'time_fields': 5, 'energy_bands': 38, 'frequency_range_Hz': '0.030-0.400 (0.01 Hz spacing)', 'format_class': 'Legacy (non-WPM)', 'data_rows': flow['n_r43']},
        {'family_code': 'WPM-47 (4 time fields)', 'token_count': 51, 'time_fields': 4, 'energy_bands': 47, 'frequency_range_Hz': '0.0200-0.4850 (WPM spacing; 46 operational bins)', 'format_class': 'WPM', 'data_rows': flow['n_r51']},
        {'family_code': 'WPM-47 (5 time fields)', 'token_count': 52, 'time_fields': 5, 'energy_bands': 47, 'frequency_range_Hz': '0.0200-0.4850 (WPM spacing; 46 operational bins)', 'format_class': 'WPM', 'data_rows': flow['n_r52_wpm']},
        {'family_code': 'Legacy-48 (4 time fields, 0.03-0.50 Hz)', 'token_count': 52, 'time_fields': 4, 'energy_bands': 48, 'frequency_range_Hz': '0.030-0.500 (0.01 Hz spacing)', 'format_class': 'Legacy (non-WPM extended-band)', 'data_rows': flow['n_r52_ext48']},
    ])
    token_table['share_of_nonheader_rows_pct'] = 100.0 * token_table['data_rows'] / flow['n_raw_data_rows_sum_by_token_class']
    assert int(token_table['data_rows'].sum()) == int(flow['n_raw_data_rows_sum_by_token_class'])
    token_table.to_csv(os.path.join(tdir, 'table_token_formats.csv'), index=False)

    pure = df[(df['frac_wpm'] == 0.0) | (df['frac_wpm'] == 1.0)].copy()
    pure_old = df[df['frac_wpm'] == 0.0]
    pure_new = df[df['frac_wpm'] == 1.0]
    sample_info = {
        'integration_flow': flow,
        'panel_n_rows': int(len(df)),
        'panel_n_stations': int(df['station'].nunique()),
        'panel_n_calendar_months': int(df['m'].nunique()),
        'year_range': [int(df['year'].min()), int(df['year'].max())],
        'strict_zero_frac_wpm_months': int((df['frac_wpm'] == 0.0).sum()),
        'strict_one_frac_wpm_months': int((df['frac_wpm'] == 1.0).sum()),
        'intermediate_frac_wpm_months': int(((df['frac_wpm'] > 0.0) & (df['frac_wpm'] < 1.0)).sum()),
        'D_gt_0p5_months': int((df['D'] == 1).sum()),
        'sum_hourly_spectra_monthly': int(df['n'].sum()),
        'pure_old_months_n_hours': int(pure_old['n'].sum()),
        'pure_new_months_n_hours': int(pure_new['n'].sum()),
        'pure_old_stations': int(pure_old['station'].nunique()),
        'pure_new_stations': int(pure_new['station'].nunique()),
    }

    ratio_map = {'period_t02': 't02', 'steepness': 'sm', 'hs': 'hs', 'power': 'pw'}
    twfe_ratios, twfe_abs, level_offsets = {}, {}, {}
    sc, su = pd.factorize(df['station'])
    mc, mu = pd.factorize(df['m'])
    Xn_all, lu_all = build_nuisance(sc, mc, len(su), len(mu))
    for name, pfx in ratio_map.items():
        r_log = np.log(df[f'{pfx}_n'].values / df[f'{pfx}_c'].values)
        twfe_ratios[name] = twfe_fit(df, r_log, df['D'].values, Xn_all, lu_all, len(su), len(mu))
        twfe_abs[f'{pfx}_n'] = twfe_fit(df, np.log(df[f'{pfx}_n'].values), df['D'].values, Xn_all, lu_all, len(su), len(mu))
        twfe_abs[f'{pfx}_c'] = twfe_fit(df, np.log(df[f'{pfx}_c'].values), df['D'].values, Xn_all, lu_all, len(su), len(mu))
        lo_old = twoway_cluster_mean(np.log(pure_old[f'{pfx}_n'] / pure_old[f'{pfx}_c']), pure_old['station'].values, pure_old['m'].values)
        lo_new = twoway_cluster_mean(np.log(pure_new[f'{pfx}_n'] / pure_new[f'{pfx}_c']), pure_new['station'].values, pure_new['m'].values)
        lo_old['median_offset_pct'] = float(100.0 * (np.median(pure_old[f'{pfx}_n'] / pure_old[f'{pfx}_c']) - 1.0))
        lo_new['median_offset_pct'] = float(100.0 * (np.median(pure_new[f'{pfx}_n'] / pure_new[f'{pfx}_c']) - 1.0))
        level_offsets[name] = {'pure_legacy_period': lo_old, 'pure_wpm_period': lo_new}

    pure['D'] = (pure['frac_wpm'] > 0.5).astype(float)
    scp, sup = pd.factorize(pure['station'])
    mcp, mup = pd.factorize(pure['m'])
    Xnp, lup = build_nuisance(scp, mcp, len(sup), len(mup))
    pure_twfe = {}
    for name, pfx in ratio_map.items():
        pure_twfe[name] = twfe_fit(pure, np.log(pure[f'{pfx}_n'] / pure[f'{pfx}_c']), pure['D'].values, Xnp, lup, len(sup), len(mup))

    t2_rows = []
    label_map = {'period_t02': 'Tm02 (2nd-moment mean period)', 'steepness': 'Spectral steepness s', 'hs': 'Significant wave height Hs', 'power': 'Wave power flux P'}
    for name, pfx in ratio_map.items():
        ft = twfe_ratios[name]
        lo, ln = level_offsets[name]['pure_legacy_period'], level_offsets[name]['pure_wpm_period']
        t2_rows.append({
            'parameter': label_map[name],
            'legacy_level_offset_pct': lo['geometric_mean_offset_pct'],
            'legacy_level_ci_low_pct': lo['ci95_pct'][0], 'legacy_level_ci_high_pct': lo['ci95_pct'][1],
            'wpm_level_offset_pct': ln['geometric_mean_offset_pct'],
            'wpm_level_ci_low_pct': ln['ci95_pct'][0], 'wpm_level_ci_high_pct': ln['ci95_pct'][1],
            'twfe_increment_pct': ft['effect_pct'], 'twfe_ci_low_pct': ft['ci95_pct'][0], 'twfe_ci_high_pct': ft['ci95_pct'][1],
            'twfe_p_two_way': ft['p_two_way_cluster'], 'twfe_se_log': ft['se_log_two_way'],
            'n_obs_full_panel': ft['n_obs'], 'n_pure_legacy_months': lo['n_obs'], 'n_pure_wpm_months': ln['n_obs'],
            'abs_param_twfe_native_pct': twfe_abs[f'{pfx}_n']['effect_pct'],
            'abs_param_twfe_ref_pct': twfe_abs[f'{pfx}_c']['effect_pct'],
        })
    pd.DataFrame(t2_rows).to_csv(os.path.join(tdir, 'table2_levels_and_twfe.csv'), index=False)

    method_map = [
        ('M1', 'Native operational operator', 'n'),
        ('M2a', 'WPM-bin interpolation with official bandwidths', 'a'),
        ('M2b', 'Capped WPM bins (<=0.385 Hz) with free trapezoid', 'b'),
    ]
    mres_rows = []
    method_residual_full = {}
    for mtag, mlabel, sfx in method_map:
        method_residual_full[mtag] = {}
        for pname, pfx in ratio_map.items():
            r_log = np.log(df[f'{pfx}_{sfx}'].values / df[f'{pfx}_c'].values)
            ft = twfe_fit(df, r_log, df['D'].values, Xn_all, lu_all, len(su), len(mu))
            lo = twoway_cluster_mean(np.log(pure_old[f'{pfx}_{sfx}'] / pure_old[f'{pfx}_c']), pure_old['station'].values, pure_old['m'].values)
            ln = twoway_cluster_mean(np.log(pure_new[f'{pfx}_{sfx}'] / pure_new[f'{pfx}_c']), pure_new['station'].values, pure_new['m'].values)
            method_residual_full[mtag][pname] = {
                'legacy_level_pct': lo['geometric_mean_offset_pct'], 'legacy_level_ci95': lo['ci95_pct'],
                'wpm_level_pct': ln['geometric_mean_offset_pct'], 'wpm_level_ci95': ln['ci95_pct'],
                'twfe_increment_pct': ft['effect_pct'], 'twfe_ci95_pct': ft['ci95_pct'], 'twfe_p': ft['p_two_way_cluster'],
            }
            mres_rows.append({
                'operator_code': mtag, 'operator_label': mlabel, 'parameter': label_map[pname],
                'legacy_level_pct': lo['geometric_mean_offset_pct'], 'legacy_level_ci_low': lo['ci95_pct'][0], 'legacy_level_ci_high': lo['ci95_pct'][1],
                'wpm_level_pct': ln['geometric_mean_offset_pct'], 'wpm_level_ci_low': ln['ci95_pct'][0], 'wpm_level_ci_high': ln['ci95_pct'][1],
                'twfe_increment_pct': ft['effect_pct'], 'twfe_ci_low': ft['ci95_pct'][0], 'twfe_ci_high': ft['ci95_pct'][1], 'twfe_p': ft['p_two_way_cluster'],
                'n_obs': ft['n_obs'],
            })
    for pname in ratio_map:
        mres_rows.append({
            'operator_code': 'M3', 'operator_label': 'Fixed common-domain reference operator', 'parameter': label_map[pname],
            'legacy_level_pct': 0.0, 'legacy_level_ci_low': 0.0, 'legacy_level_ci_high': 0.0,
            'wpm_level_pct': 0.0, 'wpm_level_ci_low': 0.0, 'wpm_level_ci_high': 0.0,
            'twfe_increment_pct': 0.0, 'twfe_ci_low': 0.0, 'twfe_ci_high': 0.0, 'twfe_p': None,
            'n_obs': int(len(df)),
        })
        method_residual_full['M3'] = method_residual_full.get('M3', {})
        method_residual_full['M3'][pname] = {
            'legacy_level_pct': 0.0, 'legacy_level_ci95': [0.0, 0.0], 'wpm_level_pct': 0.0, 'wpm_level_ci95': [0.0, 0.0],
            'twfe_increment_pct': 0.0, 'twfe_ci95_pct': [0.0, 0.0], 'twfe_p': None,
            'note': 'Identically zero by construction relative to itself; no hypothesis test applies',
        }
    mres_df = pd.DataFrame(mres_rows)
    mres_df.to_csv(os.path.join(tdir, 'table3_operator_decomposition_all_methods.csv'), index=False)

    for pname, pfx in ratio_map.items():
        m1w = method_residual_full['M1'][pname]['wpm_level_pct']
        m2aw = method_residual_full['M2a'][pname]['wpm_level_pct']
        assert abs(m1w - m2aw) < 1e-9, f'M2a and M1 must be identical in pure WPM months for {pname}: {m1w} vs {m2aw}'
        assert m2aw < 0 if pname == 'period_t02' else True
    assert len(mres_df[mres_df['parameter'] == label_map['period_t02']]) == 4
    assert len(mres_df[mres_df['operator_code'] == 'M1']) == 4

    ref_labels = {
        'c': 'Reference domain [0.035, 0.395] Hz, step 0.001 Hz (primary)',
        'c_hi380': 'Upper limit 0.380 Hz (domain [0.035, 0.380] Hz)',
        'c_hi390': 'Upper limit 0.390 Hz (domain [0.035, 0.390] Hz)',
        'c_hi400': 'Upper limit 0.400 Hz (domain [0.035, 0.400] Hz)',
        'c_lo030': 'Lower limit 0.030 Hz (domain [0.030, 0.395] Hz)',
        'c_step25': 'Coarse quadrature step 0.0025 Hz (domain [0.035, 0.395] Hz)',
    }
    ref_sens_rows = []
    for tag, rlabel in ref_labels.items():
        for pname, pfx in [('period_t02', 't02'), ('steepness', 'sm')]:
            colc = f'{pfx}_{tag}'
            r_log = np.log(df[f'{pfx}_n'].values / df[colc].values)
            ft = twfe_fit(df, r_log, df['D'].values, Xn_all, lu_all, len(su), len(mu))
            lo = twoway_cluster_mean(np.log(pure_old[f'{pfx}_n'] / pure_old[colc]), pure_old['station'].values, pure_old['m'].values)
            ln = twoway_cluster_mean(np.log(pure_new[f'{pfx}_n'] / pure_new[colc]), pure_new['station'].values, pure_new['m'].values)
            ref_sens_rows.append({
                'reference_setting_code': tag, 'reference_setting': rlabel, 'parameter': label_map[pname],
                'legacy_level_pct': lo['geometric_mean_offset_pct'], 'legacy_ci_low': lo['ci95_pct'][0], 'legacy_ci_high': lo['ci95_pct'][1],
                'wpm_level_pct': ln['geometric_mean_offset_pct'], 'wpm_ci_low': ln['ci95_pct'][0], 'wpm_ci_high': ln['ci95_pct'][1],
                'twfe_increment_pct': ft['effect_pct'], 'twfe_ci_low': ft['ci95_pct'][0], 'twfe_ci_high': ft['ci95_pct'][1], 'twfe_p': ft['p_two_way_cluster'],
                'n_obs': ft['n_obs'],
            })
    ref_sens_df = pd.DataFrame(ref_sens_rows)
    ref_sens_df.to_csv(os.path.join(tdir, 'tableS1_reference_domain_sensitivity.csv'), index=False)
    prim_ref_t = ref_sens_df[(ref_sens_df['reference_setting_code'] == 'c') & (ref_sens_df['parameter'] == label_map['period_t02'])].iloc[0]
    all_t_betas = ref_sens_df[ref_sens_df['parameter'] == label_map['period_t02']]['twfe_increment_pct']
    all_s_betas = ref_sens_df[ref_sens_df['parameter'] == label_map['steepness']]['twfe_increment_pct']

    coords_path = args.coords_csv or os.path.join(script_dir, 'stations_93_coords.csv')
    stc = pd.read_csv(coords_path, dtype={'station': str})
    stc['station'] = stc['station'].str.zfill(5)
    stc['is_gl'] = [in_great_lakes(la, lo) for la, lo in zip(stc['lat'], stc['lon'])]
    gl_stations = sorted(stc.loc[stc['is_gl'], 'station'].tolist())
    gl_info = {
        'method': 'Official NDBC station lat/lon tested against polygon basins of Superior, Michigan, Huron, Erie, and Ontario',
        'great_lakes_stations_in_93': gl_stations,
        'great_lakes_station_details': stc[stc['is_gl']][['station', 'name', 'lat', 'lon']].to_dict('records'),
    }
    nogl = df[~df['station'].isin(gl_stations)].reset_index(drop=True).copy()
    scg, sug = pd.factorize(nogl['station'])
    mcg, mug = pd.factorize(nogl['m'])
    Xng, lug = build_nuisance(scg, mcg, len(sug), len(mug))
    no48 = df[df.get('n_ext48_h', pd.Series(0, index=df.index)) == 0].reset_index(drop=True).copy()
    sc48, su48 = pd.factorize(no48['station'])
    mc48, mu48 = pd.factorize(no48['m'])
    Xn48, lu48 = build_nuisance(sc48, mc48, len(su48), len(mu48))
    no48_map = {}
    for name, pfx in ratio_map.items():
        no48_map[name] = twfe_fit(no48, np.log(no48[f'{pfx}_n'] / no48[f'{pfx}_c']), no48['D'].values, Xn48, lu48, len(su48), len(mu48))
    sens_rows = []
    nogl_out = {'n_obs': int(len(nogl)), 'n_stations': int(nogl['station'].nunique()), 'excluded_months': int(len(df) - len(nogl)), 'metrics': {}}
    n48_excl_m = int(len(df) - len(no48))
    for name, pfx in ratio_map.items():
        ft = twfe_fit(nogl, np.log(nogl[f'{pfx}_n'] / nogl[f'{pfx}_c']), nogl['D'].values, Xng, lug, len(sug), len(mug))
        nogl_out['metrics'][name] = ft
        for scen_name, ftt in [
            ('Primary TWFE (all panel months)', twfe_ratios[name]),
            ('Excluding Great Lakes buoys (coordinate-defined)', ft),
            ('Strictly pure-regime months only (frac_wpm in {0,1})', pure_twfe[name]),
            ('Excluding months containing Legacy-48 extended-band hours', no48_map[name]),
        ]:
            sens_rows.append({
                'sensitivity_analysis': scen_name, 'parameter': label_map[name],
                'effect_pct': ftt['effect_pct'], 'ci_low_pct': ftt['ci95_pct'][0], 'ci_high_pct': ftt['ci95_pct'][1],
                'se_log': ftt['se_log_two_way'], 'p_two_way_cluster': ftt['p_two_way_cluster'],
                'n_station_months': int(ftt['n_obs']), 'n_stations': int(ftt['n_stations']), 'n_calendar_months': int(ftt['n_months']),
            })
    pd.DataFrame(sens_rows).to_csv(os.path.join(tdir, 'tableS2_sample_sensitivity.csv'), index=False)

    wpm_era = df[(df['m'] >= '2013-01') & (df['m'] <= '2024-12') & (df['frac_wpm'] >= 0.95)].reset_index(drop=True).copy()

    st_wpm_counts = df[(df['m'] >= '2013-01') & (df['m'] <= '2024-12')].groupby('station')['frac_wpm'].agg(['count', 'min'])
    st_strict = set(st_wpm_counts[(st_wpm_counts['min'] >= 0.95) & (st_wpm_counts['count'] >= 100)].index)
    wpm_era = wpm_era[wpm_era['station'].isin(st_strict)].reset_index(drop=True).copy()

    rng = np.random.default_rng(42)
    sl_rows = []
    for st, g in wpm_era.groupby('station'):
        if len(g) < 100:
            continue
        yr_idx = g['year'].values + (g['month'].values - 1) / 12.0
        mo = g['month'].values
        rec = {'station': st, 'n_months': int(len(g))}
        for tag, col in [('t_n', 't02_n'), ('t_c', 't02_c'), ('s_n', 'sm_n'), ('s_c', 'sm_c'), ('pw_n', 'pw_n'), ('pw_c', 'pw_c'), ('hs_n', 'hs_n'), ('hs_c', 'hs_c')]:
            sl, se, p, cil, cih = slope_hac(np.log(g[col].values), yr_idx, mo)
            rec[f'{tag}_sl'] = sl
            rec[f'{tag}_se'] = se
            rec[f'{tag}_p'] = p
            rec[f'{tag}_ci_low'] = cil
            rec[f'{tag}_ci_high'] = cih
            rec[f'{tag}_sig_pos'] = int(sl > 0 and p < 0.05)
            rec[f'{tag}_sig_neg'] = int(sl < 0 and p < 0.05)
        sl_rows.append(rec)
    sldf = pd.DataFrame(sl_rows)
    sldf['diff_t_sl'] = sldf['t_n_sl'] - sldf['t_c_sl']
    sldf['diff_s_sl'] = sldf['s_n_sl'] - sldf['s_c_sl']
    sldf['diff_pw_sl'] = sldf['pw_n_sl'] - sldf['pw_c_sl']
    sldf['diff_hs_sl'] = sldf['hs_n_sl'] - sldf['hs_c_sl']
    sldf.to_csv(os.path.join(res_dir, 'pure_wpm_internal_trends.csv'), index=False)

    wpm_tr = {
        'n_stations': int(len(sldf)), 'min_months_threshold': 100,
        'window': '2013-01 to 2024-12 (strictly unchanged WPM grid, all months frac_wpm >= 0.95)',
        'n_grid_months_total_per_station_max': 144,
        'great_lakes_stations_in_82_trend_set': sorted([x for x in gl_stations if x in set(sldf['station'])]),
        'great_lakes_explanation_note': 'Checked automatically from pure_wpm_internal_trends.csv; see great_lakes_stations_in_82_trend_set',
        'metrics': {},
    }
    for tag in ['t_n', 't_c', 's_n', 's_c', 'pw_n', 'pw_c', 'hs_n', 'hs_c']:
        v = sldf[f'{tag}_sl'].values
        wpm_tr['metrics'][tag] = {
            'median_sl': float(np.median(v)), 'mean_sl': float(np.mean(v)),
            'median_ci95': boot_ci(v, rng, 2000, 'median'),
            'mean_ci95': boot_ci(v, rng, 2000, 'mean'),
            'n_sig_pos': int(sldf[f'{tag}_sig_pos'].sum()), 'n_sig_neg': int(sldf[f'{tag}_sig_neg'].sum()),
            'wilcoxon_vs0_p': wilx(v),
        }
    for key, col in [('diff_t_sl', 'diff_t_sl'), ('diff_s_sl', 'diff_s_sl'), ('diff_pw_sl', 'diff_pw_sl'), ('diff_hs_sl', 'diff_hs_sl')]:
        v = sldf[col].values
        wpm_tr[key] = {
            'median': float(np.median(v)), 'mean': float(np.mean(v)),
            'median_ci95': boot_ci(v, rng, 2000, 'median'),
            'mean_ci95': boot_ci(v, rng, 2000, 'mean'),
            'wilcoxon_p': wilx(v), 'frac_negative': float(np.mean(v < 0)),
        }

    mech_cross = {}
    if 'phi_m2_hf' in df.columns and df['phi_m2_hf'].notna().sum() > 0:
        tm = df[['station', 'year', 'month', 'm', 'phi_m2_hf']].dropna(subset=['phi_m2_hf']).copy()
        tm['station'] = tm['station'].str.zfill(5)

        phi_slopes = []
        for st, g in tm[(tm['m'] >= '2013-01') & (tm['m'] <= '2024-12')].groupby('station'):
            if st not in set(sldf['station']) or len(g) < 100:
                continue
            g = g.sort_values(['year', 'month'])
            gp = g[g['phi_m2_hf'].values > 0]
            if len(gp) < 100:
                continue
            yr_idx = gp['year'].values + (gp['month'].values - 1) / 12.0
            mo = gp['month'].values
            y_log_pos = np.log(gp['phi_m2_hf'].values)
            assert np.all(np.isfinite(y_log_pos))
            sl_p, se_p, p_p, cil_p, cih_p = slope_hac(y_log_pos, yr_idx, mo)

            Xp = np.column_stack([np.ones(len(gp)), yr_idx - yr_idx.mean()] + [(mo == k).astype(float) for k in range(2, 13)])
            bp = np.linalg.lstsq(Xp, gp['phi_m2_hf'].values * 100.0, rcond=None)[0]
            phi_slopes.append({'station': st, 'phi_hf_log_sl_pct_dec': sl_p, 'phi_hf_pp_sl_dec': float(bp[1] * 10.0), 'phi_mean_pct': float(gp['phi_m2_hf'].mean() * 100.0)})
        psl = pd.DataFrame(phi_slopes)
        mg_trend = sldf.merge(psl, on='station', how='inner')
        mg_trend = mg_trend[np.isfinite(mg_trend['phi_hf_log_sl_pct_dec']) & np.isfinite(mg_trend['diff_t_sl'])].reset_index(drop=True)
        mg_trend.to_csv(os.path.join(res_dir, 'tail_drift_vs_operator_trend_by_station.csv'), index=False)
        mg_trend['x_cs'] = mg_trend['phi_hf_pp_sl_dec'].values
        mg_trend = mg_trend[np.isfinite(mg_trend['x_cs']) & np.isfinite(mg_trend['diff_t_sl'])].reset_index(drop=True)
        r_phi_ln, p_phi_ln = stats.pearsonr(mg_trend['x_cs'], mg_trend['diff_t_sl'])
        sp_r, sp_p = stats.spearmanr(mg_trend['x_cs'], mg_trend['diff_t_sl'])
        lr = stats.linregress(mg_trend['x_cs'], mg_trend['diff_t_sl'])

        mm_pool = wpm_era.merge(tm[['station', 'm']], on=['station', 'm'], how='inner').dropna(subset=['phi_m2_hf']).reset_index(drop=True)
        scp2, sup2 = pd.factorize(mm_pool['station'])
        mcp2, mup2 = pd.factorize(mm_pool['m'])
        Xnp2, lup2 = build_nuisance(scp2, mcp2, len(sup2), len(mup2))
        y_pool = np.log(mm_pool['t02_n'].values / mm_pool['t02_c'].values)
        x_pool = mm_pool['phi_m2_hf'].values * 100.0  
        dx = residualize(x_pool, Xnp2, lup2)
        dy = residualize(y_pool, Xnp2, lup2)
        b_pool = float((dx @ dy) / (dx @ dx))
        u_pool = dy - b_pool * dx

        df_s = pd.DataFrame({'g': mm_pool['station'].values, 'v': dx * u_pool})
        sums_s = df_s.groupby('g')['v'].sum().values
        meat_s = float(np.sum(sums_s ** 2))
        ns_pool = len(sums_s)
        var_s = (ns_pool / (ns_pool - 1.0)) * ((len(mm_pool) - 1.0) / max(len(mm_pool) - Xnp2.shape[1] - 1, 1)) * meat_s / (dx @ dx) ** 2
        se_pool = math.sqrt(max(var_s, 1e-30))
        mech_cross = {
            'cross_station_correlation': {
                'n_stations': int(len(mg_trend)),
                'predictor_variable': 'Station OLS slope of high-frequency m2 tail share (percentage points of native m2 per decade) over 2013-2024, estimated on months with positive tail share (>=100 months)',
                'predictor_unit': 'percentage points per decade',
                'pearson_r_phi_log_slope_vs_ln_period_ratio_trend': float(r_phi_ln),
                'pearson_p': float(p_phi_ln),
                'spearman_rho': float(sp_r), 'spearman_p': float(sp_p),
                'ols_slope_operator_trend_pct_per_1pct_tail_growth': float(lr.slope),
                'ols_intercept': float(lr.intercept),
                'ols_95ci_slope': [float(lr.slope - 1.96 * lr.stderr), float(lr.slope + 1.96 * lr.stderr)],
                'ols_p_slope': float(lr.pvalue),
                'note': 'Predictor is linear tail-share trend in percentage points per decade (robust to near-zero tail months); predicted negative sign because higher tail growth raises native m2 relative to common-domain m2 and depresses native-minus-reference Tm02 trends',
            },
            'pooled_panel_tail_share_regression_pure_wpm_2013_2024': {
                'n_station_months': int(len(mm_pool)), 'n_stations': int(mm_pool['station'].nunique()),
                'slope_log_ratio_per_1pp_phi_m2_hf': b_pool,
                'approx_pct_per_1pp': float(100.0 * b_pool),
                'ci95_pct_per_1pp_station_cluster': [float(100.0 * (math.exp(b_pool - 1.96 * se_pool) - 1.0)), float(100.0 * (math.exp(b_pool + 1.96 * se_pool) - 1.0))],
                'p_station_cluster': float(2.0 * stats.t.sf(abs(b_pool / se_pool), df=ns_pool - 1)),
            },
            'mean_phi_m2_hf_in_wpm_trend_stations_pct': float(mg_trend['phi_mean_pct'].mean()),
        }

    sc_p, su_p = pd.factorize(wpm_era['station'])
    mc_p, mu_p = pd.factorize(wpm_era['m'])
    Xn_pl, lu_pl = build_nuisance(sc_p, mc_p, len(su_p), len(mu_p))
    g_t_log = np.log(wpm_era['t02_n'].values / wpm_era['t02_c'].values)
    st_names = np.array(sorted(wpm_era['station'].unique()))
    uniq_pm = sorted(wpm_era['m'].unique())
    cand_fake_m = [m_ for m_ in uniq_pm if '2014-07' <= m_ <= '2023-07']
    rng_idx = np.random.default_rng(321)
    placebos = []
    for it in range(300):
        rand_assign = {st: cand_fake_m[j] for st, j in zip(st_names, rng_idx.integers(0, len(cand_fake_m), size=len(st_names)))}
        d_fake = np.array([1.0 if cur_m >= rand_assign[s] else 0.0 for s, cur_m in zip(wpm_era['station'].values, wpm_era['m'].values)])
        if np.std(d_fake) < 1e-6:
            continue
        fit = twfe_fit(wpm_era, g_t_log, d_fake, Xn_pl, lu_pl, len(su_p), len(mu_p))
        placebos.append({'iteration': it + 1, 'effect_pct': fit['effect_pct'], 'p_two_way_cluster': fit['p_two_way_cluster']})
    pl_df = pd.DataFrame(placebos)
    pl_df.to_csv(os.path.join(res_dir, 'placebo_twfe_300_draws.csv'), index=False)
    placebo_out = {
        'n_iterations': int(len(pl_df)),
        'frame': 'Pure WPM era 2013-2024 (unchanged grid); random per-station placebo switch months drawn in 2014-07 to 2023-07',
        'interpretation_boundary': 'Sensitivity check for arbitrary within-regime time breaks in the unchanged-grid era; not a randomization test of the legacy-to-WPM step-change coefficient',
        'fake_effect_median_pct': float(pl_df['effect_pct'].median()),
        'fake_effect_p2p5_p97p5_pct': [float(np.percentile(pl_df['effect_pct'], 2.5)), float(np.percentile(pl_df['effect_pct'], 97.5))],
        'frac_fake_nominal_p05': float((pl_df['p_two_way_cluster'] < 0.05).mean()),
    }

    pair_rows = []
    for st, g in df.groupby('station'):
        old = g[(g['m'] >= '1998-01') & (g['m'] < '2006-01') & (g['frac_wpm'] <= 0.01)]
        new = g[(g['m'] >= '2012-01') & (g['m'] < '2021-01') & (g['frac_wpm'] >= 0.99)]
        if len(old) >= 24 and len(new) >= 24:
            pair_rows.append({
                'station': st, 'n_old_months': int(len(old)), 'n_wpm_months': int(len(new)),
                'legacy_window': '1998-01 to 2005-12', 'wpm_window': '2012-01 to 2020-12',
                'old_ratio_t_pct': float(100.0 * (np.median(old['t02_n'] / old['t02_c']) - 1.0)),
                'new_ratio_t_pct': float(100.0 * (np.median(new['t02_n'] / new['t02_c']) - 1.0)),
                'd_ratio_t_pct': float(100.0 * (np.median(new['t02_n'] / new['t02_c']) / np.median(old['t02_n'] / old['t02_c']) - 1.0)),
                'd_diff_t_pct': float(100.0 * ((new['t02_n'] / new['t02_c'] - 1.0).median() - (old['t02_n'] / old['t02_c'] - 1.0).median())),
                'd_ratio_s_pct': float(100.0 * (np.median(new['sm_n'] / new['sm_c']) / np.median(old['sm_n'] / old['sm_c']) - 1.0)),
            })
    pdf_pair = pd.DataFrame(pair_rows)
    pdf_pair.to_csv(os.path.join(res_dir, 'paired_pure_regime_stations.csv'), index=False)
    pair_summary = {
        'n_stations': int(len(pdf_pair)),
        'windows_exact': 'Legacy 1998-01 to 2005-12 (frac_wpm <= 0.01, >=24 months) vs WPM 2012-01 to 2020-12 (frac_wpm >= 0.99, >=24 months)',
        'interpretation_boundary': 'Corroborating directional evidence across two fixed multi-year windows, not a closed counterfactual; magnitude differs from TWFE increment partly because of different background tail-weight states',
        'columns': {},
    }
    for col in ['d_ratio_t_pct', 'd_diff_t_pct', 'd_ratio_s_pct', 'old_ratio_t_pct', 'new_ratio_t_pct']:
        v = pdf_pair[col].values
        pair_summary['columns'][col] = {
            'median': float(np.median(v)), 'mean': float(np.mean(v)),
            'median_boot95_ci': boot_ci(v, rng, 2000, 'median'),
            'wilcoxon_p': wilx(v), 'frac_negative': float(np.mean(v < 0)),
        }

    hb = mech['hourly_operator_bias_pct']['t02_m0_m2_period']
    tiers = [
        ('Median sea-state tail condition (q50)', hb['median'] / 100.0, 'Median (q50) of hourly native-minus-reference Tm02 offset in pure WPM samples'),
        ('Mean sea-state operator offset', hb['mean'] / 100.0, 'Arithmetic mean of hourly native-minus-reference Tm02 offset in pure WPM samples'),
        ('High-tail-weight 5th percentile condition (q05)', hb['q05'] / 100.0, '5th percentile (q05) of hourly native-minus-reference Tm02 offset in pure WPM samples'),
    ]
    T_ref, Hs_ref, tan_alpha = 9.0, 4.0, 0.05
    eng_rows = []
    for label, dp, tier_desc in tiers:
        Tn = T_ref * (1.0 + dp)
        rec = {
            'scenario': label, 'tier_definition': tier_desc,
            'operator_offset_pct': float(100.0 * dp),
            'T_common_reference_s': T_ref, 'T_reported_native_s': round(Tn, 5),
            'Hs_incident_h100_m': Hs_ref,
            'L0_analytical_deepwater_common_m': G * T_ref ** 2 / (2.0 * math.pi),
            'L0_analytical_deepwater_native_m': G * Tn ** 2 / (2.0 * math.pi),
            'L0_rel_err_pct': 100.0 * ((Tn / T_ref) ** 2 - 1.0),
        }
        assert abs(rec['L0_analytical_deepwater_common_m'] - (G * T_ref ** 2 / (2.0 * math.pi))) < 1e-9
        for h in (100.0, 10.0):
            Lr, _ = air_properties(T_ref, h)
            Ln, _ = air_properties(Tn, h)
            rec[f'L_h{int(h)}_common_m'] = round(Lr, 4)
            rec[f'L_h{int(h)}_native_m'] = round(Ln, 4)
            rec[f'L_h{int(h)}_rel_err_pct'] = round(100.0 * (Ln - Lr) / Lr, 4)

            rec[f'airy_steepness_h{int(h)}_common'] = round(Hs_ref / Lr, 5)
            rec[f'airy_steepness_h{int(h)}_native'] = round(Hs_ref / Ln, 5)
            rec[f'airy_steepness_h{int(h)}_rel_err_pct'] = round(100.0 * (Lr / Ln - 1.0), 4)
        _, cg100_r = air_properties(T_ref, 100.0)
        _, cg10_r = air_properties(T_ref, 10.0)
        _, cg100_n = air_properties(Tn, 100.0)
        _, cg10_n = air_properties(Tn, 10.0)
        ks_r = math.sqrt(cg100_r / cg10_r)
        ks_n = math.sqrt(cg100_n / cg10_n)
        rec['shoaling_coeff_h100_to_h10_common'] = round(ks_r, 5)
        rec['shoaling_coeff_h100_to_h10_native'] = round(ks_n, 5)
        rec['shoaled_Hs_h10_common_m'] = round(Hs_ref * ks_r, 4)
        rec['shoaled_Hs_h10_native_m'] = round(Hs_ref * ks_n, 4)
        rec['shoaled_Hs_h10_rel_err_pct'] = round(100.0 * (ks_n - ks_r) / ks_r, 4)
        rec['spectral_steepness_param_2piHs_gT2_common'] = round(2.0 * math.pi * Hs_ref / (G * T_ref ** 2), 5)
        rec['spectral_steepness_param_2piHs_gT2_native'] = round(2.0 * math.pi * Hs_ref / (G * Tn ** 2), 5)
        rec['spectral_steepness_rel_err_pct'] = round(100.0 * ((T_ref / Tn) ** 2 - 1.0), 4)
        xi_r = tan_alpha / math.sqrt(Hs_ref / rec['L0_analytical_deepwater_common_m'])
        xi_n = tan_alpha / math.sqrt(Hs_ref / rec['L0_analytical_deepwater_native_m'])
        rec['tan_alpha_slope_assumed'] = tan_alpha
        rec['iribarren_xi_common'] = round(xi_r, 5)
        rec['iribarren_xi_native'] = round(xi_n, 5)
        rec['iribarren_xi_rel_err_pct'] = round(100.0 * (xi_n / xi_r - 1.0), 4)
        assert abs(rec['iribarren_xi_rel_err_pct'] - rec['operator_offset_pct']) < 1e-3
        eng_rows.append(rec)
    eng_df = pd.DataFrame(eng_rows)
    eng_df.to_csv(os.path.join(tdir, 'table4_engineering_propagation.csv'), index=False)
    eng_df.to_csv(os.path.join(res_dir, 'engineering_propagation.csv'), index=False)

    qcache = args.query_cache if args.query_cache else os.path.join(res_dir, 'query_cache')
    os.makedirs(qcache, exist_ok=True)
    off_cache = os.path.join(qcache, 'official_apd_monthly_cache.csv')

    if not os.path.exists(off_cache):
        raise FileNotFoundError('Pre-seeded official APD monthly cache required: ' + off_cache)
    off = pd.read_csv(off_cache, dtype={'station': str})
    assert os.path.exists(off_cache), 'Pre-seeded official APD monthly cache required'
    mer = df.merge(off, on=['station', 'm'], how='inner').dropna(subset=['t02_n', 'ap_off'])
    d1 = np.abs(mer['t02_n'] - mer['ap_off'])
    in1 = d1 <= 1.0

    off_45001 = mer[(mer['station'] == '45001') & (mer['m'] == '2016-11')]
    off45001_rec = None
    if len(off_45001):
        r45 = off_45001.iloc[0]
        off45001_rec = {'station': '45001', 'month': '2016-11', 'integrated_t02_n_s': float(r45['t02_n']), 'integrated_t02_c_s': float(r45['t02_c']), 'official_monthly_apd_s': float(r45['ap_off']), 'abs_diff_s': float(abs(r45['t02_n'] - r45['ap_off']))}

    def _stdmet_official(st_code, yy_code):
        os.makedirs(qcache, exist_ok=True)
        cache_gz = os.path.join(qcache, f'stdmet_{st_code}_{yy_code}.txt.gz')
        if not os.path.exists(cache_gz):
            u_std = f'https://www.ndbc.noaa.gov/data/historical/stdmet/{st_code}h{yy_code}.txt.gz'
            import time as _time
            for _attempt in range(3):
                try:
                    resp_s = requests.get(u_std, headers={'User-Agent': 'ndbc-operator-audit'}, timeout=45)
                    if resp_s.status_code == 200 and len(resp_s.content) > 100:
                        with open(cache_gz, 'wb') as fh_w:
                            fh_w.write(resp_s.content)
                        break
                except Exception as _e:
                    print(f'[retry {_attempt+1}] stdmet {st_code} {yy_code}: {_e}', flush=True)
                    _time.sleep(2.0)
        if not os.path.exists(cache_gz):
            return pd.DataFrame(columns=['day', 'hr', 'ap', 'hs'])
        with gzip.open(cache_gz, 'rt', encoding='utf-8', errors='replace') as fh_r:
            lines_s = fh_r.read().splitlines()
        hdr_s = lines_s[0].lstrip('#').split()
        ap_i = hdr_s.index('APD')
        hs_i = hdr_s.index('WVHT')
        rec_s = []
        for ln_s in lines_s[1:]:
            ps = ln_s.split()
            if not ps or ps[0].startswith('#') or len(ps) <= max(ap_i, hs_i):
                continue
            try:
                yy_s, mm_s, dd_s, hh_s = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
                if yy_s < 100:
                    yy_s = 1900 + yy_s if yy_s >= 50 else 2000 + yy_s
                ap_s, hs_s = float(ps[ap_i]), float(ps[hs_i])
                if yy_s != yy_code:
                    continue
                rec_s.append((dd_s, hh_s, ap_s, hs_s))
            except Exception:
                continue
        df_s = pd.DataFrame(rec_s, columns=['day', 'hr', 'ap', 'hs'])
        df_s = df_s[(df_s['ap'] > 0.0) & (df_s['ap'] < 90.0)].reset_index(drop=True)
        df_s.loc[(df_s['ap'] <= 0) | (df_s['ap'] >= 90), 'ap'] = np.nan
        df_s.loc[(df_s['hs'] < 0) | (df_s['hs'] >= 90), 'hs'] = np.nan
        return df_s.dropna(subset=['ap']).groupby(['day', 'hr'], as_index=False).agg({'ap': 'mean', 'hs': 'mean'})

    daily_45_rows = []
    f45 = os.path.join(args.swden_cache, '45001w2016.txt.gz')
    if os.path.exists(f45):
        day_vals = {}
        with gzip.open(f45, 'rt') as fh:
            for line in fh:
                tk = line.split()
                if not tk:
                    continue
                try:
                    yy = int(tk[0]); mm = int(tk[1]); dd = int(tk[2])
                except Exception:
                    continue
                if yy != 2016 or mm != 11 or len(tk) not in (51, 52):
                    continue
                if len(tk) == 52 and not tk[4].isdigit():
                    continue
                tcol = len(tk) - 47
                e = np.array(tk[tcol:], dtype=float)
                if e.min() < 0 or e.max() > 90:
                    continue
                w = e[1:] * mod01.WPM_BW
                m0, m2 = w.sum(), (w * (mod01.WPM_F ** 2)).sum()
                if m0 > 0:
                    day_vals.setdefault(dd, []).append(math.sqrt(m0 / m2))
        df45_off = _stdmet_official('45001', 2016)
        df45_off = df45_off.copy()
        df45_off['month_check'] = None

        dmap45 = {}
        cache_gz45 = os.path.join(qcache, 'stdmet_45001_2016.txt.gz')
        if os.path.exists(cache_gz45):
            with gzip.open(cache_gz45, 'rt', encoding='utf-8', errors='replace') as fh_r:
                ls45 = fh_r.read().splitlines()
            hd45 = ls45[0].lstrip('#').split()
            ai45, hi45 = hd45.index('APD'), hd45.index('WVHT')
            tmp45 = []
            for ln_s in ls45[1:]:
                ps = ln_s.split()
                if not ps or ps[0].startswith('#') or len(ps) <= max(ai45, hi45):
                    continue
                yy_s, mm_s, dd_s = int(ps[0]), int(ps[1]), int(ps[2])
                if yy_s < 100: yy_s = 1900 + yy_s if yy_s >= 50 else 2000 + yy_s
                if yy_s == 2016 and mm_s == 11:
                    ap_s, hs_s = float(ps[ai45]), float(ps[hi45])
                    if 0 < ap_s < 90:
                        tmp45.append((dd_s, ap_s, hs_s if 0 <= hs_s < 90 else np.nan))
            dfo = pd.DataFrame(tmp45, columns=['day', 'ap_official', 'hs_official']).groupby('day', as_index=False).mean()
            dfo.to_csv(os.path.join(qcache, 'daily_45001_201611_official.csv'), index=False)
        else:
            dfo = pd.read_csv(os.path.join(qcache, 'daily_45001_201611_official.csv'))
        omap = {int(r['day']): (float(r['ap_official']), float(r['hs_official'])) for _, r in dfo.iterrows()}
        for dd in sorted(day_vals):
            if dd in omap:
                daily_45_rows.append({'day': dd, 'date': f'2016-11-{dd:02d}', 't02_integrated_s': float(np.mean(day_vals[dd])), 'ap_official_s': omap[dd][0], 'hs_official_m': omap[dd][1], 'n_spectra': len(day_vals[dd])})
    daily45_df = pd.DataFrame(daily_45_rows)
    daily45_df.to_csv(os.path.join(res_dir, 'daily_45001_201611.csv'), index=False)
    daily45_info = {}
    if len(daily45_df):
        daily45_df['abs_diff'] = np.abs(daily45_df['t02_integrated_s'] - daily45_df['ap_official_s'])
        mxr = daily45_df.loc[daily45_df['abs_diff'].idxmax()]
        daily45_info = {
            'n_days_matched': int(len(daily45_df)),
            'median_integrated_t02_s': float(daily45_df['t02_integrated_s'].median()),
            'median_official_apd_s': float(daily45_df['ap_official_s'].median()),
            'pearson_r_daily': float(np.corrcoef(daily45_df['t02_integrated_s'], daily45_df['ap_official_s'])[0, 1]),
            'max_abs_diff_date': str(mxr['date']),
            'max_abs_diff_integrated_s': float(mxr['t02_integrated_s']),
            'max_abs_diff_official_s': float(mxr['ap_official_s']),
            'max_abs_diff_s': float(mxr['abs_diff']),
        }

    official_bench = {
        'n_matched_station_months': int(len(mer)),
        'median_abs_diff_s_all': float(np.median(d1)),
        'pearson_r_all_monthly_means': float(np.corrcoef(mer['t02_n'], mer['ap_off'])[0, 1]),
        'share_within_1s_pct': float(100.0 * in1.mean()),
        'share_beyond_1s_pct': float(100.0 * (~in1).mean()),
        'pearson_r_within_1s_monthly_means': float(np.corrcoef(mer.loc[in1, 't02_n'], mer.loc[in1, 'ap_off'])[0, 1]),
        'n_beyond_1s_months': int((~in1).sum()),
        'buoy_45001_nov2016_monthly': off45001_rec,
        'buoy_45001_nov2016_daily': daily45_info,
        'interpretation': 'Raw bulk APD published on web platforms occasionally departs from spectral integration (frozen or offset series); all operator ratios in this study are therefore computed directly from archived raw spectra on the same hourly spectrum',
    }

    hc_targets = [
        ('41009', 2018, 4, 52, 'WPM'),
        ('46013', 2004, 6, 51, 'WPM'),
        ('41001', 2005, 1, 43, 'Legacy'),
    ]
    hc_parts, hc_sum = [], []
    for st_hc, yy_hc, mm_hc, target_nt, expected_class in hc_targets:
        fn_hc = os.path.join(args.swden_cache, f'{st_hc}w{yy_hc}.txt.gz')
        rows_hc = []
        tok_counts = {}
        with gzip.open(fn_hc, 'rt') as fh:
            for line in fh:
                tk = line.split()
                if not tk:
                    continue
                try:
                    yy = int(tk[0]); mm = int(tk[1]); dd = int(tk[2]); hh = int(tk[3])
                except Exception:
                    continue
                if yy != yy_hc or mm != mm_hc:
                    continue
                ntk = len(tk)
                if ntk == 52 and not tk[4].isdigit():
                    tok_counts['52_ext48'] = tok_counts.get('52_ext48', 0) + 1
                    continue
                tok_counts[ntk] = tok_counts.get(ntk, 0) + 1
                if ntk != target_nt:
                    continue
                tcol = ntk - (47 if ntk in (51, 52) else 38)
                e = np.array(tk[tcol:], dtype=float)
                if not (np.all(np.isfinite(e)) and e.min() >= 0.0 and e.max() <= 90.0):
                    continue
                if ntk in (51, 52):
                    w = e[1:] * mod01.WPM_BW
                    m0, m2 = w.sum(), (w * (mod01.WPM_F ** 2)).sum()
                else:
                    f_old = np.round(np.arange(0.03, 0.4001, 0.01), 4)
                    w = e * 0.01
                    m0, m2 = w.sum(), (w * (f_old ** 2)).sum()
                if m0 > 0 and m2 > 0:
                    rows_hc.append({'day': dd, 'hr': hh, 't02': math.sqrt(m0 / m2), 'hs': 4.0 * math.sqrt(m0)})

        non_target = sum(v for k, v in tok_counts.items() if k != target_nt)
        assert non_target == 0, f'Cross-check label mismatch for {st_hc} {yy_hc}-{mm_hc}: token_counts={tok_counts}, expected all {target_nt}'
        assert len(rows_hc) > 500, f'Too few rows for cross-check {st_hc}: {len(rows_hc)}'
        if expected_class == 'Legacy':
            assert target_nt in (42, 43)
        else:
            assert target_nt in (51, 52)
        hc_df = pd.DataFrame(rows_hc).groupby(['day', 'hr'], as_index=False).agg({'t02': 'mean', 'hs': 'mean'})
        ny_hc, nm_hc = (yy_hc + 1, 1) if mm_hc == 12 else (yy_hc, mm_hc + 1)
        hc_ap_cache = os.path.join(qcache, f'hc_official_ap_{st_hc}_{yy_hc}{mm_hc:02d}.csv')
        df_off_yr = _stdmet_official(st_hc, yy_hc)

        cache_gz_hc = os.path.join(qcache, f'stdmet_{st_hc}_{yy_hc}.txt.gz')
        tmp_hc = []
        with gzip.open(cache_gz_hc, 'rt', encoding='utf-8', errors='replace') as fh_r:
            ls_hc = fh_r.read().splitlines()
        hd_hc = ls_hc[0].lstrip('#').split()
        ai_hc = hd_hc.index('APD')
        for ln_s in ls_hc[1:]:
            ps = ln_s.split()
            if not ps or ps[0].startswith('#') or len(ps) <= ai_hc:
                continue
            yy_s, mm_s, dd_s, hh_s = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
            if yy_s < 100: yy_s = 1900 + yy_s if yy_s >= 50 else 2000 + yy_s
            if yy_s == yy_hc and mm_s == mm_hc:
                ap_s = float(ps[ai_hc])
                if 0 < ap_s < 90:
                    tmp_hc.append((dd_s, hh_s, ap_s))
        ap_hc = pd.DataFrame(tmp_hc, columns=['day', 'hr', 'ap']).groupby(['day', 'hr'], as_index=False).mean()
        ap_hc.to_csv(hc_ap_cache, index=False)
        m_hc = hc_df.merge(ap_hc, on=['day', 'hr'])
        m_hc['station'] = st_hc
        m_hc['token_width'] = target_nt
        m_hc['format_group'] = f'{target_nt}-token {expected_class}'
        fgrp_str = f'{target_nt}-token {expected_class}'
        hc_parts.append(m_hc[['day', 'hr', 't02', 'hs', 'ap', 'station', 'token_width', 'format_group']])
        hc_sum.append({
            'station': st_hc, 'month': f'{yy_hc}-{mm_hc:02d}', 'format_group': fgrp_str,
            'token_width_verified': target_nt, 'raw_target_token_rows_in_month': int(sum(v for k, v in tok_counts.items() if k == target_nt)), 'qc_pass_rows_before_hourly_dedup': int(len(rows_hc)),
            'other_token_width_rows_in_month': int(non_target),
            'token_counts_observed_in_month': tok_counts,
            'n_matched_hours': int(len(m_hc)),
            'r': float(np.corrcoef(m_hc['t02'], m_hc['ap'])[0, 1]),
            'rmse_s': float(np.sqrt(np.mean((m_hc['t02'] - m_hc['ap']) ** 2))),
            'median_abs_diff_s': float(np.median(np.abs(m_hc['t02'] - m_hc['ap']))),
        })
    pd.concat(hc_parts, ignore_index=True).to_csv(os.path.join(res_dir, 'hourly_apd_crosscheck_sample.csv'), index=False)
    json.dump(hc_sum, open(os.path.join(res_dir, 'hourly_apd_crosscheck_summary.json'), 'w'), indent=2)
    tS5_rows = []
    for hitem in hc_sum:
        tS5_rows.append({
            'check_type': 'Hourly cross-check vs NDBC official APD (stdmet archive)',
            'item': f"{hitem['station']} {hitem['month']} ({hitem['format_group']})",
            'n': hitem['n_matched_hours'], 'r': hitem['r'],
            'median_abs_diff_s': hitem['median_abs_diff_s'], 'rmse_s': hitem['rmse_s'],
        })
    tS5_rows.append({
        'check_type': 'Monthly cross-check vs official NDBC APD monthly means (public NDBC mirror cross-checked against stdmet)',
        'item': '93-station network monthly means',
        'n': official_bench['n_matched_station_months'], 'r': official_bench['pearson_r_all_monthly_means'],
        'median_abs_diff_s': official_bench['median_abs_diff_s_all'], 'rmse_s': None,
    })
    pd.DataFrame(tS5_rows).to_csv(os.path.join(tdir, 'tableS5_official_apd_crosschecks.csv'), index=False)

    pd.DataFrame(mech['tail_quartile_stratification']).to_csv(os.path.join(tdir, 'tableS3_tail_quartile_stratification.csv'), index=False)

    s4_summary_rows = []
    s4_spec = [
        ('m', 't_n', 'Tm02 native (M1)'), ('m', 't_c', 'Tm02 common ref. (M3)'),
        ('m', 's_n', 'Steepness s native'), ('m', 's_c', 'Steepness s common ref.'),
        ('m', 'hs_n', 'Hs native'), ('m', 'hs_c', 'Hs common ref.'),
        ('m', 'pw_n', 'Wave power native'), ('m', 'pw_c', 'Wave power common ref.'),
        ('d', 'diff_t_sl', 'Δ Tm02 (native − ref.)'), ('d', 'diff_s_sl', 'Δ Steepness (native − ref.)'),
        ('d', 'diff_hs_sl', 'Δ Hs (native − ref.)'), ('d', 'diff_pw_sl', 'Δ Wave power (native − ref.)'),
    ]
    for kind_s, tag, lbl in s4_spec:
        rec_s = wpm_tr['metrics'][tag] if kind_s == 'm' else wpm_tr[tag]
        s4_summary_rows.append({
            'metric': lbl, 'n_stations': wpm_tr['n_stations'], 'window': wpm_tr['window'],
            'median_trend_per_dec': rec_s.get('median_sl', rec_s.get('median')),
            'median_95ci_low': rec_s['median_ci95'][0], 'median_95ci_high': rec_s['median_ci95'][1],
            'mean_trend_per_dec': rec_s.get('mean_sl', rec_s.get('mean')),
            'wilcoxon_p': rec_s.get('wilcoxon_vs0_p', rec_s.get('wilcoxon_p')),
        })
    pd.DataFrame(s4_summary_rows).to_csv(os.path.join(tdir, 'tableS4_pure_wpm_trend_summary.csv'), index=False)

    master = {
        'sample': sample_info,
        'token_format_table': token_table.to_dict('records'),
        'twfe_operator_ratios': twfe_ratios,
        'twfe_absolute_parameters': twfe_abs,
        'level_offsets_relative_to_M3': level_offsets,
        'pure_regime_twfe_sensitivity': pure_twfe,
        'method_operator_decomposition': method_residual_full,
        'reference_domain_sensitivity_summary': {
            'period_twfe_beta_min_pct': float(all_t_betas.min()), 'period_twfe_beta_max_pct': float(all_t_betas.max()),
            'steepness_twfe_beta_min_pct': float(all_s_betas.min()), 'steepness_twfe_beta_max_pct': float(all_s_betas.max()),
        },
        'great_lakes_exclusion': {**gl_info, **nogl_out},
        'pure_wpm_internal_trends': wpm_tr,
        'mechanism_cross_station_and_panel': mech_cross,
        'placebo_within_pure_wpm_sensitivity': placebo_out,
        'paired_fixed_windows': pair_summary,
        'engineering_propagation': eng_rows,
        'official_apd_benchmark': official_bench,
        'hourly_crosschecks': hc_sum,
        'mechanism_reference': {
            'n_hourly_spectra': mech['n_hourly_spectra'],
            'n_files_sampled': mech['n_pure_wpm_station_year_files_sampled'],
            'exact_identity_max_abs_resid': mech['exact_operator_moment_identity']['max_abs_residual_log_units'],
            'linear_approx_r2': mech['first_order_linear_approximation']['r_squared_fixed_slope'],
            'linear_approx_mae_pct': mech['first_order_linear_approximation']['mae_pct'],
            'chain_domain_share_pct': mech['chain_decomposition_of_log_period_ratio']['domain_share_of_total_pct'],
            'chain_quad_share_pct': mech['chain_decomposition_of_log_period_ratio']['quadrature_share_of_total_pct'],
            'univariate_cluster_slope': mech['univariate_hf_tail_regression_cluster_station_year']['slope_per_unit_phi_m2'],
            'univariate_cluster_r2': mech['univariate_hf_tail_regression_cluster_station_year']['r_squared'],
        },
    }
    with open(os.path.join(res_dir, 'master_stats.json'), 'w') as fh:
        json.dump(master, fh, indent=2, ensure_ascii=False)

    assert master['sample']['integration_flow']['flow_conservation_checks_passed'] is True
    assert twfe_ratios['period_t02']['effect_pct'] < -1.0 and twfe_ratios['period_t02']['p_two_way_cluster'] < 1e-10
    assert twfe_ratios['steepness']['effect_pct'] > 2.0 and twfe_ratios['steepness']['p_two_way_cluster'] < 1e-10
    assert abs(hc_sum[2]['token_width_verified']) == 43 and hc_sum[2]['other_token_width_rows_in_month'] == 0
    print('03 PASS all assertions.')
    print('TWFE increment period/steepness %:', round(twfe_ratios['period_t02']['effect_pct'], 4), round(twfe_ratios['steepness']['effect_pct'], 4))
    print('WPM level offset period/steepness %:', round(level_offsets['period_t02']['pure_wpm_period']['geometric_mean_offset_pct'], 4), round(level_offsets['steepness']['pure_wpm_period']['geometric_mean_offset_pct'], 4))
    print('Pair stations N:', pair_summary['n_stations'], '| WPM trend stations N:', wpm_tr['n_stations'])
    print('Great Lakes stations identified:', gl_stations, '| HC r values:', [round(h['r'], 5) for h in hc_sum])

if __name__ == '__main__':
    main()
