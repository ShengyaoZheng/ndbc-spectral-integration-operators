"""Estimate exact moment-ratio identity and tail-share mechanism on pure-WPM hourly spectra.
Usage: python 02_tail_weight_mechanism.py --workdir ./run_v3 --swden-cache ./swden --station-list station_list_93.csv --n-files 120 --seed 20261227 --workers 4
Run after script 01 with --swden-cache pointing to the same local folder of .txt.gz files. Writes summary_json/mechanism_stats.json, sampled_files_120_manifest.csv and tail-weight CSV outputs under <workdir>/results/.
"""
import argparse
import glob
import gzip
import hashlib
import importlib.util
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

G = 9.80665
CF_KWM = 1025.0 * G * G / (64.0 * np.pi) / 1000.0

_MOD01 = None

def load_01(script_dir):
    global _MOD01
    if _MOD01 is not None:
        return _MOD01
    import importlib.util
    p = os.path.join(script_dir, '01_integrate_swden.py')
    spec = importlib.util.spec_from_file_location('mod01_swden', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MOD01 = mod
    return mod

def process_tail_file(args_tuple):
    fpath, want_detail = args_tuple
    m = load_01(os.path.dirname(os.path.abspath(__file__)))
    rec_time, isw_list, e_list = [], [], []
    with gzip.open(fpath, 'rt', encoding='utf-8', errors='replace') as fh:
        for ln in fh:
            p = ln.split()
            if not p:
                continue
            try:
                int(p[0])
            except Exception:
                continue
            nt = len(p)
            if nt not in (42, 43, 51, 52):
                continue
            tcol = nt - (47 if nt in (51, 52) else 38)
            try:
                yy, mm, dd, hh = int(p[0]), int(p[1]), int(p[2]), int(p[3])
                minute = int(p[4]) if tcol == 5 else 0
            except Exception:
                continue
            e = p[tcol:]
            if len(e) != (47 if nt in (51, 52) else 38):
                continue
            rec_time.append(((yy * 13 + mm) * 32 + dd) * 1440 + hh * 60 + minute)
            isw_list.append(1 if nt in (51, 52) else 0)
            e_list.append(e)

    if not rec_time:
        return [], [], {}

    lens = np.array([47 if b == 1 else 38 for b in isw_list], dtype=np.int64)
    E_pad = np.full((len(e_list), 47), np.nan, dtype=np.float64)
    for wv in (38, 47):
        msk = lens == wv
        if np.any(msk):
            E_pad[msk, :wv] = np.array([e_list[i] for i in np.where(msk)[0]], dtype=np.float64)
    col_in = np.arange(47)[None, :] < lens[:, None]
    ok_qc = ~np.any(((E_pad < 0.0) | (E_pad > 90.0) | ~np.isfinite(E_pad)) & col_in, axis=1)
    ok_idx = np.where(ok_qc)[0]
    rec_time = np.array(rec_time, dtype=np.int64)[ok_idx]
    isw = np.array(isw_list, dtype=np.int64)[ok_idx]

    hkeys_all = rec_time // 60
    wpm_time_min = np.where(isw == 1, rec_time, np.iinfo(np.int64).max // 4)

    E_wpm_rows = np.full((len(rec_time), 47), np.nan)
    for wv, msk in ((47, isw == 1), (38, isw == 0)):
        sub = np.where(msk)[0]
        if len(sub):
            arr = np.array([e_list[ok_idx[i]][:wv] for i in sub], dtype=np.float64)
            E_wpm_rows[sub, :wv] = arr

    order = np.argsort(hkeys_all, kind='mergesort')
    hk_s = hkeys_all[order]
    uhk, fidx, hcnt = np.unique(hk_s, return_index=True, return_counts=True)
    isw_s = isw[order]
    wpm_cnt_h = np.add.reduceat(isw_s, fidx)
    pure_wpm_h_mask = (wpm_cnt_h == hcnt)

    E_wpm_sum = np.zeros((len(uhk), 47))
    Ew = E_wpm_rows[order][isw_s == 1]
    hkey_wpm_rows = hk_s[isw_s == 1]
    uhk_wpm, fidx_w, cnt_w = np.unique(hkey_wpm_rows, return_index=True, return_counts=True)
    E_wpm_by_hour = np.add.reduceat(Ew, fidx_w, axis=0) / cnt_w[:, None]

    pos_in_wpm = np.searchsorted(uhk_wpm, uhk)
    pos_in_wpm_clip = np.clip(pos_in_wpm, 0, len(uhk_wpm) - 1)
    has_wpm = (len(uhk_wpm) > 0) & (uhk_wpm[pos_in_wpm_clip] == uhk)
    use_mask = pure_wpm_h_mask & has_wpm

    uh_use = uhk[use_mask]
    E_h47 = E_wpm_by_hour[pos_in_wpm[use_mask]]

    yy_arr = ((uh_use // (24 * 32)) // 13).astype(int)
    mm_arr = ((uh_use // (24 * 32)) % 13).astype(int)

    en = E_h47[:, 1:]
    wn = m.WPM_BW[None, :] * en
    m0n = wn.sum(axis=1)
    m2n = (wn * (m.WPM_F ** 2)[None, :]).sum(axis=1)

    gc = m.REF_GRIDS['c']
    Sc = m.interp_zero(en, m.WPM_F, gc)
    m0c = m.trap_y(Sc, gc)
    m2c = m.trap_y(Sc * (gc ** 2)[None, :], gc)

    dom_msk = (m.WPM_F >= 0.035) & (m.WPM_F <= 0.395)
    wd = wn[:, dom_msk]
    m0d = wd.sum(axis=1)
    m2d = (wd * (m.WPM_F[dom_msk] ** 2)[None, :]).sum(axis=1)
    low_keep_msk = m.WPM_F >= 0.035
    wl = wn[:, low_keep_msk]
    m0l = wl.sum(axis=1)
    m2l = (wl * (m.WPM_F[low_keep_msk] ** 2)[None, :]).sum(axis=1)

    tail_msk = m.WPM_F > 0.40
    tail0_wpm = (en[:, tail_msk] * m.WPM_BW[tail_msk][None, :]).sum(axis=1)
    tail2_wpm = (en[:, tail_msk] * m.WPM_BW[tail_msk][None, :] * (m.WPM_F[tail_msk] ** 2)[None, :]).sum(axis=1)
    phi_m0_hf = tail0_wpm / np.maximum(m0n, 1e-30)
    phi_m2_hf = tail2_wpm / np.maximum(m2n, 1e-30)

    x0 = (m0n - m0c) / np.maximum(m0n, 1e-30)
    x2 = (m2n - m2c) / np.maximum(m2n, 1e-30)

    monthly_rows = []
    st = os.path.basename(fpath)[:5]
    mo_ser = yy_arr * 100 + mm_arr
    for ym in np.unique(mo_ser):
        sel = mo_ser == ym
        if sel.sum() < 10:
            continue
        yy, mm = divmod(int(ym), 100)
        monthly_rows.append({
            'station': st, 'year': yy, 'month': mm, 'm': f'{yy:04d}-{mm:02d}',
            'phi_m0_hf': float(np.mean(phi_m0_hf[sel])),
            'phi_m2_hf': float(np.mean(phi_m2_hf[sel])),
            'x0_op': float(np.mean(x0[sel])),
            'x2_op': float(np.mean(x2[sel])),
            'n_wpm_hours': int(sel.sum()),
        })

    detail = {}
    if want_detail:
        cand = (m0n > 1e-9) & (m0c > 1e-9) & (m2n > 1e-12) & (m2c > 1e-12) & (m2d > 1e-12) & ((1.0 - x0) > 1e-6) & ((1.0 - x2) > 1e-6)
        idx_c = np.where(cand)[0]
        t02n_c = np.sqrt(m0n[idx_c] / m2n[idx_c])
        t02c_c = np.sqrt(m0c[idx_c] / m2c[idx_c])
        t02d_c = np.sqrt(m0d[idx_c] / m2d[idx_c])
        lnr_c = np.log(t02n_c / t02c_c)
        cdom_c = np.log(t02d_c / t02n_c)
        cquad_c = np.log(t02c_c / t02d_c)
        assert np.all(m2l[idx_c] > 0)
        t02l_c = np.sqrt(m0l[idx_c] / m2l[idx_c])
        cdom_low_c = np.log(t02l_c / t02n_c)
        cdom_high_c = np.log(t02d_c / t02l_c)
        assert np.max(np.abs((cdom_low_c + cdom_high_c) - cdom_c)) < 1e-11
        x0c, x2c = x0[idx_c], x2[idx_c]
        fin = np.isfinite(lnr_c) & np.isfinite(cdom_c) & np.isfinite(cquad_c) & np.isfinite(x0c) & np.isfinite(x2c)
        idx = idx_c[fin]
        err_exact = np.log(np.sqrt(m0n[idx] / m2n[idx]) / np.sqrt(m0c[idx] / m2c[idx])) - 0.5 * np.log((1.0 - x2[idx]) / (1.0 - x0[idx]))
        detail = {
            'file': os.path.basename(fpath), 'station': st, 'year': int(yy_arr[0]) if len(yy_arr) else -1,
            'n_hours_total_in_file': int(len(mo_ser)),
            'n_hours_dropped_nonfinite': int(len(mo_ser) - len(idx)),
            'ln_ratio': (lnr_c[fin]).tolist(),
            'ln_chain_domain': (cdom_c[fin]).tolist(),
            'ln_chain_quad': (cquad_c[fin]).tolist(),
            'ln_chain_domain_lower': (cdom_low_c[fin]).tolist(),
            'ln_chain_domain_upper': (cdom_high_c[fin]).tolist(),
            'x0': x0[idx].tolist(),
            'x2': x2[idx].tolist(),
            'phi_m2_hf': phi_m2_hf[idx].tolist(),
            'phi_m0_hf': phi_m0_hf[idx].tolist(),
            'err_exact_absmax_local': float(np.max(np.abs(err_exact))) if len(err_exact) else 0.0,
            'approx_lin': (0.5 * (x0[idx] - x2[idx])).tolist(),
            'hs_n': (4.0 * np.sqrt(m0n[idx])).tolist(),
        }
    return monthly_rows, detail, {}

def is_pure_wpm_file(p):
    nw, no = 0, 0
    with gzip.open(p, 'rt') as fh:
        for ln in fh:
            tok = ln.split()
            if len(tok) == 51 or (len(tok) == 52 and tok[4].isdigit()):
                nw += 1
            elif len(tok) in (42, 43):
                no += 1
    return nw > 1000 and no == 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--swden-cache', required=True)
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--station-list', required=True)
    ap.add_argument('--n-files', type=int, default=120)
    ap.add_argument('--seed', type=int, default=20261227)
    ap.add_argument('--workers', type=int, default=10)
    args = ap.parse_args()

    res_dir = os.path.join(args.workdir, 'results')
    os.makedirs(res_dir, exist_ok=True)
    stas = sorted(pd.read_csv(args.station_list, dtype=str)['station'].str.zfill(5).unique())

    all_cands = []
    for st in stas:
        for p in sorted(glob.glob(os.path.join(args.swden_cache, f'{st.lower()}w20*.txt.gz'))):
            yr = int(os.path.basename(p).split('w')[1][:4])
            if 2013 <= yr <= 2024:
                all_cands.append(p)

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        pure_flags = list(ex.map(is_pure_wpm_file, all_cands, chunksize=8))
    pure_pool = [p for p, ok in zip(all_cands, pure_flags) if ok]
    sel_idx = np.random.default_rng(args.seed).choice(len(pure_pool), size=args.n_files, replace=False)
    chosen_files = sorted([pure_pool[int(i)] for i in sel_idx])
    man_rows = []
    for p in chosen_files:
        h = hashlib.sha256()
        with open(p, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        bn = os.path.basename(p)
        man_rows.append({'filename': bn, 'station': bn[:5], 'year': int(bn.split('w')[1][:4]), 'sha256': h.hexdigest(), 'size_bytes': os.path.getsize(p)})
    man_df = pd.DataFrame(man_rows)
    man_df.to_csv(os.path.join(res_dir, 'sampled_files_120_manifest.csv'), index=False)

    tasks = [(p, True) for p in chosen_files]
    all_mrows = []
    detail_parts = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for mr, det, _ in ex.map(process_tail_file, tasks):
            all_mrows.extend(mr)
            if det:
                detail_parts.append(det)
    mdf = pd.DataFrame(all_mrows).sort_values(['station', 'year', 'month']).reset_index(drop=True)
    mdf.to_csv(os.path.join(res_dir, 'monthly_tail_fraction_120_sample.csv'), index=False)
    mdf = pd.DataFrame(all_mrows).sort_values(['station', 'year', 'month']).reset_index(drop=True)
    pdf_tail = pd.read_parquet(os.path.join(args.workdir, 'results', 'monthly_spectral.parquet'), columns=['station', 'year', 'month', 'm', 'phi_m0_hf', 'phi_m2_hf'])
    pdf_tail = pdf_tail.dropna(subset=['phi_m2_hf'])
    pdf_tail.to_csv(os.path.join(res_dir, 'monthly_tail_fraction_all_stations.csv'), index=False)

    d = {k: [] for k in ['ln_ratio', 'ln_chain_domain', 'ln_chain_quad', 'ln_chain_domain_lower', 'ln_chain_domain_upper', 'x0', 'x2', 'phi_m2_hf', 'phi_m0_hf', 'approx_lin', 'hs_n', 'err_exact_absmax_local']}
    cluster_ids, cluster_labels, file_nhours = [], [], []
    err_max_global = 0.0
    for k_idx, det in enumerate(detail_parts):
        n = len(det['ln_ratio'])
        if n == 0:
            continue
        err_max_global = max(err_max_global, det['err_exact_absmax_local'])
        for key in ['ln_ratio', 'ln_chain_domain', 'ln_chain_quad', 'ln_chain_domain_lower', 'ln_chain_domain_upper', 'x0', 'x2', 'phi_m2_hf', 'phi_m0_hf', 'approx_lin', 'hs_n']:
            d[key].extend(det[key])
        lbl = f"{det['station']}_{det['year']}"
        cluster_ids.extend([k_idx] * n)
        cluster_labels.extend([lbl] * n)
        file_nhours.append({'file': det['file'], 'station': det['station'], 'year': det['year'], 'n_hours_included': n})
    pd.DataFrame(file_nhours).to_csv(os.path.join(res_dir, 'sampled_files_hour_counts.csv'), index=False)

    ln_r = np.asarray(d['ln_ratio'])
    xx0 = np.asarray(d['x0'])
    xx2 = np.asarray(d['x2'])
    phi2 = np.asarray(d['phi_m2_hf'])
    phi0 = np.asarray(d['phi_m0_hf'])
    approx = np.asarray(d['approx_lin'])
    cid = np.asarray(cluster_ids)
    g_t_pct = (np.exp(ln_r) - 1.0) * 100.0

    approx_err = ln_r - approx
    r2_fixed_identity_linear = float(1.0 - np.sum(approx_err ** 2) / np.sum((ln_r - ln_r.mean()) ** 2))

    X1 = sm.add_constant(phi2)
    m1_cl = sm.OLS(ln_r, X1).fit(cov_type='cluster', cov_kwds={'groups': cid})
    m1_hc1 = sm.OLS(ln_r, X1).fit(cov_type='HC1')
    X2 = sm.add_constant(np.column_stack([phi2, phi0]))
    m2_cl = sm.OLS(ln_r, X2).fit(cov_type='cluster', cov_kwds={'groups': cid})
    m2_hc1 = sm.OLS(ln_r, X2).fit(cov_type='HC1')

    curved_feature = -0.5 * np.log(np.maximum(1.0 - phi2, 1e-12))
    X3 = sm.add_constant(np.column_stack([phi2, curved_feature]))
    m3_cl = sm.OLS(ln_r, X3).fit(cov_type='cluster', cov_kwds={'groups': cid})

    c_dom = np.asarray(d['ln_chain_domain'])
    c_quad = np.asarray(d['ln_chain_quad'])
    c_dom_low = np.asarray(d['ln_chain_domain_lower'])
    c_dom_high = np.asarray(d['ln_chain_domain_upper'])
    L_corr = -ln_r
    assert np.max(np.abs((c_dom + c_quad) - L_corr)) < 1e-11
    assert len(c_dom_low) == len(c_dom) and len(c_dom_high) == len(c_dom)
    assert np.max(np.abs((c_dom_low + c_dom_high) - c_dom)) < 1e-11
    st_file_counts = man_df['station'].value_counts()
    n_unique_st_sampled = int(st_file_counts.size)
    mult_hist = {str(int(k)): int(v) for k, v in st_file_counts.value_counts().sort_index().items()}
    assert sum(mult_hist.values()) == n_unique_st_sampled
    assert sum(int(k) * v for k, v in mult_hist.items()) == len(man_df)
    sel_c = np.abs(L_corr) > 0.005
    ratio_dom = c_dom[sel_c] / L_corr[sel_c]
    ratio_quad = c_quad[sel_c] / L_corr[sel_c]

    def summ(arr_pct):
        a = np.asarray(arr_pct) * 100.0
        return {k: float(v) for k, v in {
            'median': np.median(a), 'mean': np.mean(a),
            'q05': np.percentile(a, 5), 'q25': np.percentile(a, 25),
            'q75': np.percentile(a, 75), 'q95': np.percentile(a, 95),
            'q01': np.percentile(a, 1), 'q99': np.percentile(a, 99),
        }.items()}

    qs = np.quantile(phi2, [0.0, 0.25, 0.5, 0.75, 1.0])
    quart_out = []
    for q in range(4):
        sel = (phi2 >= qs[q]) & (phi2 <= qs[q + 1] if q == 3 else phi2 < qs[q + 1])
        quart_out.append({
            'quartile': f'Q{q+1}',
            'phi_m2_hf_range_pct': [float(qs[q]*100), float(qs[q+1]*100)],
            'n_hours': int(sel.sum()),
            'g_t_mean_pct': float(np.mean(g_t_pct[sel])),
            'g_t_median_pct': float(np.median(g_t_pct[sel])),
        })

    mech = {
        'n_pure_wpm_station_year_files_sampled': int(len(detail_parts)),
        'n_unique_station_year_clusters': int(len(np.unique(cid))),
        'n_unique_stations_in_sampled_files': n_unique_st_sampled,
        'sampled_station_multiplicity_file_counts': mult_hist,
        'sampling_seed': int(args.seed),
        'sampling_frame': 'Pure WPM station-year files (2013-2024, zero 42/43-token rows, >1000 51/52-token rows), simple random sample without replacement',
        'n_hourly_spectra': int(len(ln_r)),
        'tail_definition': 'Native WPM discrete bins with center frequency > 0.40 Hz (0.405, 0.425, 0.445, 0.465, 0.485 Hz), weighted by official bandwidths (0.02 Hz each); denominator is native WPM moment',
        'exact_operator_moment_identity': {
            'formula': 'ln(T_n/T_c) = 0.5 * ln((1 - x2)/(1 - x0)), with x_k = (m_k_native - m_k_ref)/m_k_native',
            'max_abs_residual_log_units': float(err_max_global),
            'r_squared_exact': 1.0,
        },
        'first_order_linear_approximation': {
            'formula': '0.5 * (x0 - x2)',
            'r_squared_fixed_slope': r2_fixed_identity_linear,
            'r_squared_with_intercept_free_slope': float(1.0 - np.sum(approx_err ** 2) / np.sum((ln_r - ln_r.mean()) ** 2)) if False else float(sm.OLS(ln_r, sm.add_constant(approx)).fit().rsquared),
            'free_slope_estimate': float(sm.OLS(ln_r, sm.add_constant(approx)).fit().params[1]),
            'mae_pct': float(np.mean(np.abs(approx_err)) * 100.0),
            'rmse_pct': float(np.sqrt(np.mean(approx_err ** 2)) * 100.0),
            'q95_abs_error_pct': float(np.percentile(np.abs(approx_err), 95) * 100.0),
        },
        'hf_tail_share_distributions_pct': {
            'phi_m0_hf': summ(phi0), 'phi_m2_hf': summ(phi2),
        },
        'univariate_hf_tail_regression_cluster_station_year': {
            'slope_per_unit_phi_m2': float(m1_cl.params[1]), 'se_cluster': float(m1_cl.bse[1]),
            'ci95_cluster': m1_cl.conf_int()[1].tolist(), 'p_cluster': float(m1_cl.pvalues[1]),
            'se_hc1_for_comparison': float(m1_hc1.bse[1]), 'ci95_hc1_for_comparison': m1_hc1.conf_int()[1].tolist(),
            'r_squared': float(m1_cl.rsquared),
        },
        'bivariate_hf_tail_regression_cluster_station_year': {
            'b_phi_m2': float(m2_cl.params[1]), 'b_phi_m2_ci95': m2_cl.conf_int()[1].tolist(), 'b_phi_m2_p': float(m2_cl.pvalues[1]),
            'b_phi_m0': float(m2_cl.params[2]), 'b_phi_m0_ci95': m2_cl.conf_int()[2].tolist(), 'b_phi_m0_p': float(m2_cl.pvalues[2]),
            'intercept': float(m2_cl.params[0]), 'intercept_ci95': m2_cl.conf_int()[0].tolist(), 'intercept_p': float(m2_cl.pvalues[0]),
            'r_squared': float(m2_cl.rsquared),
        },
        'curvature_model_with_log_tail_term': {
            'b_linear_phi2': float(m3_cl.params[1]), 'b_linear_ci95': m3_cl.conf_int()[1].tolist(), 'b_linear_p': float(m3_cl.pvalues[1]),
            'b_curvature_term': float(m3_cl.params[2]), 'b_curvature_ci95': m3_cl.conf_int()[2].tolist(), 'b_curvature_p': float(m3_cl.pvalues[2]),
            'r_squared': float(m3_cl.rsquared),
        },
        'chain_decomposition_of_log_period_ratio': {
            'definition': 'L_corr = ln(T_c / T_n) = c_dom + c_quad, where c_dom = ln(T_dom / T_n) = c_dom_lower + c_dom_upper and c_quad = ln(T_c / T_dom); T_c is the fine-grid common-domain period on [0.035, 0.395] Hz, T_n is native WPM Tm02, T_dom integrates native discrete WPM bins inside [0.035, 0.395] Hz with official WPM bandwidths, and T_low integrates native WPM bins >= 0.035 Hz with official bandwidths (removing only the 0.0325 Hz bin); c_dom_lower = ln(T_low / T_n) removes the lower boundary bin and c_dom_upper = ln(T_dom / T_low) removes native WPM bins above 0.395 Hz (0.405-0.485 Hz)',
            'max_abs_closure_residual_log': float(np.max(np.abs((c_dom + c_quad) - L_corr))),
            'total_mean_log_correction_pct': float(np.mean(L_corr) * 100.0),
            'domain_component_mean_pct': float(np.mean(c_dom) * 100.0),
            'quadrature_component_mean_pct': float(np.mean(c_quad) * 100.0),
            'domain_share_of_total_pct': float(100.0 * np.sum(c_dom) / np.sum(L_corr)),
            'lower_boundary_component_mean_pct': float(np.mean(c_dom_low) * 100.0),
            'upper_boundary_component_mean_pct': float(np.mean(c_dom_high) * 100.0),
            'lower_boundary_share_of_domain_component_pct': float(100.0 * np.sum(c_dom_low) / np.sum(c_dom)),
            'upper_boundary_share_of_domain_component_pct': float(100.0 * np.sum(c_dom_high) / np.sum(c_dom)),
            'lower_plus_upper_boundary_closure_residual_log': float(np.max(np.abs((c_dom_low + c_dom_high) - c_dom))),
            'quadrature_share_of_total_pct': float(100.0 * np.sum(c_quad) / np.sum(L_corr)),
            'hourly_share_min_abs_correction_pct': 0.5,
            'n_hours_in_hourly_share_stats': int(sel_c.sum()),
            'hourly_domain_share_median_pct': float(100.0 * np.median(ratio_dom)),
            'hourly_domain_share_q25_pct': float(100.0 * np.percentile(ratio_dom, 25)),
            'hourly_domain_share_q75_pct': float(100.0 * np.percentile(ratio_dom, 75)),
        },
        'hourly_operator_bias_pct': {
            't02_m0_m2_period': summ(g_t_pct / 100.0),
        },
        'tail_quartile_stratification': quart_out,
    }

    assert -60.0 < mech['hourly_operator_bias_pct']['t02_m0_m2_period']['median'] < 60.0

    hs_arr = np.asarray(d['hs_n'])
    sel_hs = hs_arr > 0.3
    mech['hourly_operator_bias_pct_hs_gt_0p3_sensitivity'] = {
        'n_hours': int(sel_hs.sum()), **summ(g_t_pct[sel_hs] / 100.0)
    }

    panel_file = os.path.join(args.workdir, 'results', 'monthly_spectral.parquet')
    pdf = pd.read_parquet(panel_file, columns=['station', 'year', 'month', 'm', 'phi_m2_hf'])
    mpm = pdf[(pdf['m'] >= '2013-01') & (pdf['m'] <= '2024-12')].dropna(subset=['phi_m2_hf']).copy()
    mpm['station'] = mpm['station'].astype(str).str.zfill(5)
    yv = mpm['phi_m2_hf'].values
    Xd = pd.get_dummies(mpm['station'], drop_first=True).values.astype(float)
    Xm = pd.get_dummies(mpm['month'], drop_first=True).values.astype(float)
    X = sm.add_constant(np.column_stack([(mpm['year'].values + (mpm['month'].values - 1) / 12.0 - (mpm['year'].mean() + 0.5)), Xd, Xm]))
    mf = sm.OLS(yv, X).fit(cov_type='HAC', cov_kwds={'maxlags': 12})
    mech['pure_wpm_monthly_hf_tail_trend'] = {
        'n_station_months': int(len(mpm)), 'n_stations': int(mpm['station'].nunique()),
        'period': '2013-01 to 2024-12',
        'slope_per_dec_fraction_points': float(mf.params[1] * 1000.0),
        'se_per_dec_fraction_points': float(mf.bse[1] * 1000.0),
        'ci95_per_dec_fraction_points': [float(mf.conf_int()[1][0] * 1000.0), float(mf.conf_int()[1][1] * 1000.0)],
        'p_value': float(mf.pvalues[1]),
        'note': 'phi_m2_hf is a fraction; multiply by 1000 for percentage points per decade (100 * 10 = 1000)',
    }

    rng = np.random.default_rng(7)
    sub_idx = rng.choice(len(ln_r), size=min(20000, len(ln_r)), replace=False)
    pd.DataFrame({
        'phi_m2_hf': phi2[sub_idx], 'phi_m0_hf': phi0[sub_idx],
        'x2_op': xx2[sub_idx], 'x0_op': xx0[sub_idx],
        'ln_ratio_t': ln_r[sub_idx], 'approx_lin': approx[sub_idx],
        'g_t_pct': g_t_pct[sub_idx],
    }).to_csv(os.path.join(res_dir, 'tail_identity_points_20000.csv'), index=False)

    with open(os.path.join(res_dir, 'mechanism_stats.json'), 'w') as fh:
        json.dump(mech, fh, indent=2)
    print('02 complete. Exact identity max residual:', err_max_global,
          'Linear approx R2:', r2_fixed_identity_linear,
          'Domain share:', mech['chain_decomposition_of_log_period_ratio']['domain_share_of_total_pct'], flush=True)

if __name__ == '__main__':
    main()
