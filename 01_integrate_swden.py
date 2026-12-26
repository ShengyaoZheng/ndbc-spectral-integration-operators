"""Reintegrate NDBC .swden spectra across five native format families into monthly operator panels.
Usage: python 01_integrate_swden.py --workdir ./run_v3 --swden-cache ./swden --workers 4
Reads station_list_93.csv from the same directory as this script. Downloads any missing station-year files named <station>w<year>.txt.gz from https://www.ndbc.noaa.gov/data/historical/swden/ into --swden-cache and writes monthly_spectral.parquet and summary_json/integration_flow.json under <workdir>/results/.
"""
import argparse
import gzip
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import requests

G = 9.80665
RHO = 1025.0
CF_KWM = RHO * G * G / (64.0 * math.pi) / 1000.0

OLD_F = np.round(np.arange(0.03, 0.4001, 0.01), 4)
OLD_BW = np.full(38, 0.01)
EXT48_F = np.round(np.arange(0.03, 0.5001, 0.01), 4)
EXT48_BW = np.full(48, 0.01)
WPM_F_ALL = np.array(
    [0.020, 0.0325, 0.0375, 0.0425, 0.0475, 0.0525, 0.0575, 0.0625, 0.0675, 0.0725, 0.0775, 0.0825, 0.0875, 0.0925]
    + [round(0.1 + 0.01 * i, 4) for i in range(26)]
    + [0.365, 0.385, 0.405, 0.425, 0.445, 0.465, 0.485]
)
WPM_BW_ALL = np.array([0.010] + [0.005] * 13 + [0.010] * 26 + [0.020] * 7)
WPM_F = WPM_F_ALL[1:]
WPM_BW = WPM_BW_ALL[1:]
WIN_FREE = WPM_F[WPM_F <= 0.40]

REF_SPECS = [
    ('c', 0.035, 0.395, 0.001),
    ('c_hi380', 0.035, 0.380, 0.001),
    ('c_hi390', 0.035, 0.390, 0.001),
    ('c_hi400', 0.035, 0.400, 0.001),
    ('c_lo030', 0.030, 0.395, 0.001),
    ('c_step25', 0.035, 0.395, 0.0025),
]
REF_GRIDS = {tag: np.round(np.arange(lo, hi + 1e-9, st), 6) for tag, lo, hi, st in REF_SPECS}

def interp_zero(E, f_src, f_tgt):

    n_t = len(f_tgt)
    pos = np.clip(np.searchsorted(f_src, f_tgt, side='right') - 1, 0, len(f_src) - 2)
    denom = f_src[pos + 1] - f_src[pos]
    frac = (f_tgt - f_src[pos]) / denom
    out = E[:, pos] * (1.0 - frac[None, :]) + E[:, pos + 1] * frac[None, :]
    outside = (f_tgt < f_src[0]) | (f_tgt > f_src[-1])
    if np.any(outside):
        out[:, outside] = 0.0
    return out

def trap_y(y, grid):
    dx = np.diff(grid)[None, :]
    return ((y[:, :-1] + y[:, 1:]) * 0.5 * dx).sum(axis=1)

def params_from_moments(m0, m1i, m2):
    hs = 4.0 * np.sqrt(np.maximum(m0, 0.0))
    t02 = np.sqrt(np.where(m0 > 0, m0 / np.maximum(m2, 1e-30), np.nan))
    sm = 2.0 * math.pi * hs / (G * np.maximum(t02, 1e-12) ** 2)
    pw = CF_KWM * hs ** 2 * np.where(m0 > 0, m1i / np.maximum(m0, 1e-30), np.nan)
    return hs, t02, sm, pw

def _native_moments(E, f_arr, bw_arr):
    m0 = (E * bw_arr[None, :]).sum(axis=1)
    m2 = (E * (bw_arr * f_arr ** 2)[None, :]).sum(axis=1)
    minv = (E * (bw_arr / f_arr)[None, :]).sum(axis=1)
    return m0, m2, minv

def _dedup_hourly_mean(t_arr, E):

    if len(t_arr) == 0:
        return np.array([], dtype=np.int64), np.zeros((0, E.shape[1])), np.zeros(0), 0
    order = np.argsort(t_arr, kind='mergesort')
    ts, Eo = t_arr[order], E[order]
    u, first, cnts = np.unique(ts, return_index=True, return_counts=True)
    if np.all(cnts == 1):
        ts_u, E_u = ts, Eo
    else:
        ts_u = u
        E_u = np.add.reduceat(Eo, first, axis=0) / cnts[:, None]
    hks = (ts_u // 60).astype(np.int64)
    uh, inv, hcnts = np.unique(hks, return_inverse=True, return_counts=True)
    S = np.zeros((len(uh), E.shape[1]), dtype=np.float64)
    np.add.at(S, inv, E_u)
    return uh, S / hcnts[:, None], hcnts.astype(np.float64), len(t_arr) - len(ts_u)

def process_file(fpath):
    st = os.path.basename(fpath)[:5]
    cnt = {
        'n_header_lines': 0, 'n_bad_token_lines': 0, 'n_bad_time_rows': 0,
        'n_r42': 0, 'n_r43': 0, 'n_r51': 0, 'n_r52_wpm': 0, 'n_r52_ext48': 0,
        'n_qc_fail_rows': 0,
    }
    tw_l, ew_l = [], []   
    t38_l, e38_l = [], [] 
    t48_l, e48_l = [], [] 
    grand_lines = 0
    with gzip.open(fpath, 'rt', encoding='utf-8', errors='replace') as fh:
        for ln in fh:
            p = ln.split()
            if not p:
                continue
            grand_lines += 1
            try:
                int(p[0])
            except Exception:
                cnt['n_header_lines'] += 1
                continue
            nt = len(p)
            fam = None
            if nt == 42:
                tcol, fam = 4, '38'
            elif nt == 43:
                tcol, fam = (5, '38') if (nt >= 5 and p[4].isdigit()) else (4, 'BAD')
            elif nt == 51:
                tcol, fam = 4, 'wpm'
            elif nt == 52:
                if p[4].isdigit():
                    tcol, fam = 5, 'wpm'
                else:
                    tcol, fam = 4, '48'
            else:
                cnt['n_bad_token_lines'] += 1
                continue
            if fam == 'BAD':
                cnt['n_bad_time_rows'] += 1
                continue
            try:
                yy, mm, dd, hh = int(p[0]), int(p[1]), int(p[2]), int(p[3])
                if yy < 100:
                    yy = 1900 + yy if yy >= 50 else 2000 + yy
                minute = int(p[4]) if tcol == 5 else 0
                if not (1996 <= yy <= 2024 and 1 <= mm <= 12 and 1 <= dd <= 31 and 0 <= hh <= 23 and 0 <= minute < 60):
                    cnt['n_bad_time_rows'] += 1
                    continue
            except Exception:
                cnt['n_bad_time_rows'] += 1
                continue
            if fam == 'wpm':
                cnt['n_r51' if nt == 51 else 'n_r52_wpm'] += 1
                tw_l.append(((yy * 13 + mm) * 32 + dd) * 1440 + hh * 60 + minute); ew_l.append(p[tcol:])
            elif fam == '38':
                cnt['n_r42' if nt == 42 else 'n_r43'] += 1
                t38_l.append(((yy * 13 + mm) * 32 + dd) * 1440 + hh * 60 + minute); e38_l.append(p[tcol:])
            else:
                cnt['n_r52_ext48'] += 1
                t48_l.append(((yy * 13 + mm) * 32 + dd) * 1440 + hh * 60 + minute); e48_l.append(p[tcol:])

    tw = np.array(tw_l, dtype=np.int64); ew = np.array(ew_l, dtype=np.float64) if ew_l else np.zeros((0, 47))
    t38 = np.array(t38_l, dtype=np.int64); e38 = np.array(e38_l, dtype=np.float64) if e38_l else np.zeros((0, 38))
    t48 = np.array(t48_l, dtype=np.int64); e48 = np.array(e48_l, dtype=np.float64) if e48_l else np.zeros((0, 48))

    def qc_ok(E):
        return (np.isfinite(E).all(axis=1) & (E.min(axis=1) >= 0.0) & (E.max(axis=1) <= 90.0)) if len(E) else np.zeros(0, dtype=bool)
    qw, q38, q48 = qc_ok(ew), qc_ok(e38), qc_ok(e48)
    cnt['n_qc_fail_rows'] = int((~qw).sum() + (~q38).sum() + (~q48).sum())
    n_qc_pass = int(qw.sum() + q38.sum() + q48.sum())
    tw, ew = tw[qw], ew[qw]
    t38, e38 = t38[q38], e38[q38]
    t48, e48 = t48[q48], e48[q48]

    hw, mw, cw, dupw = _dedup_hourly_mean(tw, ew)
    h38, m38, c38, dup38 = _dedup_hourly_mean(t38, e38)
    h48, m48, c48, dup48 = _dedup_hourly_mean(t48, e48)
    n_dup_removed = int(dupw + dup38 + dup48)
    n_valid_rows = n_qc_pass

    uhk_all = np.unique(np.concatenate([hw, h38, h48])) if (len(hw) + len(h38) + len(h48)) else np.array([], dtype=np.int64)
    if len(uhk_all) == 0:
        out_c = {**cnt, 'n_qc_pass_rows': 0, 'n_dup_ts_removed': 0, 'n_unique_ts': 0, 'n_hours_total': 0, 'n_hours_valid_param': 0, 'n_hours_used_in_months': 0}
        return [], out_c, st

    nh = len(uhk_all)
    def expand(hk_arr, val_arr, cnt_arr, ncol):
        M = np.zeros((nh, ncol)); C = np.zeros(nh)
        pos = np.searchsorted(hk_arr, uhk_all)
        ok = pos < nh
        ok2 = np.zeros(nh, dtype=bool)
        idx = np.clip(pos, 0, nh - 1)
        valid = (pos < nh) & (hk_arr[np.clip(pos, 0, max(len(hk_arr) - 1, 0))] == uhk_all) if len(hk_arr) else np.zeros(nh, dtype=bool)
        M[valid] = val_arr[pos[valid]]
        C[valid] = cnt_arr[pos[valid]]
        return M, C

    mw47, cw_h = expand(hw, mw, cw, 47)
    m38, c38_h = expand(h38, m38, c38, 38)
    m48, c48_h = expand(h48, m48, c48, 48)
    cnt_nonwpm = c38_h + c48_h
    is_wpm_hour = (cw_h > 0) & (cw_h >= cnt_nonwpm)
    use_ext48_hour = (~is_wpm_hour) & (c48_h > c38_h) & (c48_h > 0)

    mw_biz = mw47[:, 1:]  

    m0w, m2w, m1iw = _native_moments(mw_biz, WPM_F, WPM_BW)
    m038, m238, m1i38 = _native_moments(m38, OLD_F, OLD_BW)
    m048, m248, m1i48 = _native_moments(m48, EXT48_F, EXT48_BW)

    m0n = np.where(is_wpm_hour, m0w, np.where(use_ext48_hour, m048, m038))
    m2n = np.where(is_wpm_hour, m2w, np.where(use_ext48_hour, m248, m238))
    t01n = np.where(is_wpm_hour, m1iw / np.maximum(m0w, 1e-30), np.where(use_ext48_hour, m1i48 / np.maximum(m048, 1e-30), m1i38 / np.maximum(m038, 1e-30)))
    hs_n = 4.0 * np.sqrt(np.maximum(m0n, 0.0))
    t02_n = np.sqrt(np.where(m0n > 0, m0n / np.maximum(m2n, 1e-30), np.nan))
    sm_n = 2.0 * math.pi * hs_n / (G * np.maximum(t02_n, 1e-12) ** 2)
    pw_n = CF_KWM * hs_n ** 2 * t01n

    sa_w = interp_zero(mw_biz, WPM_F, WPM_F)
    sa_38 = interp_zero(m38, OLD_F, WPM_F)
    sa_48 = interp_zero(m48, EXT48_F, WPM_F)
    s_a = np.where(is_wpm_hour[:, None], sa_w, np.where(use_ext48_hour[:, None], sa_48, sa_38))
    wa = s_a * WPM_BW[None, :]
    hs_a, t02_a, sm_a, pw_a = params_from_moments(wa.sum(axis=1), (wa / WPM_F[None, :]).sum(axis=1), (wa * (WPM_F ** 2)[None, :]).sum(axis=1))

    win_idx = np.isin(WPM_F, WIN_FREE)
    sb_w = mw_biz[:, win_idx]
    sb_38 = interp_zero(m38, OLD_F, WIN_FREE)
    sb_48 = interp_zero(m48, EXT48_F, WIN_FREE)
    s_b = np.where(is_wpm_hour[:, None], sb_w, np.where(use_ext48_hour[:, None], sb_48, sb_38))
    hs_b, t02_b, sm_b, pw_b = params_from_moments(trap_y(s_b, WIN_FREE), trap_y(s_b / WIN_FREE[None, :], WIN_FREE), trap_y(s_b * (WIN_FREE ** 2)[None, :], WIN_FREE))

    h_dict = {
        'hk': uhk_all,
        'hs_n': hs_n, 't02_n': t02_n, 'sm_n': sm_n, 'pw_n': pw_n,
        'hs_a': hs_a, 't02_a': t02_a, 'sm_a': sm_a, 'pw_a': pw_a,
        'hs_b': hs_b, 't02_b': t02_b, 'sm_b': sm_b, 'pw_b': pw_b,
        'is_wpm_h': is_wpm_hour.astype(np.float64),
        'use_ext48_h': use_ext48_hour.astype(np.float64),
    }
    tail_bw_m = WPM_F > 0.40
    phi_m0_h = (mw_biz[:, tail_bw_m] * WPM_BW[tail_bw_m][None, :]).sum(axis=1) / np.maximum(m0w, 1e-30)
    phi_m2_h = (mw_biz[:, tail_bw_m] * WPM_BW[tail_bw_m][None, :] * (WPM_F[tail_bw_m] ** 2)[None, :]).sum(axis=1) / np.maximum(m2w, 1e-30)
    h_dict['phi_m0_hf_h'] = np.where(is_wpm_hour, phi_m0_h, np.nan)
    h_dict['phi_m2_hf_h'] = np.where(is_wpm_hour, phi_m2_h, np.nan)

    for tag, g in REF_GRIDS.items():
        sc_w = interp_zero(mw_biz, WPM_F, g)
        sc_38 = interp_zero(m38, OLD_F, g)
        sc_48 = interp_zero(m48, EXT48_F, g)
        sc = np.where(is_wpm_hour[:, None], sc_w, np.where(use_ext48_hour[:, None], sc_48, sc_38))
        hs, t02, sm, pw = params_from_moments(trap_y(sc, g), trap_y(sc / g[None, :], g), trap_y(sc * (g ** 2)[None, :], g))
        h_dict[f'hs_{tag}'] = hs
        h_dict[f't02_{tag}'] = t02
        h_dict[f'sm_{tag}'] = sm
        h_dict[f'pw_{tag}'] = pw

    hdf = pd.DataFrame(h_dict)
    hh_arr = uhk_all % 24
    rem = uhk_all // (24 * 32)
    mm_arr = rem % 13
    yy_arr = rem // 13
    hdf['year'] = yy_arr.astype(int)
    hdf['month'] = mm_arr.astype(int)
    assert np.all((yy_arr >= 1996) & (yy_arr <= 2024)) and np.all((mm_arr >= 1) & (mm_arr <= 12))

    param_cols = [c for c in hdf.columns if c.startswith(('hs_', 't02_', 'sm_', 'pw_'))]
    valid_param = np.isfinite(hdf[param_cols].values).all(axis=1) & (hdf['hs_n'].values > 0) & (hdf['t02_n'].values > 0)
    n_h_valid_param = int(valid_param.sum())
    hv = hdf[valid_param].copy()

    out = []
    used_hours = 0
    for (yy, mo), grp in hv.groupby(['year', 'month']):
        nh_m = len(grp)
        if nh_m < 10:
            continue
        used_hours += nh_m
        w_sub = grp[grp['is_wpm_h'] > 0.5]
        row = {
            'station': st, 'year': int(yy), 'month': int(mo),
            'm': f'{int(yy):04d}-{int(mo):02d}',
            'n': int(nh_m),
            'n_wpm_h': int(np.sum(grp['is_wpm_h'] > 0.5)),
            'n_old_h': int(np.sum(grp['is_wpm_h'] <= 0.5)),
            'n_ext48_h': int(np.sum(grp['use_ext48_h'] > 0.5)),
            'frac_wpm': float(np.mean(grp['is_wpm_h'] > 0.5)),
            'frac_ext48': float(np.mean(grp['use_ext48_h'] > 0.5)),
        }
        for c in param_cols:
            row[c] = float(grp[c].mean())
        row['phi_m0_hf'] = float(w_sub['phi_m0_hf_h'].mean()) if len(w_sub) >= 10 else None
        row['phi_m2_hf'] = float(w_sub['phi_m2_hf_h'].mean()) if len(w_sub) >= 10 else None
        out.append(row)

    cnt.update({
        'n_qc_pass_rows': int(n_valid_rows),
        'n_dup_ts_removed': int(n_dup_removed),
        'n_unique_ts': int(n_valid_rows - n_dup_removed),
        'n_hours_total': int(nh),
        'n_hours_valid_param': int(n_h_valid_param),
        'n_hours_used_in_months': int(used_hours),
    })
    return out, cnt, st

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--swden-cache', required=True)
    ap.add_argument('--y0', type=int, default=1996)
    ap.add_argument('--y1', type=int, default=2024)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    res_dir = os.path.join(args.workdir, 'results')
    os.makedirs(res_dir, exist_ok=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    st_cands = [
        os.path.join(script_dir, 'station_list_93.csv'),
        os.path.join(args.workdir, 'data', 'station_list_93.csv'),
        os.path.normpath(os.path.join(script_dir, '..', 'data', 'station_list_93.csv')),
    ]
    st_cache = next((p for p in st_cands if os.path.exists(p)), None)
    if st_cache:
        stas = sorted({str(x).strip().zfill(5) for x in pd.read_csv(st_cache, dtype=str)['station'].dropna().tolist()})
    else:
        raise FileNotFoundError('station_list_93.csv is required alongside this script.')

    lmap = {}
    try:
        r = requests.get('https://www.ndbc.noaa.gov/data/historical/swden/', headers={'User-Agent': 'Mozilla/5.0'}, timeout=20)
        hrefs = set(re.findall(r'href="([^"?]+\.txt\.gz)"', r.text))
        lmap = {h.lower(): h for h in hrefs if re.fullmatch(r'[a-z0-9]{5}w\d{4}\.txt\.gz', h.lower())}
    except Exception:
        pass

    files, to_dl = [], []
    for st in stas:
        for yr in range(args.y0, args.y1 + 1):
            fn0 = f'{st.lower()}w{yr}.txt.gz'
            lp = os.path.join(args.swden_cache, fn0)
            if os.path.exists(lp) and os.path.getsize(lp) > 0:
                files.append(lp)
            elif fn0 in lmap:
                to_dl.append((lmap[fn0], lp))
    if to_dl:
        from concurrent.futures import ThreadPoolExecutor
        def dl(item):
            h, lp = item
            u = 'https://www.ndbc.noaa.gov/data/historical/swden/' + h
            for _ in range(3):
                try:
                    rr = requests.get(u, headers={'User-Agent': 'Mozilla/5.0'}, timeout=120)
                    if rr.status_code == 200 and len(rr.content) > 100:
                        open(lp, 'wb').write(rr.content)
                        return lp
                except Exception:
                    pass
            return None
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(dl, to_dl):
                if res:
                    files.append(res)
    files = sorted(set(files))

    all_rows = []
    cnt_keys = None
    tot_cnt = None
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, (rows, cnt, st) in enumerate(ex.map(process_file, files, chunksize=4)):
            all_rows.extend(rows)
            if cnt_keys is None:
                cnt_keys = list(cnt.keys())
                tot_cnt = {k: 0 for k in cnt_keys}
            for k in cnt_keys:
                tot_cnt[k] += cnt[k]
            if (i + 1) % 300 == 0:
                print(f'Processed {i+1}/{len(files)} files, monthly records {len(all_rows)}', flush=True)

    df = pd.DataFrame(all_rows).sort_values(['station', 'year', 'month']).reset_index(drop=True)
    df.to_parquet(os.path.join(res_dir, 'monthly_spectral.parquet'), index=False)
    df.to_csv(os.path.join(res_dir, 'monthly_spectral.csv'), index=False)
    json.dump({'station_ids_93': stas}, open(os.path.join(res_dir, 'station_ids.json'), 'w'), indent=2)
    pd.DataFrame({'station': stas}).to_csv(os.path.join(res_dir, 'station_list_93.csv'), index=False)

    flow = {
        **tot_cnt,
        'n_files_processed': len(files),
        'n_station_months': int(len(df)),
        'n_stations': int(df['station'].nunique()),
        'n_calendar_months': int(df['m'].nunique()),
        'n_pure_legacy_months_frac0': int((df['frac_wpm'] == 0.0).sum()),
        'n_pure_wpm_months_frac1': int((df['frac_wpm'] == 1.0).sum()),
        'n_intermediate_frac_wpm_months': int(((df['frac_wpm'] > 0.0) & (df['frac_wpm'] < 1.0)).sum()),
        'n_D_gt_0p5_months': int((df['frac_wpm'] > 0.5).sum()),
        'sum_n_hours_in_monthly_panel': int(df['n'].sum()),
        'n_hours_excluded_by_month_lt10h_threshold': int(tot_cnt['n_hours_valid_param'] - df['n'].sum()),
        'n_raw_data_rows_sum_by_token_class': int(tot_cnt['n_r42'] + tot_cnt['n_r43'] + tot_cnt['n_r51'] + tot_cnt['n_r52_wpm'] + tot_cnt['n_r52_ext48']),
    }
    assert flow['n_raw_data_rows_sum_by_token_class'] == (tot_cnt['n_qc_pass_rows'] + tot_cnt['n_qc_fail_rows'])
    assert tot_cnt['n_qc_pass_rows'] + tot_cnt['n_qc_fail_rows'] + tot_cnt['n_bad_time_rows'] == flow['n_raw_data_rows_sum_by_token_class']
    assert tot_cnt['n_qc_pass_rows'] - tot_cnt['n_dup_ts_removed'] == tot_cnt['n_unique_ts']
    assert int(df['n_wpm_h'].sum() + df['n_old_h'].sum()) == int(df['n'].sum())
    flow['flow_conservation_checks_passed'] = True
    json.dump(flow, open(os.path.join(res_dir, 'integration_flow.json'), 'w'), indent=2)
    print(json.dumps(flow, indent=2), flush=True)

if __name__ == '__main__':
    main()
