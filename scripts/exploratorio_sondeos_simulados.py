r"""
Prueba 7: nivel a partir de sondeos simulados (validación 2024)
==============================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 7". Exploratoria y descriptiva.

En cada fecha de 2024 se sortean N píxeles volados del mapa real (los
"sondeos"), N = 5, 10, 25, 100, con 100 repeticiones y semilla fija:
  a. solo nivel:  L = media de max(0, HS) en los N puntos; mapa con la regla E
  b. Pflug:       recta HS = a + b C ajustada en los N puntos; mapa max(0, a + b C)

Climatología y métricas como en las pruebas 4 y 5 (clim_v1 2021-2023,
mosaicos por fecha, R2 y RMSE por tesela en píxeles con nieve). Como la
predicción de cada fecha depende solo de C, las sumas del error se calculan
por intervalos finos de C (0,002 m) con la media de C de cada intervalo; el
control comprueba que esto reproduce el cálculo exacto.

Control: con todos los píxeles volados, la versión a reproduce el techo de
la prueba 2 (0,721245; tolerancia 1e-3).

Salida: analysis/exploratorio_sondeos_simulados.json

Uso (desde la raíz del repo)
----------------------------
    python scripts/exploratorio_sondeos_simulados.py
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

_AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_AQUI, '..', 'data'))
sys.path.insert(0, _AQUI)
from patch_clim_channels import mosaic, season_of  # noqa: E402

TILE = 256
SNOW = 0.01
NS = (5, 10, 25, 100)
REPS = 100
SEED = 2026
BIN = 0.002
TECHO = 0.721245
TOL = 1e-3


def r6(x):
    return round(float(x), 6)


def main():
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    ap = argparse.ArgumentParser(description='Sondeos simulados')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--out', default='analysis/exploratorio_sondeos_simulados.json')
    a = ap.parse_args()
    masks_dir = os.path.join(a.dataset, 'masks')

    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv(a.georef, dtype={'date': str}).merge(split[['tile_id', 'exp_temporal_split']], on='tile_id')
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    geo = geo[geo['exp_temporal_split'].isin(['train', 'val'])].copy()
    if (geo['date'] > '20240930').any():
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2024')
    geo['season'] = geo['date'].map(season_of)
    train, val = geo[geo['exp_temporal_split'] == 'train'], geo[geo['exp_temporal_split'] == 'val']

    suma, cuenta = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
    for d in sorted(train['date'].unique()):
        mz = mosaic(train[train['date'] == d], masks_dir, shape)
        v = np.isfinite(mz)
        suma[v] += mz[v]
        cuenta[v] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        cw = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0).astype(np.float32)

    # --- por fecha: estadísticos por intervalo de C (píxeles con nieve, por tesela) y píxeles volados
    fechas = {}
    exacto = {'sse': 0.0, 'n': 0, 's1': 0.0, 's2': 0.0}
    for d in sorted(val['date'].unique()):
        g = val[val['date'] == d]
        mz = mosaic(g, masks_dir, shape)
        v = np.isfinite(mz)
        hs_v, c_v = np.maximum(mz[v], 0.0).astype(np.float64), cw[v].astype(np.float64)
        L, cm = hs_v.mean(), c_v.mean()
        O, C = [], []
        for t, r, c in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
            m = np.load(os.path.join(masks_dir, t)).astype(np.float32)
            ok = np.isfinite(m) & (m > -100)
            o = np.maximum(m, 0.0)
            snow = ok & (o > SNOW)
            O.append(o[snow])
            C.append(cw[r:r + TILE, c:c + TILE][snow])
        O, C = np.concatenate(O).astype(np.float64), np.concatenate(C).astype(np.float64)
        w = min(1.0, L / cm)
        p = np.maximum(L + w * (C - cm), 0.0)                                       # cálculo exacto (control)
        exacto['sse'] += ((O - p) ** 2).sum()
        exacto['n'] += O.size
        exacto['s1'] += O.sum()
        exacto['s2'] += (O ** 2).sum()
        k = np.floor(C / BIN).astype(np.int64)
        u, inv = np.unique(k, return_inverse=True)
        n_k = np.bincount(inv).astype(np.float64)
        fechas[d] = {'n': n_k, 'c': np.bincount(inv, C) / n_k, 's1': np.bincount(inv, O), 's2': np.bincount(inv, O * O),
                     'hs_v': hs_v, 'c_v': c_v, 'cm': cm, 'L': L}
        print(f'  {d}: {v.sum()} píxeles volados, {O.size} píxeles con nieve evaluados, {u.size} intervalos', flush=True)
    N_tot, S1, S2 = exacto['n'], exacto['s1'], exacto['s2']
    sst = S2 - S1 ** 2 / N_tot

    def total(preds):
        sse = 0.0
        for d, f in fechas.items():
            q = preds[d]
            sse += (f['n'] * q * q - 2 * q * f['s1'] + f['s2']).sum()
        return 1 - sse / sst, float(np.sqrt(sse / N_tot))

    def pred_a(f, L):
        w = min(1.0, L / f['cm'])
        return np.maximum(L + w * (f['c'] - f['cm']), 0.0)

    def pred_b(f, idx):
        x, y = f['c_v'][idx], f['hs_v'][idx]
        if np.ptp(x) < 1e-9:
            return pred_a(f, y.mean())
        b, a0 = np.polyfit(x, y, 1)
        return np.maximum(a0 + b * f['c'], 0.0)

    r2_exacto = 1 - exacto['sse'] / sst
    r2_a_todo, _ = total({d: pred_a(f, f['L']) for d, f in fechas.items()})
    r2_b_todo, rm_b_todo = total({d: pred_b(f, np.arange(f['hs_v'].size)) for d, f in fechas.items()})
    print(f'Control: exacto {r2_exacto:.6f}, por intervalos {r2_a_todo:.6f}, prueba 2 {TECHO}')
    if abs(r2_exacto - TECHO) > TOL or abs(r2_a_todo - TECHO) > TOL:
        raise SystemExit('STOP control: no se reproduce el techo de la prueba 2')

    rng = np.random.default_rng(SEED)
    res = {'descripcion': 'Prueba 7 (exploratoria): nivel a partir de sondeos simulados. Fuera del protocolo 2026.',
           'control': {'R2_exacto': r6(r2_exacto), 'R2_intervalos': r6(r2_a_todo), 'techo_prueba2': TECHO},
           'todos_los_pixeles': {'a_regla_E': r6(r2_a_todo), 'b_recta_Pflug': r6(r2_b_todo), 'b_RMSE': r6(rm_b_todo)},
           'por_N': {}}
    for N in NS:
        ra, rb, ma, mb = [], [], [], []
        for _ in range(REPS):
            pa, pb = {}, {}
            for d, f in fechas.items():
                idx = rng.choice(f['hs_v'].size, N, replace=False)
                pa[d] = pred_a(f, f['hs_v'][idx].mean())
                pb[d] = pred_b(f, idx)
            x, y = total(pa), total(pb)
            ra.append(x[0]); ma.append(x[1]); rb.append(y[0]); mb.append(y[1])
        q = lambda z: {'mediana': r6(np.median(z)), 'p10': r6(np.percentile(z, 10)), 'p90': r6(np.percentile(z, 90))}
        res['por_N'][N] = {'a_regla_E': {'R2': q(ra), 'RMSE': q(ma)}, 'b_recta_Pflug': {'R2': q(rb), 'RMSE': q(mb)},
                           'b_mejor_que_a_en_repeticiones': f'{sum(y > x for x, y in zip(ra, rb))}/{REPS}'}
        print(f'N={N:3d}: a R2 {np.median(ra):.3f} [{np.percentile(ra,10):.3f}, {np.percentile(ra,90):.3f}] | '
              f'b R2 {np.median(rb):.3f} [{np.percentile(rb,10):.3f}, {np.percentile(rb,90):.3f}]', flush=True)
    print(f'Todos los píxeles: a {r2_a_todo:.4f} | b {r2_b_todo:.4f}')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
