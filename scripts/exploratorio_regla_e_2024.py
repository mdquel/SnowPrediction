r"""
Prueba 4: regla E en validación 2024 con el nivel de la red B (sin GPU)
======================================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 4". Exploratoria (B eligió su mejor época mirando 2024).

Igual que la parte "techo_2024" de scripts/exploratorio_combinacion_nivel.py
(climatología media de los vuelos de 2021-2023 sobre la rejilla del DEM,
mosaicos por fecha, métricas por tesela en píxeles con nieve), pero el nivel
de cada fecha sale de la red B:

    L_B(d) = media de max(0, mosaico de la predicción de B) en los píxeles
             volados de la fecha (los mismos donde se mide el nivel observado)
    A: HS = max(0, L_B + (C - Cm))
    E: HS = max(0, L_B + w (C - Cm)),  w = min(1, L_B / Cm)

El mosaico de la predicción se construye igual que el de la máscara
(patch_clim_channels.mosaic: mismas teselas, mismo orden, píxel válido de la
máscara; la última tesela que lo cubre es la que queda).

Controles (si alguno falla, se detiene sin escribir nada)
--------------------------------------------------------
1. Las máscaras de 2021-2023 coinciden en md5 con el manifiesto de regen2024
   (las de 2024 y las entradas, en predicciones_b_val2024.py).
3. Con el nivel observado, A, C y E reproducen el techo 2024 de
   analysis/exploratorio_combinacion_nivel.json (tolerancia 1e-4).

Salida: analysis/exploratorio_regla_e_2024.json

Uso (desde la raíz del repo, después de predicciones_b_val2024.py)
------------------------------------------------------------------
    python scripts/exploratorio_regla_e_2024.py
"""

import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

_AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_AQUI, '..', 'data'))
sys.path.insert(0, _AQUI)
from patch_clim_channels import mosaic, season_of  # noqa: E402
from exploratorio_climatologia import acc_add, acc_metrics, acc_new, r6  # noqa: E402
from exploratorio_combinacion_nivel import pred  # noqa: E402
from predicciones_b_val2024 import md5  # noqa: E402

TILE = 256
SNOW = 0.01
TOL = 1e-4
SEEDS = (7, 42, 123)


def main():
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    ap = argparse.ArgumentParser(description='Regla E en 2024 con el nivel de B')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--manifest', default='results/regen2024/para_el_repo/analysis/'
                                          'manifest_dataset_v4_ms_sx200_regen2024.csv')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--previo', default='analysis/exploratorio_combinacion_nivel.json')
    ap.add_argument('--out', default='analysis/exploratorio_regla_e_2024.json')
    ap.add_argument('--con-escalar', action='store_true',
                    help='añade la regla de escalar (C) con el nivel de B (protocolo 8.32; tabla A.10) '
                         'y comprueba que A y E reproducen el JSON anterior')
    a = ap.parse_args()
    t0 = time.time()
    masks_dir = os.path.join(a.dataset, 'masks')

    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv(a.georef, dtype={'date': str})
    geo = geo.merge(split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    geo = geo[geo['exp_temporal_split'].isin(['train', 'val'])].copy()
    if (geo['date'] > '20240930').any():
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2024')
    geo['season'] = geo['date'].map(season_of)
    train, val = geo[geo['exp_temporal_split'] == 'train'], geo[geo['exp_temporal_split'] == 'val']
    if sorted(int(s) for s in train['season'].unique()) != [2021, 2022, 2023] or set(val['season']) != {2024}:
        raise SystemExit('STOP: temporadas inesperadas')

    man = {(r['subdir'], r['name']): r['md5'] for r in csv.DictReader(open(a.manifest, encoding='utf-8'))}
    malos = [t for t in train['tile_id'] if man.get(('masks', t)) != md5(os.path.join(masks_dir, t))]
    if malos:                                                                      # control 1
        raise SystemExit(f'STOP control 1: {len(malos)} máscaras de entrenamiento no coinciden, p. ej. {malos[:3]}')
    print(f'Control 1 superado: {len(train)} máscaras de 2021-2023 con el md5 del manifiesto')

    # --- climatología 2021-2023 (cada vuelo pesa igual)
    suma, cuenta = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
    for d in sorted(train['date'].unique()):
        mz = mosaic(train[train['date'] == d], masks_dir, shape)
        v = np.isfinite(mz)
        suma[v] += mz[v]
        cuenta[v] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        cw = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0).astype(np.float32)
    print(f'  climatología lista ({(time.time() - t0) / 60:.1f} min)')

    # --- predicciones de B en 2024
    pb = {}
    for s in SEEDS:
        n = f'resunetpp_sat2_B_s{s}'
        z = np.load(os.path.join(a.b_dir, n, f'{n}_val2024_predictions.npz'))
        pb[s] = {str(t): p for t, p in zip(z['tile_ids'], z['preds'])}
        if set(pb[s]) != set(val['tile_id']):
            raise SystemExit(f'STOP: las predicciones de s{s} no son las teselas de validación')

    reglas_b = ('A', 'C', 'E') if a.con_escalar else ('A', 'E')
    lecturas = ['obs_A', 'obs_C', 'obs_E'] + [f'B{s}_{r}' for s in SEEDS for r in reglas_b]
    acc = {k: acc_new() for k in lecturas}
    por_fecha = {}
    for d in sorted(val['date'].unique()):
        g = val[val['date'] == d]
        mz = mosaic(g, masks_dir, shape)
        v = np.isfinite(mz)
        L_obs, cm = float(np.maximum(mz[v], 0.0).mean()), float(cw[v].mean())
        niveles = {'obs': L_obs}
        for s in SEEDS:
            mp = np.full(shape, np.nan, np.float32)
            for t, r, c in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
                m = np.load(os.path.join(masks_dir, t)).astype(np.float32)
                ok = np.isfinite(m) & (m > -100)
                mp[r:r + TILE, c:c + TILE][ok] = pb[s][t][ok]
            niveles[f'B{s}'] = float(np.maximum(mp[v], 0.0).mean())
        acc_d = {k: acc_new() for k in lecturas}
        for t, r, c in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
            m = np.load(os.path.join(masks_dir, t)).astype(np.float32)
            ok = np.isfinite(m) & (m > -100)
            o = np.maximum(m, 0.0)
            snow = ok & (o > SNOW)
            if not snow.any():
                continue
            w = cw[r:r + TILE, c:c + TILE]
            for k in lecturas:
                fuente, regla = k.split('_')
                p = pred(regla, w, niveles[fuente], cm)
                acc_add(acc[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
                acc_add(acc_d[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
        r2 = {k: acc_metrics(acc_d[k])['R2'] for k in lecturas}
        por_fecha[d] = {'L_obs_m': r6(L_obs), 'Cm_m': r6(cm),
                        'regla_con_L_obs': 'multiplica' if L_obs < cm else 'suma',
                        **{f'L_B{s}_m': r6(niveles[f'B{s}']) for s in SEEDS},
                        **{f'regla_con_L_B{s}': 'multiplica' if niveles[f'B{s}'] < cm else 'suma' for s in SEEDS},
                        **{f'R2_{k}': r6(x) for k, x in r2.items()}}
        print(f"  {d} L_obs {L_obs:.3f} Cm {cm:.3f} | " +
              ' '.join(f"L_B{s} {niveles[f'B{s}']:.3f}" for s in SEEDS) +
              f" | obs A {r2['obs_A']:+.3f} E {r2['obs_E']:+.3f} | " +
              ' '.join(f"s{s} A {r2[f'B{s}_A']:+.3f} E {r2[f'B{s}_E']:+.3f}" for s in SEEDS), flush=True)

    tot = {k: {x: (r6(y) if x != 'n_pixeles' else y) for x, y in acc_metrics(acc[k]).items()} for k in lecturas}
    prev = json.load(open(a.previo, encoding='utf-8'))['partes']['techo_2024']['total']
    fallos = [f'{r}: {tot["obs_" + r]["R2"]} frente a {prev[r]["R2"]}' for r in ('A', 'C', 'E')
              if abs(tot['obs_' + r]['R2'] - prev[r]['R2']) > TOL]
    if fallos:                                                                     # control 3
        raise SystemExit('STOP control 3: ' + '; '.join(fallos))
    print('Control 3 superado: con el nivel observado se reproduce el techo 2024 de la prueba 2')

    if a.con_escalar:                                                              # control 4
        ant = json.load(open('analysis/exploratorio_regla_e_2024.json', encoding='utf-8'))['total']
        dif = [f'{k}: {tot[k]["R2"]} frente a {ant[k]["R2"]}' for k in ant if abs(tot[k]['R2'] - ant[k]['R2']) > 1e-4]
        if dif:
            raise SystemExit('STOP control 4: ' + '; '.join(dif))
        print('Control 4 superado: A y E reproducen la prueba 4 anterior')
    res = {'descripcion': ('Prueba 4 (exploratoria): regla E en validación 2024 con el nivel de la red B. '
                           'Fuera del protocolo 2026.'),
           'controles': 'superados (md5, pérdida de validación, techo 2024)',
           'total': tot, 'por_fecha': por_fecha,
           'media_semillas': {r: {k: r6(np.mean([tot[f'B{s}_{r}'][k] for s in SEEDS])) for k in ('R2', 'RMSE', 'sesgo')}
                              for r in reglas_b}}
    for s in SEEDS:
        print(f"s{s}: R2 A {tot[f'B{s}_A']['R2']:.4f} E {tot[f'B{s}_E']['R2']:.4f} | "
              f"RMSE A {tot[f'B{s}_A']['RMSE']:.4f} E {tot[f'B{s}_E']['RMSE']:.4f}")
    print('Media de semillas:', res['media_semillas'])
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out} ({(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    main()
