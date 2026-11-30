r"""
Prueba 5: nivel a partir del telenivómetro de la CHE (validación 2024)
=====================================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 5". Exploratoria.

1. Nivel observado L(d) de cada vuelo de 2021-2024: media de max(0, mosaico)
   en los píxeles volados (igual que en las pruebas 2 y 4).
2. Estación S(d): columna MEDIA (cm -> m) del telenivómetro CHE N002 en la
   fecha del vuelo. Solo se leen fechas anteriores al 1-10-2024.
3. Calibración solo con 2021-2023 (fechas con dato de estación):
     principal  L = max(0, a S + b)      (mínimos cuadrados)
     secundaria L = a S                  (mínimos cuadrados por el origen)
4. Evaluación en 2024: error del nivel (MAE, sesgo) frente al nivel de la
   red B (media de semillas, analysis/exploratorio_regla_e_2024.json) y mapa
   con A (sumar) y E (w = min(1, L/Cm)), como en la prueba 4.

Criterio (registrado): seguir si el nivel de la estación (principal) tiene
menos MAE que el de B en 2024 Y el R2 de E con ese nivel supera 0,465.

Controles: nada posterior al 30-09-2024; con el nivel observado se reproduce
el techo 2024 de la prueba 2 (tolerancia 1e-4).

Salida: analysis/exploratorio_nivel_estacion.json

Uso (desde la raíz del repo; necesita openpyxl)
-----------------------------------------------
    python scripts/exploratorio_nivel_estacion.py
"""

import argparse
import datetime as dt
import json
import os
import sys
import warnings

import numpy as np
import openpyxl
import pandas as pd

_AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_AQUI, '..', 'data'))
sys.path.insert(0, _AQUI)
from patch_clim_channels import mosaic, season_of  # noqa: E402
from exploratorio_climatologia import acc_add, acc_metrics, acc_new, r6  # noqa: E402
from exploratorio_combinacion_nivel import pred  # noqa: E402

TILE = 256
SNOW = 0.01
TOL = 1e-4
LIMITE = dt.datetime(2024, 10, 1)
ESTACION = ('Articulo 1/Data/izas/LiDAR/Meteo/2026-11-30_jesus/MeteoIzas_Mapunet/'
            'DatosHistoricos_TelenivometroCHE_Izas_.xlsx')
SEEDS = (7, 42, 123)


def leer_estacion(path):
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    out = {}
    for r in list(ws.iter_rows(values_only=True))[1:]:
        d = dt.datetime.strptime(r[0], '%d/%m/%Y')
        if d < LIMITE and r[2] is not None:                                        # control: corte
            out[d.strftime('%Y%m%d')] = float(r[2]) / 100.0
    return out


def main():
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    ap = argparse.ArgumentParser(description='Nivel a partir del telenivómetro CHE')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--estacion', default=ESTACION)
    ap.add_argument('--prueba4', default='analysis/exploratorio_regla_e_2024.json')
    ap.add_argument('--previo', default='analysis/exploratorio_combinacion_nivel.json')
    ap.add_argument('--out', default='analysis/exploratorio_nivel_estacion.json')
    a = ap.parse_args()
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
    est = leer_estacion(a.estacion)

    # --- climatología 2021-2023 y nivel observado por fecha
    suma, cuenta = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
    L_obs = {}
    for d in sorted(train['date'].unique()):
        mz = mosaic(train[train['date'] == d], masks_dir, shape)
        v = np.isfinite(mz)
        suma[v] += mz[v]
        cuenta[v] += 1
        L_obs[d] = float(np.maximum(mz[v], 0.0).mean())
    with np.errstate(invalid='ignore', divide='ignore'):
        cw = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0).astype(np.float32)

    # --- calibración (solo 2021-2023)
    cal = [d for d in sorted(L_obs) if d in est]
    S = np.array([est[d] for d in cal])
    Y = np.array([L_obs[d] for d in cal])
    a_lin, b_lin = np.polyfit(S, Y, 1)
    a_prop = float((S * Y).sum() / (S * S).sum())
    niv = {'lin': lambda s: max(0.0, a_lin * s + b_lin), 'prop': lambda s: a_prop * s}
    print(f'Calibración con {len(cal)} fechas de 2021-2023 (sin estación: '
          f'{[d for d in sorted(L_obs) if d not in est]})')
    print(f'  recta L = {a_lin:.4f} S + {b_lin:+.4f} | proporcional L = {a_prop:.4f} S')

    # --- 2024
    p4 = json.load(open(a.prueba4, encoding='utf-8'))['por_fecha']
    lecturas = ['obs_A', 'obs_E', 'lin_A', 'lin_E', 'prop_A', 'prop_E']
    acc = {k: acc_new() for k in lecturas}
    por_fecha, err = {}, {'lin': [], 'prop': [], 'B': []}
    for d in sorted(val['date'].unique()):
        if d not in est:
            raise SystemExit(f'STOP: {d} sin dato de estación')
        g = val[val['date'] == d]
        mz = mosaic(g, masks_dir, shape)
        v = np.isfinite(mz)
        lo, cm = float(np.maximum(mz[v], 0.0).mean()), float(cw[v].mean())
        L = {'obs': lo, 'lin': niv['lin'](est[d]), 'prop': niv['prop'](est[d])}
        LB = float(np.mean([p4[d][f'L_B{s}_m'] for s in SEEDS]))
        for k in ('lin', 'prop'):
            err[k].append(L[k] - lo)
        err['B'].append(LB - lo)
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
                p = pred(regla, w, L[fuente], cm)
                acc_add(acc[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
                acc_add(acc_d[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
        r2 = {k: acc_metrics(acc_d[k])['R2'] for k in lecturas}
        por_fecha[d] = {'S_m': r6(est[d]), 'L_obs_m': r6(lo), 'Cm_m': r6(cm), 'L_lin_m': r6(L['lin']),
                        'L_prop_m': r6(L['prop']), 'L_B_media_m': r6(LB),
                        'regla_obs': 'multiplica' if lo < cm else 'suma',
                        'regla_lin': 'multiplica' if L['lin'] < cm else 'suma',
                        **{f'R2_{k}': r6(x) for k, x in r2.items()}}
        print(f"  {d} S {est[d]:.2f} | L obs {lo:.3f} lin {L['lin']:.3f} prop {L['prop']:.3f} B {LB:.3f} "
              f"Cm {cm:.3f} | R2 lin A {r2['lin_A']:+.3f} E {r2['lin_E']:+.3f}  prop E {r2['prop_E']:+.3f}")

    tot = {k: {x: (r6(y) if x != 'n_pixeles' else y) for x, y in acc_metrics(acc[k]).items()} for k in lecturas}
    prev = json.load(open(a.previo, encoding='utf-8'))['partes']['techo_2024']['total']
    for r in ('A', 'E'):                                                           # control
        if abs(tot['obs_' + r]['R2'] - prev[r]['R2']) > TOL:
            raise SystemExit(f'STOP control: obs {r} {tot["obs_" + r]["R2"]} frente a {prev[r]["R2"]}')
    nivel = {k: {'MAE_m': r6(np.mean(np.abs(e))), 'sesgo_m': r6(np.mean(e))} for k, e in err.items()}
    r2_B_E = float(np.mean([json.load(open(a.prueba4, encoding='utf-8'))['total'][f'B{s}_E']['R2'] for s in SEEDS]))
    sigue = nivel['lin']['MAE_m'] < nivel['B']['MAE_m'] and tot['lin_E']['R2'] > r2_B_E
    res = {'descripcion': 'Prueba 5 (exploratoria): nivel a partir del telenivómetro CHE. Fuera del protocolo 2026.',
           'control_techo_2024': 'superado',
           'calibracion': {'fechas': cal, 'recta': {'a': r6(a_lin), 'b': r6(b_lin)}, 'proporcional': {'a': r6(a_prop)}},
           'error_nivel_2024': nivel, 'total_2024': tot, 'por_fecha': por_fecha,
           'criterio': {'MAE_estacion_menor_que_B': nivel['lin']['MAE_m'] < nivel['B']['MAE_m'],
                        'R2_E_estacion': tot['lin_E']['R2'], 'R2_E_nivel_B': r6(r2_B_E), 'merece_seguir': bool(sigue)}}
    print('Control superado: con el nivel observado se reproduce el techo 2024')
    print('Error del nivel en 2024:', nivel)
    print({k: tot[k]['R2'] for k in lecturas})
    print('Criterio:', res['criterio'])
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
