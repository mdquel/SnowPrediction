r"""
Prueba 6: combinar el nivel de la estación y el de la red B
==========================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 6". Exploratoria.

Niveles (sin parámetros nuevos):
  est   L_est = max(0, a S + b), recta de la prueba 5 (calibrada con 2021-2023)
  B     L_B, nivel de la red B de cada semilla
  media (L_est + L_B) / 2                          <- principal
  res   L_est, salvo S < 0,05 m; entonces L_B       <- secundaria

2024 (7 fechas): como las pruebas 4 y 5 (climatología media de 2021-2023,
mosaicos por fecha, métricas por tesela en píxeles con nieve).
2025 (5 fechas, descriptivo): como la prueba 3 (predicciones de B en test y
climatología clim_v1 por tesela). Se lee la estación hasta el 30-09-2025.

Criterio: la combinación principal con la regla E supera en R2 (media de
semillas) a la estación sola y a la red sola en 2024 Y en 2025.

Controles: en 2024 la estación sola y la red sola reproducen las pruebas 5 y
4; en 2025 la red sola reproduce la prueba 3 (tolerancia 1e-4).

Salida: analysis/exploratorio_nivel_combinado.json

Uso (desde la raíz del repo, después de las pruebas 3, 4 y 5)
-------------------------------------------------------------
    python scripts/exploratorio_nivel_combinado.py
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
from patch_clim_channels import mosaic  # noqa: E402
from exploratorio_climatologia import acc_add, acc_metrics, acc_new, r6  # noqa: E402
from exploratorio_combinacion_nivel import pred  # noqa: E402
from exploratorio_nivel_estacion import ESTACION  # noqa: E402
from exploratorio_regla_e_2025 import load  # noqa: E402

TILE = 256
SNOW = 0.01
TOL = 1e-4
UMBRAL = 0.05
SEEDS = (7, 42, 123)
FUENTES = ('est', 'B', 'media', 'res')
LIMITE = dt.datetime(2025, 10, 1)


def leer_estacion(path):
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    out = {}
    for r in list(ws.iter_rows(values_only=True))[1:]:
        d = dt.datetime.strptime(r[0], '%d/%m/%Y')
        if d < LIMITE and r[2] is not None:                                        # nada de 2025-26
            out[d.strftime('%Y%m%d')] = float(r[2]) / 100.0
    return out


def niveles(S, L_B, a, b):
    L_est = max(0.0, a * S + b)
    return {'est': L_est, 'B': L_B, 'media': 0.5 * (L_est + L_B), 'res': L_est if S >= UMBRAL else L_B}


def resumen(acc):
    return {k: {x: (r6(y) if x != 'n_pixeles' else y) for x, y in acc_metrics(v).items()} for k, v in acc.items()}


def main():
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    ap = argparse.ArgumentParser(description='Nivel combinado estación + red B')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--estacion', default=ESTACION)
    ap.add_argument('--clim25', default='results/regen2024/clim_v1/climatologia_sola/climatologia_sola_predictions.npz')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--out', default='analysis/exploratorio_nivel_combinado.json')
    a = ap.parse_args()
    masks_dir = os.path.join(a.dataset, 'masks')
    p3 = json.load(open('analysis/exploratorio_regla_e_2025.json', encoding='utf-8'))
    p4 = json.load(open('analysis/exploratorio_regla_e_2024.json', encoding='utf-8'))
    p5 = json.load(open('analysis/exploratorio_nivel_estacion.json', encoding='utf-8'))
    ca, cb = p5['calibracion']['recta']['a'], p5['calibracion']['recta']['b']
    est = leer_estacion(a.estacion)
    res = {'descripcion': 'Prueba 6 (exploratoria): nivel combinado estación + red B. Fuera del protocolo 2026.',
           'recta_prueba5': {'a': ca, 'b': cb}, 'umbral_reserva_m': UMBRAL}

    # ===================== 2024 (como pruebas 4 y 5)
    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv(a.georef, dtype={'date': str}).merge(split[['tile_id', 'exp_temporal_split']], on='tile_id')
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    train, val = geo[geo['exp_temporal_split'] == 'train'], geo[geo['exp_temporal_split'] == 'val']
    suma, cuenta = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
    for d in sorted(train['date'].unique()):
        mz = mosaic(train[train['date'] == d], masks_dir, shape)
        v = np.isfinite(mz)
        suma[v] += mz[v]
        cuenta[v] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        cw = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), 0.0).astype(np.float32)

    claves = [f's{s}_{f}_{r}' for s in SEEDS for f in FUENTES for r in ('A', 'E')]
    acc = {k: acc_new() for k in claves}
    pf24, err24 = {}, {f: [] for f in FUENTES}
    for d in sorted(val['date'].unique()):
        g = val[val['date'] == d]
        mz = mosaic(g, masks_dir, shape)
        v = np.isfinite(mz)
        lo, cm = float(np.maximum(mz[v], 0.0).mean()), float(cw[v].mean())
        Ls = {s: niveles(est[d], p4['por_fecha'][d][f'L_B{s}_m'], ca, cb) for s in SEEDS}
        for f in FUENTES:
            err24[f].append(np.mean([Ls[s][f] for s in SEEDS]) - lo)
        acc_d = {k: acc_new() for k in claves}
        for t, r, c in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
            m = np.load(os.path.join(masks_dir, t)).astype(np.float32)
            ok = np.isfinite(m) & (m > -100)
            o = np.maximum(m, 0.0)
            snow = ok & (o > SNOW)
            if not snow.any():
                continue
            w = cw[r:r + TILE, c:c + TILE]
            for k in claves:
                s, f, regla = k.split('_')
                p = pred(regla, w, Ls[int(s[1:])][f], cm)
                acc_add(acc[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
                acc_add(acc_d[k], o[snow].astype(np.float64), p[snow].astype(np.float64))
        r2 = {k: acc_metrics(acc_d[k])['R2'] for k in claves}
        pf24[d] = {'S_m': r6(est[d]), 'L_obs_m': r6(lo), 'Cm_m': r6(cm),
                   **{f'L_{f}_m': r6(np.mean([Ls[s][f] for s in SEEDS])) for f in FUENTES},
                   **{f'R2_{f}_E': r6(np.mean([r2[f's{s}_{f}_E'] for s in SEEDS])) for f in FUENTES}}
        print(f"  2024 {d} S {est[d]:.2f} obs {lo:.3f} | " +
              ' '.join(f"{f} {pf24[d][f'L_{f}_m']:.3f}" for f in FUENTES) + ' | E ' +
              ' '.join(f"{f} {pf24[d][f'R2_{f}_E']:+.3f}" for f in FUENTES), flush=True)
    tot24 = resumen(acc)
    fallos = []                                                                    # controles 2024
    for s in SEEDS:
        if abs(tot24[f's{s}_est_E']['R2'] - p5['total_2024']['lin_E']['R2']) > TOL:
            fallos.append(f'2024 est s{s}')
        if abs(tot24[f's{s}_B_E']['R2'] - p4['total'][f'B{s}_E']['R2']) > TOL:
            fallos.append(f'2024 B s{s}')

    # ===================== 2025 (como prueba 3)
    c_ids, c_p, c_o, c_v = load(a.clim25)
    valid = c_v & np.isfinite(c_o)
    snow = valid & (c_o > SNOW)
    dates = np.array([t.split('_')[0] for t in c_ids])
    pf25, err25, tot25 = {}, {f: [] for f in FUENTES}, {}
    preds = {}
    for s in SEEDS:
        n = f'resunetpp_sat2_B_s{s}'
        b_ids, b_p, _, _ = load(os.path.join(a.b_dir, n, f'{n}_predictions.npz'))
        idx = {t: k for k, t in enumerate(b_ids)}
        b_p = b_p[np.array([idx[t] for t in c_ids])]
        for f in FUENTES:
            for r in ('A', 'E'):
                preds[(s, f, r)] = np.empty_like(c_p)
        for d in np.unique(dates):
            k = dates == d
            vk = valid[k]
            L_B = float(np.maximum(b_p[k][vk], 0.0).mean())
            lo = float(np.maximum(c_o[k][vk], 0.0).mean())
            cm = float(c_p[k][vk].mean())
            Ls = niveles(est[d], L_B, ca, cb)
            for f in FUENTES:
                for r in ('A', 'E'):
                    preds[(s, f, r)][k] = pred(r, c_p[k], Ls[f], cm)
                pf25.setdefault(d, {'S_m': r6(est[d]), 'L_obs_m': r6(lo), 'Cm_m': r6(cm)}) \
                    .setdefault(f'L_{f}_m_por_semilla', []).append(r6(Ls[f]))
            for f in FUENTES:
                m = snow[k]
                o_, p_ = c_o[k][m].astype(np.float64), preds[(s, f, 'E')][k][m].astype(np.float64)
                r2 = 1 - ((o_ - p_) ** 2).sum() / ((o_ - o_.mean()) ** 2).sum()
                pf25[d].setdefault(f'R2_{f}_E_por_semilla', []).append(r6(r2))
        for f in FUENTES:
            for r in ('A', 'E'):
                acc_ = acc_new()
                acc_add(acc_, c_o[snow].astype(np.float64), preds[(s, f, r)][snow].astype(np.float64))
                tot25[f's{s}_{f}_{r}'] = {x: (r6(y) if x != 'n_pixeles' else y) for x, y in acc_metrics(acc_).items()}
        if abs(tot25[f's{s}_B_E']['R2'] - p3['semillas'][str(s)]['total']['E']['R2']) > TOL:   # control 2025
            fallos.append(f'2025 B s{s}')
    for d, x in pf25.items():
        for f in FUENTES:
            err25[f].append(np.mean(x[f'L_{f}_m_por_semilla']) - x['L_obs_m'])
        print(f"  2025 {d} S {x['S_m']:.2f} obs {x['L_obs_m']:.3f} | " +
              ' '.join(f"{f} {np.mean(x[f'L_{f}_m_por_semilla']):.3f}" for f in FUENTES) + ' | E ' +
              ' '.join(f"{f} {np.mean(x[f'R2_{f}_E_por_semilla']):+.3f}" for f in FUENTES))
    if fallos:
        raise SystemExit('STOP controles: ' + ', '.join(fallos))
    print('Controles superados (2024: estación sola y red sola; 2025: red sola)')

    def media(tot, f, r, x='R2'):
        return r6(np.mean([tot[f's{s}_{f}_{r}'][x] for s in SEEDS]))
    tabla = {año: {f: {r: {x: media(tot, f, r, x) for x in ('R2', 'RMSE', 'sesgo')} for r in ('A', 'E')}
                   for f in FUENTES} for año, tot in (('2024', tot24), ('2025', tot25))}
    errn = {año: {f: {'MAE_m': r6(np.mean(np.abs(e[f]))), 'sesgo_m': r6(np.mean(e[f]))} for f in FUENTES}
            for año, e in (('2024', err24), ('2025', err25))}
    ok = {año: tabla[año]['media']['E']['R2'] > max(tabla[año]['est']['E']['R2'], tabla[año]['B']['E']['R2'])
          for año in ('2024', '2025')}
    res.update({'controles': 'superados', 'media_semillas': tabla, 'error_nivel': errn,
                'por_semilla_2024': tot24, 'por_semilla_2025': tot25, 'por_fecha_2024': pf24, 'por_fecha_2025': pf25,
                'criterio': {'media_supera_a_ambas_2024': ok['2024'], 'media_supera_a_ambas_2025': ok['2025'],
                             'merece_seguir': ok['2024'] and ok['2025']}})
    for año in ('2024', '2025'):
        print(f'{año}: R2 E ' + ' '.join(f"{f} {tabla[año][f]['E']['R2']:.4f}" for f in FUENTES) +
              ' | R2 A ' + ' '.join(f"{f} {tabla[año][f]['A']['R2']:.4f}" for f in FUENTES))
        print(f'      error nivel ' + ' '.join(f"{f} {errn[año][f]['MAE_m']:.3f}/{errn[año][f]['sesgo_m']:+.3f}"
                                               for f in FUENTES))
    print('Criterio:', res['criterio'])
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
