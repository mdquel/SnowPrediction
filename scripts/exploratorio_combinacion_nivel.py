r"""
Prueba exploratoria: combinación según el nivel de nieve (sin GPU)
==================================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 2". Fuera del protocolo de 2026.

Regla E (sin parámetros): el contraste de la climatología depende de la nieve
del día respecto a la media de la climatología,

    HS = max(0, L(d) + w * (C - Cm(d))),   w = min(1, L(d) / Cm(d))

que equivale a multiplicar si L(d) < Cm(d) y a sumar si L(d) >= Cm(d).
Se compara con A (sumar, w = 1) y C (multiplicar, w = L/Cm). Climatología:
media de los vuelos (la de la clim_v1), nivel observado de cada fecha.

Dos partes, en la misma ejecución:

  * Comprobación (cuenta): temporadas 2022 y 2023, con climatología causal
    como la clim_v1 (2022 con los vuelos de 2021; 2023 con los de 2021-2022).
    No se han mirado para esta idea.
  * Techo (no cuenta): validación 2024 con la climatología de 2021-2023. La
    idea salió de 2024; sirve para ver cuánto podría dar como máximo.

No se lee ninguna tesela de 2025 ni de 2026.

Controles (si alguno falla, se detiene sin escribir nada)
--------------------------------------------------------
1. Nada posterior al 30-09-2024; temporadas de entrenamiento 2021-2023.
2. En 2024, A y C reproducen el R2 de analysis/exploratorio_climatologia.json
   (tolerancia 1e-4).
3. En cada fecha, E coincide con A si L >= Cm, y con C si L < Cm (por
   construcción).

Criterio (registrado): la idea merece seguir si en 2022-2023 E mejora el R2
de A en al menos 2 de cada 3 fechas con L < Cm y el R2 total de 2022-2023 no
baja.

Salida: analysis/exploratorio_combinacion_nivel.json

Uso (desde la raíz del repo)
----------------------------
    python scripts/exploratorio_combinacion_nivel.py --dataset RUTA/dataset_v4_ms_sx200
"""

import argparse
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

TILE = 256
SNOW = 0.01
LIMITE = '20240930'
TOL = 1e-4
REGLAS = ('A', 'C', 'E')


def pred(regla, w_clim, L, cm):
    if regla == 'A':
        w = 1.0
    elif regla == 'C':
        w = L / cm
    else:
        w = min(1.0, L / cm)
    return np.maximum(L + w * (w_clim - cm), 0.0)


def main():
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    ap = argparse.ArgumentParser(description='Combinación según el nivel de nieve')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--csv', default=None)
    ap.add_argument('--georef', default='data/tile_georef.csv')
    ap.add_argument('--previo', default='analysis/exploratorio_climatologia.json')
    ap.add_argument('--out', default='analysis/exploratorio_combinacion_nivel.json')
    a = ap.parse_args()
    t0 = time.time()
    masks_dir = os.path.join(a.dataset, 'masks')

    split = pd.read_csv(a.csv or os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv(a.georef, dtype={'date': str})
    geo = geo.merge(split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    geo = geo[geo['exp_temporal_split'].isin(['train', 'val'])].copy()          # control 1
    if (geo['date'] > LIMITE).any():
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2024')
    geo['season'] = geo['date'].map(season_of)
    train = geo[geo['exp_temporal_split'] == 'train']
    if sorted(int(s) for s in train['season'].unique()) != [2021, 2022, 2023]:
        raise SystemExit('STOP: las temporadas de entrenamiento no son 2021-2023')

    # --- suma y cuenta de mosaicos por temporada de entrenamiento (cada vuelo pesa igual)
    acc_s = {}
    for s in (2021, 2022, 2023):
        suma, cuenta = np.zeros(shape, np.float64), np.zeros(shape, np.int32)
        for d in sorted(train.loc[train['season'] == s, 'date'].unique()):
            mz = mosaic(train[train['date'] == d], masks_dir, shape)
            v = np.isfinite(mz)
            suma[v] += mz[v]
            cuenta[v] += 1
        acc_s[s] = (suma, cuenta)
        print(f'  temporada {s} acumulada ({(time.time() - t0) / 60:.1f} min)')

    def clim_de(temporadas):
        suma = sum(acc_s[s][0] for s in temporadas)
        cuenta = sum(acc_s[s][1] for s in temporadas)
        with np.errstate(invalid='ignore', divide='ignore'):
            c = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
        return np.where(np.isfinite(c), c, 0.0).astype(np.float32)

    partes = {'comprobacion_2022_2023': [(2022, [2021]), (2023, [2021, 2022])],
              'techo_2024': [(2024, [2021, 2022, 2023])]}
    res = {'descripcion': ('Combinación según el nivel: w = min(1, L/Cm). Comprobación en 2022-2023 '
                           '(climatología causal); techo en 2024 (no cuenta). Fuera del protocolo 2026.'),
           'partes': {}}
    for parte, temporadas in partes.items():
        acc = {r: acc_new() for r in REGLAS}
        por_fecha = {}
        for s, usadas in temporadas:
            cw = clim_de(usadas)
            g_s = geo[geo['season'] == s]
            for d in sorted(g_s['date'].unique()):
                g = g_s[g_s['date'] == d]
                mz = mosaic(g, masks_dir, shape)
                v = np.isfinite(mz)
                L, cm = float(np.maximum(mz[v], 0.0).mean()), float(cw[v].mean())
                acc_d = {r: acc_new() for r in REGLAS}
                for t, r, c in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
                    m = np.load(os.path.join(masks_dir, t)).astype(np.float32)
                    ok = np.isfinite(m) & (m > -100)
                    o = np.maximum(m, 0.0)
                    snow = ok & (o > SNOW)
                    if not snow.any():
                        continue
                    w = cw[r:r + TILE, c:c + TILE]
                    for regla in REGLAS:
                        p = pred(regla, w, L, cm)
                        acc_add(acc[regla], o[snow].astype(np.float64), p[snow].astype(np.float64))
                        acc_add(acc_d[regla], o[snow].astype(np.float64), p[snow].astype(np.float64))
                r2d = {regla: acc_metrics(acc_d[regla])['R2'] for regla in REGLAS}
                ref = 'C' if L < cm else 'A'                                        # control 3
                if abs(r2d['E'] - r2d[ref]) > TOL:
                    raise SystemExit(f'STOP: {d}: E no coincide con {ref} ({r2d["E"]:.6f} frente a {r2d[ref]:.6f})')
                por_fecha[d] = {'temporada': int(s), 'clim_de': usadas, 'L_m': r6(L), 'Cm_m': r6(cm),
                                'poca_nieve': L < cm, **{f'R2_{k}': r6(x) for k, x in r2d.items()}}
                print(f"  {d} L {L:.3f} Cm {cm:.3f} {'poca ' if L < cm else 'mucha'} | "
                      f"A {r2d['A']:+.3f}  C {r2d['C']:+.3f}  E {r2d['E']:+.3f}")
        tot = {regla: acc_metrics(acc[regla]) for regla in REGLAS}
        res['partes'][parte] = {'total': {k: {x: r6(y) if x != 'n_pixeles' else y for x, y in v.items()}
                                          for k, v in tot.items()},
                                'por_fecha': por_fecha}
        print(f"{parte}: R2 total  A {tot['A']['R2']:.4f}  C {tot['C']['R2']:.4f}  E {tot['E']['R2']:.4f} | "
              f"RMSE  A {tot['A']['RMSE']:.4f}  C {tot['C']['RMSE']:.4f}  E {tot['E']['RMSE']:.4f}\n")

    # --- control 2: 2024 reproduce la prueba anterior
    prev = json.load(open(a.previo, encoding='utf-8'))['variantes']
    t24 = res['partes']['techo_2024']['total']
    for regla in ('A', 'C'):
        if abs(t24[regla]['R2'] - prev[regla]['R2']) > TOL:
            raise SystemExit(f'STOP: 2024 {regla}: R2 {t24[regla]["R2"]} frente a {prev[regla]["R2"]} de la prueba anterior')
    res['control_2024_reproduce_prueba_anterior'] = 'superado'

    # --- criterio registrado (solo la comprobación 2022-2023)
    comp = res['partes']['comprobacion_2022_2023']
    poca = [d for d, x in comp['por_fecha'].items() if x['poca_nieve']]
    mejores = sum(comp['por_fecha'][d]['R2_E'] > comp['por_fecha'][d]['R2_A'] for d in poca)
    dr2 = comp['total']['E']['R2'] - comp['total']['A']['R2']
    sigue = bool(poca) and mejores * 3 >= 2 * len(poca) and dr2 >= 0
    res['criterio'] = {'fechas_poca_nieve': poca, 'E_mejor_que_A': f'{mejores}/{len(poca)}',
                       'dif_R2_total_E_menos_A': r6(dr2), 'merece_seguir': sigue}
    print(f'Comprobación 2022-2023: E mejor que A en {mejores}/{len(poca)} fechas de poca nieve; '
          f'R2 total E - A {dr2:+.4f} -> {"MERECE SEGUIR" if sigue else "no merece seguir"} según el criterio')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out} ({(time.time() - t0) / 60:.1f} min)')


if __name__ == '__main__':
    main()
