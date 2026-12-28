r"""
Control tipo Crumley y curva de amplitud en el test 2025 (fase 1, punto 3; descriptivo)
=====================================================================================

Plan experimental de la revisión, E1, pasos 2 y 3.

Control tipo Crumley (adaptación a Izas de una ley proporcional; no reproduce
los conjuntos físicos de Crumley ni importa el 0,26 de Alaska)
  - Para cada vuelo de entrenamiento j (temporadas 2021-2023): media mu_j y
    desviación sigma_j en sus píxeles válidos, sobre la rejilla del MDE (mosaico
    de teselas, como la climatología). Z_j = (HS_j - mu_j) / sigma_j.
  - Z = promedio de los Z_j por píxel, centrado y normalizado de nuevo en el
    dominio con histórico.
  - k = media de sigma_j / mu_j en los vuelos de entrenamiento.
  - Salida: max(0, B + B * k * Z). Donde no hay histórico, Z = 0 (B uniforme,
    alternativa declarada en el plan); se informa la fracción.

Curva de amplitud (paso 3): para cada vuelo y regla (F, P, A, Fc, Crumley),
desviación típica predicha frente a observada en los píxeles válidos, cociente
de amplitudes, RMSE y R2 del vuelo, frente a B/M.

Fuentes del nivel: red base (semillas 7, 42, 123, mejor época) y, solo como
diagnóstico, el nivel observado. Las reglas F, P, A y Fc son las de
scripts/matriz_nivel_transformacion_2025.py.

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. Con la red base, la adaptativa reproduce el R2 de la matriz (0,441 de media,
   analysis/matriz_nivel_transformacion_2025.json) en las tres semillas.
2. Z tiene media 0 y desviación 1 en el dominio con histórico (< 1e-6).
3. Ningún vuelo posterior al 30-09-2025; Z y k solo con vuelos de entrenamiento.

Salida: analysis/control_crumley_amplitud_2025.json
Uso (desde la raíz de repo-moises): python scripts/control_crumley_amplitud_2025.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'data'))
from metricas_ampliadas_2025 import load, evaluar, date_of, SNOW             # noqa: E402
from matriz_nivel_transformacion_2025 import (aplicar, niveles, alinear,     # noqa: E402
                                               descomp, TRANSF)
from patch_clim_channels import mosaic                                        # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TILE = 256
LIMITE = '20250930'
SEEDS = (7, 42, 123)


def plantilla_z(geo, masks_dir):
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    tr = geo[geo['exp_temporal_split'] == 'train']
    suma = np.zeros(shape)
    cuenta = np.zeros(shape, np.int32)
    vuelos, cv = [], []
    for d in sorted(tr['date'].unique()):
        hs = mosaic(tr[tr['date'] == d], masks_dir, shape).astype(np.float64)
        v = np.isfinite(hs)
        mu, sd = float(hs[v].mean()), float(hs[v].std())
        if not (mu > 0 and sd > 0):
            vuelos.append({'fecha': d, 'mu': mu, 'sigma': sd, 'excluido': True})
            continue
        z = (hs - mu) / sd
        suma[v] += z[v]
        cuenta[v] += 1
        vuelos.append({'fecha': d, 'mu': mu, 'sigma': sd, 'cv': sd / mu, 'excluido': False})
        cv.append(sd / mu)
    with np.errstate(invalid='ignore', divide='ignore'):
        Z = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    D = np.isfinite(Z)
    Z = (Z - Z[D].mean()) / Z[D].std()
    return Z, float(np.mean(cv)), vuelos, shape


def por_fecha(ids, p, O, Vc, B, M):
    fe = np.array([date_of(t) for t in ids])
    out = {}
    for d in np.unique(fe):
        q = fe == d
        v = Vc[q]
        pp, oo = np.maximum(p[q][v], 0.0), O[q][v]
        ss = ((oo - oo.mean()) ** 2).sum()
        out[d] = {'B_M': B[d] / M[d], 'sigma_pred': float(pp.std()), 'sigma_obs': float(oo.std()),
                  'cociente_amplitud': float(pp.std() / oo.std()), 'media_pred': float(pp.mean()),
                  'rmse': float(np.sqrt(((pp - oo) ** 2).mean())),
                  'R2_vuelo': float(1 - ((pp - oo) ** 2).sum() / ss)}
    return out


def main():
    ap = argparse.ArgumentParser(description='Control tipo Crumley y curva de amplitud (2025)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--out', default='analysis/control_crumley_amplitud_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)
    fallos = []

    ids, C, O, V = load(os.path.join(a.clim_dir, 'climatologia_sola', 'climatologia_sola_predictions.npz'))
    if any(date_of(t) > LIMITE for t in ids):
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2025.')
    Vc = V & np.isfinite(O)
    fe = np.array([date_of(t) for t in ids])
    M = {d: float(C[fe == d][Vc[fe == d]].mean()) for d in np.unique(fe)}

    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv('data/tile_georef.csv', dtype={'date': str}).merge(
        split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    Zg, k, vuelos, shape = plantilla_z(geo, os.path.join(a.dataset, 'masks'))
    D = np.isfinite(Zg)
    if abs(Zg[D].mean()) > 1e-6 or abs(Zg[D].std() - 1) > 1e-6:
        fallos.append('Z no está normalizada en D')
    gi = geo.set_index('tile_id')
    Zt = np.zeros_like(C)
    sin_hist = 0
    for i, t in enumerate(ids):
        r, c = int(gi.loc[t, 'row_real']), int(gi.loc[t, 'col_real'])
        z = Zg[r:r + TILE, c:c + TILE]
        sin_hist += int((~np.isfinite(z) & Vc[i]).sum())
        Zt[i] = np.where(np.isfinite(z), z, 0.0)
    frac_sin_hist = sin_hist / int(Vc.sum())

    ref = json.load(open('analysis/matriz_nivel_transformacion_2025.json', encoding='utf-8'))['fuentes']

    def crumley(B):
        out = np.empty_like(C)
        for d in np.unique(fe):
            q = fe == d
            out[q] = np.maximum(B[d] + B[d] * k * Zt[q], 0.0)
        return out

    res = {'descripcion': ('Control tipo Crumley y curva de amplitud en el test 2025, sobre las teselas '
                           'válidas de cada vuelo. Descriptivo, fuera de los criterios del protocolo.'),
           'k': k, 'vuelos_entrenamiento': vuelos, 'frac_sin_historico': frac_sin_hist,
           'M_por_fecha': M, 'fuentes': {}}
    fuentes = {f'red_base_s{s}': None for s in SEEDS}
    fuentes['observado'] = None
    for f in fuentes:
        if f == 'observado':
            B = niveles(ids, O, Vc)
        else:
            n = f'resunetpp_sat2_B_{f.split("_")[-1]}'
            i2, p2, _, _ = load(os.path.join(a.b_dir, n, f'{n}_predictions.npz'))
            B = niveles(ids, alinear(ids, i2, p2), Vc)
        salidas = {tr: aplicar(ids, C, Vc, B, tr) for tr in TRANSF}
        salidas['crumley'] = crumley(B)
        r = {'diagnostico': f == 'observado'}
        for tr, p in salidas.items():
            ev = evaluar(ids, p, O, V)
            r[tr] = {'R2': ev['tal_cual']['R2'], 'SPAEF': ev['tal_cual']['SPAEF'],
                     'descomposicion': descomp(ids, p, O, V), 'por_fecha': por_fecha(ids, p, O, Vc, B, M)}
        cr = salidas['crumley']
        r['crumley']['media_antes_despues_recorte'] = {
            d: {'antes': float((B[d] + B[d] * k * Zt[fe == d])[Vc[fe == d]].mean()),
                'despues': float(cr[fe == d][Vc[fe == d]].mean())} for d in np.unique(fe)}
        refA = ref[f]['A']['tal_cual']['R2']
        if abs(r['A']['R2'] - refA) > 1e-6:
            fallos.append(f'{f}: adaptativa {r["A"]["R2"]:.4f} frente a la matriz {refA:.4f}')
        res['fuentes'][f] = r
        print(f'{f:16s} ' + '  '.join(f'{tr} {r[tr]["R2"]:.3f}' for tr in salidas), flush=True)

    res['resumen_red_base'] = {tr: float(np.mean([res['fuentes'][f'red_base_s{s}'][tr]['R2'] for s in SEEDS]))
                               for tr in TRANSF + ('crumley',)}
    res['controles'] = {'fallos': fallos, 'superados': not fallos}
    if fallos:
        print('\nControles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
    print(f'\nk = {k:.3f}; píxeles sin histórico: {100 * frac_sin_hist:.2f} %')
    print('Red base (media de 3 semillas): ' + '  '.join(f'{t} {v:.3f}' for t, v in res['resumen_red_base'].items()))
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
