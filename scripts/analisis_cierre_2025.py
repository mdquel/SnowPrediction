r"""
Análisis descriptivos de cierre en desarrollo (protocolo 8.32; fuera de los criterios)
====================================================================================

Fijados en el registro 8.32 de analysis/protocolo_test_2026.md (30-12-2026)
antes de calcularlos. Solo datos de desarrollo (hasta el 30-09-2025).

1. Error del nivel. Por vuelo, |B - L|, con L la media observada (HS
   rectificada, con ceros) en los píxeles válidos, y la media en los píxeles con
   nieve (HS > 0,01 m) del mapa combinado menos la HS observada. Se resume con
   el mismo peso por vuelo (MAE). 2024-25: red base (3 semillas), RF, ridge,
   media histórica y nivel observado; mapa combinado con la adaptativa y con la
   fija. 2023-24 (exploratorio): niveles de la red guardados en
   analysis/exploratorio_regla_e_2024.json, ridge de 8.27 sin reajustar y media
   histórica.
2. Control tipo Crumley con k = mediana de los 15 coeficientes de 8.28, junto al
   de k = media; porcentaje de píxeles recortados a 0 con cada k.
3. Bootstrap pareado por teselas (1000 réplicas, semilla 0, dentro de cada
   fecha) de las diferencias de R2 acumulado; mismas teselas para los dos
   modelos de cada par y las tres semillas.
4. Número de vuelos de entrenamiento con dato por píxel de la plantilla.
5. Tablas de apoyo: extensión de nieve el 21-05-2025 con los cuatro umbrales
   (de analysis/metricas_por_vuelo_2025.csv) y SPAEF con el nivel corregido.

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. Los niveles de 2024-25 coinciden con los de la matriz (8.27) (< 1e-9 m).
2. Con el nivel observado, |B - L| = 0 en todos los vuelos.
3. El ridge reconstruido da los mismos coeficientes que la matriz (< 1e-9).
4. Las réplicas del bootstrap con pesos 1 reproducen el R2 de evaluar() (< 1e-6).
5. El control tipo Crumley con k = media reproduce el R2 de 8.28 (< 1e-6).
6. Ninguna fecha posterior al 30-09-2025.

Salida: analysis/analisis_cierre_2025.json
Uso (desde la raíz de repo-moises): python scripts/analisis_cierre_2025.py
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
from metricas_ampliadas_2025 import load, evaluar, date_of, SNOW              # noqa: E402
from matriz_nivel_transformacion_2025 import aplicar, niveles, alinear, ridge  # noqa: E402
from patch_clim_channels import mosaic                                         # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TILE = 256
LIMITE = '20250930'
SEEDS = (7, 42, 123)
N_BOOT = 1000
UMBRALES = (0.01, 0.05, 0.10, 0.20)


def sumas_tesela(p, o, v):
    """Por tesela: n, suma o, suma o^2, SSE en píxeles con nieve observada."""
    m = v & (o > SNOW)
    pp = np.maximum(p, 0.0)
    n = m.sum(axis=(1, 2)).astype(float)
    so = np.where(m, o, 0).sum(axis=(1, 2))
    so2 = np.where(m, o ** 2, 0).sum(axis=(1, 2))
    sse = np.where(m, (o - pp) ** 2, 0).sum(axis=(1, 2))
    return np.stack([n, so, so2, sse], axis=1)


def r2_pesos(W, S):
    t = W @ S
    return 1.0 - t[:, 3] / (t[:, 2] - t[:, 1] ** 2 / t[:, 0])


def sesgo_nieve(ids, H, O, Vc):
    fe = np.array([date_of(t) for t in ids])
    out = {}
    for d in np.unique(fe):
        q = fe == d
        m = Vc[q] & (O[q] > SNOW)
        out[d] = float((np.maximum(H[q], 0)[m] - O[q][m]).mean())
    return out


def main():
    ap = argparse.ArgumentParser(description='Análisis de cierre (8.32)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--rf', default=r'..\experimentos\P6_rf_referencia\rf_referencia_predictions.npz')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--out', default='analysis/analisis_cierre_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)
    fallos = []

    ids, C, O, V = load(os.path.join(a.clim_dir, 'climatologia_sola', 'climatologia_sola_predictions.npz'))
    if any(date_of(t) > LIMITE for t in ids):
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2025.')
    Vc = V & np.isfinite(O)
    fe = np.array([date_of(t) for t in ids])
    fechas = sorted(set(fe))
    matriz = json.load(open('analysis/matriz_nivel_transformacion_2025.json', encoding='utf-8'))
    MF = matriz['fuentes']
    M = {d: float(C[fe == d][Vc[fe == d]].mean()) for d in fechas}
    L = niveles(ids, O, Vc)

    # ---------------- mapas por fuente
    redes = {}
    for s in SEEDS:
        n = f'resunetpp_sat2_B_s{s}'
        i2, p2, _, _ = load(os.path.join(a.b_dir, n, f'{n}_predictions.npz'))
        redes[s] = alinear(ids, i2, p2)
    i2, p2, _, _ = load(a.rf)
    rf = alinear(ids, i2, p2)
    B = {f'red_base_s{s}': niveles(ids, redes[s], Vc) for s in SEEDS}
    B['rf'] = niveles(ids, rf, Vc)
    B['ridge'] = {d: MF['ridge']['nivel_por_fecha'][d]['B'] for d in fechas}
    B['media_historica'] = dict(M)
    B['observado'] = dict(L)
    for f in ('red_base_s7', 'red_base_s42', 'red_base_s123', 'rf'):
        dif = max(abs(B[f][d] - MF[f]['nivel_por_fecha'][d]['B']) for d in fechas)
        if dif > 1e-9:
            fallos.append(f'nivel de {f} distinto de la matriz ({dif:.2e})')

    # ---------------- 1. error del nivel en 2024-25
    nivel_2025 = {}
    for f, b in B.items():
        r = {'por_vuelo': {}}
        for tr in ('A', 'F'):
            H = aplicar(ids, C, Vc, b, tr)
            sn = sesgo_nieve(ids, H, O, Vc)
            for d in fechas:
                r['por_vuelo'].setdefault(d, {'B': b[d], 'L': L[d], 'error_B_m': b[d] - L[d]})
                r['por_vuelo'][d][f'sesgo_nieve_{tr}_m'] = sn[d]
            r[f'MAE_sesgo_nieve_{tr}_m'] = float(np.mean([abs(sn[d]) for d in fechas]))
        r['MAE_B_m'] = float(np.mean([abs(b[d] - L[d]) for d in fechas]))
        nivel_2025[f] = r
    if nivel_2025['observado']['MAE_B_m'] > 1e-12:
        fallos.append('con el nivel observado |B - L| no es 0')
    nivel_2025['red_base_media_3_semillas'] = {
        k: float(np.mean([nivel_2025[f'red_base_s{s}'][k] for s in SEEDS]))
        for k in ('MAE_B_m', 'MAE_sesgo_nieve_A_m', 'MAE_sesgo_nieve_F_m')}

    # ---------------- 1b. error del nivel en 2023-24 (exploratorio)
    e24 = json.load(open('analysis/exploratorio_regla_e_2024.json', encoding='utf-8'))['por_fecha']
    tab = pd.DataFrame(matriz['predictores_por_vuelo'])
    cols = ['frac_nieve_obs', 'frac_observada', 'pers_30d', 'sin_doy', 'cos_doy']
    b_ridge, info = ridge(tab, cols)
    dif_c = max(abs(info['coef_estandarizados'][c] - matriz['ridge']['coef_estandarizados'][c]) for c in cols)
    if dif_c > 1e-9:
        fallos.append(f'ridge reconstruido distinto de la matriz ({dif_c:.2e})')
    y24 = tab.set_index('date')['y']
    nivel_2024 = {'exploratorio': True, 'por_vuelo': {}}
    fechas24 = sorted(e24)
    if any(d > LIMITE for d in fechas24):
        raise SystemExit('STOP')
    for d in fechas24:
        x = e24[d]
        fila = {'L_obs': x['L_obs_m'], 'L_obs_auditoria': float(y24[d]), 'media_historica': x['Cm_m'],
                'ridge': float(b_ridge[d])}
        for s in SEEDS:
            fila[f'red_base_s{s}'] = x[f'L_B{s}_m']
        nivel_2024['por_vuelo'][d] = fila
    for f in ['red_base_s7', 'red_base_s42', 'red_base_s123', 'ridge', 'media_historica']:
        nivel_2024[f'MAE_{f}_m'] = float(np.mean([abs(nivel_2024['por_vuelo'][d][f] - nivel_2024['por_vuelo'][d]['L_obs'])
                                                 for d in fechas24]))
    nivel_2024['MAE_red_base_media_3_semillas_m'] = float(np.mean([nivel_2024[f'MAE_red_base_s{s}_m'] for s in SEEDS]))
    nivel_2024['max_dif_L_obs_vs_auditoria_m'] = float(max(abs(v['L_obs'] - v['L_obs_auditoria'])
                                                          for v in nivel_2024['por_vuelo'].values()))

    # ---------------- 2. control tipo Crumley con la mediana de k
    cr = json.load(open('analysis/control_crumley_amplitud_2025.json', encoding='utf-8'))
    cvs = [v['cv'] for v in cr['vuelos_entrenamiento'] if not v['excluido']]
    k_media, k_mediana = float(np.mean(cvs)), float(np.median(cvs))
    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv('data/tile_georef.csv', dtype={'date': str}).merge(
        split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    tr_geo = geo[geo['exp_temporal_split'] == 'train']
    suma = np.zeros(shape)
    cuenta = np.zeros(shape, np.int32)
    for d in sorted(tr_geo['date'].unique()):
        hs = mosaic(tr_geo[tr_geo['date'] == d], os.path.join(a.dataset, 'masks'), shape).astype(np.float64)
        v = np.isfinite(hs)
        mu, sd = hs[v].mean(), hs[v].std()
        if mu > 0 and sd > 0:
            suma[v] += (hs[v] - mu) / sd
            cuenta[v] += 1
    D = cuenta > 0
    Zg = np.full(shape, np.nan)
    Zg[D] = suma[D] / cuenta[D]
    Zg = (Zg - Zg[D].mean()) / Zg[D].std()
    gi = geo.set_index('tile_id')
    Zt = np.zeros_like(C)
    nT = np.zeros(C.shape, np.int16)
    for i, t in enumerate(ids):
        r, c = int(gi.loc[t, 'row_real']), int(gi.loc[t, 'col_real'])
        z = Zg[r:r + TILE, c:c + TILE]
        Zt[i] = np.where(np.isfinite(z), z, 0.0)
        nT[i] = cuenta[r:r + TILE, c:c + TILE]

    def crumley(b, k):
        out = np.empty_like(C)
        rec = []
        for d in fechas:
            q = fe == d
            raw = b[d] + b[d] * k * Zt[q]
            out[q] = np.maximum(raw, 0.0)
            rec.append(float((raw[Vc[q]] < 0).mean()))
        return out, rec

    crum = {'k_media': k_media, 'k_mediana': k_mediana,
            'coeficientes': [{'fecha': v['fecha'], 'mu_m': v['mu'], 'sigma_m': v['sigma'], 'cv': v.get('cv')}
                             for v in cr['vuelos_entrenamiento']],
            'soporte_Z': 'píxeles con al menos un vuelo de entrenamiento (2021-2023) en la rejilla del MDE; Z = 0 fuera',
            'fuentes': {}}
    for f in [f'red_base_s{s}' for s in SEEDS] + ['observado']:
        rr = {}
        for nombre, k in (('k_media', k_media), ('k_mediana', k_mediana)):
            H, rec = crumley(B[f], k)
            rr[nombre] = {'R2': evaluar(ids, H, O, V)['tal_cual']['R2'],
                          'frac_recortada_por_vuelo': dict(zip(fechas, rec))}
        ref = cr['fuentes'][f]['crumley']['R2']
        if abs(rr['k_media']['R2'] - ref) > 1e-6:
            fallos.append(f'Crumley con k media en {f}: {rr["k_media"]["R2"]:.4f} frente a {ref:.4f}')
        crum['fuentes'][f] = rr
    crum['red_base_media_R2'] = {n: float(np.mean([crum['fuentes'][f'red_base_s{s}'][n]['R2'] for s in SEEDS]))
                                 for n in ('k_media', 'k_mediana')}

    # ---------------- 3. bootstrap pareado por teselas
    S = {}
    for s in SEEDS:
        S[('red_base', s)] = sumas_tesela(redes[s], O, Vc)
        S[('F_red_base', s)] = sumas_tesela(aplicar(ids, C, Vc, B[f'red_base_s{s}'], 'F'), O, Vc)
        S[('A_red_base', s)] = sumas_tesela(aplicar(ids, C, Vc, B[f'red_base_s{s}'], 'A'), O, Vc)
        n = f'resunetpp_clim1_Bclim_s{s}'
        i2, p2, _, _ = load(os.path.join(a.clim_dir, n, f'{n}_predictions.npz'))
        S[('red_clim', s)] = sumas_tesela(alinear(ids, i2, p2), O, Vc)
    S[('A_ridge', 0)] = sumas_tesela(aplicar(ids, C, Vc, B['ridge'], 'A'), O, Vc)
    S[('A_rf', 0)] = sumas_tesela(aplicar(ids, C, Vc, B['rf'], 'A'), O, Vc)
    S[('rf', 0)] = sumas_tesela(rf, O, Vc)
    uno = np.ones((1, len(ids)))
    for (mod, s), x in S.items():
        if mod in ('red_base', 'A_red_base'):
            ref = evaluar(ids, redes[s] if mod == 'red_base'
                          else aplicar(ids, C, Vc, B[f'red_base_s{s}'], 'A'), O, V)['tal_cual']['R2']
            if abs(r2_pesos(uno, x)[0] - ref) > 1e-6:
                fallos.append(f'bootstrap con pesos 1 no reproduce {mod} s{s}')
    rng = np.random.default_rng(0)
    W = np.zeros((N_BOOT, len(ids)))
    for d in fechas:
        idx = np.where(fe == d)[0]
        draw = rng.choice(idx, size=(N_BOOT, idx.size), replace=True)
        for b in range(N_BOOT):
            W[b] += np.bincount(draw[b], minlength=len(ids))
    pares = {'combinacion_vs_red_base': ('F_red_base', 'red_base'),
             'adaptativa_vs_combinacion': ('A_red_base', 'F_red_base'),
             'red_clim_vs_red_base': ('red_clim', 'red_base'),
             'adaptativa_red_base_vs_A_ridge': ('A_red_base', 'A_ridge'),
             'adaptativa_red_base_vs_A_rf': ('A_red_base', 'A_rf'),
             'A_rf_vs_rf_directo': ('A_rf', 'rf')}
    boot = {'n_replicas': N_BOOT, 'semilla': 0, 'pares': {}}
    for nombre, (x, y) in pares.items():
        def r2(mod, s, Wm):
            key = (mod, s) if (mod, s) in S else (mod, 0)
            return r2_pesos(Wm, S[key])
        dif = np.mean([r2(x, s, W) - r2(y, s, W) for s in SEEDS], axis=0)
        obs = float(np.mean([r2(x, s, uno)[0] - r2(y, s, uno)[0] for s in SEEDS]))
        boot['pares'][nombre] = {'diferencia_media_3_semillas': obs,
                                 'IC95': [float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
                                 'frac_replicas_positivas': float((dif > 0).mean())}

    # ---------------- 4. cobertura de la climatología
    ev = Vc & (O > -100)
    cobertura = {'D_pixeles': int(D.sum()),
                 'vuelos_por_pixel_D': {'min': int(cuenta[D].min()), 'p25': float(np.percentile(cuenta[D], 25)),
                                        'mediana': float(np.median(cuenta[D])),
                                        'p75': float(np.percentile(cuenta[D], 75)), 'max': int(cuenta[D].max())},
                 'vuelos_por_pixel_test_2025': {'min': int(nT[ev].min()), 'mediana': float(np.median(nT[ev])),
                                                'max': int(nT[ev].max()),
                                                'frac_con_0': float((nT[ev] == 0).mean())},
                 'n_vuelos_entrenamiento': int(tr_geo['date'].nunique())}

    # ---------------- 5. tablas de apoyo
    pv = pd.read_csv('analysis/metricas_por_vuelo_2025.csv', dtype={'fecha': str})
    q = pv[pv.fecha == '20250521']
    ext = {}
    for mod, g in q.groupby('modelo'):
        ext[mod] = {f'{u:.2f}': {'frac_obs': float(g[f'frac_obs_{u:.2f}'].mean()),
                                 'frac_pred': float(g[f'frac_pred_{u:.2f}'].mean()),
                                 'IoU': float(g[f'IoU_{u:.2f}'].mean()), 'FPR': float(g[f'FP_{u:.2f}'].mean()),
                                 'FNR': float(g[f'FN_{u:.2f}'].mean())} for u in UMBRALES}
    spaef = {}
    for nombre, mapa in (('rf', rf),) + tuple((f'red_base_s{s}', redes[s]) for s in SEEDS) + tuple(
            (f'A_red_base_s{s}', aplicar(ids, C, Vc, B[f'red_base_s{s}'], 'A')) for s in SEEDS):
        e = evaluar(ids, mapa, O, V)
        spaef[nombre] = {'tal_cual': e['tal_cual']['SPAEF'], 'nivel_corregido': e['nivel_corregido']['SPAEF']}

    res = {'descripcion': 'Análisis descriptivos de cierre en desarrollo (protocolo 8.32). Fuera de los criterios.',
           'nivel_2024_25': nivel_2025, 'nivel_2023_24': nivel_2024, 'crumley_mediana': crum,
           'bootstrap': boot, 'cobertura_climatologia': cobertura, 'extension_21_05_2025': ext,
           'spaef': spaef, 'controles': {'fallos': fallos, 'superados': not fallos}}
    if fallos:
        print('Controles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
    print('MAE nivel 2024-25:', {f: round(v['MAE_B_m'], 3) for f, v in nivel_2025.items() if 'MAE_B_m' in v})
    print('MAE sesgo nieve A:', {f: round(v['MAE_sesgo_nieve_A_m'], 3) for f, v in nivel_2025.items()
                                 if 'MAE_sesgo_nieve_A_m' in v})
    print('MAE nivel 2023-24:', {k: round(v, 3) for k, v in nivel_2024.items() if k.startswith('MAE')})
    print('Crumley:', round(k_media, 3), round(k_mediana, 3), crum['red_base_media_R2'])
    for k, v in boot['pares'].items():
        print(f'  {k:32s} {v["diferencia_media_3_semillas"]:+.3f} IC95 [{v["IC95"][0]:+.3f}, {v["IC95"][1]:+.3f}]')
    print('Cobertura:', cobertura)
    print('Controles: SUPERADOS')


if __name__ == '__main__':
    main()
