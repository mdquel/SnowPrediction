r"""
Matriz fuente del nivel x transformación en el test 2025 (fase 1, punto 2; descriptivo)
=======================================================================================

Responde a la revisión (plan experimental, E1 y E2): separar lo que aporta la
fuente del nivel B (la media de HS de cada vuelo) de lo que aporta la regla
que lo combina con la plantilla histórica C. Primero se fija la transformación
y se cambia la fuente; después se fija la fuente y se cambia la transformación.

Soporte: el del flujo original (teselas válidas de cada vuelo de test). B y M
se calculan sobre esa huella, como en el borrador; el dominio fijo D queda como
limitación declarada (auditoría de máscaras, analysis/auditoria_mascaras_2025).

Plantilla C: climatología de las temporadas 2021-2023 (climatologia_sola).
M = media de C en los píxeles válidos del vuelo.

Fuentes del nivel B (media rectificada, max(0, ·), en los píxeles válidos)
--------------------------------------------------------------------------
  media_historica    B = M (control sin información de la fecha)
  ridge              un registro por vuelo de entrenamiento (15), predictores
                     agregados en la huella: fracción de nieve entre observados,
                     fracción observada, persistencia media a 30 días (canales
                     sat_v2) y seno y coseno del día del año; intercepto,
                     penalización 1 tras estandarizar con entrenamiento
  ridge_calendario   solo seno y coseno del día del año
  rf                 RF de referencia (P6, semilla 42)
  red_base_s*        ResUNet++ de 26 canales, mejor época, semillas 7, 42, 123
  red_clim_s*        red de 28 canales con histórico, mejor época
  red_clim_apagada_s* la misma con el histórico apagado en inferencia
  observado          media observada del vuelo (con ceros). Solo diagnóstico

Transformaciones (plan experimental, E1, paso 1)
------------------------------------------------
  F   fija                 max(0, C + B - M)
  P   proporcional         (B / M) * C
  A   adaptativa           P si B < M; F en otro caso (= regla E)
  Fc  fija compensada F*   max(0, C + a), con a tal que la media sea B
  directo                  el mapa del propio modelo (RF y redes)

Diferencia con el flujo registrado: la combinación registrada (hybrid) usa la
media de la red sin rectificar; aquí B se rectifica, como pide el plan. El
control 1 reproduce la registrada con su definición; la diferencia que
introduce la rectificación se guarda en el resultado.

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. hybrid() con la red base reproduce el R2 registrado de la combinación en
   las tres semillas (metricas_ampliadas_2025_regen2024.json), y regla_e() el
   de la adaptativa (metricas_regla_e_2025.json).
2. A coincide con regla_e() en todas las fuentes (diferencia < 1e-9 m).
3. Pruebas unitarias del plan: C = [0, 1, 2], B = 0,5 da A = [0, 0,5, 1] y
   F = [0, 0,5, 1,5] (media 2/3); B = M da A = C; B = 0 da ceros.
4. La media de Fc es B en cada vuelo (diferencia < 1e-6 m).
5. La etiqueta del ridge coincide con la media de teselas de la auditoría de
   máscaras (< 1e-6 m) y el ridge solo se ajusta con vuelos de entrenamiento.
6. Predicciones del RF con la huella MD5 de P6; ninguna fecha posterior al
   30-09-2025.

Salida: analysis/matriz_nivel_transformacion_2025.json
Uso (desde la raíz de repo-moises): python scripts/matriz_nivel_transformacion_2025.py
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas_ampliadas_2025 import load, hybrid, evaluar, date_of, SNOW   # noqa: E402
from descomposicion_por_fecha import regla_e, murphy                       # noqa: E402

REPO = Path(__file__).resolve().parent.parent
TILE = 256
LIMITE = '20250930'
SEEDS = (7, 42, 123)
MD5_RF = '9711319dc5915f1810bd2459389d27a8'
ALPHA = 1.0
TRANSF = ('F', 'P', 'A', 'Fc')


# --------------------------------------------------------------------------
# transformaciones (una fecha: c = plantilla en los píxeles de la fecha,
# v = válidos, B = nivel rectificado)
# --------------------------------------------------------------------------
def t_fija(c, v, B):
    return np.maximum(c + B - c[v].mean(), 0.0)


def t_prop(c, v, B):
    M = c[v].mean()
    if not M > 0:
        raise ValueError('M no positivo: cociente no definido')
    # C tiene valores negativos pequeños (la media histórica conserva los negativos
    # del LiDAR, hasta -0,1 m); se rectifica como en regla_e. No cambia el R2,
    # que ya rectifica las predicciones.
    return np.maximum((B / M) * c, 0.0)


def t_adapt(c, v, B):
    return t_prop(c, v, B) if B < c[v].mean() else t_fija(c, v, B)


def t_comp(c, v, B):
    cv = c[v]
    if B <= 0:
        return np.zeros_like(c)
    lo, hi = B - cv.max() - 1.0, B - cv.min() + 1.0
    for _ in range(200):
        a = 0.5 * (lo + hi)
        if np.maximum(cv + a, 0.0).mean() < B:
            lo = a
        else:
            hi = a
    return np.maximum(c + 0.5 * (lo + hi), 0.0)


FUN = {'F': t_fija, 'P': t_prop, 'A': t_adapt, 'Fc': t_comp}


def pruebas_unitarias():
    c, v = np.array([0.0, 1.0, 2.0]), np.ones(3, bool)
    fallos = []
    if not np.allclose(t_adapt(c, v, 0.5), [0, 0.5, 1]):
        fallos.append('A con C=[0,1,2], B=0,5')
    f = t_fija(c, v, 0.5)
    if not (np.allclose(f, [0, 0.5, 1.5]) and abs(f.mean() - 2 / 3) < 1e-12):
        fallos.append('F con C=[0,1,2], B=0,5')
    if not np.allclose(t_adapt(c, v, 1.0), c):
        fallos.append('A con B=M')
    if not np.allclose(t_adapt(c, v, 0.0), 0):
        fallos.append('A con B=0')
    if abs(t_comp(c, v, 0.5).mean() - 0.5) > 1e-9:
        fallos.append('Fc con B=0,5')
    return fallos


# --------------------------------------------------------------------------
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def alinear(ref_ids, ids, p):
    k = {t: i for i, t in enumerate(ids)}
    return p[np.array([k[t] for t in ref_ids])]


def niveles(ids, p, v):
    """Media rectificada por fecha en los válidos."""
    f = np.array([date_of(t) for t in ids])
    return {d: float(np.maximum(p[f == d][v[f == d]], 0.0).mean()) for d in np.unique(f)}


def aplicar(ids, c, v, B, tr):
    f = np.array([date_of(t) for t in ids])
    out = np.empty_like(c)
    for d in np.unique(f):
        q = f == d
        out[q] = FUN[tr](c[q], v[q], B[d])
    return out


def descomp(ids, p, o, v):
    valid = v & np.isfinite(o)
    m = valid & (o > SNOW)
    pc = np.maximum(p, 0.0)
    fe = np.repeat(np.array([date_of(t) for t in ids]), m.reshape(len(ids), -1).sum(axis=1))
    oo = np.concatenate([o[i][m[i]] for i in range(len(ids))])
    pp = np.concatenate([pc[i][m[i]] for i in range(len(ids))])
    N, A, P, sst, _ = murphy(oo, pp, fe)
    return {'N_SST': N / sst, 'A_SST': A / sst, 'P_SST': P / sst}


def doy(d):
    t = date(int(d[:4]), int(d[4:6]), int(d[6:]))
    return t.timetuple().tm_yday


# --------------------------------------------------------------------------
# predictores agregados por vuelo (píxeles únicos y válidos de la huella)
# --------------------------------------------------------------------------
def agregados(geo, ds):
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)
    filas = []
    for d, g in geo.groupby('date'):
        hs = np.full(shape, np.nan, np.float32)
        sat = np.zeros((3,) + shape, np.float32)            # sat_nieve, sat_observado, pers_nieve_30d
        for t, r, cc in g[['tile_id', 'row_real', 'col_real']].itertuples(index=False):
            m = np.load(os.path.join(ds, 'masks', t)).astype(np.float32)
            s = np.load(os.path.join(ds, 'sat_v2', t)).astype(np.float32)
            if s.shape[0] != 8:
                raise SystemExit(f'STOP: sat_v2 de {t} tiene {s.shape[0]} canales')
            ok = np.isfinite(m) & (m > -100)
            hs[r:r + TILE, cc:cc + TILE][ok] = m[ok]
            for k, ch in enumerate((0, 1, 3)):
                sat[k, r:r + TILE, cc:cc + TILE][ok] = s[ch][ok]
        v = np.isfinite(hs)
        nie, obs, per = sat[0][v], sat[1][v], sat[2][v]
        filas.append({'date': d, 'split': g['exp_temporal_split'].iloc[0],
                      'y': float(np.maximum(hs[v], 0.0).mean()),
                      'frac_nieve_obs': float(nie.sum() / obs.sum()) if obs.sum() > 0 else np.nan,
                      'frac_observada': float(obs.mean()), 'pers_30d': float(per.mean()),
                      'sin_doy': np.sin(2 * np.pi * doy(d) / 365.25),
                      'cos_doy': np.cos(2 * np.pi * doy(d) / 365.25)})
    return pd.DataFrame(filas)


def ridge(tab, cols):
    tr = tab[tab['split'] == 'train']
    X = tr[cols].to_numpy(float)
    mu = np.nanmean(X, axis=0)
    faltan = {c: int(np.isnan(tab[c]).sum()) for c in cols}
    Xa = np.where(np.isnan(tab[cols].to_numpy(float)), mu, tab[cols].to_numpy(float))
    X = np.where(np.isnan(X), mu, X)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z, Za = (X - mu) / sd, (Xa - mu) / sd
    y = tr['y'].to_numpy(float)
    beta = np.linalg.solve(Z.T @ Z + ALPHA * np.eye(len(cols)), Z.T @ (y - y.mean()))
    pred = np.maximum(y.mean() + Za @ beta, 0.0)
    out = dict(zip(tab['date'], pred))
    ajuste = float(np.sqrt(np.mean((np.maximum(y.mean() + Z @ beta, 0) - y) ** 2)))
    return out, {'coef_estandarizados': dict(zip(cols, map(float, beta))), 'intercepto': float(y.mean()),
                 'rmse_entrenamiento_m': ajuste, 'n_entrenamiento': len(tr), 'faltantes': faltan}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Matriz nivel x transformación (2025)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--rf', default=r'..\experimentos\P6_rf_referencia\rf_referencia_predictions.npz')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--out', default='analysis/matriz_nivel_transformacion_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)
    fallos = pruebas_unitarias()

    if md5(a.rf) != MD5_RF:
        raise SystemExit('STOP: las predicciones del RF no son las de P6 (MD5).')
    ids, C, O, V = load(os.path.join(a.clim_dir, 'climatologia_sola', 'climatologia_sola_predictions.npz'))
    if any(date_of(t) > LIMITE for t in ids):
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2025.')
    Vc = V & np.isfinite(O)
    fechas = sorted(set(date_of(t) for t in ids))

    def red(nombre, s):
        if nombre == 'red_base':
            n = f'resunetpp_sat2_B_s{s}'
            return os.path.join(a.b_dir, n, f'{n}_predictions.npz')
        n = f'resunetpp_clim1_Bclim_s{s}'
        suf = '_sinclim' if nombre == 'red_clim_apagada' else ''
        return os.path.join(a.clim_dir, n, f'{n}{suf}_predictions.npz')

    mapas = {}                                               # fuente -> mapa directo alineado
    for nombre in ('red_base', 'red_clim', 'red_clim_apagada'):
        for s in SEEDS:
            i2, p2, _, _ = load(red(nombre, s))
            mapas[f'{nombre}_s{s}'] = alinear(ids, i2, p2)
    i2, p2, _, _ = load(a.rf)
    mapas['rf'] = alinear(ids, i2, p2)

    # control 1: flujo registrado
    ref_h = json.load(open('analysis/metricas_ampliadas_2025_regen2024.json', encoding='utf-8'))[
        'mejor_epoca']['combinacion']['tal_cual']['R2']['por_semilla']
    ref_e = json.load(open('analysis/metricas_regla_e_2025.json', encoding='utf-8'))[
        'mejor_epoca']['regla_E']['tal_cual']['R2']['por_semilla']
    reg = {}
    for k, s in enumerate(SEEDS):
        bp = mapas[f'red_base_s{s}']
        rh = evaluar(ids, hybrid(ids, C, ids, bp, Vc)[0], O, V)['tal_cual']['R2']
        re_ = evaluar(ids, regla_e(ids, C, ids, bp, Vc), O, V)['tal_cual']['R2']
        reg[f's{s}'] = {'combinacion_registrada': [rh, ref_h[k]], 'adaptativa_registrada': [re_, ref_e[k]]}
        if abs(rh - ref_h[k]) > 1e-4 or abs(re_ - ref_e[k]) > 1e-4:
            fallos.append(f'flujo registrado s{s}: {rh:.4f}/{ref_h[k]:.4f}, {re_:.4f}/{ref_e[k]:.4f}')

    # ridge
    split = pd.read_csv(os.path.join(a.dataset, 'dataset_v4_ms_sx200.csv'), dtype={'date': str})
    geo = pd.read_csv('data/tile_georef.csv', dtype={'date': str}).merge(
        split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    tab = agregados(geo, a.dataset)
    aud = pd.read_csv('analysis/auditoria_mascaras_2025.csv', dtype={'fecha': str}).set_index('fecha')
    dif_y = float(np.max(np.abs(tab.set_index('date')['y'] - aud.loc[tab['date'], 'teselas_media_m'].values)))
    if dif_y > 1e-4:
        fallos.append(f'etiqueta del ridge distinta de la auditoría: {dif_y:.2e} m')
    if (tab['split'] == 'train').sum() != 15:
        fallos.append('el ridge no tiene 15 vuelos de entrenamiento')
    cols = ['frac_nieve_obs', 'frac_observada', 'pers_30d', 'sin_doy', 'cos_doy']
    b_ridge, info_ridge = ridge(tab, cols)
    b_cal, info_cal = ridge(tab, ['sin_doy', 'cos_doy'])

    # niveles por fuente
    Bs = {'media_historica': {d: None for d in fechas},
          'ridge': {d: b_ridge[d] for d in fechas},
          'ridge_calendario': {d: b_cal[d] for d in fechas},
          'observado': niveles(ids, O, Vc)}
    for k, p in mapas.items():
        Bs[k] = niveles(ids, p, Vc)
    fe = np.array([date_of(t) for t in ids])
    M = {d: float(C[fe == d][Vc[fe == d]].mean()) for d in fechas}
    Bs['media_historica'] = dict(M)

    res = {'descripcion': ('Matriz fuente del nivel x transformación en el test 2025, sobre las teselas '
                           'válidas de cada vuelo. Descriptivo, fuera de los criterios del protocolo.'),
           'M_por_fecha': M, 'ridge': info_ridge, 'ridge_calendario': info_cal,
           'predictores_por_vuelo': tab.to_dict(orient='records'), 'fuentes': {}}
    dif_a, dif_fc = 0.0, 0.0
    for fuente, B in Bs.items():
        r = {'nivel_por_fecha': {d: {'B': B[d], 'B_obs': Bs['observado'][d], 'sesgo': B[d] - Bs['observado'][d]}
                                 for d in fechas},
             'diagnostico': fuente == 'observado'}
        salidas = {}
        for tr in TRANSF:
            salidas[tr] = aplicar(ids, C, Vc, B, tr)
        if fuente in mapas:
            salidas['directo'] = mapas[fuente]
            ea = np.abs(salidas['A'] - regla_e(ids, C, ids, mapas[fuente], Vc))
            dif_a = max(dif_a, float(np.nanmax(np.where(Vc, ea, 0))))
        for d in fechas:
            q = fe == d
            dif_fc = max(dif_fc, abs(float(salidas['Fc'][q][Vc[q]].mean()) - B[d]))
        f_trunc = {}
        for d in fechas:
            q = fe == d
            raw = C[q] + B[d] - M[d]
            f_trunc[d] = {'frac_truncada': float((raw[Vc[q]] < 0).mean()),
                          'cambio_media_m': float(np.maximum(raw, 0)[Vc[q]].mean() - B[d])}
        r['F_recorte'] = f_trunc
        for tr, p in salidas.items():
            ev = evaluar(ids, p, O, V)
            ev['descomposicion'] = descomp(ids, p, O, V)
            r[tr] = ev
        res['fuentes'][fuente] = r
        print(f'{fuente:22s} ' + '  '.join(f'{tr} {r[tr]["tal_cual"]["R2"]:.3f}' for tr in salidas), flush=True)
    if dif_a > 1e-9:
        fallos.append(f'A distinta de regla_e: {dif_a:.2e} m')
    if dif_fc > 1e-6:
        fallos.append(f'media de Fc distinta de B: {dif_fc:.2e} m')

    # resumen: medias de las tres semillas
    resumen = {}
    for fam in ('red_base', 'red_clim', 'red_clim_apagada'):
        resumen[fam] = {tr: float(np.mean([res['fuentes'][f'{fam}_s{s}'][tr]['tal_cual']['R2'] for s in SEEDS]))
                        for tr in TRANSF + ('directo',)}
    for f in ('media_historica', 'ridge', 'ridge_calendario', 'rf', 'observado'):
        resumen[f] = {tr: res['fuentes'][f][tr]['tal_cual']['R2'] for tr in res['fuentes'][f]
                      if tr in TRANSF + ('directo',)}
    res['resumen_R2'] = resumen
    res['rectificacion_vs_registrada'] = reg
    res['controles'] = {'A_vs_regla_e_max_m': dif_a, 'Fc_media_max_m': dif_fc, 'etiqueta_ridge_max_m': dif_y,
                        'fallos': fallos, 'superados': not fallos}
    if fallos:
        print('\nControles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
    print('\nR2 (medias de 3 semillas en las redes):')
    for f, d in resumen.items():
        print(f'  {f:18s} ' + '  '.join(f'{k} {v:.3f}' for k, v in d.items()))
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
