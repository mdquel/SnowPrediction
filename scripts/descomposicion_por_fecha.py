r"""
Descomposición del error por fecha (protocolo 2026, enmienda 4, apartado 8.22)
=============================================================================

Para todos los modelos del apartado 4, la regla E (8.19) y el RF (8.21), con
la mejor época y con la última, tal cual, en el test de 2025. Mismos píxeles
que el R²: con nieve (HS > 0,01 m) y dato válido; predicción recortada a 0,
como en scripts/metricas_ampliadas_2025.py.

Por fecha d, con n_d píxeles:
    b_d          media(p) - media(o)
    σ_d, σ̂_d     desviaciones típicas poblacionales de o y de p
    r_d          Pearson entre o y p
    SSE_d = n_d [ b_d² + (σ̂_d - r_d σ_d)² + (1 - r_d²) σ_d² ]     (sin resto)
Suma sobre fechas:
    Nivel    N = Σ n_d b_d²
    Amplitud A = Σ n_d (σ̂_d - r_d σ_d)²
    Patrón   P = Σ n_d (1 - r_d²) σ_d²
    R² = 1 - (N + A + P) / SST,  SST respecto a la media global de o
Se informan N/SST, A/SST y P/SST por semilla (media [mín-máx]) y por fecha.

Modelos
-------
    combinacion             climatología + nivel de B (hybrid() de metricas_ampliadas_2025)
    regla_E                 máx(0, L + w (C - C̄)), w = mín(1, L/C̄) (como exploratorio_regla_e_2025.py)
    Bclim_con_climatologia, Bclim_sin_climatologia, B_paso1
    climatologia_sola       una ejecución
    rf_referencia           una ejecución; solo si ya existe su .npz (scripts/rf_referencia.py)

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. 1 - (N + A + P)/SST es igual al R² acumulado de conjunto() (el código de
   las métricas) con una diferencia menor que 1e-6, en cada modelo y semilla.
2. Ese R² coincide con el de las tablas ya publicadas en el repo:
   analysis/metricas_ampliadas_2025_regen2024.json (4 decimales: 1e-4),
   analysis/exploratorio_regla_e_2025.json para la regla E (si existe) y
   analysis/rf_referencia_2025.json para el RF.
3. Ninguna tesela posterior al 30-09-2025.

Solo numpy: no necesita scipy.

Uso (desde la raíz de repo-moises)
----------------------------------
    python scripts/descomposicion_por_fecha.py
Salida: analysis/descomposicion_2025.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas_ampliadas_2025 import (load, hybrid, conjunto, date_of, mmm,   # noqa: E402
                                     SNOW, SEEDS, LIMITE, EPOCAS)

REPO = Path(__file__).resolve().parent.parent
TOL_IDENTIDAD = 1e-6
TOL_TABLA = 1e-4


def murphy(o, p, fechas):
    """Términos de nivel, amplitud y patrón (sumas, en m²) y por fecha."""
    N = A = P = 0.0
    por_fecha = {}
    for d in np.unique(fechas):
        k = fechas == d
        od, pd_ = o[k], p[k]
        n = od.size
        b = pd_.mean() - od.mean()
        so, sp = od.std(), pd_.std()
        r = 0.0 if so == 0 or sp == 0 else float(np.corrcoef(od, pd_)[0, 1])
        nd, ad, pdd = n * b ** 2, n * (sp - r * so) ** 2, n * (1 - r ** 2) * so ** 2
        N += nd; A += ad; P += pdd
        por_fecha[d] = {'n': int(n), 'b_m': b, 'sigma_obs_m': so, 'sigma_pred_m': sp, 'r': r,
                        'N': nd, 'A': ad, 'P': pdd,
                        'SSE_directo': float(((pd_ - od) ** 2).sum())}
    sst = float(((o - o.mean()) ** 2).sum())
    return N, A, P, sst, por_fecha


def regla_e(c_ids, c_p, b_ids, b_p, valid):
    """Regla E (8.19), igual que scripts/exploratorio_regla_e_2025.py."""
    k = {t: q for q, t in enumerate(b_ids)}
    b_p = b_p[np.array([k[t] for t in c_ids])]
    fechas = np.array([date_of(t) for t in c_ids])
    out = np.empty_like(c_p)
    for d in np.unique(fechas):
        q = fechas == d
        v = valid[q]
        L = float(np.maximum(b_p[q][v], 0.0).mean())
        cm = float(c_p[q][v].mean())
        w = min(1.0, L / cm)
        out[q] = np.maximum(L + w * (c_p[q] - cm), 0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description='Descomposición por fecha (protocolo 8.22)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--rf', default='results/rf_referencia/rf_referencia_predictions.npz')
    ap.add_argument('--ref', default='analysis/metricas_ampliadas_2025_regen2024.json')
    ap.add_argument('--ref-e', default='analysis/exploratorio_regla_e_2025.json')
    ap.add_argument('--ref-rf', default='analysis/rf_referencia_2025.json')
    ap.add_argument('--out', default='analysis/descomposicion_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)

    ref = json.load(open(a.ref, encoding='utf-8'))
    ref_e = json.load(open(a.ref_e, encoding='utf-8')) if os.path.exists(a.ref_e) else None
    fallos, avisos = [], []

    def path(modelo, s, e):
        if modelo == 'B_paso1':
            n = f'resunetpp_sat2_B_s{s}'
            return os.path.join(a.b_dir, n, f'{n}{e}_predictions.npz')
        n = f'resunetpp_clim1_Bclim_s{s}'
        suf = e + ('_sinclim' if modelo == 'Bclim_sin_climatologia' else '')
        return os.path.join(a.clim_dir, n, f'{n}{suf}_predictions.npz')

    def una(nombre, ids, p, o, v):
        """Descomposición de una ejecución, con el control 1."""
        if any(date_of(t) > LIMITE for t in ids):
            raise SystemExit('STOP: hay teselas posteriores al 30-09-2025 (temporada reservada).')
        valid = v & np.isfinite(o)
        m = valid & (o > SNOW)
        pc = np.maximum(p, 0.0)
        fe = np.repeat(np.array([date_of(t) for t in ids]), m.reshape(len(ids), -1).sum(axis=1))
        oo = np.concatenate([o[i][m[i]] for i in range(len(ids))])
        pp = np.concatenate([pc[i][m[i]] for i in range(len(ids))])
        N, A, P, sst, pf = murphy(oo, pp, fe)
        r2 = 1.0 - (N + A + P) / sst
        r2_codigo = conjunto([(o[i][m[i]], pc[i][m[i]]) for i in range(len(ids))])['R2']
        if abs(r2 - r2_codigo) > TOL_IDENTIDAD:
            fallos.append(f'{nombre}: identidad {r2:.8f} frente a {r2_codigo:.8f}')
        for d, x in pf.items():
            if abs(x['N'] + x['A'] + x['P'] - x['SSE_directo']) > 1e-6 * max(1.0, x['SSE_directo']):
                fallos.append(f'{nombre} {d}: la suma por fecha no cierra')
        return {'R2': r2, 'R2_codigo': float(r2_codigo), 'N_SST': N / sst, 'A_SST': A / sst,
                'P_SST': P / sst, 'SST': sst,
                'por_fecha': {d: {'n': x['n'], 'b_m': round(x['b_m'], 4),
                                  'sigma_obs_m': round(x['sigma_obs_m'], 4),
                                  'sigma_pred_m': round(x['sigma_pred_m'], 4),
                                  'r': round(x['r'], 4), 'N_SST': x['N'] / sst,
                                  'A_SST': x['A'] / sst, 'P_SST': x['P'] / sst}
                              for d, x in sorted(pf.items())}}

    def tabla(nombre, valor, esperado, tol=TOL_TABLA):
        if abs(valor - esperado) > tol:
            fallos.append(f'{nombre}: R2 {valor:.5f} frente a {esperado:.5f} en la tabla')

    def resumen(filas):
        out = {'semillas': sorted(filas)}
        for k in ('R2', 'N_SST', 'A_SST', 'P_SST'):
            out[k] = mmm([filas[s][k] for s in sorted(filas)])
        fechas = sorted(next(iter(filas.values()))['por_fecha'])
        out['por_fecha'] = {d: {k: mmm([filas[s]['por_fecha'][d][k] for s in sorted(filas)])
                                for k in ('b_m', 'r', 'N_SST', 'A_SST', 'P_SST')} for d in fechas}
        out['por_semilla'] = filas
        return out

    res = {'descripcion': ('Descomposición del error por fecha (Murphy, 1988), protocolo 2026 '
                           'apartado 8.22. Test 2025, tal cual. N = nivel, A = amplitud, '
                           'P = patrón, como fracción de SST; R2 = 1 - (N + A + P).'),
           'definiciones': {'umbral_nieve_m': SNOW, 'recorte_a_0': True,
                            'desviaciones': 'poblacionales (ddof = 0)'}}

    c_ids, c_p, c_o, c_v = load(os.path.join(a.clim_dir, 'climatologia_sola',
                                             'climatologia_sola_predictions.npz'))
    valid_c = c_v & np.isfinite(c_o)

    r = una('climatologia_sola', c_ids, c_p, c_o, c_v)
    tabla('climatologia_sola', r['R2'], ref['climatologia_sola']['tal_cual']['R2'])
    res['climatologia_sola'] = r

    if os.path.exists(a.rf):
        ids, p, o, v = load(a.rf)
        r = una('rf_referencia', ids, p, o, v)
        if os.path.exists(a.ref_rf):
            tabla('rf_referencia', r['R2'],
                  json.load(open(a.ref_rf, encoding='utf-8'))['test_2025']['tal_cual']['R2'], 1e-6)
        res['rf_referencia'] = r
    else:
        avisos.append(f'RF sin calcular: falta {a.rf} (ejecutar antes scripts/rf_referencia.py)')

    for epoca, e in EPOCAS:
        res[epoca] = {}
        for modelo in ('combinacion', 'regla_E', 'Bclim_con_climatologia',
                       'Bclim_sin_climatologia', 'B_paso1'):
            filas = {}
            for s in SEEDS:
                fuente = 'B_paso1' if modelo in ('combinacion', 'regla_E') else modelo
                f = path(fuente, s, e)
                if not os.path.exists(f):
                    fallos.append(f'falta {f}')
                    continue
                ids, p, o, v = load(f)
                nombre = f'{epoca} {modelo} s{s}'
                if modelo == 'combinacion':
                    h, _ = hybrid(c_ids, c_p, ids, p, valid_c)
                    r = una(nombre, c_ids, h, c_o, c_v)
                elif modelo == 'regla_E':
                    r = una(nombre, c_ids, regla_e(c_ids, c_p, ids, p, valid_c), c_o, c_v)
                else:
                    r = una(nombre, ids, p, o, v)
                i = SEEDS.index(s)
                if modelo == 'regla_E':
                    if ref_e is not None and epoca == 'mejor_epoca':
                        tabla(nombre, r['R2'], ref_e['semillas'][str(s)]['total']['E']['R2'], 1e-5)
                else:
                    tabla(nombre, r['R2'], ref[epoca][modelo]['tal_cual']['R2']['por_semilla'][i])
                filas[s] = r
                print(f"{epoca:12s} {modelo:24s} s{s:<3d} R2 {r['R2']:.4f} = 1 - "
                      f"({r['N_SST']:.3f} nivel + {r['A_SST']:.3f} amplitud + {r['P_SST']:.3f} patrón)",
                      flush=True)
            if filas:
                res[epoca][modelo] = resumen(filas)

    for nombre in ('climatologia_sola', 'rf_referencia'):
        if nombre in res:
            r = res[nombre]
            print(f"{'':12s} {nombre:24s} {'':4s} R2 {r['R2']:.4f} = 1 - "
                  f"({r['N_SST']:.3f} nivel + {r['A_SST']:.3f} amplitud + {r['P_SST']:.3f} patrón)")

    res['controles'] = {'tolerancia_identidad': TOL_IDENTIDAD, 'tolerancia_tabla': TOL_TABLA,
                        'fallos': fallos, 'avisos': avisos, 'superados': not fallos,
                        'control_regla_E_con_tabla': ref_e is not None}
    for x in avisos:
        print('AVISO: ' + x)
    if fallos:
        print('\nControles NO superados:')
        for f in fallos:
            print('  ' + f)
        raise SystemExit('STOP: no se escribe nada.')
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('\nControles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
