r"""
Métricas por vuelo, de extensión de nieve y dejando un vuelo fuera, test 2025 (fase 1, punto 4; descriptivo)
==========================================================================================================

Responde a la revisión: (1) cuánto depende cada resultado de un solo vuelo, en
particular del 21-05-2025, del que sale la ganancia de la adaptativa; (2) si
los modelos aciertan dónde hay nieve, no solo cuánta.

Modelos (mejor época; redes con las semillas 7, 42 y 123)
  red_base             mapa directo de la red de 26 canales
  red_clim             mapa directo de la red de 28 canales con histórico
  rf                   mapa directo del RF de referencia (P6)
  climatologia         media histórica 2021-2023 (B = M)
  F_red_base           combinación fija con el nivel de la red base
  A_red_base           combinación adaptativa con el nivel de la red base
  A_rf, A_ridge        adaptativa con el nivel del RF y del ridge
  A_observado          adaptativa con el nivel observado (diagnóstico)
Las reglas F y A y los niveles son los de scripts/matriz_nivel_transformacion_2025.py;
el nivel del ridge se lee de analysis/matriz_nivel_transformacion_2025.json.

Métricas
  por vuelo        R2 (píxeles con nieve observada > 0,01 m, como el resto del
                   trabajo), RMSE, sesgo de la media y cociente de amplitud
  extensión        en todos los píxeles válidos, para umbrales 0,01, 0,05, 0,10
                   y 0,20 m: IoU de la nieve, tasa de falsos positivos (nieve
                   predicha donde la observada no supera el umbral, sobre los
                   píxeles sin nieve observada), tasa de falsos negativos y
                   fracción nevada predicha y observada
  un vuelo fuera   R2 acumulado sin cada uno de los cinco vuelos; en cada caso,
                   las diferencias de la combinación frente a la red base, de
                   la adaptativa frente a la combinación y de la red base frente
                   al ridge-A, por semilla, con el umbral del protocolo
                   (diferencia media > 0,0125 y mejora en las 3 semillas)

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. El R2 acumulado con los cinco vuelos coincide con evaluar() (< 1e-6) en
   todos los modelos.
2. A_red_base reproduce el R2 de la matriz (< 1e-6) en las tres semillas.
3. Ninguna fecha posterior al 30-09-2025.

Salidas: analysis/metricas_por_vuelo_2025.json y .csv (una fila por modelo,
semilla y vuelo)
Uso (desde la raíz de repo-moises): python scripts/metricas_por_vuelo_2025.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas_ampliadas_2025 import load, evaluar, date_of, SNOW            # noqa: E402
from matriz_nivel_transformacion_2025 import aplicar, niveles, alinear       # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LIMITE = '20250930'
SEEDS = (7, 42, 123)
UMBRALES = (0.01, 0.05, 0.10, 0.20)
DIF_MIN = 0.0125
MD5_RF = '9711319dc5915f1810bd2459389d27a8'


def sumas(p, o, m):
    """Sumas para el R2 acumulado en los píxeles m (con nieve observada)."""
    pp, oo = np.maximum(p[m], 0.0), o[m]
    return np.array([oo.size, oo.sum(), (oo ** 2).sum(), ((oo - pp) ** 2).sum()])


def r2_de(s):
    n, so, so2, sse = s
    return 1.0 - sse / (so2 - so ** 2 / n)


def metricas_vuelo(p, o, v):
    m = v & (o > SNOW)
    pp, oo = np.maximum(p[m], 0.0), o[m]
    pv, ov = np.maximum(p[v], 0.0), o[v]
    r = {'R2': float(1 - ((oo - pp) ** 2).sum() / ((oo - oo.mean()) ** 2).sum()),
         'RMSE': float(np.sqrt(((oo - pp) ** 2).mean())),
         'sesgo_media_m': float(pv.mean() - np.maximum(ov, 0).mean()),
         'cociente_amplitud': float(pv.std() / ov.std())}
    for u in UMBRALES:
        po, ob = pv > u, ov > u
        inter, union = (po & ob).sum(), (po | ob).sum()
        r[f'IoU_{u:.2f}'] = float(inter / union) if union else np.nan
        r[f'FP_{u:.2f}'] = float((po & ~ob).sum() / max((~ob).sum(), 1)) if (~ob).sum() else np.nan
        r[f'FN_{u:.2f}'] = float((~po & ob).sum() / max(ob.sum(), 1)) if ob.sum() else np.nan
        r[f'frac_pred_{u:.2f}'] = float(po.mean())
        r[f'frac_obs_{u:.2f}'] = float(ob.mean())
    return r


def main():
    ap = argparse.ArgumentParser(description='Métricas por vuelo y un vuelo fuera (2025)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--rf', default=r'..\experimentos\P6_rf_referencia\rf_referencia_predictions.npz')
    ap.add_argument('--out', default='analysis/metricas_por_vuelo_2025')
    a = ap.parse_args()
    os.chdir(REPO)
    fallos = []

    ids, C, O, V = load(os.path.join(a.clim_dir, 'climatologia_sola', 'climatologia_sola_predictions.npz'))
    if any(date_of(t) > LIMITE for t in ids):
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2025.')
    Vc = V & np.isfinite(O)
    fe = np.array([date_of(t) for t in ids])
    fechas = sorted(set(fe))
    matriz = json.load(open('analysis/matriz_nivel_transformacion_2025.json', encoding='utf-8'))['fuentes']
    B_ridge = {d: matriz['ridge']['nivel_por_fecha'][d]['B'] for d in fechas}

    modelos = {}                                      # nombre -> {semilla: mapa}
    for s in SEEDS:
        n = f'resunetpp_sat2_B_s{s}'
        i2, p2, _, _ = load(os.path.join(a.b_dir, n, f'{n}_predictions.npz'))
        b = alinear(ids, i2, p2)
        n = f'resunetpp_clim1_Bclim_s{s}'
        i2, p2, _, _ = load(os.path.join(a.clim_dir, n, f'{n}_predictions.npz'))
        modelos.setdefault('red_base', {})[s] = b
        modelos.setdefault('red_clim', {})[s] = alinear(ids, i2, p2)
        Bb = niveles(ids, b, Vc)
        modelos.setdefault('F_red_base', {})[s] = aplicar(ids, C, Vc, Bb, 'F')
        modelos.setdefault('A_red_base', {})[s] = aplicar(ids, C, Vc, Bb, 'A')
    i2, p2, _, _ = load(a.rf)
    rf = alinear(ids, i2, p2)
    modelos['rf'] = {42: rf}
    modelos['A_rf'] = {42: aplicar(ids, C, Vc, niveles(ids, rf, Vc), 'A')}
    modelos['A_ridge'] = {0: aplicar(ids, C, Vc, B_ridge, 'A')}
    modelos['climatologia'] = {0: C}
    modelos['A_observado'] = {0: aplicar(ids, C, Vc, niveles(ids, O, Vc), 'A')}

    filas, S = [], {}                                 # S[(modelo, semilla, fecha)] = sumas
    for nombre, por_semilla in modelos.items():
        for s, p in por_semilla.items():
            for d in fechas:
                q = fe == d
                r = metricas_vuelo(p[q], O[q], Vc[q])
                filas.append({'modelo': nombre, 'semilla': s, 'fecha': d, **r})
                S[(nombre, s, d)] = sumas(p[q], O[q], Vc[q] & (O[q] > SNOW))
            r_all = r2_de(sum(S[(nombre, s, d)] for d in fechas))
            r_ev = evaluar(ids, p, O, V)['tal_cual']['R2']
            if abs(r_all - r_ev) > 1e-6:
                fallos.append(f'{nombre} s{s}: R2 acumulado {r_all:.6f} frente a evaluar {r_ev:.6f}')
            if nombre == 'A_red_base' and abs(r_ev - matriz[f'red_base_s{s}']['A']['tal_cual']['R2']) > 1e-6:
                fallos.append(f'A_red_base s{s} no reproduce la matriz')
        print(f'{nombre:14s} hecho', flush=True)

    # un vuelo fuera
    casos = {'todos': None, **{f'sin_{d}': d for d in fechas}}
    lofo = {}
    for caso, fuera in casos.items():
        fs = [d for d in fechas if d != fuera]

        def R(nombre, s):
            return r2_de(sum(S[(nombre, s, d)] for d in fs))

        tabla = {nombre: {str(s): R(nombre, s) for s in por} for nombre, por in modelos.items()}
        comp = {}
        for etiqueta, x, y in (('combinacion_vs_red_base', 'F_red_base', 'red_base'),
                               ('adaptativa_vs_combinacion', 'A_red_base', 'F_red_base'),
                               ('adaptativa_red_base_vs_A_ridge', 'A_red_base', 'A_ridge')):
            dif = [R(x, s) - (R(y, s) if y != 'A_ridge' else R('A_ridge', 0)) for s in SEEDS]
            comp[etiqueta] = {'por_semilla': dif, 'media': float(np.mean(dif)),
                              'mejora_3_semillas': bool(all(v > 0 for v in dif)),
                              'supera_umbral': bool(np.mean(dif) > DIF_MIN and all(v > 0 for v in dif))}
        lofo[caso] = {'R2': tabla, 'comparaciones': comp}

    df = pd.DataFrame(filas)
    res = {'descripcion': ('Métricas por vuelo, de extensión de nieve y dejando un vuelo fuera en el test '
                           '2025. Descriptivo, fuera de los criterios del protocolo.'),
           'umbrales_m': list(UMBRALES), 'un_vuelo_fuera': lofo,
           'por_vuelo': filas,
           'controles': {'fallos': fallos, 'superados': not fallos}}
    if fallos:
        print('\nControles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out + '.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
    df.to_csv(a.out + '.csv', index=False, float_format='%.4f')

    print('\nUn vuelo fuera: diferencias medias de R2 (mejora en 3 semillas / supera umbral)')
    for caso, v in lofo.items():
        print(f'  {caso:14s} ' + '  '.join(
            f'{k.split("_vs_")[0][:11]}-{k.split("_vs_")[1][:11]} {c["media"]:+.3f} '
            f'({"s" if c["mejora_3_semillas"] else "n"}/{"s" if c["supera_umbral"] else "n"})'
            for k, c in v['comparaciones'].items()))
    med = df.groupby(['modelo'])[[f'IoU_{u:.2f}' for u in UMBRALES] + [f'FP_{u:.2f}' for u in UMBRALES]].mean()
    print('\nExtensión (media de vuelos y semillas):')
    print(med.round(3).to_string())
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}.json y .csv')


if __name__ == '__main__':
    main()
