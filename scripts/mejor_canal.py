r"""
Mejor canal (protocolo 2026, apartado 8.21 con la elección de 8.24)
==================================================================

1. Elección, solo con entrenamiento (2021-2023), criterio de 8.24: en cada
   tesela con al menos 10 píxeles con nieve (HS > 0,01 m y dato válido), Pearson
   entre cada uno de los 26 canales de la red B y la HS; si el canal es
   constante en la tesela, cuenta como 0. Se elige el canal con mayor valor
   absoluto de la media sobre esas teselas, con su signo.
   Como registro se calcula también el criterio inicial de 8.21 (Pearson con
   todos los píxeles con nieve juntos) y su elección.
2. Lectura en 2025 (descriptiva), para las dos elecciones: correlación de
   patrón por tesela (8.1.1) con su signo, media y mediana en las teselas donde
   está definida, cuántas son, y la media con las de canal constante a 0.
   No se calculan R², SPAEF, RMSE, MAE ni la descomposición de 8.22.

Los canales son las entradas de la red B tal como las ve la red
(scripts/entradas_b.py). Las teselas de entrenamiento se solapan un 50 %, como
en el entrenamiento de la red.

Controles (si alguno falla, se detiene)
---------------------------------------
1. Ninguna tesela de entrenamiento posterior a 2023 ni de test posterior al
   30-09-2025 (scripts/entradas_b.py).
2. En 2025, las teselas y la HS observada en los píxeles con nieve son las
   mismas que en las predicciones de la red B (s42).

Solo numpy (sin torch, con el sustituto de scripts/entradas_b.py) y pyyaml.

Uso (desde la raíz de repo-moises)
----------------------------------
    python scripts/mejor_canal.py
Salida: analysis/mejor_canal.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entradas_b import REPO, datasets_b, tesela                      # noqa: E402
from metricas_ampliadas_2025 import load, pearson, SNOW              # noqa: E402

B_REF = 'results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz'
MIN_PX = 10


def corr_por_canal(xs, ys):
    """Pearson de cada fila de xs (C, k) con ys (k); canal constante -> nan."""
    dx = xs - xs.mean(axis=1, keepdims=True)
    dy = ys - ys.mean()
    den = np.sqrt((dx ** 2).sum(1) * (dy ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (dx * dy).sum(1) / den
    return np.where(den > 0, r, np.nan)


def lectura(cr):
    cr = np.array(cr, float)
    ok = np.isfinite(cr)
    return {'corr_media': float(np.mean(cr[ok])) if ok.any() else None,
            'corr_mediana': float(np.median(cr[ok])) if ok.any() else None,
            'n_teselas_definida': int(ok.sum()), 'n_teselas': int(cr.size),
            'corr_media_constante_a_0': float(np.mean(np.where(ok, cr, 0.0)))}


def main():
    ap = argparse.ArgumentParser(description='Mejor canal (protocolo 8.21 y 8.24)')
    ap.add_argument('--b-ref', default=B_REF)
    ap.add_argument('--out', default='analysis/mejor_canal.json')
    a = ap.parse_args()
    os.chdir(REPO)

    train_ds, test_ds, idx, nombres = datasets_b()
    b_ids, _, b_o, b_v = load(a.b_ref)
    if sorted(b_ids) != sorted(str(t) for t in test_ds.df['tile_id']):
        raise SystemExit('STOP: las teselas de test no coinciden con las de la red B.')

    # 1. Entrenamiento: por tesela (8.24) y con todos los píxeles juntos (8.21,
    #    sumas centradas tesela a tesela, fórmula de Chan).
    C = len(idx)
    n = 0
    mx = np.zeros(C); my = 0.0
    sxx = np.zeros(C); syy = 0.0; sxy = np.zeros(C)
    r_tes = []
    t0 = time.time()
    for i in range(len(train_ds)):
        x, o, v, t = tesela(train_ds, i)
        m = v & (o > SNOW)
        k = int(m.sum())
        if k == 0:
            continue
        xs = x[:, m].astype(np.float64)
        ys = o[m]
        if k >= MIN_PX:
            r_tes.append(corr_por_canal(xs, ys))
        bx, by = xs.mean(axis=1), ys.mean()
        dx, dy = xs - bx[:, None], ys - by
        cxx, cyy, cxy = (dx ** 2).sum(1), (dy ** 2).sum(), (dx * dy).sum(1)
        N = n + k
        ex, ey = bx - mx, by - my
        sxx += cxx + ex ** 2 * n * k / N
        syy += cyy + ey ** 2 * n * k / N
        sxy += cxy + ex * ey * n * k / N
        mx += ex * k / N; my += ey * k / N
        n = N
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{len(train_ds)} teselas ({(time.time() - t0) / 60:.1f} min)', flush=True)

    with np.errstate(invalid='ignore', divide='ignore'):
        r_junto = sxy / np.sqrt(sxx * syy)
    r_junto = np.where(np.isfinite(r_junto), r_junto, 0.0)
    R = np.array(r_tes)                                   # (teselas, C)
    r_media = np.where(np.isfinite(R), R, 0.0).mean(axis=0)
    definida = np.isfinite(R).mean(axis=0)

    def elegir(r, criterio):
        j = int(np.argmax(np.abs(r)))
        s = 1.0 if r[j] > 0 else -1.0
        print(f"{criterio}: {'-' if s < 0 else '+'}{nombres[j]} (índice {idx[j]}), r = {r[j]:+.4f}")
        return j, s

    print()
    j0, s0 = elegir(r_junto, 'Criterio inicial (8.21, píxeles juntos)')
    j, s = elegir(r_media, 'Elección (8.24, media por tesela)   ')

    # 2. Lectura en 2025 de las dos elecciones.
    k_b = {t: q for q, t in enumerate(b_ids)}
    cr, cr0, dif = [], [], 0.0
    for i in range(len(test_ds)):
        x, o, v, t = tesela(test_ds, i)
        m = v & (o > SNOW)
        q = k_b[t]
        if not np.array_equal(m, b_v[q] & (b_o[q] > SNOW)):
            raise SystemExit(f'STOP: píxeles con nieve distintos de los de la red B en {t}.')
        if m.any():
            dif = max(dif, float(np.max(np.abs(o[m] - b_o[q][m]))))
        if m.sum() >= MIN_PX:
            cr.append(pearson(o[m], s * x[j][m].astype(np.float64)))
            cr0.append(pearson(o[m], s0 * x[j0][m].astype(np.float64)))
    if dif > 1e-6:
        raise SystemExit(f'STOP: la HS observada difiere de la de la red B ({dif:.2e} m).')

    tabla = sorted(({'canal': nombres[c], 'indice': int(idx[c]),
                     'r_media_por_tesela': round(float(r_media[c]), 4),
                     'fraccion_teselas_definida': round(float(definida[c]), 3),
                     'r_pixeles_juntos': round(float(r_junto[c]), 4)} for c in range(C)),
                   key=lambda z: -abs(z['r_media_por_tesela']))
    ficha = lambda jj, ss, r: {'canal': nombres[jj], 'indice': int(idx[jj]), 'posicion_en_B': jj,
                               'signo': int(ss), 'r_entrenamiento': round(float(r[jj]), 4)}
    res = {'descripcion': ('Mejor canal, protocolo 2026: 8.21 con la elección de 8.24 (media de '
                           'la correlación por tesela en entrenamiento, 2021-2023). En 2025, '
                           'solo correlación de patrón por tesela (8.1.1). Descriptivo.'),
           'eleccion': ficha(j, s, r_media),
           'test_2025': lectura(cr),
           'criterio_inicial_8_21': {'eleccion': ficha(j0, s0, r_junto), 'test_2025': lectura(cr0),
                                     'nota': 'Sustituido por 8.24 (Enmienda 5, 23-12-2026).'},
           'entrenamiento': {'teselas_con_10_o_mas_pixeles_nieve': int(R.shape[0]),
                             'pixeles_nieve': int(n), 'min_pixeles_nieve_por_tesela': MIN_PX},
           'r_entrenamiento_26_canales': tabla,
           'controles': {'teselas_y_pixeles_iguales_a_B': True,
                         'hs_observada_max_dif_m': dif, 'superados': True}}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    for nombre, l in (('Elegido (8.24)', res['test_2025']),
                      ('Criterio inicial (8.21)', res['criterio_inicial_8_21']['test_2025'])):
        print(f"2025, {nombre}: correlación por tesela media {l['corr_media']:.3f}, mediana "
              f"{l['corr_mediana']:.3f} ({l['n_teselas_definida']} de {l['n_teselas']} teselas); "
              f"con constante a 0: {l['corr_media_constante_a_0']:.3f}")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
