r"""
Mejor canal (protocolo 2026, enmienda 4, apartado 8.21)
=======================================================

1. Elección, solo con entrenamiento (2021-2023): para cada uno de los 26
   canales de la red B, correlación de Pearson con la HS en todos los píxeles
   con nieve (HS > 0,01 m y dato válido) de las teselas de entrenamiento.
   Se elige el de mayor valor absoluto, con su signo.
2. Lectura en 2025 (descriptiva): solo la correlación de patrón por tesela
   (8.1.1) del canal elegido, con su signo: Pearson por tesela en los píxeles
   con nieve, en las teselas con al menos 10 de ellos; media y mediana.
   No se calculan R², SPAEF, RMSE, MAE ni la descomposición de 8.22.

Los canales son las entradas de la red B tal como las ve la red
(scripts/entradas_b.py). La correlación no cambia con el escalado lineal de
la normalización; sí, un poco, con su recorte de extremos (±3), que es el
mismo que ve la red. Las teselas de entrenamiento se solapan un 50 %, como
en el entrenamiento de la red: la correlación usa esas mismas teselas.

Controles (si alguno falla, se detiene)
---------------------------------------
1. Ninguna tesela de entrenamiento posterior a 2023 ni de test posterior al
   30-09-2025 (scripts/entradas_b.py).
2. En 2025, las teselas y la HS observada en los píxeles con nieve son las
   mismas que en las predicciones de la red B (s42).

Solo numpy y torch (data/dataset.py): no necesita scipy.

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


def main():
    ap = argparse.ArgumentParser(description='Mejor canal (protocolo 8.21)')
    ap.add_argument('--b-ref', default=B_REF)
    ap.add_argument('--out', default='analysis/mejor_canal.json')
    a = ap.parse_args()
    os.chdir(REPO)

    train_ds, test_ds, idx, nombres = datasets_b()
    b_ids, _, b_o, b_v = load(a.b_ref)
    if sorted(b_ids) != sorted(str(t) for t in test_ds.df['tile_id']):
        raise SystemExit('STOP: las teselas de test no coinciden con las de la red B.')

    # 1. Elección en entrenamiento: sumas acumuladas en float64, centradas
    #    tesela a tesela (fórmula de Chan) para no perder precisión.
    C = len(idx)
    n = 0
    mx = np.zeros(C); my = 0.0
    sxx = np.zeros(C); syy = 0.0; sxy = np.zeros(C)
    t0 = time.time()
    for i in range(len(train_ds)):
        x, o, v, t = tesela(train_ds, i)
        m = v & (o > SNOW)
        k = int(m.sum())
        if k == 0:
            continue
        xs = x[:, m].astype(np.float64)          # (C, k)
        ys = o[m]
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
        r = sxy / np.sqrt(sxx * syy)
    r = np.where(np.isfinite(r), r, 0.0)
    j = int(np.argmax(np.abs(r)))
    signo = 1.0 if r[j] > 0 else -1.0
    tabla = sorted(({'canal': nombres[c], 'indice': int(idx[c]), 'r': round(float(r[c]), 4)}
                    for c in range(C)), key=lambda z: -abs(z['r']))
    eleccion = {'canal': nombres[j], 'indice': int(idx[j]), 'posicion_en_B': j,
                'signo': int(signo), 'r_entrenamiento': round(float(r[j]), 4)}
    print(f"\nElegido: {'-' if signo < 0 else '+'}{nombres[j]} (índice {idx[j]}), "
          f"r = {r[j]:+.4f} en {n:,} píxeles con nieve de entrenamiento")

    # 2. Lectura en 2025: correlación por tesela del canal elegido.
    k_b = {t: q for q, t in enumerate(b_ids)}
    cr, dif = [], 0.0
    for i in range(len(test_ds)):
        x, o, v, t = tesela(test_ds, i)
        m = v & (o > SNOW)
        q = k_b[t]
        if not np.array_equal(m, b_v[q] & (b_o[q] > SNOW)):
            raise SystemExit(f'STOP: píxeles con nieve distintos de los de la red B en {t}.')
        if m.any():
            dif = max(dif, float(np.max(np.abs(o[m] - b_o[q][m]))))
        if m.sum() >= MIN_PX:
            cr.append(pearson(o[m], signo * x[j][m].astype(np.float64)))
    if dif > 1e-6:
        raise SystemExit(f'STOP: la HS observada difiere de la de la red B ({dif:.2e} m).')
    cr = np.array(cr, float)

    res = {'descripcion': ('Mejor canal, protocolo 2026 apartado 8.21. Elegido solo con '
                           'entrenamiento (2021-2023); en 2025, solo correlación de patrón '
                           'por tesela (8.1.1). Descriptivo.'),
           'eleccion': eleccion,
           'pixeles_nieve_entrenamiento': int(n),
           'r_entrenamiento_26_canales': tabla,
           'test_2025': {'corr_media': float(np.nanmean(cr)),
                         'corr_mediana': float(np.nanmedian(cr)),
                         'n_teselas': int(np.isfinite(cr).sum()),
                         'min_pixeles_nieve_por_tesela': MIN_PX},
           'controles': {'teselas_y_pixeles_iguales_a_B': True,
                         'hs_observada_max_dif_m': dif, 'superados': True}}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"2025: correlación por tesela media {res['test_2025']['corr_media']:.3f}, "
          f"mediana {res['test_2025']['corr_mediana']:.3f} ({res['test_2025']['n_teselas']} teselas)")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
