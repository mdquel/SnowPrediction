r"""
Combinación con el nivel del RF en el test de 2025 (descriptivo, fuera de los criterios)
=====================================================================================

Pregunta: la combinación toma de la red base solo el nivel. ¿Qué R² daría si el
nivel viniera del RF de referencia (P6), que tiene más R² que la red base pero
peor nivel? Si da menos, el nivel de la red es lo que aporta a la combinación.

Mismas fórmulas y el mismo código que el resto:
  combinación            hybrid() de scripts/metricas_ampliadas_2025.py (w = 1)
  combinación adaptativa regla_e() de scripts/descomposicion_por_fecha.py
  métricas               evaluar() (tal cual, nivel corregido, 5 m, 10 m, error de nivel)
  descomposición         murphy() de scripts/descomposicion_por_fecha.py

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. Las predicciones del RF son las del experimento P6 (MD5 de la entrada 8.21).
2. Con el nivel de la red base (s42), el mismo código reproduce el R² publicado de
   la combinación (metricas_ampliadas_2025_regen2024.json) y de la adaptativa
   (metricas_regla_e_2025.json).
3. Ninguna tesela posterior al 30-09-2025 (evaluar()).

Solo numpy. Uso (desde la raíz de repo-moises):
    python scripts/combinacion_nivel_rf_2025.py
Salida: analysis/combinacion_nivel_rf_2025.json
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas_ampliadas_2025 import load, hybrid, evaluar, date_of, SNOW   # noqa: E402
from descomposicion_por_fecha import regla_e, murphy                       # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MD5_RF = '9711319dc5915f1810bd2459389d27a8'


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def descomp(ids, p, o, v):
    valid = v & np.isfinite(o)
    m = valid & (o > SNOW)
    pc = np.maximum(p, 0.0)
    fe = np.repeat(np.array([date_of(t) for t in ids]), m.reshape(len(ids), -1).sum(axis=1))
    oo = np.concatenate([o[i][m[i]] for i in range(len(ids))])
    pp = np.concatenate([pc[i][m[i]] for i in range(len(ids))])
    N, A, P, sst, _ = murphy(oo, pp, fe)
    return {'N_SST': N / sst, 'A_SST': A / sst, 'P_SST': P / sst, 'R2': 1 - (N + A + P) / sst}


def main():
    ap = argparse.ArgumentParser(description='Combinación con el nivel del RF (2025)')
    ap.add_argument('--rf', default=r'..\experimentos\P6_rf_referencia\rf_referencia_predictions.npz')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-ref', default='results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz')
    ap.add_argument('--out', default='analysis/combinacion_nivel_rf_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)

    fallos = []
    if md5(a.rf) != MD5_RF:
        raise SystemExit('STOP: las predicciones del RF no son las de P6 (MD5).')

    c_ids, c_p, c_o, c_v = load(os.path.join(a.clim_dir, 'climatologia_sola', 'climatologia_sola_predictions.npz'))
    valid_c = c_v & np.isfinite(c_o)

    # Control 2: el código reproduce lo publicado con el nivel de la red base (s42).
    b_ids, b_p, _, _ = load(a.b_ref)
    h, _ = hybrid(c_ids, c_p, b_ids, b_p, valid_c)
    r_h = evaluar(c_ids, h, c_o, c_v)['tal_cual']['R2']
    r_e = evaluar(c_ids, regla_e(c_ids, c_p, b_ids, b_p, valid_c), c_o, c_v)['tal_cual']['R2']
    ref_h = json.load(open('analysis/metricas_ampliadas_2025_regen2024.json', encoding='utf-8'))[
        'mejor_epoca']['combinacion']['tal_cual']['R2']['por_semilla'][1]
    ref_e = json.load(open('analysis/metricas_regla_e_2025.json', encoding='utf-8'))[
        'mejor_epoca']['regla_E']['tal_cual']['R2']['por_semilla'][1]
    if abs(r_h - ref_h) > 1e-4:
        fallos.append(f'combinación con base s42: {r_h:.4f} frente a {ref_h:.4f}')
    if abs(r_e - ref_e) > 1e-4:
        fallos.append(f'adaptativa con base s42: {r_e:.4f} frente a {ref_e:.4f}')

    rf_ids, rf_p, _, _ = load(a.rf)
    hs_c, _ = hybrid(c_ids, c_p, rf_ids, rf_p, valid_c)
    hs_e = regla_e(c_ids, c_p, rf_ids, rf_p, valid_c)

    res = {'descripcion': ('Combinación y combinación adaptativa con el nivel del RF de referencia '
                           '(P6) en el test 2025. Descriptivo, fuera de los criterios del protocolo.'),
           'fuente_rf': {'fichero': a.rf, 'md5': MD5_RF}}
    for nombre, hs in (('combinacion_nivel_rf', hs_c), ('adaptativa_nivel_rf', hs_e)):
        r = evaluar(c_ids, hs, c_o, c_v)
        r['descomposicion'] = descomp(c_ids, hs, c_o, c_v)
        res[nombre] = r
    res['controles'] = {'reproduce_con_base_s42': {'combinacion': [r_h, ref_h], 'adaptativa': [r_e, ref_e]},
                        'fallos': fallos, 'superados': not fallos}
    if fallos:
        print('Controles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    for nombre in ('combinacion_nivel_rf', 'adaptativa_nivel_rf'):
        r = res[nombre]; t = r['tal_cual']; d = r['descomposicion']
        print(f"{nombre:22s} R2 {t['R2']:.3f}  SPAEF {t['SPAEF']:.3f}  corr {t['corr_media']:.3f}  "
              f"RMSE {t['RMSE']:.3f}  MAE {t['MAE']:.3f}  error de nivel {r['error_nivel_media_abs']:.3f} m  "
              f"| nivel {d['N_SST']:.3f} amplitud {d['A_SST']:.3f} patrón {d['P_SST']:.3f}")
        print(f"{'':22s} error de nivel por fecha: {r['error_nivel_por_fecha']}")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
