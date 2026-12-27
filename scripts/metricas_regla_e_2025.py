r"""
Métricas ampliadas de la combinación con regla E en el test de 2025
====================================================================

La sección 4 presenta la regla E (protocolo 2026, 8.19) como uno de los dos
métodos principales, pero solo tenía R², RMSE y sesgo
(analysis/exploratorio_regla_e_2025.json, prueba exploratoria). Este script
le aplica exactamente las mismas métricas que al resto de modelos, con el
mismo código: evaluar() de scripts/metricas_ampliadas_2025.py (tal cual,
nivel corregido, 5 m, 10 m y error de nivel por fecha), con la mejor época y
con la última, y las tres semillas de la red B.

Regla E (igual que scripts/descomposicion_por_fecha.py y
exploratorio_regla_e_2025.py), por fecha d, en los píxeles válidos:
    L  = media de máx(0, predicción de B)
    C̄  = media de la climatología
    w  = mín(1, L / C̄)
    HS = máx(0, L + w (C - C̄))

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. El R² tal cual reproduce el de analysis/descomposicion_2025.json
   (regla_E, las dos épocas, cada semilla) con una diferencia menor que 1e-6.
2. Con la mejor época, también el de analysis/exploratorio_regla_e_2025.json
   (6 decimales: 1e-5).
3. Ninguna tesela posterior al 30-09-2025 (evaluar()).

Solo numpy. Uso (desde la raíz de repo-moises):
    python scripts/metricas_regla_e_2025.py
Salida: analysis/metricas_regla_e_2025.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metricas_ampliadas_2025 import load, evaluar, mmm, SEEDS, EPOCAS   # noqa: E402
from descomposicion_por_fecha import regla_e                            # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLAVES = ('R2', 'SPAEF', 'RMSE', 'MAE', 'corr_media', 'corr_mediana')


def main():
    ap = argparse.ArgumentParser(description='Métricas ampliadas de la regla E (2025)')
    ap.add_argument('--clim-dir', default='results/regen2024/clim_v1')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--ref-desc', default='analysis/descomposicion_2025.json')
    ap.add_argument('--ref-e', default='analysis/exploratorio_regla_e_2025.json')
    ap.add_argument('--out', default='analysis/metricas_regla_e_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)

    ref_d = json.load(open(a.ref_desc, encoding='utf-8'))
    ref_e = json.load(open(a.ref_e, encoding='utf-8'))
    fallos = []

    c_ids, c_p, c_o, c_v = load(os.path.join(a.clim_dir, 'climatologia_sola',
                                             'climatologia_sola_predictions.npz'))
    valid_c = c_v & np.isfinite(c_o)

    res = {'descripcion': ('Combinación con regla E (protocolo 2026, 8.19) en el test 2025, con '
                           'las mismas métricas que analysis/metricas_ampliadas_2025_regen2024.json. '
                           'Media [mín-máx] y valor por semilla (7, 42, 123).')}
    for epoca, e in EPOCAS:
        filas, w_fechas = {}, {}
        for s in SEEDS:
            n = f'resunetpp_sat2_B_s{s}'
            f = os.path.join(a.b_dir, n, f'{n}{e}_predictions.npz')
            if not os.path.exists(f):
                fallos.append(f'falta {f}')
                continue
            ids, p, _, _ = load(f)
            hs = regla_e(c_ids, c_p, ids, p, valid_c)
            r = evaluar(c_ids, hs, c_o, c_v)
            r2 = r['tal_cual']['R2']
            i = SEEDS.index(s)
            ref1 = ref_d[epoca]['regla_E']['por_semilla'][str(s)]['R2']
            if abs(r2 - ref1) > 1e-6:
                fallos.append(f'{epoca} s{s}: R2 {r2:.6f} frente a {ref1:.6f} (descomposición)')
            if epoca == 'mejor_epoca':
                ref2 = ref_e['semillas'][str(s)]['total']['E']['R2']
                if abs(r2 - ref2) > 1e-5:
                    fallos.append(f'{epoca} s{s}: R2 {r2:.6f} frente a {ref2:.6f} (exploratorio)')
            filas[s] = r
            print(f"{epoca:12s} regla E s{s:<3d} R2 {r2:.3f}  SPAEF {r['tal_cual']['SPAEF']:.3f}  "
                  f"corr {r['tal_cual']['corr_media']:.3f}  error de nivel {r['error_nivel_media_abs']:.3f} m",
                  flush=True)
        if not filas:
            continue
        out = {'semillas': sorted(filas)}
        for lect in ('tal_cual', 'nivel_corregido', 'a_5m', 'a_10m'):
            out[lect] = {k: mmm([filas[s][lect][k] for s in filas]) for k in CLAVES}
        fechas = sorted(next(iter(filas.values()))['error_nivel_por_fecha'])
        out['error_nivel_por_fecha'] = {d: mmm([filas[s]['error_nivel_por_fecha'][d] for s in filas])
                                        for d in fechas}
        out['error_nivel_media_abs'] = mmm([filas[s]['error_nivel_media_abs'] for s in filas])
        res[epoca] = {'regla_E': out}

    res['controles'] = {'fallos': fallos, 'superados': not fallos}
    if fallos:
        print('\nControles NO superados:')
        for f in fallos:
            print('  ' + f)
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    print()
    for epoca, _ in EPOCAS:
        d = res[epoca]['regla_E']
        g = lambda lect, k: d[lect][k]['media']
        print(f"{epoca}: tal cual R2 {g('tal_cual','R2'):.3f} SPAEF {g('tal_cual','SPAEF'):.3f} "
              f"corr {g('tal_cual','corr_media'):.3f} RMSE {g('tal_cual','RMSE'):.3f} MAE {g('tal_cual','MAE'):.3f} "
              f"| nivel corregido R2 {g('nivel_corregido','R2'):.3f} | 5 m {g('a_5m','R2'):.3f} | 10 m {g('a_10m','R2'):.3f} "
              f"| error de nivel {d['error_nivel_media_abs']['media']:.3f} m")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
