r"""
Prueba 3 (descriptiva): regla E en 2025 con el nivel de la red B
================================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 3". 2025 ya se ha mirado: solo describe, no decide nada.

Por fecha d (medias sobre los píxeles volados con dato válido, como en
scripts/clim_v1_hybrid.py):

    L_B(d) = media de max(0, predicción de B)
    Cm(d)  = media de la climatología clim_v1 (2021-2023)
    A: HS = max(0, C + (L_B - Cm))                     (sumar, w = 1)
    E: HS = max(0, L_B + w (C - Cm)),  w = min(1, L_B/Cm)

Métricas en píxeles con nieve (HS observada > 0,01 m): R2, RMSE, sesgo
(predicho - observado), R2 por fecha. Se anota también si la elección
sumar/multiplicar con L_B coincide con la del nivel observado
(L_obs = media de max(0, observado) en los mismos píxeles).

Control: A reproduce el R2 de B_paso1 / clim_mas_nivel_de_la_red /
mejor_epoca de analysis/clim_v1_hibrido_regen2024.json (tolerancia 1e-3).
Si falla, se detiene sin escribir nada.

Uso (desde la raíz del repo)
----------------------------
    python scripts/exploratorio_regla_e_2025.py
"""

import argparse
import json
import os

import numpy as np

SEEDS = (7, 42, 123)
SNOW = 0.01
TOL = 1e-3


def load(npz):
    z = np.load(npz)
    p = np.squeeze(z['preds']).astype(np.float64)
    o = np.squeeze(z['targets']).astype(np.float64)
    v = np.squeeze(z['valids']) > 0.5
    return np.array([str(t) for t in z['tile_ids']]), p, o, v


def acc_metrics(o, p):
    n = o.size
    ss = (o ** 2).sum() - o.sum() ** 2 / n
    sr = ((o - p) ** 2).sum()
    return {'R2': 1.0 - sr / ss, 'RMSE': float(np.sqrt(sr / n)), 'sesgo': float((p - o).mean()), 'n_pixeles': int(n)}


def r6(x):
    return round(float(x), 6)


def main():
    ap = argparse.ArgumentParser(description='Regla E en 2025 con el nivel de B')
    ap.add_argument('--clim', default='results/regen2024/clim_v1/climatologia_sola/climatologia_sola_predictions.npz')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    ap.add_argument('--ref', default='analysis/clim_v1_hibrido_regen2024.json')
    ap.add_argument('--out', default='analysis/exploratorio_regla_e_2025.json')
    a = ap.parse_args()

    c_ids, c_p, c_o, c_v = load(a.clim)
    if any(not t.startswith('2025') for t in c_ids):
        raise SystemExit('STOP: hay teselas que no son de 2025')
    valid = c_v & np.isfinite(c_o)
    snow = valid & (c_o > SNOW)
    dates = np.array([t.split('_')[0] for t in c_ids])
    ref = json.load(open(a.ref, encoding='utf-8'))['mejor_epoca']['B_paso1']['clim_mas_nivel_de_la_red']['R2']['por_semilla']

    res = {'descripcion': ('Prueba 3 (descriptiva): regla E en 2025 con el nivel de la red B. '
                           'Fuera del protocolo 2026.'), 'semillas': {}}
    fallos = []
    for i, s in enumerate(SEEDS):
        n = f'resunetpp_sat2_B_s{s}'
        b_ids, b_p, _, _ = load(os.path.join(a.b_dir, n, f'{n}_predictions.npz'))
        idx = {t: k for k, t in enumerate(b_ids)}
        b_p = b_p[np.array([idx[t] for t in c_ids])]
        preds = {'A': np.empty_like(c_p), 'E': np.empty_like(c_p)}
        por_fecha = {}
        for d in np.unique(dates):
            k = dates == d
            v = valid[k]
            L = float(np.maximum(b_p[k][v], 0.0).mean())
            L_obs = float(np.maximum(c_o[k][v], 0.0).mean())
            cm = float(c_p[k][v].mean())
            w = min(1.0, L / cm)
            preds['A'][k] = np.maximum(c_p[k] + (L - cm), 0.0)
            preds['E'][k] = np.maximum(L + w * (c_p[k] - cm), 0.0)
            m = snow[k]
            r2 = {r: acc_metrics(c_o[k][m], preds[r][k][m])['R2'] for r in preds}
            por_fecha[d] = {'L_B_m': r6(L), 'L_obs_m': r6(L_obs), 'Cm_m': r6(cm),
                            'regla_con_L_B': 'multiplica' if L < cm else 'suma',
                            'regla_con_L_obs': 'multiplica' if L_obs < cm else 'suma',
                            'coincide': (L < cm) == (L_obs < cm),
                            'R2_A': r6(r2['A']), 'R2_E': r6(r2['E'])}
            print(f"  s{s} {d} L_B {L:.3f} L_obs {L_obs:.3f} Cm {cm:.3f} "
                  f"{por_fecha[d]['regla_con_L_B']:10s} (obs: {por_fecha[d]['regla_con_L_obs']:10s}) "
                  f"A {r2['A']:+.3f} E {r2['E']:+.3f}")
        tot = {r: {x: (r6(y) if x != 'n_pixeles' else y) for x, y in acc_metrics(c_o[snow], preds[r][snow]).items()}
               for r in preds}
        if abs(tot['A']['R2'] - ref[i]) > TOL:
            fallos.append(f's{s}: A R2 {tot["A"]["R2"]:.4f} frente a {ref[i]:.4f}')
        res['semillas'][s] = {'total': tot, 'por_fecha': por_fecha}
        print(f"s{s}: R2 A {tot['A']['R2']:.4f} E {tot['E']['R2']:.4f} | RMSE A {tot['A']['RMSE']:.4f} "
              f"E {tot['E']['RMSE']:.4f} | sesgo A {tot['A']['sesgo']:+.4f} E {tot['E']['sesgo']:+.4f}\n")
    if fallos:
        raise SystemExit('STOP control: ' + '; '.join(fallos))
    res['control_A_reproduce_hibrido'] = 'superado'
    res['media_semillas'] = {r: {k: r6(np.mean([res['semillas'][s]['total'][r][k] for s in SEEDS]))
                                 for k in ('R2', 'RMSE', 'sesgo')} for r in ('A', 'E')}
    print('Media de semillas:', res['media_semillas'])
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(f'Resultados: {a.out}')


if __name__ == '__main__':
    main()
