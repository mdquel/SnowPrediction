r"""
Pruebas unitarias de las reglas de combinación (fase 1, punto 5)
===============================================================

Comprueba con mapas artificiales las reglas que usa el trabajo, tal como las
pide el plan experimental de la revisión (E0, «Pruebas unitarias con mapas
artificiales»), más las identidades entre implementaciones.

Reglas probadas
  scripts/matriz_nivel_transformacion_2025.py   F, P, A, Fc (t_fija, t_prop, t_adapt, t_comp)
  scripts/descomposicion_por_fecha.py           regla_e (combinación adaptativa registrada)
  scripts/metricas_ampliadas_2025.py            hybrid (combinación registrada)

Sin datos reales: no lee ningún mapa ni predicción. Solo numpy.
Uso (desde la raíz de repo-moises): python scripts/pruebas_reglas.py
Sale con código 1 si alguna prueba falla.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matriz_nivel_transformacion_2025 import t_fija, t_prop, t_adapt, t_comp   # noqa: E402
from descomposicion_por_fecha import regla_e                                  # noqa: E402
from metricas_ampliadas_2025 import hybrid                                    # noqa: E402

RESULTADOS = []


def prueba(nombre, condicion):
    RESULTADOS.append((nombre, bool(condicion)))
    print(f'  {"OK   " if condicion else "FALLA"}  {nombre}')


def ids_sinteticos(fechas, n):
    return [f'{d}_lidar_tile_{i}_0.npy' for d in fechas for i in range(n)]


def main():
    c = np.array([0.0, 1.0, 2.0])
    v = np.ones(3, bool)
    print('Casos del plan (C = [0, 1, 2], M = 1)')
    prueba('A con B = 0,5 da [0, 0,5, 1]', np.allclose(t_adapt(c, v, 0.5), [0, 0.5, 1]))
    f = t_fija(c, v, 0.5)
    prueba('F con B = 0,5 da [0, 0,5, 1,5]', np.allclose(f, [0, 0.5, 1.5]))
    prueba('F con B = 0,5 tiene media 2/3 (el recorte sube la media)', abs(f.mean() - 2 / 3) < 1e-12)
    prueba('A con B = M devuelve C', np.allclose(t_adapt(c, v, 1.0), c))
    prueba('A con B = 0 devuelve ceros', np.allclose(t_adapt(c, v, 0.0), 0))
    prueba('A con B > M coincide con F', np.allclose(t_adapt(c, v, 1.7), t_fija(c, v, 1.7)))
    prueba('A con B < M coincide con P', np.allclose(t_adapt(c, v, 0.3), t_prop(c, v, 0.3)))

    print('Cocientes no definidos y datos ausentes')
    try:
        t_prop(np.zeros(3), v, 0.5)
        prueba('P con M = 0 avisa (cociente no definido)', False)
    except ValueError:
        prueba('P con M = 0 avisa (cociente no definido)', True)
    cn = np.array([0.0, 1.0, np.nan, 2.0])
    vn = np.isfinite(cn)
    out = t_fija(cn, vn, 0.5)
    prueba('Sin histórico no se convierte en suelo desnudo (queda sin dato)', np.isnan(out[2]))
    prueba('M se calcula solo con píxeles válidos', np.allclose(out[vn], [0, 0.5, 1.5]))

    print('Fija compensada F*')
    rng = np.random.default_rng(0)
    cr = rng.gamma(1.5, 0.5, 1000)
    vr = np.ones(cr.size, bool)
    for B in (0.05, 0.4, cr.mean(), 2.0):
        prueba(f'media de F* = B (B = {B:.3f})', abs(t_comp(cr, vr, B).mean() - B) < 1e-9)
    prueba('F* con B = 0 da ceros', np.allclose(t_comp(cr, vr, 0.0), 0))
    prueba('F* = F cuando F no recorta', np.allclose(t_comp(c + 1, v, 2.5), t_fija(c + 1, v, 2.5)))

    print('Plantilla con negativos pequeños (como la media histórica del LiDAR)')
    cneg = np.array([-0.05, 0.5, 1.5])
    prueba('P rectifica a 0', (t_prop(cneg, v, 0.3) >= 0).all())
    prueba('F rectifica a 0', (t_fija(cneg, v, 0.1) >= 0).all())

    print('Identidades entre implementaciones (mapas artificiales, 3 fechas)')
    fechas = ['20250101', '20250201', '20250301']
    ids = ids_sinteticos(fechas, 4)
    C = rng.gamma(1.5, 0.5, (len(ids), 8, 8)) - 0.02
    net = rng.normal(0.0, 0.4, C.shape) + np.repeat([0.3, 0.9, 1.6], 4)[:, None, None]
    V = rng.random(C.shape) > 0.1
    fe = np.array([i[:8] for i in ids])
    A = np.empty_like(C)
    F = np.empty_like(C)
    for d in fechas:
        q = fe == d
        B = float(np.maximum(net[q][V[q]], 0).mean())
        A[q] = t_adapt(C[q], V[q], B)
        Bsin = float(net[q][V[q]].mean())
        F[q] = t_fija(C[q], V[q], Bsin)
    prueba('A coincide con regla_e()', np.abs(np.where(V, A - regla_e(ids, C, ids, net, V), 0)).max() < 1e-12)
    prueba('F con B sin rectificar coincide con hybrid()',
           np.abs(np.where(V, F - hybrid(ids, C, ids, net, V)[0], 0)).max() < 1e-12)
    perm = rng.permutation(len(ids))
    prueba('regla_e() no depende del orden de las teselas de la red',
           np.allclose(regla_e(ids, C, [ids[i] for i in perm], net[perm], V), regla_e(ids, C, ids, net, V)))

    n_ok = sum(ok for _, ok in RESULTADOS)
    print(f'\n{n_ok} de {len(RESULTADOS)} pruebas superadas')
    sys.exit(0 if n_ok == len(RESULTADOS) else 1)


if __name__ == '__main__':
    main()
