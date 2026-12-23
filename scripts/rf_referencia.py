r"""
Random Forest de referencia (protocolo 2026, enmienda 4, apartado 8.21)
=======================================================================

Referencia descriptiva, con el diseño del borrador Davos-Izas (Tabla 4,
13-12-2026) para que los dos trabajos se puedan comparar. Lo entrenamos
nosotros, una sola vez y antes de abrir 2026.

Diseño (fijado en 8.21, no se toca)
-----------------------------------
- Entradas: los 26 canales de la red B, tal como los ve la red
  (scripts/entradas_b.py: misma configuración, normalización y limpieza).
- Entrenamiento: teselas de entrenamiento (2021-2023, exp_temporal_split),
  150 píxeles válidos al azar por tesela, semilla 42. Válido = dato LiDAR
  (finito y > -100), con o sin nieve, igual que la pérdida enmascarada de la
  red. Si una tesela tiene menos de 150 válidos, entran todos (se cuenta).
- Hiperparámetros: 300 árboles, profundidad máxima 15, log2 de las variables
  en cada división, una muestra mínima por hoja, random_state 42.
- Evaluación en 2025 con las mismas métricas, píxeles y teselas que el resto
  de modelos: evaluar() de scripts/metricas_ampliadas_2025.py (tal cual,
  5 m, 10 m, nivel corregido y error de nivel por fecha).

Controles (si alguno falla, se detiene)
---------------------------------------
1. Ninguna tesela de entrenamiento posterior a 2023 ni de test posterior al
   30-09-2025 (scripts/entradas_b.py y evaluar()).
2. Las teselas de test, la HS observada y la máscara de validez son idénticas
   a las de las predicciones de la red B (s42) que se usan en el resto de la
   tabla.
3. El número de píxeles de entrenamiento es 150 x teselas, menos los que
   faltan en las teselas con menos de 150 válidos (se informa).

Salidas
-------
results/rf_referencia/rf_referencia_predictions.npz  (mismo formato que la red)
results/rf_referencia/rf_referencia.joblib          (el modelo congelado; su
                                                     MD5 va en el JSON, para
                                                     aplicarlo a 2026 sin
                                                     reentrenar)
analysis/rf_referencia_2025.json                    (métricas e importancias)

Necesita scikit-learn (y por tanto scipy). En el portátil, la directiva de
Control de aplicaciones de Windows bloquea una DLL de scipy: ejecutarlo en
otra máquina (p. ej. Vast.ai, solo CPU) con el dataset y este repo.

Uso (desde la raíz de repo-moises)
----------------------------------
    python scripts/rf_referencia.py
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from entradas_b import REPO, datasets_b, tesela                      # noqa: E402
from metricas_ampliadas_2025 import evaluar, load                     # noqa: E402

PARAMS = {'n_estimators': 300, 'max_depth': 15, 'max_features': 'log2',
          'min_samples_leaf': 1}
PX_POR_TESELA = 150
SEMILLA = 42
B_REF = 'results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def muestra_entrenamiento(ds):
    """150 píxeles válidos al azar por tesela, con un solo generador (semilla 42)."""
    rng = np.random.default_rng(SEMILLA)
    X, y, cortas = [], [], []
    t0 = time.time()
    for i in range(len(ds)):
        x, o, v, t = tesela(ds, i)
        idx = np.flatnonzero(v.ravel())
        if idx.size < PX_POR_TESELA:
            cortas.append([t, int(idx.size)])
            sel = idx
        else:
            sel = rng.choice(idx, PX_POR_TESELA, replace=False)
        X.append(x.reshape(x.shape[0], -1)[:, sel].T)
        y.append(o.ravel()[sel])
        if (i + 1) % 500 == 0:
            print(f'  {i + 1}/{len(ds)} teselas ({(time.time() - t0) / 60:.1f} min)', flush=True)
    return np.concatenate(X).astype(np.float32), np.concatenate(y), cortas


def predecir_test(rf, ds):
    """Predice los píxeles válidos de cada tesela de test; el resto queda a 0."""
    ids, P, O, V = [], [], [], []
    for i in range(len(ds)):
        x, o, v, t = tesela(ds, i)
        p = np.zeros(o.shape, np.float32)
        if v.any():
            p[v] = rf.predict(x[:, v].T)
        ids.append(t); P.append(p); O.append(o.astype(np.float32)); V.append(v.astype(np.float32))
    return np.array(ids), np.stack(P), np.stack(O), np.stack(V)


def main():
    ap = argparse.ArgumentParser(description='RF de referencia (protocolo 8.21)')
    ap.add_argument('--b-ref', default=B_REF)
    ap.add_argument('--out-dir', default='results/rf_referencia')
    ap.add_argument('--out', default='analysis/rf_referencia_2025.json')
    a = ap.parse_args()
    os.chdir(REPO)

    from sklearn import __version__ as skv
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    train_ds, test_ds, idx, nombres = datasets_b()

    # Control 2 antes de gastar tiempo: mismas teselas de test que la red B.
    b_ids, _, b_o, b_v = load(a.b_ref)
    if sorted(b_ids) != sorted(str(t) for t in test_ds.df['tile_id']):
        raise SystemExit('STOP: las teselas de test no coinciden con las de la red B.')

    print(f'\nMuestra de entrenamiento: {len(train_ds)} teselas x {PX_POR_TESELA} píxeles', flush=True)
    X, y, cortas = muestra_entrenamiento(train_ds)
    esperado = PX_POR_TESELA * len(train_ds) - sum(PX_POR_TESELA - n for _, n in cortas)
    if X.shape[0] != esperado:
        raise SystemExit(f'STOP: {X.shape[0]} píxeles de entrenamiento, se esperaban {esperado}.')
    print(f'  {X.shape[0]:,} píxeles ({len(cortas)} teselas con menos de {PX_POR_TESELA} válidos)')

    print('Entrenando...', flush=True)
    t0 = time.time()
    rf = RandomForestRegressor(**PARAMS, random_state=SEMILLA, n_jobs=-1)
    rf.fit(X, y)
    t_fit = (time.time() - t0) / 60
    print(f'  {t_fit:.1f} min')
    del X, y

    os.makedirs(a.out_dir, exist_ok=True)
    f_model = os.path.join(a.out_dir, 'rf_referencia.joblib')
    joblib.dump(rf, f_model, compress=3)

    print('Prediciendo 2025...', flush=True)
    ids, P, O, V = predecir_test(rf, test_ds)
    k = {t: j for j, t in enumerate(b_ids)}
    orden = np.array([k[t] for t in ids])
    if not np.array_equal(V > 0.5, b_v[orden]):
        raise SystemExit('STOP: la máscara de validez no coincide con la de la red B.')
    dif = float(np.max(np.abs(np.where(V > 0.5, O, 0) - np.where(b_v[orden], b_o[orden], 0))))
    if dif > 1e-6:
        raise SystemExit(f'STOP: la HS observada difiere de la de la red B ({dif:.2e} m).')

    f_npz = os.path.join(a.out_dir, 'rf_referencia_predictions.npz')
    np.savez_compressed(f_npz, tile_ids=ids, preds=P, targets=O, valids=V)

    r = evaluar(list(ids), P.astype(np.float64), O.astype(np.float64), V > 0.5)
    imp = sorted(zip(nombres, idx, rf.feature_importances_), key=lambda z: -z[2])

    res = {'descripcion': ('Random Forest de referencia, protocolo 2026 apartado 8.21. '
                           'Descriptivo en 2025 y en 2026; sin criterio asociado.'),
           'diseno': {'parametros': PARAMS, 'random_state': SEMILLA,
                      'pixeles_por_tesela': PX_POR_TESELA,
                      'pixeles': 'válidos (dato LiDAR), con o sin nieve',
                      'teselas_entrenamiento': len(train_ds),
                      'pixeles_entrenamiento': int(esperado),
                      'teselas_con_menos_de_150': cortas,
                      'canales': dict(zip(nombres, idx)),
                      'origen': 'Tabla 4 del borrador Davos-Izas (13-12-2026)'},
           'test_2025': r,
           'importancias': [{'canal': n, 'indice': int(i), 'importancia': round(float(v), 5)}
                            for n, i, v in imp],
           'ficheros': {'modelo': f_model, 'md5_modelo': md5(f_model),
                        'predicciones': f_npz, 'md5_predicciones': md5(f_npz)},
           'entorno': {'sklearn': skv, 'python': platform.python_version(),
                       'minutos_entrenamiento': round(t_fit, 1)},
           'controles': {'teselas_test_iguales_a_B': True, 'validez_igual_a_B': True,
                         'hs_observada_max_dif_m': dif, 'superados': True}}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)

    t = r['tal_cual']
    print(f"\nRF 2025, tal cual: R2 {t['R2']:.3f}  SPAEF {t['SPAEF']:.3f}  "
          f"corr {t['corr_media']:.3f}  RMSE {t['RMSE']:.3f}  MAE {t['MAE']:.3f}  "
          f"error de nivel {r['error_nivel_media_abs']:.3f} m")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}\nMD5 del modelo: {res["ficheros"]["md5_modelo"]}')


if __name__ == '__main__':
    main()
