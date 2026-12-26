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
  de modelos: evaluar() de scripts/metricas_ampliadas_2025.py.

Tres pasos, porque el portátil no puede cargar scikit-learn (directiva de
Windows sobre scipy) y bajar las teselas a Vast.ai es lento:

  1. extraer  (portátil, numpy): lee las teselas y guarda solo lo que
     necesita el RF en results/rf_referencia/rf_entradas.npz: la muestra de
     entrenamiento y los píxeles válidos de 2025 con sus 26 canales.
     Controles: teselas de test, HS observada y validez iguales a las de las
     predicciones de la red B (s42); número de píxeles de entrenamiento.
  2. entrenar (Vast.ai, numpy + scikit-learn + joblib; no necesita el repo):
     entrena, guarda el modelo y predice los píxeles de 2025.
         python rf_referencia.py entrenar --dir .
  3. evaluar  (portátil, numpy): rehace los mapas de 2025 en el formato de la
     red, calcula las métricas y escribe analysis/rf_referencia_2025.json.

Salidas en results/rf_referencia/:
  rf_entradas.npz, rf_pred_validos.npy, rf_entrenamiento.json,
  rf_referencia.joblib (modelo congelado; su MD5 va al JSON, para aplicarlo a
  2026 sin reentrenar), rf_referencia_predictions.npz (formato de la red).

Uso (desde la raíz de repo-moises, salvo el paso 2)
---------------------------------------------------
    python scripts/rf_referencia.py extraer
    python rf_referencia.py entrenar --dir .          (en Vast.ai)
    python scripts/rf_referencia.py evaluar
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

PARAMS = {'n_estimators': 300, 'max_depth': 15, 'max_features': 'log2',
          'min_samples_leaf': 1}
PX_POR_TESELA = 150
SEMILLA = 42
B_REF = 'results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz'
DIR = 'results/rf_referencia'
ENTRADAS = 'rf_entradas.npz'
PRED = 'rf_pred_validos.npy'
INFO = 'rf_entrenamiento.json'
MODELO = 'rf_referencia.joblib'


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _repo():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from entradas_b import REPO
    os.chdir(REPO)


# --------------------------------------------------------------------------
# 1. extraer (portátil)
# --------------------------------------------------------------------------
def extraer(a):
    _repo()
    from entradas_b import datasets_b, tesela, TORCH
    from metricas_ampliadas_2025 import load
    print(f'torch: {TORCH}')
    train_ds, test_ds, idx, nombres = datasets_b()

    b_ids, _, b_o, b_v = load(a.b_ref)
    if sorted(b_ids) != sorted(str(t) for t in test_ds.df['tile_id']):
        raise SystemExit('STOP: las teselas de test no coinciden con las de la red B.')

    print(f'\nMuestra de entrenamiento: {len(train_ds)} teselas x {PX_POR_TESELA} píxeles', flush=True)
    rng = np.random.default_rng(SEMILLA)
    X, y, cortas = [], [], []
    t0 = time.time()
    for i in range(len(train_ds)):
        x, o, v, t = tesela(train_ds, i)
        sel = np.flatnonzero(v.ravel())
        if sel.size < PX_POR_TESELA:
            cortas.append([t, int(sel.size)])
        else:
            sel = rng.choice(sel, PX_POR_TESELA, replace=False)
        X.append(x.reshape(x.shape[0], -1)[:, sel].T)
        y.append(o.ravel()[sel])
        if (i + 1) % 250 == 0:
            print(f'  {i + 1}/{len(train_ds)} teselas ({(time.time() - t0) / 60:.1f} min)', flush=True)
    X = np.concatenate(X).astype(np.float32)
    y = np.concatenate(y).astype(np.float32)
    esperado = PX_POR_TESELA * len(train_ds) - sum(PX_POR_TESELA - n for _, n in cortas)
    if X.shape[0] != esperado:
        raise SystemExit(f'STOP: {X.shape[0]} píxeles de entrenamiento, se esperaban {esperado}.')
    print(f'  {X.shape[0]:,} píxeles ({len(cortas)} teselas con menos de {PX_POR_TESELA} válidos)')

    print(f'Píxeles válidos de 2025: {len(test_ds)} teselas', flush=True)
    k_b = {t: q for q, t in enumerate(b_ids)}
    ids, O, V, Xt = [], [], [], []
    dif = 0.0
    for i in range(len(test_ds)):
        x, o, v, t = tesela(test_ds, i)
        q = k_b[t]
        if not np.array_equal(v, b_v[q]):
            raise SystemExit(f'STOP: la validez no coincide con la de la red B en {t}.')
        if v.any():
            dif = max(dif, float(np.max(np.abs(o[v] - b_o[q][v]))))
        ids.append(t); O.append(o.astype(np.float32)); V.append(v)
        Xt.append(x[:, v].T)
    if dif > 1e-6:
        raise SystemExit(f'STOP: la HS observada difiere de la de la red B ({dif:.2e} m).')
    Xt = np.concatenate(Xt).astype(np.float32)
    print(f'  {Xt.shape[0]:,} píxeles válidos')

    os.makedirs(a.dir, exist_ok=True)
    f = os.path.join(a.dir, ENTRADAS)
    np.savez(f, X=X, y=y, X_test=Xt, tile_ids=np.array(ids), targets=np.stack(O),
             valids=np.stack(V), canales=np.array(nombres), indices=np.array(idx),
             cortas=np.array(json.dumps(cortas)))
    print(f'\nGuardado {f} ({os.path.getsize(f) / 1e9:.2f} GB), MD5 {md5(f)}')
    print('Controles: SUPERADOS (teselas, validez y HS iguales a la red B; píxeles de entrenamiento)')


# --------------------------------------------------------------------------
# 2. entrenar (Vast.ai)
# --------------------------------------------------------------------------
def entrenar(a):
    from sklearn import __version__ as skv
    from sklearn.ensemble import RandomForestRegressor
    import joblib

    f = os.path.join(a.dir, ENTRADAS)
    z = np.load(f)
    X, y, Xt = z['X'], z['y'], z['X_test']
    if X.shape[1] != 26 or Xt.shape[1] != 26:
        raise SystemExit('STOP: se esperaban 26 canales.')
    if int(z['valids'].sum()) != Xt.shape[0]:
        raise SystemExit('STOP: los píxeles de test no cuadran con la máscara de validez.')
    print(f'{X.shape[0]:,} píxeles de entrenamiento; {Xt.shape[0]:,} de test; {os.cpu_count()} hilos', flush=True)

    t0 = time.time()
    rf = RandomForestRegressor(**PARAMS, random_state=SEMILLA, n_jobs=-1)
    rf.fit(X, y)
    t_fit = (time.time() - t0) / 60
    print(f'Entrenado en {t_fit:.1f} min', flush=True)

    fm = os.path.join(a.dir, MODELO)
    joblib.dump(rf, fm, compress=3)
    t0 = time.time()
    p = rf.predict(Xt).astype(np.float32)
    print(f'Predicho en {(time.time() - t0) / 60:.1f} min', flush=True)
    fp = os.path.join(a.dir, PRED)
    np.save(fp, p)

    info = {'parametros': PARAMS, 'random_state': SEMILLA,
            'importancias': [round(float(v), 6) for v in rf.feature_importances_],
            'md5_entradas': md5(f), 'md5_modelo': md5(fm), 'md5_predicciones_validos': md5(fp),
            'entorno': {'sklearn': skv, 'numpy': np.__version__,
                        'python': platform.python_version(), 'hilos': os.cpu_count(),
                        'minutos_entrenamiento': round(t_fit, 1)}}
    json.dump(info, open(os.path.join(a.dir, INFO), 'w', encoding='utf-8'), indent=2)
    print(f"Modelo {fm} ({os.path.getsize(fm) / 1e9:.2f} GB), MD5 {info['md5_modelo']}")
    print('Hecho: traer rf_pred_validos.npy, rf_entrenamiento.json y rf_referencia.joblib')


# --------------------------------------------------------------------------
# 3. evaluar (portátil)
# --------------------------------------------------------------------------
def evaluar_rf(a):
    _repo()
    from metricas_ampliadas_2025 import evaluar
    f = os.path.join(a.dir, ENTRADAS)
    z = np.load(f)
    info = json.load(open(os.path.join(a.dir, INFO), encoding='utf-8'))
    if info['md5_entradas'] != md5(f):
        raise SystemExit('STOP: el RF se entrenó con otro rf_entradas.npz.')
    fp = os.path.join(a.dir, PRED)
    if info['md5_predicciones_validos'] != md5(fp):
        raise SystemExit('STOP: rf_pred_validos.npy no es el que salió del entrenamiento.')
    fm = os.path.join(a.dir, MODELO)
    if not os.path.exists(fm) or md5(fm) != info['md5_modelo']:
        raise SystemExit(f'STOP: falta {fm} o no es el modelo entrenado (MD5).')

    ids, O, V = [str(t) for t in z['tile_ids']], z['targets'], z['valids']
    P = np.zeros(O.shape, np.float32)
    P[V] = np.load(fp)
    f_npz = os.path.join(a.dir, 'rf_referencia_predictions.npz')
    np.savez_compressed(f_npz, tile_ids=np.array(ids), preds=P, targets=O,
                        valids=V.astype(np.float32))

    r = evaluar(ids, P.astype(np.float64), O.astype(np.float64), V)
    nombres, idx = [str(c) for c in z['canales']], [int(i) for i in z['indices']]
    cortas = json.loads(str(z['cortas']))
    imp = sorted(zip(nombres, idx, info['importancias']), key=lambda t: -t[2])
    res = {'descripcion': ('Random Forest de referencia, protocolo 2026 apartado 8.21. '
                           'Descriptivo en 2025 y en 2026; sin criterio asociado.'),
           'diseno': {'parametros': PARAMS, 'random_state': SEMILLA,
                      'pixeles_por_tesela': PX_POR_TESELA,
                      'pixeles': 'válidos (dato LiDAR), con o sin nieve',
                      'pixeles_entrenamiento': int(z['X'].shape[0]),
                      'teselas_con_menos_de_150': cortas,
                      'canales': dict(zip(nombres, idx)),
                      'origen': 'Tabla 4 del borrador Davos-Izas (13-12-2026)'},
           'test_2025': r,
           'importancias': [{'canal': n, 'indice': i, 'importancia': round(v, 5)} for n, i, v in imp],
           'ficheros': {'entradas': f, 'md5_entradas': info['md5_entradas'],
                        'modelo': fm, 'md5_modelo': info['md5_modelo'],
                        'predicciones': f_npz, 'md5_predicciones': md5(f_npz)},
           'entorno_entrenamiento': info['entorno'],
           'controles': {'teselas_validez_y_hs_iguales_a_B': 'en el paso extraer',
                         'md5_cadena_entradas_modelo_predicciones': True, 'superados': True}}
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    t = r['tal_cual']
    print(f"RF 2025, tal cual: R2 {t['R2']:.3f}  SPAEF {t['SPAEF']:.3f}  corr {t['corr_media']:.3f}  "
          f"RMSE {t['RMSE']:.3f}  MAE {t['MAE']:.3f}  error de nivel {r['error_nivel_media_abs']:.3f} m")
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}')


def main():
    ap = argparse.ArgumentParser(description='RF de referencia (protocolo 8.21)')
    ap.add_argument('paso', choices=('extraer', 'entrenar', 'evaluar'))
    ap.add_argument('--dir', default=DIR)
    ap.add_argument('--b-ref', default=B_REF)
    ap.add_argument('--out', default='analysis/rf_referencia_2025.json')
    a = ap.parse_args()
    {'extraer': extraer, 'entrenar': entrenar, 'evaluar': evaluar_rf}[a.paso](a)


if __name__ == '__main__':
    main()
