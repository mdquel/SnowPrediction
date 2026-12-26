r"""
Entradas de la red B para los scripts del apartado 8.21-8.22 del protocolo
=========================================================================

Lee las teselas exactamente como las ve la red B en el entrenamiento y la
evaluación: misma configuración (configs/sat_v2/resunetpp_sat2_B_s42.yaml),
mismo reparto (exp_temporal_split), mismos 26 canales (channel_indices),
misma normalización v3 y misma limpieza (data/dataset.py, SnowDatasetEval).

No escribe nada. La usan scripts/rf_referencia.py y scripts/mejor_canal.py.

Sin torch (el portátil): data/dataset.py solo usa torch para convertir los
arrays al final (torch.from_numpy, torch.zeros) y para la clase base Dataset.
Si torch no está, se sustituye por un módulo mínimo que hace solo eso; la
lectura, la limpieza y la normalización siguen siendo las de data/dataset.py.

Devuelve, por tesela:
    x  (26, 256, 256) float32  entradas normalizadas de la red B
    o  (256, 256)     float64  HS observada tras la limpieza (nodata -> 0,
                               negativos -> 0), igual que los 'targets' de
                               training/evaluate.py
    v  (256, 256)     bool     dato LiDAR válido (finito y > -100), igual que
                               los 'valids' de training/evaluate.py
    tile_id
"""

import os
import sys
import types
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _torch_minimo():
    """Sustituto de torch con lo único que usa data/dataset.py."""
    class T:
        def __init__(self, a):
            self.a = np.asarray(a)

        def numpy(self):
            return self.a

        def unsqueeze(self, d):
            return T(np.expand_dims(self.a, d))

    t = types.ModuleType('torch')
    t.from_numpy = lambda a: T(a)
    t.zeros = lambda shape, *a, **k: T(np.zeros(shape, np.float32))
    u = types.ModuleType('torch.utils')
    ud = types.ModuleType('torch.utils.data')
    ud.Dataset = type('Dataset', (object,), {})
    t.utils, u.data = u, ud
    sys.modules.update({'torch': t, 'torch.utils': u, 'torch.utils.data': ud})


try:
    import torch  # noqa: F401
    TORCH = 'torch'
except ImportError:
    _torch_minimo()
    TORCH = 'sustituto mínimo (sin torch)'

from data.dataset import SnowDatasetEval, load_splits    # noqa: E402

CONFIG_B = 'configs/sat_v2/resunetpp_sat2_B_s42.yaml'
LIMITE_TEST = '20250930'     # 2025-26 reservada (protocolo, sección 9)
LIMITE_TRAIN = '20230930'    # entrenamiento: temporadas 2021-2023

# Nombres de los índices de la pila completa (MAPA_DEL_CODIGO.md, sección 2,
# y analysis/sat_v2_canales.json). Los de 6-13 y 17-21 no tienen nombre
# individual en el mapa: se identifican por su índice.
NOMBRES = {0: 'DEM', 1: 'pendiente', 2: 'northness', 3: 'eastness', 4: 'TPI_1m',
           **{i: f'Sx200_{i - 5}' for i in range(6, 14)},
           **{i: f'contexto_5m_{i - 16}' for i in range(17, 22)},
           22: 'sat_nieve', 23: 'sat_observado',
           24: 'pers_nieve_15d', 25: 'pers_nieve_30d', 26: 'pers_nieve_60d',
           27: 'frac_despejado_15d', 28: 'frac_despejado_30d', 29: 'frac_despejado_60d'}


def fecha(tile_id):
    return str(tile_id).split('_')[0]


def datasets_b(config_path=CONFIG_B):
    """Datasets de entrenamiento y test de la red B, como en main.py."""
    cfg = yaml.safe_load(open(REPO / config_path, encoding='utf-8'))
    d = cfg['data']
    root = REPO / d['root']
    csv = root / d['csv_file']
    train_df, _, test_df = load_splits(str(csv), source=d['source'],
                                       split_type=d['split_type'])

    if any(fecha(t) > LIMITE_TRAIN for t in train_df['tile_id']):
        raise SystemExit('STOP: hay teselas de entrenamiento posteriores a 2023.')
    if any(fecha(t) > LIMITE_TEST for t in test_df['tile_id']):
        raise SystemExit('STOP: hay teselas posteriores al 30-09-2025 (temporada reservada).')

    extra = d.get('extra_channels_dir')
    extra = ([str(root / e) for e in extra] if isinstance(extra, (list, tuple))
             else str(root / extra) if extra else None)

    def hacer(df):
        ds = SnowDatasetEval(df, str(root / d['images_dir']), str(root / d['masks_dir']),
                             use_sce=d.get('use_sce', False),
                             n_channels=cfg['model']['in_channels'])
        ds.channel_indices = d.get('channel_indices')
        ds.norm_extended = d.get('norm_extended', True)
        ds.norm_version = d.get('norm_version')
        ds.extra_channels_dir = extra
        ds.return_valid = True
        return ds

    idx = d['channel_indices']
    nombres = [NOMBRES.get(i, f'canal_{i}') for i in idx]
    if len(idx) != 26:
        raise SystemExit(f'STOP: se esperaban 26 canales y hay {len(idx)}.')
    return hacer(train_df), hacer(test_df), idx, nombres


def tesela(ds, i):
    """(x, o, v, tile_id) de la tesela i, como en training/evaluate.py."""
    x, o, v, t = ds[i][:4]
    x, o, v = x.numpy(), o.numpy()[0].astype(np.float64), v.numpy()[0] > 0.5
    # data/dataset.py devuelve ceros si no puede leer una tesela: aquí se para.
    if not v.any() and not x.any():
        raise SystemExit(f'STOP: no se pudo leer la tesela {t}.')
    return x, o, v, str(t)
