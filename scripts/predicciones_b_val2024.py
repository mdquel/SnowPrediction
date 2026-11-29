r"""
Prueba 4: predicciones de la red B en validación 2024 (solo inferencia)
=======================================================================

Plan registrado antes de calcular: analysis/exploratorio_climatologia.md,
apartado "Prueba 4". Las predicciones de B en 2024 no se guardaron al
entrenar; aquí se obtienen pasando los pesos de la mejor época por las
teselas de validación, con la MISMA configuración y el MISMO dataset que la
validación durante el entrenamiento (scripts/generate_sat_v2_configs.py,
main.run_train).

Controles (si alguno falla, se detiene sin escribir nada)
--------------------------------------------------------
1. Imágenes, canales sat_v2 y máscaras de validación coinciden en md5 con
   el manifiesto de regen2024.
2. La pérdida de validación recalculada (misma pérdida, mismo tamaño de
   lote) reproduce best_val_loss del historial de cada semilla (tol. 1e-3).

Salida: results/regen2024/sat_v2/resunetpp_sat2_B_s<semilla>/
        resunetpp_sat2_B_s<semilla>_val2024_predictions.npz
        (tile_ids, preds)

Uso (desde la raíz del repo)
----------------------------
    python scripts/predicciones_b_val2024.py
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, 'scripts'))
from data.dataset import SnowDataset, load_splits  # noqa: E402
from models.unet import build_model  # noqa: E402
from training.train import _unpack_batch, get_loss_fn  # noqa: E402
from generate_sat_v2_configs import config as config_sat_v2  # noqa: E402

SEEDS = (7, 42, 123)
TOL = 1e-3


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description='Predicciones de B en validación 2024')
    ap.add_argument('--dataset', default='dataset_v4_ms_sx200')
    ap.add_argument('--manifest', default='results/regen2024/para_el_repo/analysis/'
                                          'manifest_dataset_v4_ms_sx200_regen2024.csv')
    ap.add_argument('--weights', default='results/regen2024/weights')
    ap.add_argument('--b-dir', default='results/regen2024/sat_v2')
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 1)

    cfg = config_sat_v2('B', SEEDS[0])
    cfg['data']['root'] = a.dataset
    d = cfg['data']
    _, val_df, _ = load_splits(os.path.join(d['root'], d['csv_file']),
                               source=d['source'], split_type=d['split_type'])
    if not all(str(t).startswith('2024') for t in val_df['tile_id']):
        raise SystemExit('STOP: la validación no es solo 2024')

    # --- control 1: md5 frente al manifiesto
    man = {(r['subdir'], r['name']): r['md5'] for r in csv.DictReader(open(a.manifest, encoding='utf-8'))}
    malos = [f'{sd}/{t}' for t in val_df['tile_id'] for sd in ('images', 'sat_v2', 'masks')
             if man.get((sd, t)) != md5(os.path.join(d['root'], sd, t))]
    if malos:
        raise SystemExit(f'STOP control 1: {len(malos)} ficheros no coinciden con el manifiesto, p. ej. {malos[:3]}')
    print(f'Control 1 superado: {3 * len(val_df)} ficheros de validación con el md5 del manifiesto')

    val_ds = SnowDataset(val_df, os.path.join(d['root'], d['images_dir']), os.path.join(d['root'], d['masks_dir']),
                         use_sce=d['use_sce'], augment=False, n_channels=cfg['model']['in_channels'])
    val_ds.channel_indices = d['channel_indices']
    val_ds.norm_extended = d.get('norm_extended', True)
    val_ds.norm_version = d['norm_version']
    val_ds.return_valid = cfg['training']['masked_loss']
    val_ds.extra_channels_dir = os.path.join(d['root'], d['extra_channels_dir'])
    val_ds.clim_channels = None
    val_ds.clim_dropout = 0.0
    loader = DataLoader(val_ds, batch_size=cfg['training']['batch_size'], shuffle=False, num_workers=0)
    tr = cfg['training']
    crit = get_loss_fn(tr['loss'], lambda_pearson=tr.get('lambda_pearson', 0.5))

    salidas, fallos = {}, []
    for s in SEEDS:
        name = f'resunetpp_sat2_B_s{s}'
        cfg_s = config_sat_v2('B', s)
        model = build_model(cfg_s)
        model.load_state_dict(torch.load(os.path.join(a.weights, f'{name}.pth'), map_location='cpu'))
        model.eval()
        total, preds = 0.0, []
        with torch.no_grad():
            for k, batch in enumerate(loader):
                images, masks, valid, _ = _unpack_batch(batch, torch.device('cpu'))
                out = model(images)
                total += crit(out, masks, valid).item()
                preds.append(out[:, 0].numpy().astype(np.float32))
                if k % 10 == 0:
                    print(f'  s{s} lote {k + 1}/{len(loader)}', flush=True)
        val_loss = total / len(loader)
        ref = json.load(open(os.path.join(a.b_dir, name, f'{name}_history.json'), encoding='utf-8'))['best_val_loss']
        print(f's{s}: pérdida de validación {val_loss:.6f} (historial {ref:.6f})', flush=True)
        if abs(val_loss - ref) > TOL:
            fallos.append(f's{s}: {val_loss:.6f} frente a {ref:.6f}')
        salidas[s] = np.concatenate(preds, axis=0)

    if fallos:                                                                     # control 2
        raise SystemExit('STOP control 2: ' + '; '.join(fallos))
    print('Control 2 superado: la pérdida de validación reproduce el historial en las tres semillas')
    ids = np.array([str(t) for t in val_df['tile_id']])
    for s, p in salidas.items():
        name = f'resunetpp_sat2_B_s{s}'
        out = os.path.join(a.b_dir, name, f'{name}_val2024_predictions.npz')
        np.savez_compressed(out, tile_ids=ids, preds=p)
        print(f'Guardado: {out}')


if __name__ == '__main__':
    main()
