r"""
Auditoría de máscaras y dominios por vuelo (fase 1, punto 1; solo desarrollo 2020-21 a 2024-25)
==============================================================================================

Responde a la revisión (objeción «Qué superficie se predice»): para cada vuelo
de desarrollo, cuántos píxeles tiene el mapa original, cuántos quedan tras
reinterpolarlo a la rejilla del MDE, cuántos cubren las teselas y por qué se
pierde el resto, cuántos tienen histórico y cuántos tienen nieve. Además mide
cuánto cambia la media de la climatología (M) si se calcula en un dominio fijo
D en lugar de en la huella del vuelo (sensibilidad pedida por la revisión).

Reproduce el corte de teselas de data/generate_dataset_v4_ms_sx200.py (pasos A
y H): recorte del MDE a los límites del mapa, mapa de HS reinterpolado con
interpolación bilineal, teselas completas de 256 px con paso 128
(entrenamiento) o 256 (validación y test), y descarte si más del 10 % de la
tesela no tiene MDE, si algún valor es < -100 o si menos del 30 % es válido.
Los mapas corregidos del 7 y 14-03-2024 se leen de SnowDepth_2024_corregidos
(-9999 -> NaN), como data/regen_mapas_2024.py.

La climatología se construye exactamente como data/patch_clim_channels.py
(mosaicos de teselas de entrenamiento sobre la rejilla del MDE, media fecha a
fecha, píxeles finitos y > -100).

Controles (si alguno falla, se detiene sin escribir)
---------------------------------------------------
1. Las teselas que da el corte reproducido son exactamente las del dataset
   (mismos nombres) en cada fecha.
2. La máscara reproducida coincide con la guardada en una muestra de teselas
   de cada fecha (diferencia máxima < 1e-4 m).
3. En el test 2025, el total de píxeles válidos de las teselas es el de las
   predicciones de la red base (12 706 961).
4. La climatología reconstruida coincide con la de climatologia_sola en las
   teselas de test (diferencia máxima < 1e-4 m donde hay histórico).
5. Ninguna fecha posterior al 30-09-2025.

Salidas: analysis/auditoria_mascaras_2025.json y .csv (una fila por vuelo).
Uso (desde la raíz de repo-moises): python scripts/auditoria_mascaras_2025.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'data'))
sys.path.insert(0, str(REPO / 'scripts'))
from patch_clim_channels import mosaic, season_of          # noqa: E402

TILE, STRIDE_TRAIN, STRIDE_EVAL = 256, 128, 256
MIN_VALID_FRAC, NODATA = 0.30, -9999.0
SNOW = 0.01
LIMITE = '20250930'
TRAIN_SEASONS = {2021, 2022, 2023}
N_PX_TEST = 12706961
LID = 'Articulo 1/Data/izas/LiDAR'


def leer_sd(fecha):
    corr = REPO / LID / 'SnowDepth_2024_corregidos' / f'SD_{fecha}.tif'
    f = corr if corr.exists() else REPO / LID / 'SnowDepth' / f'SD_{fecha}_1m.tif'
    src = rasterio.open(f)
    a = src.read(1).astype(np.float64)
    if corr.exists():
        a[a <= NODATA + 1] = np.nan
    return src, a, f.name


def resumen_hs(x):
    x0 = np.maximum(x, 0.0)
    return {'media_m': float(x0.mean()) if x.size else None,
            'media_trunc5_m': float(np.minimum(x0, 5.0).mean()) if x.size else None,
            'frac_nieve': float((x > SNOW).mean()) if x.size else None}


def main():
    ap = argparse.ArgumentParser(description='Auditoría de máscaras por vuelo')
    ap.add_argument('--out', default='analysis/auditoria_mascaras_2025')
    a = ap.parse_args()
    os.chdir(REPO)

    split = pd.read_csv('dataset_v4_ms_sx200/dataset_v4_ms_sx200.csv', dtype={'date': str})
    geo = pd.read_csv('data/tile_georef.csv', dtype={'date': str}).merge(
        split[['tile_id', 'exp_temporal_split']], on='tile_id', how='inner')
    geo['season'] = geo['date'].map(season_of)
    fechas = sorted(geo['date'].unique())
    if any(f > LIMITE for f in fechas):
        raise SystemExit('STOP: hay fechas posteriores al 30-09-2025.')
    masks_dir = 'dataset_v4_ms_sx200/masks'
    shape = (int(geo['row_real'].max()) + TILE, int(geo['col_real'].max()) + TILE)

    # climatología de validación y test (temporadas 2021-2023), como patch_clim_channels
    suma = np.zeros(shape); cuenta = np.zeros(shape, np.int32)
    for d in sorted(geo.loc[geo['exp_temporal_split'] == 'train', 'date'].unique()):
        mz = mosaic(geo[geo['date'] == d], masks_dir, shape)
        v = np.isfinite(mz); suma[v] += mz[v]; cuenta[v] += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.where(cuenta > 0, suma / np.maximum(cuenta, 1), np.nan)
    D = np.isfinite(C)
    print(f'Dominio con histórico (D, temporadas 2021-2023): {D.sum() / 1e6:.3f} km2', flush=True)

    # climatología causal para fechas de entrenamiento (temporadas anteriores)
    acc = {}
    for s in sorted(TRAIN_SEASONS):
        su = np.zeros(shape); cu = np.zeros(shape, np.int32)
        for d in sorted(geo.loc[(geo['exp_temporal_split'] == 'train') & (geo['season'] == s), 'date'].unique()):
            mz = mosaic(geo[geo['date'] == d], masks_dir, shape)
            v = np.isfinite(mz); su[v] += mz[v]; cu[v] += 1
        acc[s] = (su, cu)

    def hist_disp(row_split, season):
        ss = [s for s in TRAIN_SEASONS if s < season] if row_split == 'train' else sorted(TRAIN_SEASONS)
        if not ss:
            return np.zeros(shape, bool)
        return sum(acc[s][1] for s in ss) > 0

    # control 4: climatología frente a climatologia_sola (teselas de test)
    z = np.load('results/regen2024/clim_v1/climatologia_sola/climatologia_sola_predictions.npz')
    cs_ids = [str(t) for t in z['tile_ids']]; cs_p = np.squeeze(z['preds'])
    gi = geo.set_index('tile_id')
    dif_c = 0.0
    for i, t in enumerate(cs_ids):
        r, c = int(gi.loc[t, 'row_real']), int(gi.loc[t, 'col_real'])
        cc = C[r:r + TILE, c:c + TILE]; ok = np.isfinite(cc)
        if ok.any():
            dif_c = max(dif_c, float(np.abs(cc[ok] - cs_p[i][ok]).max()))

    with rasterio.open(REPO / LID / 'Topografia' / 'DEMbigIzas_1m.tif') as dem:
        filas, fallos, n_px_test = [], [], 0
        for fecha in fechas:
            g = geo[geo['date'] == fecha]
            sp = g['exp_temporal_split'].iloc[0]
            season = season_of(fecha)
            stride = STRIDE_TRAIN if sp == 'train' else STRIDE_EVAL

            src, sd, fname = leer_sd(fecha)
            v0 = np.isfinite(sd) & (sd > -100)
            res_area = abs(src.res[0] * src.res[1])
            win = dem.window(*src.bounds).round_offsets().round_lengths()
            tr = dem.window_transform(win)
            dem_crop = dem.read(1, window=win, boundless=True, fill_value=NODATA)
            h, w = dem_crop.shape
            sd_crop = np.zeros((h, w), np.float32)
            src_data = sd.astype(np.float32)
            reproject(source=src_data, destination=sd_crop, src_transform=src.transform,
                      src_crs=src.crs or dem.crs, dst_transform=tr, dst_crs=dem.crs,
                      resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
            src.close()
            vr = np.isfinite(sd_crop) & (sd_crop > -100)

            cub = np.zeros((h, w), np.int16)           # veces que cada píxel cae en una tesela guardada
            motivo = {'nodata_mde': 0, 'min_menor_-100': 0, 'pocos_validos': 0}
            px_desc = {k: np.zeros((h, w), bool) for k in motivo}
            en_rejilla = np.zeros((h, w), bool)
            guardadas = []
            for ty in range(0, h - TILE + 1, stride):
                for tx in range(0, w - TILE + 1, stride):
                    en_rejilla[ty:ty + TILE, tx:tx + TILE] = True
                    ti = dem_crop[ty:ty + TILE, tx:tx + TILE]
                    tm = sd_crop[ty:ty + TILE, tx:tx + TILE]
                    if np.mean(ti == NODATA) > 0.10:
                        k = 'nodata_mde'
                    elif np.nanmin(tm) < -100 if np.isfinite(tm).any() else False:
                        k = 'min_menor_-100'
                    elif np.mean(tm > -100) < MIN_VALID_FRAC:
                        k = 'pocos_validos'
                    else:
                        guardadas.append(f'{fecha}_lidar_tile_{ty}_{tx}.npy')
                        cub[ty:ty + TILE, tx:tx + TILE] += 1
                        continue
                    motivo[k] += 1
                    px_desc[k][ty:ty + TILE, tx:tx + TILE] = True

            # control 1 y 2
            if sorted(guardadas) != sorted(g['tile_id']):
                fallos.append(f'{fecha}: teselas reproducidas {len(guardadas)} frente a {len(g)} en el dataset')
            for t in list(g['tile_id'])[:3]:
                ty, tx = map(int, t.replace('.npy', '').split('_')[-2:])
                mg = np.load(os.path.join(masks_dir, t)).astype(np.float32)
                mr = sd_crop[ty:ty + TILE, tx:tx + TILE]
                ok = np.isfinite(mg) & np.isfinite(mr)
                if (np.isfinite(mg) != np.isfinite(mr)).any() or (ok.any() and np.abs(mg[ok] - mr[ok]).max() > 1e-4):
                    fallos.append(f'{fecha}: la máscara de {t} no coincide con la reproducida')

            U = cub > 0
            vu = vr & U
            dup = float((cub[vr] ).sum() / max(vu.sum(), 1))
            if sp == 'test':
                n_px_test += int((cub * vr).sum())

            # histórico en la rejilla del MDE: posición de la ventana
            r0, c0 = int(win.row_off), int(win.col_off)
            Hd = hist_disp(sp, season)
            Hc = np.zeros((h, w), bool)
            rr0, cc0 = max(r0, 0), max(c0, 0)
            rr1, cc1 = min(r0 + h, shape[0]), min(c0 + w, shape[1])
            if rr1 > rr0 and cc1 > cc0:
                Hc[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = Hd[rr0:rr1, cc0:cc1]

            fila = {'fecha': fecha, 'conjunto': sp, 'temporada': f'{season - 1}-{str(season)[2:]}',
                    'mapa': fname,
                    'mapa_validos_km2': v0.sum() * res_area / 1e6,
                    'reinterpolado_validos_km2': vr.sum() / 1e6,
                    'teselas': len(guardadas), 'paso': stride,
                    'teselas_area_max_km2': U.sum() / 1e6,
                    'teselas_validos_km2': vu.sum() / 1e6,
                    'fuera_rejilla_bordes_km2': (vr & ~en_rejilla).sum() / 1e6,
                    'descartadas_nodata_mde_km2': (vr & px_desc['nodata_mde'] & ~U).sum() / 1e6,
                    'descartadas_pocos_validos_km2': (vr & px_desc['pocos_validos'] & ~U).sum() / 1e6,
                    'descartadas_min_km2': (vr & px_desc['min_menor_-100'] & ~U).sum() / 1e6,
                    'teselas_descartadas': motivo,
                    'repeticion_media_px': dup,
                    'con_historico_km2': (vu & Hc).sum() / 1e6,
                    'con_nieve_km2': (vu & (sd_crop > SNOW)).sum() / 1e6}
            fila['excluido_km2'] = fila['reinterpolado_validos_km2'] - fila['teselas_validos_km2']
            fila.update({f'mapa_{k}': v for k, v in resumen_hs(sd[v0]).items()})
            fila.update({f'teselas_{k}': v for k, v in resumen_hs(sd_crop[vu]).items()})

            # sensibilidad de M (solo validación y test): huella frente a dominio fijo D
            if sp != 'train':
                Cc = np.full((h, w), np.nan)
                if rr1 > rr0 and cc1 > cc0:
                    Cc[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = C[rr0:rr1, cc0:cc1]
                CV = np.where(np.isfinite(Cc[vu]), Cc[vu], 0.0)        # como la combinación: 0 sin histórico
                fila['M_huella_m'] = float(CV.mean())
                fila['M_dominio_D_m'] = float(C[D].mean())
                fila['M_huella_con_hist_m'] = float(np.nanmean(Cc[vu])) if np.isfinite(Cc[vu]).any() else None
            filas.append(fila)
            print(f"{fecha} {sp:5s} mapa {fila['mapa_validos_km2']:.3f} km2 | reinterp {fila['reinterpolado_validos_km2']:.3f} | "
                  f"teselas {fila['teselas']:3d} cubren {fila['teselas_area_max_km2']:.3f} (válidos {fila['teselas_validos_km2']:.3f}) | "
                  f"excluido {fila['excluido_km2']:.3f} | media mapa {fila['mapa_media_m']:.3f} teselas {fila['teselas_media_m']:.3f}",
                  flush=True)

    if n_px_test != N_PX_TEST:
        fallos.append(f'píxeles válidos de test {n_px_test} frente a {N_PX_TEST}')
    if dif_c > 1e-4:
        fallos.append(f'climatología distinta de climatologia_sola: {dif_c:.2e} m')
    res = {'descripcion': ('Auditoría de máscaras y dominios por vuelo de desarrollo (2020-21 a 2024-25). '
                           'Áreas en km2 (píxel de 1 m). Medias con los negativos a 0.'),
           'dominio_D_km2': float(D.sum() / 1e6), 'M_dominio_D_m': float(C[D].mean()),
           'vuelos': filas,
           'controles': {'pixeles_validos_test': n_px_test, 'clim_max_dif_m': dif_c,
                         'fallos': fallos, 'superados': not fallos}}
    if fallos:
        print('\nControles NO superados:', *fallos, sep='\n  ')
        raise SystemExit('STOP: no se escribe nada.')
    json.dump(res, open(a.out + '.json', 'w', encoding='utf-8'), indent=2, ensure_ascii=False, default=float)
    plana = [{k: v for k, v in f.items() if k != 'teselas_descartadas'} for f in filas]
    pd.DataFrame(plana).to_csv(a.out + '.csv', index=False, float_format='%.4f')
    print('Controles: SUPERADOS')
    print(f'Resultados: {a.out}.json y .csv')


if __name__ == '__main__':
    main()
