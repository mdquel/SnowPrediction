#!/usr/bin/env bash
# =============================================================================
# RF de referencia y mejor canal (protocolo 2026, enmienda 4, apartado 8.21)
# =============================================================================
#
# Solo CPU: no necesita GPU. En el portatil no se puede (torch no esta y la
# directiva de Windows bloquea scipy/sklearn).
#
#   1. datos: baja de Kaggle images, masks, sat_v2 y los CSV (salta si ya
#      estan), los enlaza en <repo>/dataset_v4_ms_sx200 y comprueba el reparto
#      (4241 de entrenamiento, 220 de test). Kaggle tiene las teselas de 2024
#      anteriores a la regeneracion: no importa, aqui no se usa 2024
#   2. comprueba con el manifiesto (MD5) que las teselas de entrenamiento y de
#      test son las del repositorio; las de 2024 no se usan y no se miran
#   3. comprueba que esta la prediccion de B (s42) que usan los controles
#   4. ejecuta scripts/mejor_canal.py y scripts/rf_referencia.py (salta lo hecho)
#   5. empaqueta las salidas para llevarlas al repositorio
#
# Antes: subir a GitHub los scripts nuevos (git push) y, en la instancia,
# copiar con scp la prediccion de B:
#   results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz
#
# Uso (desde /workspace/SnowPrediction):
#   nohup bash scripts/vast_run_rf.sh > /workspace/rf.out 2>&1 &
# =============================================================================
set -euo pipefail

WORK="${WORK:-/workspace}"
REPO="$WORK/SnowPrediction"
DATA="$WORK/kaggle_data"
KAGGLE_DS="martinezdequel/articulo-1-data"
MAN=analysis/manifest_dataset_v4_ms_sx200_regen2024.csv
BREF=results/regen2024/sat_v2/resunetpp_sat2_B_s42/resunetpp_sat2_B_s42_predictions.npz
log() { echo "[$(date '+%F %T')] $*"; }

cd "$REPO"
COMMIT=$(git rev-parse --short HEAD)
OUT="$REPO/results/rf_referencia"
mkdir -p "$OUT/logs"
log "Codigo en el commit $COMMIT; $(nproc) hilos; espacio libre: $(df -h "$WORK" | awk 'NR==2{print $4}')"
for f in scripts/entradas_b.py scripts/mejor_canal.py scripts/rf_referencia.py "$MAN"; do
  [ -f "$f" ] || { echo "STOP: falta $f (hiciste git push?)"; exit 1; }
done

# --- 1. datos -------------------------------------------------------------------
# Descarga de Kaggle (solo images, masks, sat_v2 y CSV), como en vast_run_sat_v2.sh
pip install -q "kaggle==1.6.17"
[ -f "$HOME/.kaggle/kaggle.json" ] || { echo "STOP: falta ~/.kaggle/kaggle.json"; exit 1; }
chmod 600 "$HOME/.kaggle/kaggle.json"
mkdir -p "$DATA"
if [ ! -f "$DATA/.descomprimido" ]; then
  log "Descargando $KAGGLE_DS (ficheros necesarios)"
  python scripts/kaggle_fetch_files.py "$KAGGLE_DS" "$DATA"
  touch "$DATA/.descomprimido"
fi
SRC=$(find "$DATA" -type f -name dataset_v4_ms_sx200.csv -printf '%h\n' | while read -r d; do
        [ -d "$d/images" ] && [ -d "$d/masks" ] && echo "$d"; done | head -1)
SAT=$(find "$DATA" -type d -name sat_v2 | while read -r d; do
        ls "$d"/*.npy >/dev/null 2>&1 && echo "$d"; done | head -1)
[ -n "$SRC" ] || { echo "STOP: no encuentro dataset_v4_ms_sx200 (images, masks y CSV)"; exit 1; }
[ -n "$SAT" ] || { echo "STOP: no encuentro la carpeta sat_v2 con los .npy"; exit 1; }
log "Dataset: $SRC"
log "sat_v2 : $SAT"
DS="$REPO/dataset_v4_ms_sx200"
mkdir -p "$DS"
for x in images masks dataset_v4_ms_sx200.csv; do
  if [ -e "$DS/$x" ] && [ ! -L "$DS/$x" ]; then echo "STOP: $DS/$x existe y no es un enlace"; exit 1; fi
  ln -sfn "$SRC/$x" "$DS/$x"
done
ln -sfn "$SAT" "$DS/sat_v2"

# --- 2. reparto y manifiesto -------------------------------------------------------
pip install -q pyyaml scikit-learn joblib pandas
python - "$MAN" <<'EOF'
import csv, hashlib, os, sys
import pandas as pd
d = pd.read_csv('dataset_v4_ms_sx200/dataset_v4_ms_sx200.csv', dtype={'date': str})
d = d[d.source == 'lidar']
n = d.exp_temporal_split.value_counts().to_dict()
print(f'  CSV: por conjunto {n}')
if n.get('train') != 4241 or n.get('test') != 220:
    sys.exit('STOP: el reparto no es el del repositorio (4241 de entrenamiento, 220 de test)')
if (d.tile_id.str[:8] > '20250930').any():
    sys.exit('STOP: el CSV tiene teselas posteriores al 30-09-2025')
man = {(r['subdir'], r['name']): r['md5'] for r in csv.DictReader(open(sys.argv[1], encoding='utf-8'))}
ids = d[d.exp_temporal_split.isin(['train', 'test'])].tile_id
mal = 0
for i, t in enumerate(ids):
    for sd in ('images', 'masks', 'sat_v2'):
        h = hashlib.md5(open(os.path.join('dataset_v4_ms_sx200', sd, t), 'rb').read()).hexdigest()
        if man.get((sd, t)) != h:
            mal += 1
            if mal <= 10:
                print(f'    distinto o ausente en el manifiesto: {sd}/{t}')
    if (i + 1) % 1000 == 0:
        print(f'  MD5: {i + 1}/{len(ids)} teselas', flush=True)
if mal:
    sys.exit(f'STOP: {mal} ficheros no coinciden con el manifiesto')
print(f'  MD5: las {len(ids)} teselas de entrenamiento y test coinciden con el manifiesto')
EOF

# --- 3. prediccion de B para los controles -------------------------------------------------
[ -f "$BREF" ] || { echo "STOP: falta $BREF (copiarla con scp)"; exit 1; }

# --- 4. ejecuciones -------------------------------------------------------------------
{
  echo "fecha_inicio: $(date -u '+%F %T') UTC"
  echo "commit: $COMMIT"
  echo "cpu: $(nproc) hilos; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  python -c "import torch, sklearn, numpy, platform; print('torch:', torch.__version__); print('sklearn:', sklearn.__version__); print('numpy:', numpy.__version__); print('python:', platform.python_version())"
} >> "$OUT/entorno.txt"

if [ -f analysis/mejor_canal.json ]; then log "mejor_canal ya hecho, se salta"
else
  log "=== Mejor canal ==="
  python scripts/mejor_canal.py 2>&1 | tee "$OUT/logs/mejor_canal.log"
fi
if [ -f analysis/rf_referencia_2025.json ]; then log "RF ya hecho, se salta"
else
  log "=== RF de referencia ==="
  python scripts/rf_referencia.py 2>&1 | tee "$OUT/logs/rf_referencia.log"
fi

# --- 5. empaquetado --------------------------------------------------------------------
echo "fecha_fin: $(date -u '+%F %T') UTC" >> "$OUT/entorno.txt"
cp analysis/mejor_canal.json analysis/rf_referencia_2025.json "$OUT/"
tar -czf "$WORK/resultados_rf.tar.gz" -C "$REPO/results" rf_referencia
log "Resultados en $WORK/resultados_rf.tar.gz ($(du -h "$WORK/resultados_rf.tar.gz" | cut -f1))"
