#!/usr/bin/env bash
# =============================================================================
# RF de referencia en Vast.ai: solo el paso de entrenamiento (protocolo 8.21)
# =============================================================================
#
# Solo CPU. No necesita el repositorio ni el dataset: las teselas ya se han
# leido en el portatil (python scripts/rf_referencia.py extraer), que deja
# results/rf_referencia/rf_entradas.npz.
#
# En la instancia, en una carpeta con rf_referencia.py y rf_entradas.npz
# (copiados con scp):
#   nohup bash vast_run_rf.sh > rf.out 2>&1 &
#
# Deja en la misma carpeta: rf_pred_validos.npy, rf_entrenamiento.json,
# rf_referencia.joblib y entorno.txt. Despues, en el portatil:
#   python scripts/rf_referencia.py evaluar
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"
for f in rf_referencia.py rf_entradas.npz; do
  [ -f "$f" ] || { echo "STOP: falta $f en $(pwd)"; exit 1; }
done
pip install -q numpy scikit-learn joblib
{
  echo "fecha_inicio: $(date -u '+%F %T') UTC"
  echo "cpu: $(nproc) hilos; $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  echo "memoria: $(free -g | awk '/Mem/{print $2}') GB"
  python -c "import sklearn, numpy, platform; print('sklearn:', sklearn.__version__); print('numpy:', numpy.__version__); print('python:', platform.python_version())"
} > entorno.txt
cat entorno.txt
echo "md5 rf_entradas.npz: $(md5sum rf_entradas.npz | cut -d' ' -f1)"
python rf_referencia.py entrenar --dir .
echo "fecha_fin: $(date -u '+%F %T') UTC" >> entorno.txt
ls -lh rf_pred_validos.npy rf_entrenamiento.json rf_referencia.joblib entorno.txt
