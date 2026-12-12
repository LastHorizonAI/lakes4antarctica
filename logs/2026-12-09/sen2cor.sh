#!/bin/bash
cd "$(dirname "$0")/../.."
ls -d data/l2a_local/S2A_MSIL2A_20170104T054712_N9999_R019_T39DVF_*.SAFE/GRANULE/*/IMG_DATA/R10m 2>/dev/null && { echo already done; exit 0; }
export OMP_NUM_THREADS=4
python3 scripts/runmon.py --limit-gb 4 --log logs/2026-12-09/peak.log -- nice data/sen2cor/Sen2Cor-02.08.00-Linux64/bin/L2A_Process --resolution 10 --output_dir data/l2a_local data/l1c/S2A_MSIL1C_20170104T054712_N0204_R019_T39DVF_20170104T054707.SAFE
