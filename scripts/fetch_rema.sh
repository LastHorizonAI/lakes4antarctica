#!/bin/bash
# Round-4 data step A3: REMA v2.0 10 m DEM tiles (PGC, CC-BY-4.0, anonymous S3) over the 4 AOIs. Tile id = (floor(y/1e5)+31)_(floor(x/1e5)+31) in EPSG:3031. Skips existing.
cd "$(dirname "$0")/../data/rema"; B=https://pgc-opendata-dems.s3.us-west-2.amazonaws.com/rema/mosaics/v2.0/10m
for t in ${TILES:-49_26 49_27 49_40 49_41 49_42 49_43 50_26 50_27 51_34 51_35 52_34 52_35}; do
  f=${t}_10m_v2.0_dem.tif; [ -s $f ] && continue
  code=$(curl -sL -m 900 -o $f.part -w "%{http_code}" $B/$t/$f); if [ "$code" = 200 ]; then mv $f.part $f; echo "got $f $(du -h $f | cut -f1)"; else rm -f $f.part; echo "no $t http=$code"; fi
done
du -sh .
