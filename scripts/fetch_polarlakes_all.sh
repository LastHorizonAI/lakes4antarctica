#!/bin/bash
# Round-4 data step A1: PolarLakes bi-weekly masks + contribution maps, ALL seasons 2017-2024, for the 3 AOI shelves (CC-BY-4.0, DLR EOC Geoservice).
# Skips existing files. Same layout as data/polarlakes_r3. Usage: nohup scripts/fetch_polarlakes_all.sh > data/polarlakes_r3/fetch_all.log 2>&1 &
set -u; cd "$(dirname "$0")/../data"; mkdir -p polarlakes_r3; cd polarlakes_r3; B=https://download.geoservice.dlr.de/POLARLAKES/files
for s in Baudouin Nivlisen Riiser; do for y in 2017 2018 2019 2020 2021 2022 2023 2024; do
  mkdir -p $s/biweekly_mosaics/$y $s/contribution/$y
  curl -sL -m 60 $B/$s/${s}_biweekly_mosaics/$y/ | grep -o 'href="[0-9-]*_max_extent.tif"' | sed 's/href="//;s/"//' | while read f; do [ -s $s/biweekly_mosaics/$y/$f ] || curl -sL -m 300 -o $s/biweekly_mosaics/$y/$f $B/$s/${s}_biweekly_mosaics/$y/$f; done
  curl -sL -m 60 $B/$s/${s}_biweekly_contribution_mosaics/$y/ | grep -o 'href="[0-9-]*_[A-Za-z]*_contribution_map.tif"' | sed 's/href="//;s/"//' | while read f; do [ -s $s/contribution/$y/$f ] || curl -sL -m 300 -o $s/contribution/$y/$f $B/$s/${s}_biweekly_contribution_mosaics/$y/$f; done
  echo "$s $y $(ls $s/biweekly_mosaics/$y | wc -l) masks"
done; done
find . -name "*.tif" -size 0 -delete; find . -name "*.tif" | wc -l; du -sh .
