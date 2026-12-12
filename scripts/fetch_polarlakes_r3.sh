#!/bin/bash
# Re-downloads the PolarLakes bi-weekly masks + contribution maps used in round 3 (CC-BY-4.0, DLR EOC Geoservice; ~11 MB). Skips existing files.
set -u; cd "$(dirname "$0")/../data"; mkdir -p polarlakes_r3; cd polarlakes_r3; B=https://download.geoservice.dlr.de/POLARLAKES/files
for s in Baudouin Nivlisen Riiser; do for y in 2023 2024; do
  mkdir -p $s/biweekly_mosaics/$y $s/contribution/$y
  curl -sL $B/$s/${s}_biweekly_mosaics/$y/ | grep -o 'href="[0-9-]*_max_extent.tif"' | sed 's/href="//;s/"//' | while read f; do [ -s $s/biweekly_mosaics/$y/$f ] || curl -sL -o $s/biweekly_mosaics/$y/$f $B/$s/${s}_biweekly_mosaics/$y/$f; done
  curl -sL $B/$s/${s}_biweekly_contribution_mosaics/$y/ | grep -o 'href="[0-9-]*_[A-Za-z]*_contribution_map.tif"' | sed 's/href="//;s/"//' | while read f; do [ -s $s/contribution/$y/$f ] || curl -sL -o $s/contribution/$y/$f $B/$s/${s}_biweekly_contribution_mosaics/$y/$f; done
done; done
find . -name "*.tif" | wc -l; md5sum $(find . -name "*.tif" | sort) | md5sum
