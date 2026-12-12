#!/usr/bin/env bash
# Re-create upstream/ and data/ from the official, account-free sources and verify checksums.
set -euo pipefail
cd "$(dirname "$0")/.."
Z=https://zenodo.org/api/records
mkdir -p upstream data/labels data/weights
fetch() { [ -f "$2" ] || curl -fsSL -o "$2" "$1"; echo "$3  $2" | md5sum -c -; }
# Code (Zenodo 17467230, v1.0.0; GitHub archive of celiabaumhoer/polarlakes @ d7df56b24c8a49e60c62cb0f0274568f35d907e4)
fetch $Z/17467230/files/polarlakes-main.zip/content upstream/polarlakes-main.zip de7c73433c8237109c5e7538535437cc
[ -d upstream/polarlakes ] || { unzip -q upstream/polarlakes-main.zip -d upstream && mv upstream/polarlakes-main upstream/polarlakes; }
# Labels + rules (Zenodo 15723722, v1.0.0, CC-BY-4.0)
fetch $Z/15723722/files/SGL-S2-train-test-data.zip/content data/labels/SGL-S2-train-test-data.zip 0606fb91fa07a4bf4ce0a3707b68ceb9
fetch $Z/15723722/files/SGL_annotation_rules.pdf/content data/labels/SGL_annotation_rules.pdf 0dee6a92c5ccc0eddac35396a2e1565a
[ -d data/labels/SGL-S2-train-test-data ] || (cd data/labels && unzip -q SGL-S2-train-test-data.zip)
# S2 weights: one member of checkpoints-polarlakes.zip (524 MB, md5 edf464beabf2da6ba918ddd0ecb78585).
# Either download the whole zip and extract, or range-read just this member (CRC32 0x65b44385).
W=data/weights/model_I090_4L_V29_11_E50.25-0.06.h5
if [ ! -f $W ]; then
  curl -fsSL -o data/weights/checkpoints-polarlakes.zip $Z/17467230/files/checkpoints-polarlakes.zip/content
  echo "edf464beabf2da6ba918ddd0ecb78585  data/weights/checkpoints-polarlakes.zip" | md5sum -c -
  unzip -j -o data/weights/checkpoints-polarlakes.zip checkpoints/model_I090_4L_V29_11_E50.25-0.06.h5 -d data/weights
fi
echo "e55b88b97b38e0cbaba2902fcc3a58bb  $W" | md5sum -c -
