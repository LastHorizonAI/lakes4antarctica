#!/bin/bash
# Probe the Apollo (Cambridge) file API for Dell 2024 every 30 min until it answers 200; touch data/dell2024/API_UP then stop.
# Restart: nohup scripts/dell_retry.sh > data/dell2024/retry.log 2>&1 &   (light: one curl / 30 min)
cd "$(dirname "$0")/.."
I=765253e1-c4c9-45cc-ab20-7c9969de12ae
for i in $(seq 1 40); do
  c=$(curl -s -m 40 -o data/dell2024/item.json -w "%{http_code}" "https://www.repository.cam.ac.uk/server/api/core/items/$I")
  echo "$(date '+%F %T') http=$c"
  [ "$c" = "200" ] && touch data/dell2024/API_UP && break
  sleep 1800
done
