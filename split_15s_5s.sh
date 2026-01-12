#!/usr/bin/env bash
set -euo pipefail

IN_DIR="/root/ai-music-detection/my_audio"

SEGMENTS=(15 5)

for SEG in "${SEGMENTS[@]}"; do
  OUT_DIR="${IN_DIR}/segments_${SEG}s"
  mkdir -p "$OUT_DIR"

  shopt -s nullglob
  for f in "$IN_DIR"/*.mp3; do
    base="$(basename "$f" .mp3)"   # ex: 001__Nom
    echo "Découpage ${base}.mp3 en ${SEG}s"

    ffmpeg -hide_banner -loglevel error -y \
      -i "$f" \
      -f segment -segment_time "$SEG" -reset_timestamps 1 \
      -c copy \
      "${OUT_DIR}/${base}__seg%03d.mp3"
  done
done

echo "✅ Découpage 15s et 5s terminé."
