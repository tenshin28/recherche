#!/usr/bin/env bash
set -euo pipefail

IN_DIR="/root/ai-music-detection/my_audio"
OUT_DIR="${IN_DIR}/segments_30s"
SEG=30

mkdir -p "$OUT_DIR"

shopt -s nullglob
for f in "$IN_DIR"/*.mp3; do
  base="$(basename "$f" .mp3)"   # ex: 001__Nom
  # segments: 001__Nom__seg000.mp3, seg001, ...
  ffmpeg -hide_banner -loglevel error -y \
    -i "$f" \
    -f segment -segment_time "$SEG" -reset_timestamps 1 \
    -c copy \
    "${OUT_DIR}/${base}__seg%03d.mp3"
done

echo "✅ Découpage terminé. Sortie: $OUT_DIR"
