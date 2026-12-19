#!/usr/bin/env bash
# Download the YuNet face detector (about 230 KB) into assets/.
# Run from the project root:  bash scripts/download_face_model.sh
set -euo pipefail

MODEL="assets/face_detection_yunet_2023mar.onnx"
# media.githubusercontent.com serves the real file (the model is stored with Git LFS)
URL="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"

mkdir -p assets
if [ -f "$MODEL" ] && [ "$(stat -c%s "$MODEL")" -gt 100000 ]; then
  echo "Already downloaded: $MODEL"
else
  echo "Downloading YuNet face detector..."
  curl -fL --progress-bar -o "$MODEL" "$URL"

  SIZE=$(stat -c%s "$MODEL")
  if [ "$SIZE" -lt 100000 ]; then
    echo "ERROR: file is only $SIZE bytes (probably a Git LFS pointer, not the model)."
    echo "Download it by hand from: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"
    rm -f "$MODEL"
    exit 1
  fi
  echo "Saved $MODEL ($SIZE bytes)"
fi

# SFace face embeddings (about 37 MB) for the matching model (sface_match)
SFACE="assets/face_recognition_sface_2021dec.onnx"
SFACE_URL="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
if [ -f "$SFACE" ] && [ "$(stat -c%s "$SFACE")" -gt 1000000 ]; then
  echo "Already downloaded: $SFACE"
else
  echo "Downloading SFace face recognizer..."
  curl -fL --progress-bar -o "$SFACE" "$SFACE_URL"
  [ "$(stat -c%s "$SFACE")" -gt 1000000 ] || { echo "ERROR: $SFACE is not the model"; rm -f "$SFACE"; exit 1; }
  echo "Saved $SFACE"
fi
