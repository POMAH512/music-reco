#!/bin/sh
# Скачивает чекпоинт CLAP, который использует движок (~2.35 GB).
# Источник: https://github.com/LAION-AI/CLAP (music_audioset_epoch_15_esc_90.14.pt)
set -e
DEST="${1:-/data/music_things/reco_models}"
mkdir -p "$DEST"
python3 - <<'PY'
import os, urllib.request
url = "https://huggingface.co/lukewys/laion_clap/resolve/main/music_audioset_epoch_15_esc_90.14.pt"
dest = os.environ.get("DEST", "/data/music_things/reco_models")
path = os.path.join(dest, "music_audioset_epoch_15_esc_90.14.pt")
if os.path.exists(path):
    print("уже есть:", path)
else:
    print("скачиваю в", path)
    urllib.request.urlretrieve(url, path)
    print("готово")
PY