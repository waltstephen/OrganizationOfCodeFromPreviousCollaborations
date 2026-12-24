#!/usr/bin/env bash
# Text2Shape (Chen et al. 2018): official split pickles + vocabulary and colored 128^3 surface voxels,
# plus the pre-trained Uni3D-g and EVA02-E-14-plus checkpoints from the Hugging Face Hub.
set -euo pipefail
ROOT=data/text2shape
mkdir -p "$ROOT"
BASE=https://text2shape.stanford.edu/dataset
[ -f "$ROOT/text2shape-data.zip" ] || curl -sL -o "$ROOT/text2shape-data.zip" "$BASE/text2shape-data.zip"
[ -f "$ROOT/nrrd_256_filter_div_128.zip" ] || curl -sL -o "$ROOT/nrrd_256_filter_div_128.zip" "$BASE/shapenet/nrrd_256_filter_div_128.zip"
[ -d "$ROOT/text2shape-data/shapenet" ] || unzip -q -o "$ROOT/text2shape-data.zip" \
  'text2shape-data/shapenet/processed_captions_*.p' 'text2shape-data/shapenet/shapenet.json' -d "$ROOT"
[ -d "$ROOT/nrrd_256_filter_div_128" ] || unzip -q -o "$ROOT/nrrd_256_filter_div_128.zip" -d "$ROOT"
.venv/bin/python - <<'EOF'
from huggingface_hub import hf_hub_download
from daer.encoders import CLIP_REPO, UNI3D_G_FILE, UNI3D_REPO
hf_hub_download(UNI3D_REPO, UNI3D_G_FILE)
for f in ("open_clip_config.json", "open_clip_model.safetensors"):
    hf_hub_download(CLIP_REPO, f)
EOF
