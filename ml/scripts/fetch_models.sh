#!/usr/bin/env bash
# Downloads the released areobot ONNX models and card tables from GitHub Releases
# and verifies every file against ml/MODEL_CHECKSUMS.sha256.
set -euo pipefail

REPO="${AREOBOT_REPO:-chakib-belgaid/terraforming-mars}"
TAG="${1:-${AREOBOT_RELEASE_TAG:-areobot-v3-pilot-i6}}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

mkdir -p ml/models/v3-ppo-pilot-i6 ml/models/v2-ppo-val

download() {
  local asset="$1"
  local dest="$2"
  echo "Downloading ${asset} -> ${dest}"
  curl -fL --retry 3 --output "${dest}" "${BASE_URL}/${asset}"
}

download "v3-ppo-pilot-i6-model.onnx" "ml/models/v3-ppo-pilot-i6/model.onnx"
download "v3-ppo-pilot-i6-cards.json" "ml/models/v3-ppo-pilot-i6/cards.json"
download "v2-ppo-val-model.onnx"      "ml/models/v2-ppo-val/model.onnx"
download "v2-ppo-val-cards.json"      "ml/models/v2-ppo-val/cards.json"

echo "Verifying SHA-256 checksums against ml/MODEL_CHECKSUMS.sha256..."
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c ml/MODEL_CHECKSUMS.sha256
else
  shasum -a 256 -c ml/MODEL_CHECKSUMS.sha256
fi
echo "All model files verified."
