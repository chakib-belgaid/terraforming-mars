#!/usr/bin/env bash
# Downloads (or stages from a local directory with --from-dir) the released areobot ONNX models
# and card tables, verifies every file against ml/MODEL_CHECKSUMS.sha256 inside a temp directory,
# and only then atomically installs them under ml/models/.
set -euo pipefail

REPO="${AREOBOT_REPO:-chakib-belgaid/terraforming-mars}"
TAG="${AREOBOT_RELEASE_TAG:-areobot-v3-pilot-i6}"
FROM_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --from-dir)
      FROM_DIR="$2"
      shift 2
      ;;
    --tag)
      TAG="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--tag RELEASE_TAG | --from-dir LOCAL_STAGED_DIR]"
      exit 0
      ;;
    *)
      TAG="$1"
      shift
      ;;
  esac
done

BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/areobot-fetch.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT
mkdir -p "${TMP_DIR}/ml/models/v3-ppo-pilot-i6" "${TMP_DIR}/ml/models/v2-ppo-val"
cp ml/MODEL_CHECKSUMS.sha256 "${TMP_DIR}/ml/MODEL_CHECKSUMS.sha256"

fetch_asset() {
  local asset="$1"
  local rel_dest="$2"
  local stage_dest="${TMP_DIR}/${rel_dest}"
  if [[ -n "${FROM_DIR}" ]]; then
    echo "Staging local ${FROM_DIR}/${asset} -> ${rel_dest}"
    cp "${FROM_DIR}/${asset}" "${stage_dest}"
  else
    echo "Downloading ${asset} -> ${rel_dest}"
    curl -fL --retry 3 --output "${stage_dest}" "${BASE_URL}/${asset}"
  fi
}

fetch_asset "v3-ppo-pilot-i6-model.onnx" "ml/models/v3-ppo-pilot-i6/model.onnx"
fetch_asset "v3-ppo-pilot-i6-cards.json" "ml/models/v3-ppo-pilot-i6/cards.json"
fetch_asset "v2-ppo-val-model.onnx"      "ml/models/v2-ppo-val/model.onnx"
fetch_asset "v2-ppo-val-cards.json"      "ml/models/v2-ppo-val/cards.json"

echo "Verifying SHA-256 checksums against ml/MODEL_CHECKSUMS.sha256..."
(
  cd "${TMP_DIR}"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c ml/MODEL_CHECKSUMS.sha256
  else
    shasum -a 256 -c ml/MODEL_CHECKSUMS.sha256
  fi
)

mkdir -p ml/models/v3-ppo-pilot-i6 ml/models/v2-ppo-val
mv "${TMP_DIR}/ml/models/v3-ppo-pilot-i6/model.onnx" "ml/models/v3-ppo-pilot-i6/model.onnx"
mv "${TMP_DIR}/ml/models/v3-ppo-pilot-i6/cards.json" "ml/models/v3-ppo-pilot-i6/cards.json"
mv "${TMP_DIR}/ml/models/v2-ppo-val/model.onnx"      "ml/models/v2-ppo-val/model.onnx"
mv "${TMP_DIR}/ml/models/v2-ppo-val/cards.json"      "ml/models/v2-ppo-val/cards.json"
echo "All model files verified and installed."
