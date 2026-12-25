#!/usr/bin/env bash
# Download on the training host, using the operator's local HF login.
set -euo pipefail
cd "$(dirname "$0")"
: "${NAV2_DATA:?Set NAV2_DATA to the final extraction directory}"
: "${NAV2_MODEL:?Set NAV2_MODEL to the local Qwen3.5-4B directory}"
: "${NAV2_SNAPSHOT:?Set NAV2_SNAPSHOT to the packet directory}"
hf download WaltzZ105/nav2-tree4-r2-simplevln-20261220 --repo-type dataset \
    --revision 4f505ea9dcaff6b22b6efb592eeaec257de04f00 --local-dir "$NAV2_SNAPSHOT"
(
    cd "$NAV2_SNAPSHOT"
    test -s UPLOAD_COMPLETE.json
    sha256sum -c --quiet SHA256SUMS
)
python "$NAV2_SNAPSHOT/unpack.py" --out "$NAV2_DATA"
test -s "$NAV2_DATA/RGB_VERIFIED.json"
hf download Qwen/Qwen3.5-4B --local-dir "$NAV2_MODEL"
