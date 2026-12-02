#!/usr/bin/env bash
# Load composite recipe + R2 SecureString from SSM into the current shell.
# Never echo secret values.
set -euo pipefail
set +x
umask 077

RECIPE_JSON=$(aws ssm get-parameter --name /mpwg/composite/recipe --query Parameter.Value --output text --region us-east-1)
R2_JSON=$(aws ssm get-parameter --name /mpwg/composite/r2 --with-decryption --query Parameter.Value --output text --region us-east-1)

eval "$(
RECIPE_JSON="$RECIPE_JSON" R2_JSON="$R2_JSON" python3 - <<'PY'
import json, os, shlex, sys
recipe = json.loads(os.environ["RECIPE_JSON"])
r2 = json.loads(os.environ["R2_JSON"])
for k, v in recipe.items():
    if k.startswith("COOKER_") or k.endswith("_SHA256"):
        continue
    if k in ("PRIVATE_R2_PREFIX", "PUBLIC_R2_PREFIX", "SLEEP_SECONDS", "MIN_FREE_KIB") or k.startswith("MPWG_") or k.startswith("R2_"):
        print(f"export {k}={shlex.quote(str(v))}")
for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "R2_ENDPOINT"):
    if k not in r2 or not r2[k]:
        sys.exit(f"missing {k} in SSM")
    print(f"export {k}={shlex.quote(str(r2[k]))}")
print("export credential_names_present=1")
PY
)"

unset MPWG_RECLAIM MPWG_PALETTE MPWG_DISPLAY_MIN_DBZ MPWG_PIN_FRAME_IDS_FILE || true
export MPWG_KEEP_DBZ="${MPWG_KEEP_DBZ:-0}"
export MPWG_RETENTION_FRAMES="${MPWG_RETENTION_FRAMES:-30}"
export MPWG_PRODUCT="${MPWG_PRODUCT:-composite}"
export MPWG_MODES="${MPWG_MODES:-clean}"
export MPWG_REGION="${MPWG_REGION:-conus}"
export MPWG_MIN_ZOOM="${MPWG_MIN_ZOOM:-6}"
export MPWG_MAX_ZOOM="${MPWG_MAX_ZOOM:-8}"
export MPWG_TILE_SIZE="${MPWG_TILE_SIZE:-512}"
export MPWG_UPLOAD=1
export AWS_DEFAULT_REGION=us-east-1
