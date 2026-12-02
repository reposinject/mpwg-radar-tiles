#!/usr/bin/env bash
# MPWG composite publisher on m7g. Private prefix unless state/public_mode is 1 (public writer since Nov 10 2026 handoff).
set -euo pipefail
umask 077

ROOT=/workspace/mpwg-composite
LOG_DIR=$ROOT/logs
STATE=$ROOT/state
OUT=$ROOT/cook-out
BIN=$ROOT/venv/bin/mpwg-radar
PY=$ROOT/venv/bin/python
LOCK=$STATE/.writer.lock
LOAD_ENV=$ROOT/bin/load-ssm-env.sh
MODE=${1:-run}
PUBLIC_MODE_FILE=$STATE/public_mode

# systemd drop-in may set SLEEP_SECONDS. load-ssm-env.sh re-exports the
# recipe value (180) on every loop and would otherwise clobber the unit value.
UNIT_SLEEP_SECONDS=${SLEEP_SECONDS-}
apply_unit_sleep() {
  if [[ -n "${UNIT_SLEEP_SECONDS}" ]]; then
    export SLEEP_SECONDS="$UNIT_SLEEP_SECONDS"
  fi
}


PUBLIC_BASE=${PUBLIC_BASE:-https://pub-829cdbedbe614c25b476d3e0a83c26c8.r2.dev}

# Missing-frame guard (Nov 10 handoff). Runs between cooks, never during one.
# A scan whose upload did not finish (no .uploaded-<id> marker), or whose public
# frame.json returns 404, gets its local frame.json renamed to frame.json.unlisted,
# so the next manifest stops listing it. Tiles and metadata stay on disk; nothing
# is deleted locally or on R2. Network errors other than 404 never unlist a scan.
reconcile_frames() {
  local remote=0
  if [[ "$COOK_MODE" == public ]]; then remote=1; fi
  "$PY" - "$OUT" "$PUBLIC_BASE/$R2_PREFIX" "$remote" <<'PY2'
import sys, urllib.request, urllib.error
from pathlib import Path
clean = Path(sys.argv[1]) / "radar" / "clean"
base, remote = sys.argv[2].rstrip("/"), sys.argv[3] == "1"
if not clean.is_dir():
    print("RECONCILE_OK checked=0"); raise SystemExit(0)
# Only the newest 40 scan directories (playback is 30), so older history is never walked.
dirs = [p for p in sorted((p for p in clean.iterdir() if p.is_dir() and p.name.startswith("20")), reverse=True)[:40] if (p / "frame.json").is_file()]
unlisted = 0
for p in dirs:
    fid, reason = p.name, None
    if not (clean / f".uploaded-{fid}").is_file():
        reason = "upload_unfinished"
    elif remote:
        req = urllib.request.Request(f"{base}/clean/{fid}/frame.json", method="HEAD", headers={"User-Agent": "mpwg-composite-reconcile"})
        try:
            urllib.request.urlopen(req, timeout=15).close()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                reason = "public_frame_json_404"
        except Exception:
            pass
    if reason:
        (p / "frame.json").rename(p / "frame.json.unlisted")
        unlisted += 1
        print(f"UNLISTED {fid} reason={reason}")
print(f"RECONCILE_OK checked={len(dirs)} unlisted={unlisted}")
PY2
}

mkdir -p "$LOG_DIR" "$STATE" "$OUT" "$ROOT/data"

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG_DIR/launcher.log"; }

disk_ok() {
  local avail floor
  floor=${MIN_FREE_KIB:-2097152}
  avail=$(df -Pk "$ROOT" | awk 'NR==2 {print $4}')
  if [[ -z "$avail" || "$avail" -lt "$floor" ]]; then
    log "STOP disk_guard avail_kib=${avail:-unknown} floor=$floor"
    return 1
  fi
}

assert_guards() {
  "$PY" - <<'PY'
import os,sys
missing=[n for n in ("R2_ACCESS_KEY_ID","R2_SECRET_ACCESS_KEY") if not os.environ.get(n)]
if not (os.environ.get("R2_ENDPOINT") or os.environ.get("R2_ACCOUNT_ID")):
    missing.append("R2_ENDPOINT_or_R2_ACCOUNT_ID")
if os.environ.get("MPWG_RECLAIM"):
    missing.append("MPWG_RECLAIM_still_set")
if os.environ.get("MPWG_PALETTE") or os.environ.get("MPWG_DISPLAY_MIN_DBZ"):
    missing.append("palette_override_still_set")
prefix=os.environ.get("R2_PREFIX","")
print("credential_names_present")
print("guards_ok retention="+os.environ.get("MPWG_RETENTION_FRAMES","")+" product="+os.environ.get("MPWG_PRODUCT","")+" reclaim_unset=1 prefix="+prefix)
if missing:
    sys.exit("refusing cook: "+",".join(missing))
PY
}

set_prefix() {
  # Must NOT run in command substitution — export must stick in this shell.
  if [[ -f "$PUBLIC_MODE_FILE" ]] && [[ "$(cat "$PUBLIC_MODE_FILE")" == "1" ]]; then
    export R2_PREFIX="${PUBLIC_R2_PREFIX:-radar}"
    COOK_MODE=public
  else
    export R2_PREFIX="${PRIVATE_R2_PREFIX:-radar-m7g-private}"
    COOK_MODE=private
  fi
}

cook_once() {
  local cook_log=$1
  # shellcheck disable=SC1090
  source "$LOAD_ENV"
  set_prefix
  assert_guards
  export MPWG_DATA_DIR=$ROOT/data
  export MPWG_OUTPUT_DIR=$OUT
  log "cook_start mode=$COOK_MODE prefix=$R2_PREFIX retention=$MPWG_RETENTION_FRAMES"
  (
    cd "$STATE"
    "$BIN" cook \
      --source mrms \
      --region conus \
      --modes clean \
      --product composite \
      --min-zoom 6 \
      --max-zoom 8 \
      --out "$OUT" \
      --upload
  ) >"$cook_log" 2>&1
}

assert_clean_log() {
  if grep -E 'Pruning local frame|Deleted [0-9]+ objects' "$1" >/dev/null; then
    log "FATAL deletion text in cook log; stopping"
    return 2
  fi
}

verify_recipe_output() {
  "$PY" - <<'PY' "$OUT"
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
out=root/'radar'/'manifest.json'
if not out.exists():
    cands=list(root.rglob('manifest.json'))
    if not cands:
        raise SystemExit('no local manifest')
    out=cands[0]
man=json.loads(out.read_text())
pal=(man.get('palette') or {}).get('id','')
prod=man.get('cooked_product')
latest=man.get('latest_valid_time')
frames=((man.get('modes') or {}).get('clean') or {}).get('frames') or []
print(f'RECIPE_CHECK palette={pal} product={prod} latest={latest} nframes={len(frames)} path={out}')
if pal != 'mpwg-clean-2026-10-61':
    raise SystemExit('palette mismatch: '+pal)
if prod != 'composite':
    raise SystemExit('product mismatch: '+str(prod))
if len(frames) > 30:
    raise SystemExit('playback longer than 30')
print('RECIPE_OK')
PY
}

run_loop() {
  trap '' HUP
  exec 9>"$LOCK"
  if ! flock -n 9; then
    log "writer lock held: $LOCK"
    exit 1
  fi
  set_prefix
  log "composite launcher pid=$$ mode=$COOK_MODE prefix=$R2_PREFIX (public_mode file: $PUBLIC_MODE_FILE)"
  sha256sum "$ROOT/src/mpwg_radar/cooker.py" | tee -a "$LOG_DIR/launcher.log"
  local backoff=15
  while true; do
    # shellcheck disable=SC1090
    source "$LOAD_ENV"
    disk_ok || exit 1
    set_prefix
    reconcile_frames 2>&1 | tee -a "$LOG_DIR/launcher.log" || log "reconcile_warn (non-fatal)"
    local cook_log="$LOG_DIR/cook-$(date -u +%Y%m%dT%H:%M:%SZ).log"
    # fix bad date format in path — use compact
    cook_log="$LOG_DIR/cook-$(date -u +%Y%m%dT%H%M%SZ).log"
    set +e
    cook_once "$cook_log"
    local cook_rc=$?
    set -e
    if [[ "$cook_rc" -ne 0 ]]; then
      log "cook exit=$cook_rc; retry in ${backoff}s"
      tail -n 60 "$cook_log" 2>/dev/null | sed -E 's/(AKIA[0-9A-Z]{16}|secret|token|password)[=:][^ ]+/\1=<redacted>/Ig' >> "$LOG_DIR/launcher.log" || true
      sleep "$backoff"
      if [[ "$backoff" -lt 300 ]]; then backoff=$((backoff*2)); fi
      continue
    fi
    assert_clean_log "$cook_log" || exit 1
    if ! verify_recipe_output | tee -a "$LOG_DIR/launcher.log"; then
      log "recipe verification failed; retry in ${backoff}s"
      sleep "$backoff"
      if [[ "$backoff" -lt 300 ]]; then backoff=$((backoff*2)); fi
      continue
    fi
    log "AFTER_COOK_OK see RECIPE_CHECK above"
    backoff=15
    apply_unit_sleep
    log "sleep ${SLEEP_SECONDS:-180}s"
    sleep "${SLEEP_SECONDS:-180}"
  done
}

case "$MODE" in
  run) run_loop ;;
  once)
    source "$LOAD_ENV"
    disk_ok
    cook_log="$LOG_DIR/cook-once-$(date -u +%Y%m%dT%H%M%SZ).log"
    cook_once "$cook_log"
    assert_clean_log "$cook_log"
    verify_recipe_output | tee -a "$LOG_DIR/launcher.log"
    log "once complete; log=$cook_log"
    ;;
  *) echo "usage: $0 run|once" >&2; exit 2 ;;
esac
