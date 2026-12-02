# Live composite cooker backup (Dec 1 2026) - NOT FOR MERGE TO MAIN

Snapshot of what was running on the composite cooker (i-0476feb3468990ed7, /workspace/mpwg-composite) on 2026-12-01.
Taken read-only. The box was not changed. No secrets, env files, keys or logs are included.

- `src/mpwg_radar/**` replaces main's copy with the box's files (the unpushed `oct29c-improved-composite` line plus the Nov 17 drop-latest change).
- `ops/live-composite/bin/` launcher scripts (credentials are read from SSM at run time, none are stored here).
- `ops/live-composite/systemd/` unit and drop-ins (60s, 70-cook-speed, 80-skipped-scan).
- Not included: venv, logs, cook-out, state, data, egg-info, `deploy/` (byte-identical duplicate of src), tarballs, `.bak` files.

Review before this goes anywhere near main: see the PR/report notes (config.py, cooker.py, palette.py, products.py, publish.py, tiles.py differ from main; dbz_interp_offline.py and palette mpwg-clean-2026-10-61.json are new).
