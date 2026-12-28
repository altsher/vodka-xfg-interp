# XFG changelog (v52 → v58; final release v1)

## v1 (2026-12-29) — final release (no future updates)
- Final build; the project will not be updated further. Packaged from the v58 binary/source under the `v1` release label.
- Includes: v58 one-frame buffer (`xfg_interp_mod`) on by default (absent/`default` = on; `off` / `LARP_XFG_INTERP_MOD=0` disables), v57 F9 keyboard input-latency graph, v56 forward-splat-from-C interpolation, v55 pass-10 fixes, v53 odd-p target.
- Assets: `vodka-xfg-v1-windows-x64.zip`, `vodka-xfg-v1-source.zip`; `vodka.exe` SHA256 `0277cadc67b621f3d3f3f5d5e2b4377b04d84e8a0ebc05a46604cbba6c023bfb`.

## v58 (2026-12-29) — one-frame buffer on by default
- `xfg_interp_mod` (`XFG interp mod (1-frame buffer)`) now defaults to `on`: `Target::layer_default()` returns `"on"`, and an absent/`default` value in `settings.ini` enables the one-frame-buffer interpolation mod in `larp-hle` (`is_none_or`). Explicit `off` / `LARP_XFG_INTERP_MOD=0` still disables it.
- `INTERP_MOD` static default in `xfgpres.rs` is `true`.
- Base: v57 build; binary `vodka.exe` v58 (SHA256 `0277cadc67b621f3d3f3f5d5e2b4377b04d84e8a0ebc05a46604cbba6c023bfb`).

## v57 (2026-12-25) — F9 keyboard input-latency graph
- `overlay/perf.rs`: keyboard key edges are timestamped in `larp_hle`'s 8 ms input poll and paired with the real picture displayed at/after the edge. Full F9 overlay shows a second bar graph (last 120 samples) and a row `input <last> avg <avg> max <max> ms`.
- Plain (non-XFG) presents and the XFG presenter's real-picture display both feed the graph; F9/F10 keys are filtered out.
- Base: v56 quality build.

## v56 (2026-12-25) — one motion field from the newer frame
- `LARP_XFG_DUAL_SPLATNEW=1`: at C's present, `submit_gen_dual` skips pass 10 and generates all in-betweens from the newer frame C via the existing forward-splat passes 0–6 (`Frame { force_splat: true, interp: 2, current: C, cameras B→C, T = τ−1 }`).
- Scatter keys by nearest depth, resolve colour, pull-push hole fill; no dual-endpoint averaging.
- Bypasses the 45° `dual_homographies` gate; logs `new-frame forward-splat interpolation batch`.
- Observed on GTX 1660 Super: character doubling minimal; ~90–120 pictures/s at real 16–23 fps; GPU often 100%.
- Trade-off: interpolation still holds each real frame until the next one arrives, so `real age` ~90–110 ms and F9 input latency ~117–190 ms; heavy scenes drop real fps to 14.

## v55 (2026-12-25) — pass 10 geometry fixes (non-splatnew path)
- `LARP_XFG_FIX_RESIDUAL` (default 1): residual warp `s = q + T*r` instead of `T*Jinv(Hbc)*r`; velocity becomes destination-space `-J*r`.
- `LARP_XFG_FIX_LOCAL` (default 1; 0 old, 2 disable): local screen-layer path requires camera flow `vj2 > 4` and `align < 0.30` and depth < 10 m.
- `LARP_XFG_DUAL_SELECT=3` (`hard-nearest`): when both warps are valid, pick the nearer endpoint (`tau < 0.5` → B, else C) and never blend; modes 1 (`prefer-new`) and 2 (`rgb-v53`) remain.
- Separate `dual_said` OnceLock so the first-dispatch log appears; dual ok/fallback counters in `XFG shown`.
- Env thresholds: `LARP_XFG_DUAL_VEL_TOL` (2.0), `LARP_XFG_DUAL_COL_TOL` (0.02).

## v53 (2026-12-24) — odd-p high-rate target
- `LARP_XFG_INTERP_TARGET=120` (>= 90): picture count per real interval is forced odd (`p ∈ {1,3,5}`), avoiding a picture exactly at τ=0.5 and capping max warp horizon at `0.4·I` for p=5.
- Baseline: v52 dual-source pass 10 and 5-slot ring.

## Rollback / toggles
- `LARP_XFG_DUAL_SPLATNEW=0` (or unset) → pass 10 dual path.
- `LARP_XFG_INTERP_DUAL=0` → single-source forward/backward halves (pass 9).
- `LARP_XFG_BACKWARP=0` → force forward-splat passes 0–6 instead of pass 9 for single-source paths.
- `LARP_XFG_INTERP_TARGET` default 55; set 120 for odd-p p=5.
- `xfg_interp_mod = off` in F10/settings.ini (or `LARP_XFG_INTERP_MOD=0`) → regular extrapolation XFG (low latency, ghosting returns). Since v58 this option defaults to `on`.
