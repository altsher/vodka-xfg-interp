# VODKA XFG Interp v1 — release notes

**Final build v1. It will not be updated in the future.** Custom build of VODKA 0.7.0 for GTA VI with quality-first XFG frame generation and a keyboard input-latency graph in the F9 overlay.

## Summary

- Final build, packaged from the v58 code line and binary (same `vodka.exe` and source snapshot).
- One-frame-buffer interpolation (`xfg_interp_mod`) is **on by default**: absent or `default` enables it; `xfg_interp_mod = off` / `LARP_XFG_INTERP_MOD=0` disables it.
- Sources are included in `vodka-xfg-v1-source.zip` (GPL-3.0-or-later); you can rebuild it yourself.
- No further updates will be published for this project.

## Frame generation work

- **One-frame-buffer interpolation (`xfg_interp_mod`, default on).** The presenter holds each real frame until the next one arrives and then builds the in-betweens from the two real endpoints: a forward half from the current frame and a backward half from the next frame. The warp horizon stays within half a real interval; no prediction reaches past the newest real frame. Default enabled in settings (`layer_default() = "on"`, absent/`default` handled as on, `INTERP_MOD` static default `true`); explicit `off` / `LARP_XFG_INTERP_MOD=0` still disables it.
- **Single motion field, forward-splat from the newer frame C (`LARP_XFG_DUAL_SPLATNEW=1`).** All in-betweens of B→C are generated from the newer frame C through the existing forward-splat passes 0–6 (`Frame { force_splat: true, interp: 2, current: C, cameras B→C, T = τ−1 }`): C's motion vectors are scattered to each time τ, nearest depth wins, colour is resolved, holes are filled by the pull-push pyramid. This replaces the old dual pass 10 (two independent warps) and removes the character double image; it bypasses the 45° homography gate and logs `new-frame forward-splat interpolation batch`.
- **Odd-p high-rate cadence.** For target rates ≥ 90 pictures/s, the picture count per real interval is forced odd (`p ∈ {1, 3, 5}`) so no generated picture sits at the midpoint τ = 0.5. At target 120 the presenter uses p = 5 (one real + four generated pictures per real interval, horizon 0.4·I).
- **Camera-aware halves.** `LARP_XFG_INTERP_CAM` (default on) passes camera homographies to the forward/backward halves; `LARP_XFG_INTERP_DUAL` (default on) blends both endpoints at the midpoint tie from one shared interpolated camera pose.
- **Legacy pass-10 fixes (when `DUAL_SPLATNEW=0`).** Residual `s = q + T*r`; local layer gated by camera flow/alignment; hard-nearest selection (`LARP_XFG_DUAL_SELECT=3`); velocity/colour thresholds `LARP_XFG_DUAL_VEL_TOL=2.0`, `LARP_XFG_DUAL_COL_TOL=0.02`.
- **F9 keyboard input-latency graph.** Keyboard key edges are timestamped in `larp_hle`'s 8 ms input poll and paired with the first real picture shown at/after the edge. The Full F9 overlay shows a second bar graph (last 120 samples) and `input <last> avg <avg> max <max> ms`; plain and XFG real-picture displays both feed it, F9/F10 are excluded, mouse and gamepad are not included.

## Tested configuration

GTX 1660 Super 6 GB, Ryzen 5 5600, 16 GB RAM, 1920×1080 @ 120 Hz, output 1664×936, FSR Balanced 960×544, CAS 0.2, `frame_generation = 6x`/`10x`, `frame_generator = mvfg`, `xfg_interp_mod` default/on, target 120. Results: 90–120 pictures/s at 16–23 real fps, minimal ghosting on characters; in heavy scenes GPU is at 100%, with possible hitches and input latency around 190–230 ms.

## Important notes

- The mode is quality-first: interpolation holds a real frame until the next one arrives, so F9 input latency is typically 90–140 ms. To reduce latency, disable interpolation explicitly (`xfg_interp_mod = off` or `LARP_XFG_INTERP_MOD=0`) — regular extrapolation returns with ghosting/judder.
- `frame_generation = 2x/3x` lowers GPU load but does not remove the hold and hurts output smoothness.
- `vodka.exe` SHA256: `0277cadc67b621f3d3f3f5d5e2b4377b04d84e8a0ebc05a46604cbba6c023bfb`.

## Installation

Requires an existing **VODKA 0.7.0** installation; the archive only replaces `vodka.exe` and adds docs/scripts (it does not include VODKA runtimes such as `D3D12` or `fsr`).

1. Back up `vodka.exe` and `settings.ini`.
2. Copy `vodka.exe` and `launch_xfg.ps1` into your existing VODKA 0.7.0 folder, replacing the old `vodka.exe`. If `launch_xfg.ps1` stays elsewhere, pass `-VodkaDir "C:\path\to\VODKA"`; the script also changes into the VODKA directory before launching.
3. Merge `settings-xfg.ini` into `settings.ini` (or set in F10): `frame_generation = 6x`, `frame_generator = mvfg`, `xfg_low_fps_mod = default`; `xfg_interp_mod` is default-on in v1 and may be set explicitly to `on`.
4. Launch from the VODKA folder: `powershell -ExecutionPolicy Bypass -File .\launch_xfg.ps1 -GameExe "D:\path\to\Game\game_scarlett_master.exe"`, or set the environment variables yourself: `LARP_FG_XFG=1`, `LARP_SWAP_BUFFERS=3`, `LARP_XFG_INTERP_TARGET=120`, `LARP_XFG_INTERP_DUAL=1`, `LARP_XFG_DUAL_SPLATNEW=1`.
5. Use a 120 Hz monitor, launch the game, load a save. F9 → Full shows the input-latency graph.

## Assets

- `vodka-xfg-v1-windows-x64.zip` — `vodka.exe` (v1, Windows x64) plus documentation and launch/settings templates.
- `vodka-xfg-v1-source.zip` — corresponding source snapshot (GPL-3.0-or-later).

License: **GPL-3.0-or-later** (same as VODKA). No game files or saves are included; you need your own game copy and VODKA installation.
