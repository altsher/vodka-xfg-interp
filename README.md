# VODKA XFG Interp v1

Custom build of **VODKA 0.7.0** for GTA VI (Xbox Series compatibility layer) with quality-first XFG frame generation and a keyboard input-latency graph in the F9 overlay.

> **Final build v1. It will not be updated in the future.** This is the final release, packaged from the v58 code line and binary. Sources are included so you can build it yourself.

> Unofficial fan build. Contains no game files, saves, keys or Rockstar assets. You need your own copy of the game and an already installed/configured VODKA. License: **GPL-3.0-or-later**, same as VODKA.

## Frame generation work in this build

The XFG frame-generation path was reworked from blind extrapolation into a quality-first interpolation pipeline. The work done in the final version:

- **One-frame-buffer interpolation, enabled by default (`xfg_interp_mod`).** The presenter holds each real frame until the next real frame arrives, then generates the in-betweens from the two known endpoints: a forward half from the current frame and a backward half from the next frame. No prediction reaches past the next real frame; the warp horizon stays within half a real interval. The setting now defaults to **on**: an absent key or `default` in `settings.ini` enables it (`layer_default() = "on"`, `is_none_or(...)` in the HLE settings), and the static `INTERP_MOD` default is `true`. Explicit `xfg_interp_mod = off` / `LARP_XFG_INTERP_MOD=0` still disables it.
- **Single motion field, forward-splat from the newer frame C (`LARP_XFG_DUAL_SPLATNEW=1`).** All in-betweens of the B→C interval are generated from the newer frame **C** using the existing forward-splat passes 0–6 (`Frame { force_splat: true, interp: 2, current: C, cameras B→C, T = τ−1 }`). C's motion vectors are scattered to each time τ, nearest depth wins, colour is resolved, and holes are filled by the pull-push pyramid. One motion field replaces the old dual pass 10 that averaged two independent warps, which removes the character double image; the 45° `dual_homographies` gate is bypassed for this path and the log prints `new-frame forward-splat interpolation batch`.
- **Odd-p high-rate cadence.** For target rates ≥ 90 pictures/s the count of pictures per real interval is forced odd (`p ∈ {1, 3, 5}`) so no generated picture sits exactly at the midpoint τ = 0.5. At `LARP_XFG_INTERP_TARGET=120` the presenter uses p = 5 (one real + four generated pictures per real interval, horizon 0.4·I). The target is set by `LARP_XFG_INTERP_TARGET` (default 55; 120 in the tested configuration).
- **Camera-aware interpolation halves.** `LARP_XFG_INTERP_CAM` (default on) passes camera homographies to the forward/backward halves so static world geometry and foliage follow the camera rotation instead of noisy per-pixel motion vectors; the residual motion vector carries parallax and moving objects. `LARP_XFG_INTERP_DUAL` (default on) blends both endpoints for the midpoint tie from one shared interpolated camera pose.
- **Legacy pass-10 fixes (used when `DUAL_SPLATNEW=0`).** Direct source-space residual `s = q + T*r` instead of `T*Jinv(Hbc)*r`; the local screen-layer path is gated by camera flow and alignment; `LARP_XFG_DUAL_SELECT=3` selects hard-nearest (never average disagreeing warps), with velocity/colour thresholds `LARP_XFG_DUAL_VEL_TOL=2.0` and `LARP_XFG_DUAL_COL_TOL=0.02`.
- **F9 keyboard input-latency graph.** Keyboard key edges are timestamped in `larp_hle`'s 8 ms input poll and paired with the first real picture shown on screen at or after the edge. The Full F9 overlay adds a second bar graph (last 120 samples) under frame times and a row `input <last> avg <avg> max <max> ms`. Both plain (non-XFG) presents and the XFG presenter's real-picture display feed the graph; F9/F10 are filtered out, mouse and gamepad are not included.
- **Implementation touchpoints.** `crates/larp-gpu/src/xfgpres.rs` (presenter, one-frame buffer, forward-splat batch, v53 odd-p, input-latency hook), `crates/larp-gpu/src/xfgwarp.rs` and `xfgwarp.hlsl` (pass 9/10 warp, `Frame.force_splat`, v55 controls), `crates/larp-gpu/src/overlay/perf.rs` and `crates/larp-hle/src/modules/gameinput.rs` (F9 graph and key-edge hook), `crates/larp-game/src/settings.rs` and `crates/larp-hle/src/settings.rs` (default-on `xfg_interp_mod`).

## Tested configuration

- Windows 10/11 x64, GTX 1660 Super 6 GB, Ryzen 5 5600, 16 GB RAM;
- 1920×1080 **120 Hz** monitor;
- 1664×936 output, FSR Balanced (960×544), CAS 0.2;
- `frame_generation = 6x` (or `10x`), `frame_generator = mvfg`, `xfg_interp_mod = default`/`on`, target 120;
- real 16–23 fps → **90–120 pictures/s** output (5 pictures per real interval, 4 generated), minimal ghosting on characters; in heavy scenes GPU is at 100%, hitches and low 1% lows are possible.

Requires the same environment as VODKA 0.7.0 (Direct3D 12, Shader Model 6.6). Other GPUs are untested.

## Package contents

| File | Purpose |
|---|---|
| `vodka.exe` | Modified VODKA v1 (Windows x64; SHA256 in `SHA256SUMS.txt`) |
| `launch_xfg.ps1` | Launch template: sets the XFG environment variables and starts `vodka.exe` |
| `settings-xfg.ini` | Required keys for your `settings.ini` |
| `README.md` | This guide (English) |
| `CONTRIBUTORS.md` | Project contributors |
| `CHANGELOG-XFG.md` | XFG technical changelog (v52–v58) |
| `NOTICE.md` | Credits, licenses and modification notes |
| `LICENSE` | GPL-3.0 |
| `SHA256SUMS.txt` | File checksums |

The source snapshot for this build is in the separate archive `vodka-xfg-v1-source.zip`.

## Installation

> Requires an existing **VODKA 0.7.0** installation (Windows x64). Other VODKA versions and fresh standalone folders are not supported: this archive contains only the modified `vodka.exe` and docs, not VODKA's runtimes (`D3D12`, `fsr`, `vodka-launcher.exe`, etc.).

1. **Back up** your existing `vodka.exe` and `settings.ini`.
2. Copy **`vodka.exe` and `launch_xfg.ps1`** from the archive into your existing VODKA 0.7.0 folder (the one containing `D3D12`, `fsr`, `bindings.ini`, `vodka-launcher.exe`), replacing the old `vodka.exe`. Other VODKA files stay unchanged. Do **not** run from the extracted archive folder itself: if you keep `launch_xfg.ps1` elsewhere, pass `-VodkaDir "C:\path\to\VODKA"`.
3. Merge the keys from `settings-xfg.ini` into your `settings.ini` (usually `%LOCALAPPDATA%\larp\data\<id>\settings.ini`; run VODKA once if the folder does not exist yet) or set them in the in-game F10 menu:
   ```ini
   frame_generator = mvfg
   frame_generation = 6x
   xfg_low_fps_mod = default
   xfg_interp_mod = on
   ```
   `xfg_interp_mod` is on by default in v1; the explicit line is optional. For the tested GTX 1660 Super cadence also select FSR Balanced / 1664×936 output (or equivalent) in F10/launcher; `settings-xfg.ini` has optional keys commented.
4. Add the environment variables **before launching** the game. Either run the script from your VODKA folder:
   ```powershell
   cd C:\path\to\VODKA
   powershell -ExecutionPolicy Bypass -File .\launch_xfg.ps1 -GameExe "D:\path\to\Game\game_scarlett_master.exe"
   ```
   (If the script is in another folder, add `-VodkaDir "C:\path\to\VODKA"`.)
   Or add these lines to your working VODKA launcher (before it starts `vodka.exe` / `run_vodka.ps1`):
   ```powershell
   $env:LARP_FG_XFG            = '1'
   $env:LARP_SWAP_BUFFERS      = '3'
   $env:LARP_XFG_INTERP_TARGET = '120'
   $env:LARP_XFG_INTERP_DUAL   = '1'
   $env:LARP_XFG_DUAL_SPLATNEW = '1'
   ```
   Keep your existing `LARP_RESOLUTION`, `LARP_FRAME_RATE`, `LARP_FSR_PATH` and other usual variables as they are; the XFG variables only add to them.
5. Set the monitor to **120 Hz** in Windows (recommended for target 120).
6. Launch the game and load a save.

### Verifying the mode

The log (`vodka-play.log.err` / `vodka-play.log`) should contain lines like:

```
XFG dual interpolation: first dispatch ... mode="hard-nearest" ... fix_res=1 fix_loc=1
XFG presenter: new-frame forward-splat interpolation batch (one motion field from C)
XFG mod interp: one-frame interpolated generation on=true
```

The F9 Full overlay should show generated pictures/s in parentheses next to real FPS.

## F9 input-latency graph

- **F9** cycles the overlay: `Off → Simple → Full → Off`.
- In **Full**, below the frame-time graph there is a **second graph for keyboard input latency** and a row such as:
  ```
  input  117 avg 132 max 190 ms
  ```
- Each bar is one key edge (press or release): time from the edge in VODKA's input poll to the first **real** picture shown on screen after it. It includes waiting for the next real frame, the render/snapshot, and the frame-generation hold.
- Press/release WASD, Space, etc. to collect samples. **F9 and F10 are excluded**; mouse is not included.
- In quality (interpolation) mode expect **90–140 ms** typically (up to ~190–230 ms in heavy scenes with hitches). This is the cost of interpolating from a future frame: without the next real frame the in-betweens cannot be built. The graph makes this visible.

## Controls and environment variables

| Variable | Default in `launch_xfg.ps1` | Effect |
|---|---|---|
| `LARP_FG_XFG` | `1` | Enables XFG frame generation |
| `LARP_SWAP_BUFFERS` | `3` | Three swap-chain buffers |
| `LARP_XFG_INTERP_TARGET` | `120` | Target pictures/s; ≥ 90 enables odd-p (p=5 → 4 generated pictures per real frame) |
| `LARP_XFG_INTERP_DUAL` | `1` | Two-endpoint (B/C) interpolation |
| `LARP_XFG_DUAL_SPLATNEW` | `1` | Generates all in-betweens from C via forward-splat (one motion field) |
| `LARP_XFG_DUAL_SELECT` | `0` (mode `3` = hard-nearest) | Pass-10 only (`DUAL_SPLATNEW=0`): `3` never blend warps, `1` prefer C, `2` old RGB blend |
| `LARP_XFG_DUAL_VEL_TOL` / `LARP_XFG_DUAL_COL_TOL` | `2.0` / `0.02` | Velocity/colour thresholds for pass-10 blending |
| `LARP_XFG_FIX_RESIDUAL` / `LARP_XFG_FIX_LOCAL` | `1` / `1` | Pass-10 residual and local-layer fixes |
| `LARP_XFG_INTERP_MOD` | on (v1 default) | `0`/`off` disables the one-frame-buffer interpolation |
| `LARP_XFG_INTERP_CAM` | `1` | Camera homographies for the interpolation halves |

### Frame count (`frame_generation`)

- For quality mode use **`6x`** or **`10x`**: with `target=120` both cap at 5 pictures per real interval (4 generated).
- `2x`/`3x` reduce the number of generated pictures (and may lower GPU load), but they do **not** remove the real-frame hold until the next frame arrives, so input latency barely drops and output smoothness suffers (at 14 real fps, `2x` gave ~27 pictures/s and input avg ~155 ms).
- `10x` without a target cap would allow more predictions, but in v1 with `target=120` the p=5 limit applies.

## Rollback

- Disable interpolation: set `xfg_interp_mod = off` in F10/`settings.ini` (or `LARP_XFG_INTERP_MOD=0`) — input latency on the graph drops sharply, but ghosting/judder return.
- Full rollback: restore your saved old `vodka.exe` and old environment variables.

## Known limitations

- **High input latency** in quality mode: about two real frame intervals (90–140 ms at 16–23 fps; up to ~190–230 ms in heavy scenes with hitches). Not a competitive mode; intended for story/single-player play.
- **GPU at 100%** in heavy scenes; 1% low can drop to 10–14 fps. Lowering `frame_generation` to 3x/2x reduces load but drops output to 27–70 pictures/s while input latency stays high.
- Ghosting/artifacts are reduced but not eliminated: some smearing is possible on foliage, hair and fast-moving edges; character doubling was minimal in tested scenes.
- Not tested on GPUs other than the GTX 1660 Super / similar Turing cards.
- The F9 measurement is approximate (±1 frame): a keyboard edge is paired with the first real picture presented after it; mouse and gamepad are not included.
- Do not use together with other FPS/frame-generation mods; keep backups of settings and saves.

## License and credits

- **VODKA** by skuza and larpcity/larp contributors — GPL-3.0-or-later; upstream repository: https://github.com/skuza/vodka (mirror: https://git.gtahub.st/skuza/vodka).
- XFG v1 frame-generation changes and the F9 input graph — this build, GPL-3.0-or-later. See `CONTRIBUTORS.md` and `NOTICE.md`.
- Research ideas: AMD FidelityFX FSR3 Frame Generation, NVIDIA DLSS Frame Generation, `Swordpdf/ps5-fgng` (algorithm study only, no code copied), LPZ Framegen (observations on GTA VI character/hair handling).
- Full license text: `LICENSE`; details: `NOTICE.md`.
