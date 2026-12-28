# Notice, credits and licenses

## Base project
This binary and source archive are a modified build of **VODKA 0.7.0** by skuza and contributors (a Windows x64 fork of `larp`, the Xbox Series compatibility layer).

- VODKA repository: https://github.com/skuza/vodka
- Mirror: https://git.gtahub.st/skuza/vodka
- License of VODKA and this modified build: **GNU General Public License v3.0 or later** (see `LICENSE`).

This is an unofficial modification. It is not affiliated with or endorsed by the VODKA author, Rockstar Games, Take-Two, Microsoft or AMD/NVIDIA/Intel.

## Modifications in this build (final release v1; code XFG v52–v58)
- **v1 (2026-12-29):** final release, no further updates. Packaged from the v58 binary and source snapshot (`vodka.exe` SHA256 `0277cadc67b621f3d3f3f5d5e2b4377b04d84e8a0ebc05a46604cbba6c023bfb`).
- `crates/larp-game/src/settings.rs`, `crates/larp-hle/src/settings.rs`, `crates/larp-gpu/src/xfgpres.rs` — v58: `xfg_interp_mod` (1-frame buffer) defaults to on (`layer_default() = "on"`, absent/`default` enables it in `larp-hle`, `INTERP_MOD` static default true); explicit `off` / `LARP_XFG_INTERP_MOD=0` still disables it.
- `crates/larp-gpu/src/xfgwarp.hlsl` — pass 9/10 camera-aware warp, dual-source pass 10, v55 residual/local/hard-nearest controls.
- `crates/larp-gpu/src/xfgwarp.rs` — dual/pass-10 generator, v55 constants and toggles, `Frame.force_splat`.
- `crates/larp-gpu/src/xfgpres.rs` — interpolation presenter, held-frame dual deferral, v53 odd-p target, v56 `DUAL_SPLATNEW` forward-splat-from-C batch, v57 input-latency hook at real-picture display, v58 default-on interp mod.
- `crates/larp-gpu/src/overlay/perf.rs` — F9 full overlay, v57 keyboard input-latency graph and stats row.
- `crates/larp-hle/src/modules/gameinput.rs` — v57 keyboard-edge detection for the F9 graph.
- Earlier XFG pipeline code in the same files and related frame-generation plumbing in the VODKA fork.

The full source snapshot corresponding to the v1 binary (v58 code) is provided in `vodka-xfg-v1-source.zip` (GPL-3.0-or-later). Build configuration paths in `.cargo/config.toml` were sanitized; the binary was built with LLVM-MinGW (x86_64-pc-windows-gnu) and DXC.

## Research and ideas
- AMD FidelityFX FSR3 Frame Generation — public framework/ideas for depth-aware motion-vector field construction and disocclusion handling.
- NVIDIA DLSS Frame Generation / DLSS 4 — optical-flow and multi-frame-generation background.
- `Swordpdf/ps5-fgng` (GTA VI PS5 frame generation, GPL-3.0-or-later) — reference for the idea of scattering the newer frame's motion vectors, nearest-depth winner, hole fill, and selecting a single visible sample instead of blending. No code from that project was copied into this build.
- `Lilpez/LPZ-Framegen` — public observations about GTA VI motion vectors (hair/character limitations) and real-frame character handling.
- VODKA / larp contributors and the community for the base layer and testing.
- **Co-author of final release v1:** DeepSeek ([@deepseek-ai](https://github.com/deepseek-ai)) — XFG default-on one-frame buffer changes, build, documentation and release packaging; see `CONTRIBUTORS.md`.

## No game content
This archive contains no game executable, game data, RPF archives, saves, settings, keys, user credentials or screenshots. You must own a copy of the game and use your own VODKA setup.
