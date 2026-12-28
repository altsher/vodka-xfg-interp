//! The title's own non-BVH twin programs, run in place of the ray-traced ones.
//!
//! Several of the compute programs whose console BVH walk the translator turns
//! into host ray queries (`larp_shader::emit::sites`) were shipped twice: the
//! `_BVH`/ray-tracing program and a second one that computes the pass without
//! rays, by another route (`_Fallback`, `_Voxels`). The title's own dispatch is
//! the same group count for both, and both write the pass's outputs, so on a
//! host whose device has no inline ray queries (DXR tier 1.0) the twin is a
//! better answer than the ray-traced program: the layer runs the developer's
//! alternative path, exactly the game's logic, instead of a translation whose
//! `SFI0` makes the driver refuse the pipeline.
//!
//! The twin is the title's console container, not a replacement of ours: the
//! layer translates it like any other program and builds its pipeline from the
//! translation's own interface (`Pending::twin_stage` in `super::make`), so the
//! `shader-replace` folder is not involved and no `.views` is needed.
//!
//! # Which pairs, and why only these
//!
//! A twin substitutes for the ray-traced program only where it is the same
//! pass at the same granularity: the host runs one thread group per console
//! group (`draw.rs`), so a group must cover the same work, which for these
//! programs means the same number of threads. A twin whose group total differs
//! covers a different span of the pass with the same dispatch, so it is not
//! usable (`compatible` refuses it: "thread-group size"). The programs with a
//! twin of the same group total are the three in [`PAIRS`]; the others need a
//! replacement of their own (`<analysis-note>`).
//!
//! # Where the container comes from
//!
//! [`container`] reads `<bvh-hash>.compute.cdxil` — the twin's console container
//! under the name of the ray-traced program it stands in for — from the folder
//! the launcher ships (`LARP_SHADER_CONTAINERS`, else `shader-containers` beside
//! the executable or one folder above it, as `shader_replace` looks for its
//! own). A file named after the twin itself (`<twin-hash>.compute.cdxil`, a
//! container extracted from the title by its own hash) reads too, and then the
//! layer's record of the containers the title has created
//! (`super::created::containers_named`).
//!
//! # What must hold
//!
//! [`compatible`] is the whole of it: the twin's thread-group size is the
//! ray-traced program's; every user-data dword it reads is one the title fills
//! for the ray-traced program (the same `(slot, root, dword)` of the title's
//! root signature — the twin's dword index is its own, measured: the
//! `3592`/`8156` pair has the group base at 6 and 12); its root CBVs, SRVs and
//! UAVs are a subset of the ray-traced program's (the title binds those, the
//! host adds its own, and the twin's are all ones the title sets); and what it
//! stores is covered by the ray-traced program's copyback flags.
//!
//! Not required: the root signature (the layer builds the twin's own), static
//! samplers (declared from the twin's own console container), the pipeline
//! layout, the descriptor heap's contents, the shader model.
//!
//! # What the log says
//!
//! * `tier 1.0: a compute pipeline runs the title's own twin program` (info) —
//!   with the ray-traced program's hash, the twin's, and the group size; then
//!   `host pipeline: made shaders=[compute <twin>]`, and no
//!   `host pipeline: refused` for the ray-traced program.
//! * `tier 1.0: the title's twin does not fit this program; its pipeline stays
//!   refused` (warn) with `why` — one of [`compatible`]'s reasons; the
//!   ray-traced program's refusal stands.
//! * `tier 1.0: the title's twin program is not at hand` (info) — no container
//!   file and none in the record of the title's creations: drop
//!   `<bvh-hash>.compute.cdxil` (the twin's container, named by the ray-traced
//!   program) in the folder named in the message.
//! * `tier 1.0: the twin's translation is not available` (warn) — the container
//!   is there and the translator refuses it.
//!
//! `LARP_RT_TWINS=0` (also `off`, `false`, `no`) turns the substitution off
//! and says so once; the default is on.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use super::Translated;

/// A ray-traced program (the console BVH walk, `larp_shader::emit::sites`) and
/// its own non-BVH twin, in preference order: the same pass without rays, at
/// the same thread-group size.
///
/// The rest of the seven are deliberately absent: `b58eb3ca6ee46427`,
/// `ca91c1392fd098a4` and `f22a76fcb967ee59` ship twins with another group
/// size (a replacement ports them), and `0873f80dd84a3c5c` /
/// `f607780aa8e502d0` have no non-BVH twin at all.
pub(crate) const PAIRS: &[(&str, &str)] = &[
    // CS_LaserLightShadowRaytracing -> CS_LaserLightShadowRaytracingFallback (32/32)
    ("32ed072b9f845048", "e4918eaa6752a8a0"),
    // CS_GatherAlphaVBuffer_WithFar -> CS_GatherAlphaVoxels (32/32)
    ("36f04a4ed0ad1d9b", "d7752c9f275803d8"),
    // CS_Primary_GatherVBuffer_WithFar -> CS_Primary_Gather_Fallback (32/32), then the voxels one
    ("3592426e3e9142d8", "81560230fcde2b0a"),
    ("3592426e3e9142d8", "1a1c5c02e73751b6"),
];

/// The first twin of `hash` ([`PAIRS`]' order): what a caller that tries one
/// asks for, [`twins_of`] where a refusal leaves the next to try.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn twin_of(hash: &str) -> Option<&'static str> {
    twins_of(hash).first().copied()
}

/// Every twin of `hash`, in preference order: an absent or refused one leaves
/// the next to try.
pub(crate) fn twins_of(hash: &str) -> Vec<&'static str> {
    PAIRS.iter().filter(|(bvh, _)| *bvh == hash).map(|(_, twin)| *twin).collect()
}

/// Whether the substitution is on: `LARP_RT_TWINS` unset or anything but
/// `0`/`off`/`false`/`no`. Read once, and said once when it is off.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_TWINS").ok();
        let off = raw.as_deref().is_some_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        if off {
            tracing::info!("tier 1.0: the title's twin programs are not used (LARP_RT_TWINS=0)");
        }
        !off
    })
}

/// The twin's console container for the pipeline of `bvh`: the file named after
/// the pipeline (`<bvh>.compute.cdxil`, what the launcher ships, so a pass is
/// named by the program it fixes), the file named after the twin itself
/// (`<twin>.compute.cdxil`, a container extracted from the title by its own
/// hash), then the layer's record of the containers the title has created (for
/// the twin's hash only: the pipeline's own container is not a twin of itself).
///
/// Kept, a hit or a miss, so a program's first pipeline asks once.
pub(crate) fn container(bvh: &str, twin: &str) -> Option<Vec<u8>> {
    static CACHE: Mutex<Option<HashMap<(String, String), Option<Vec<u8>>>>> = Mutex::new(None);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = cache.get_or_insert_with(HashMap::new);
    let key = (bvh.to_owned(), twin.to_owned());
    if let Some(hit) = cache.get(&key) {
        return hit.clone();
    }
    let bytes = from_folder(bvh)
        .or_else(|| from_folder(twin))
        .or_else(|| super::created::containers_named(&[twin]).remove(twin));
    cache.insert(key, bytes.clone());
    bytes
}

/// The folders a shipped container is read from, in order: the one
/// `LARP_SHADER_CONTAINERS` names outright, else `shader-containers` beside the
/// executable and one folder above it (where a launcher's install puts it, as
/// `shader_replace` finds its own).
pub(crate) fn folders() -> Vec<PathBuf> {
    if let Some(dir) = std::env::var_os("LARP_SHADER_CONTAINERS") {
        return vec![PathBuf::from(dir)];
    }
    let Ok(exe) = std::env::current_exe() else { return Vec::new() };
    let at = exe.parent().unwrap_or(std::path::Path::new("."));
    [Some(at), at.parent().and_then(std::path::Path::parent)]
        .into_iter()
        .flatten()
        .map(|dir| dir.join("shader-containers"))
        .collect()
}

/// [`container`] from the shipped folders alone, the first file found.
fn from_folder(hash: &str) -> Option<Vec<u8>> {
    let name = format!("{hash}.compute.cdxil");
    folders().into_iter().find_map(|dir| std::fs::read(dir.join(&name)).ok())
}

/// Every root argument the twin reads must be one the ray-traced program reads
/// too, and its stores must be covered by that program's copyback flags.
///
/// `a` is the ray-traced program's translation, `b` the twin's. The reason is
/// the log's `why`.
///
/// The group size is compared as the group's *total*, not its shape: the
/// console's `numthreads` may be `(4,4,2)` where the ray-traced program's is
/// `(32,1,1)` (`d7752c9f275803d8`), and the host runs one group of that many
/// threads per console group, its thread ids the console's (`emit`'s
/// flattening is the console's). What must not differ is how much work one
/// group covers.
pub(crate) fn compatible(a: &Translated, b: &Translated) -> Result<(), &'static str> {
    if group_total(a.threads) != group_total(b.threads) {
        return Err("thread-group size");
    }
    for u in &b.host.user_data {
        // The title fills a dword from its root signature, at `(slot, root,
        // dword)`; the twin's index in its own constants is the twin's. Only a
        // structure-view dword carries its view's number *in* the index
        // (`sites::USER_RTAS + k`), so that one must be the same dword here.
        let same_place = a.host.user_data.iter().any(|v| {
            v.slot == u.slot
                && v.root == u.root
                && v.dword == u.dword
                && (v.index == u.index || !structure_view(u.root))
        });
        if !same_place {
            return Err("a user-data dword the title does not fill for this program");
        }
    }
    for (b_set, a_set, what) in [
        (&b.host.root_cbvs, &a.host.root_cbvs, "root CBV"),
        (&b.host.root_srvs, &a.host.root_srvs, "root SRV"),
        (&b.host.root_uavs, &a.host.root_uavs, "root UAV"),
    ] {
        if !b_set.iter().all(|slot| a_set.contains(slot)) {
            return Err(what);
        }
    }
    if (b.stores && !a.stores)
        || (b.stores_by_address && !a.stores_by_address)
        || (b.stores_images && !a.stores_images)
    {
        return Err("stores the BVH program does not declare");
    }
    Ok(())
}

/// A console group's thread count, whatever its shape.
fn group_total(threads: Option<[u32; 3]>) -> Option<u32> {
    threads.map(|t| t[0].saturating_mul(t[1]).saturating_mul(t[2]))
}

/// Whether a user-data dword is one that names a structure view
/// (`sites::USER_RTAS` to `USER_RTAS + 3`): its value is the view's number, and
/// so is its index.
fn structure_view(root: larp_shader::RootType) -> bool {
    use larp_shader::emit::sites::{USER_RTAS, RTAS_VIEWS};
    matches!(root, larp_shader::RootType::Other(code)
        if (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&code))
}

#[cfg(test)]
mod tests {
    use larp_shader::emit::{HostShader, UserData};
    use larp_shader::{HwStage, RootType};

    use super::*;

    /// A translation of the bindings alone: what [`compatible`] reads.
    fn translated(
        threads: Option<[u32; 3]>,
        user_data: Vec<UserData>,
        cbvs: &[u8],
        srvs: &[u8],
        uavs: &[u8],
        stores: (bool, bool, bool),
    ) -> Translated {
        let (stores, stores_by_address, stores_images) = stores;
        Translated {
            host: HostShader {
                stage: HwStage::Cs,
                dxil: Vec::new(),
                user_data,
                samplers: Vec::new(),
                static_samplers: Vec::new(),
                root_cbvs: cbvs.to_vec(),
                root_srvs: srvs.to_vec(),
                root_uavs: uavs.to_vec(),
                root_indexed_views: Vec::new(),
                half_views: Vec::new(),
                half_accesses: 0,
                lds_meetings: [0; 2],
                constant_reads: Vec::new(),
                slot_views: Vec::new(),
            },
            used: Vec::new(),
            stores,
            stores_by_address,
            stores_images,
            threads,
            replaced: false,
            dxil: Mutex::new(None),
            plan: OnceLock::new(),
        }
    }

    fn dword(index: u32, slot: u8, root: RootType, dword: u32) -> UserData {
        UserData { index, slot, root, dword }
    }

    /// The three shipped pairs' shape: the twin's bindings a subset of the
    /// ray-traced program's, the same group size.
    #[test]
    fn a_subset_interface_fits() {
        // 32ed072b9f845048 (BVH) and e4918eaa6752a8a0 (its fallback).
        let bvh = translated(
            Some([32, 1, 1]),
            vec![dword(0, 2, RootType::Constants, 0), dword(2, 3, RootType::Table, 0)],
            &[0],
            &[248, 252, 253],
            &[],
            (false, false, false),
        );
        let twin = translated(
            Some([32, 1, 1]),
            vec![dword(0, 2, RootType::Constants, 0)],
            &[0],
            &[252, 253],
            &[],
            (false, false, false),
        );
        assert_eq!(compatible(&bvh, &twin), Ok(()));
    }

    /// A twin at another group size would cover another span of the pass with
    /// the title's dispatch (`b58e`/`ca91`/`f22a`'s twins).
    #[test]
    fn another_group_size_is_refused() {
        let bvh = translated(Some([32, 1, 1]), Vec::new(), &[], &[252], &[], (false, false, false));
        let twin = translated(Some([64, 1, 1]), Vec::new(), &[], &[252], &[], (false, false, false));
        assert_eq!(compatible(&bvh, &twin), Err("thread-group size"));
        // And none the translation does not give at all.
        let unknown = translated(None, Vec::new(), &[], &[], &[], (false, false, false));
        assert_eq!(compatible(&bvh, &unknown), Err("thread-group size"));
        // A group of the same total in another shape covers the same work: the
        // console's `(4,4,2)` (`d7752c9f275803d8`) against a `(32,1,1)`.
        let shaped = translated(Some([4, 4, 2]), Vec::new(), &[], &[252], &[], (false, false, false));
        assert_eq!(compatible(&bvh, &shaped), Ok(()));
    }

    /// A root the ray-traced program does not read is not one the title sets
    /// for it: the twin would read a view nothing bound, or a table entry
    /// nothing wrote.
    #[test]
    fn a_root_the_bvh_program_does_not_read_is_refused() {
        let bvh = translated(
            Some([32, 1, 1]),
            Vec::new(),
            &[0],
            &[252, 253],
            &[253],
            (true, true, true),
        );
        for (cbvs, srvs, uavs, why) in [
            (vec![0u8, 1], vec![252u8, 253], vec![253u8], "root CBV"),
            (vec![0], vec![252, 254], vec![253], "root SRV"),
            (vec![0], vec![252, 253], vec![254], "root UAV"),
        ] {
            let twin = translated(Some([32, 1, 1]), Vec::new(), &cbvs, &srvs, &uavs, (true, true, true));
            assert_eq!(compatible(&bvh, &twin), Err(why), "{why}: {cbvs:?} {srvs:?} {uavs:?}");
        }
    }

    /// A user-data dword of another root parameter or dword is not the same
    /// value the title fills; the same place at another *index* is (the twin's
    /// layout is its own), and a structure-view dword's index is its view.
    #[test]
    fn a_user_data_dword_the_title_does_not_fill_is_refused() {
        use larp_shader::emit::sites::USER_RTAS;
        let bvh = translated(
            Some([32, 1, 1]),
            vec![
                dword(4, 0, RootType::Table, 0),
                dword(5, 1, RootType::Table, 0),
                dword(12, 0, RootType::Other(0x104), 0),
                dword(17, 1, RootType::Other(USER_RTAS + 1), 32),
            ],
            &[],
            &[252],
            &[],
            (false, false, false),
        );
        // The same index, from another root parameter or dword, or of another kind.
        for shifted in [
            dword(4, 0, RootType::Table, 8),
            dword(4, 2, RootType::Table, 0),
            dword(4, 0, RootType::Constants, 0),
        ] {
            let twin = translated(
                Some([32, 1, 1]),
                vec![shifted],
                &[],
                &[252],
                &[],
                (false, false, false),
            );
            assert_eq!(
                compatible(&bvh, &twin),
                Err("a user-data dword the title does not fill for this program"),
                "{shifted:?}"
            );
        }
        // The group base at another index: the title fills it from the same
        // place (`3592426e3e9142d8`'s is at 12, `81560230fcde2b0a`'s at 6).
        let moved = translated(
            Some([32, 1, 1]),
            vec![dword(6, 0, RootType::Other(0x104), 0)],
            &[],
            &[252],
            &[],
            (false, false, false),
        );
        assert_eq!(compatible(&bvh, &moved), Ok(()));
        // A structure view's index is which view: another one is not the same.
        let other_view = translated(
            Some([32, 1, 1]),
            vec![dword(18, 1, RootType::Other(USER_RTAS + 1), 32)],
            &[],
            &[252],
            &[],
            (false, false, false),
        );
        assert_eq!(
            compatible(&bvh, &other_view),
            Err("a user-data dword the title does not fill for this program")
        );
    }

    /// The copyback is the chosen stage's (`draw.rs`): a twin may store where
    /// the ray-traced program does, not where it does not.
    #[test]
    fn stores_outside_the_copyback_flags_are_refused() {
        let everywhere = translated(Some([32, 1, 1]), Vec::new(), &[], &[], &[], (true, true, true));
        let none = translated(Some([32, 1, 1]), Vec::new(), &[], &[], &[], (false, false, false));
        // A twin that stores nothing is covered by any flags.
        assert_eq!(compatible(&none, &none), Ok(()));
        assert_eq!(compatible(&everywhere, &none), Ok(()));
        for (stores, why) in [
            ((true, false, false), "buffer stores"),
            ((false, true, false), "address stores"),
            ((false, false, true), "image stores"),
        ] {
            let twin = translated(Some([32, 1, 1]), Vec::new(), &[], &[], &[], stores);
            assert_eq!(
                compatible(&none, &twin),
                Err("stores the BVH program does not declare"),
                "{why} outside the ray-traced program's flags"
            );
        }
    }

    /// The pair table: a program's twins in the order to try them, and none
    /// for the four that need a replacement.
    #[test]
    fn the_pairs_are_the_three_same_size_twins() {
        assert_eq!(twin_of("32ed072b9f845048"), Some("e4918eaa6752a8a0"));
        assert_eq!(twin_of("36f04a4ed0ad1d9b"), Some("d7752c9f275803d8"));
        assert_eq!(twin_of("3592426e3e9142d8"), Some("81560230fcde2b0a"));
        assert_eq!(
            twins_of("3592426e3e9142d8"),
            vec!["81560230fcde2b0a", "1a1c5c02e73751b6"],
            "the fallback first, the voxels one second"
        );
        for ported in [
            "b58eb3ca6ee46427",
            "ca91c1392fd098a4",
            "f22a76fcb967ee59",
            "0873f80dd84a3c5c",
            "f607780aa8e502d0",
        ] {
            assert_eq!(twin_of(ported), None, "{ported} has no twin of its own group size");
        }
    }

    /// `LARP_RT_TWINS_DIR=<folder>`: the three shipped pairs, against their
    /// ray-traced programs, as `Pending::twin_stage` reads them at the first
    /// dispatch. `<folder>` holds each program's console container as
    /// `<hash>.compute.cdxil`. Nothing is read without the variable, so the
    /// test is inert in a run that does not ask for it.
    ///
    /// `cargo test -p larp-gpu --lib -- --nocapture the_shipped_pairs`
    #[test]
    fn the_shipped_pairs_fit_their_ray_traced_programs() {
        let Some(dir) = std::env::var_os("LARP_RT_TWINS_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let translate = |hash: &str| -> Translated {
            let path = dir.join(format!("{hash}.compute.cdxil"));
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("{}: {e} (LARP_RT_TWINS_DIR)", path.display()));
            let c = larp_shader::Container::parse(&bytes).expect("a container");
            let programs = c
                .part(larp_shader::FourCC::DXIL)
                .map(|part| larp_shader::native_programs(part.data))
                .expect("a DXIL part")
                .expect("programs");
            crate::descriptor::host::probe_view_limit();
            let host = larp_shader::emit::translate(&bytes).expect("a translation");
            super::super::native_half(host, programs)
        };
        for &(bvh_hash, twin_hash) in PAIRS {
            let a = translate(bvh_hash);
            let b = translate(twin_hash);
            println!(
                "{bvh_hash} <- {twin_hash}: threads {:?} / {:?}; user data {} / {}; \
                 CBVs {:?} / {:?}; SRVs {:?} / {:?}; UAVs {:?} / {:?}; stores {:?}/{:?}",
                a.threads,
                b.threads,
                a.host.user_data.len(),
                b.host.user_data.len(),
                a.host.root_cbvs,
                b.host.root_cbvs,
                a.host.root_srvs,
                b.host.root_srvs,
                a.host.root_uavs,
                b.host.root_uavs,
                (a.stores, a.stores_by_address, a.stores_images),
                (b.stores, b.stores_by_address, b.stores_images),
            );
            println!("  ray-traced user data {:?}", a.host.user_data);
            println!("  twin user data       {:?}", b.host.user_data);
            if let Err(why) = compatible(&a, &b) {
                if twins_of(bvh_hash).len() > 1 && why == "thread-group size" {
                    // The second twin of a pair may still fit: that is the
                    // order `twin_stage` tries.
                    println!("  {twin_hash}: not this one ({why}); the next twin is tried");
                    continue;
                }
                panic!("{bvh_hash} <- {twin_hash} does not fit: {why}");
            }
        }
    }

    /// `LARP_RT_TWINS_DIR=<folder>` too: the pair this patch does **not** wire,
    /// `b58eb3ca6ee46427` <- `64673ea7805c27be`, and the reason `compatible`
    /// gives. Written down as a test so the blocker stays visible: if a later
    /// change makes it fit, this fails and the pair can be added to [`PAIRS`].
    #[test]
    fn the_deferred_pair_says_why_it_does_not_fit() {
        let Some(dir) = std::env::var_os("LARP_RT_TWINS_DIR") else { return };
        let dir = std::path::PathBuf::from(dir);
        let translate = |hash: &str| -> Translated {
            let path = dir.join(format!("{hash}.compute.cdxil"));
            let bytes = std::fs::read(&path)
                .unwrap_or_else(|e| panic!("{}: {e} (LARP_RT_TWINS_DIR)", path.display()));
            let c = larp_shader::Container::parse(&bytes).expect("a container");
            let programs = c
                .part(larp_shader::FourCC::DXIL)
                .map(|part| larp_shader::native_programs(part.data))
                .expect("a DXIL part")
                .expect("programs");
            crate::descriptor::host::probe_view_limit();
            let host = larp_shader::emit::translate(&bytes).expect("a translation");
            super::super::native_half(host, programs)
        };
        let a = translate("b58eb3ca6ee46427");
        let b = translate("64673ea7805c27be");
        println!(
            "b58eb3ca6ee46427 <- 64673ea7805c27be: threads {:?} / {:?}; user data {:?} / {:?}",
            a.threads, b.threads, a.host.user_data, b.host.user_data
        );
        assert_eq!(compatible(&a, &b), Err("thread-group size"));
    }

    /// `LARP_RT_TWINS` is on unless it says 0/off/false/no.
    #[test]
    fn the_switch_is_on_by_default() {
        for off in ["0", "off", "FALSE", " no "] {
            assert!(
                matches!(off.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
                "{off:?} must read as off"
            );
        }
        for on in [None, Some("1"), Some("on"), Some("yes"), Some("")] {
            let off = on.is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            assert!(!off, "{on:?} must read as on");
        }
    }
}
