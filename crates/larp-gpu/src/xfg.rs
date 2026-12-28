//! XFG: image-based frame extrapolation. Predicts frames AFTER the current
//! picture from the title's own final pictures only (previous A and current B):
//! no title depth, no title motion vectors, no FSR frame-generation dispatch.
//!
//! Enabled with `LARP_FG_XFG=1` while the MVFG generator is selected
//! (`frame_generator = mvfg`); `dlssfg` still owns the presentation schedule:
//! the real frame is shown first and the predicted pictures fill the slots
//! after it. A coarse-to-fine Lucas-Kanade flow A->B drives a forward warp of
//! B to time t; every sample is validated against A and falls back to B(q)
//! when uncertain, so a wrong vector never becomes a ghost.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::compile;

const SOURCE: &str = include_str!("xfg.hlsl");

/// Generated frames to one real frame (up to 5x).
pub(crate) const MOST: u32 = 5;
const LEVELS: usize = 4;
const HEAPS: usize = 16;
const DESCS: u32 = 48;
/// Descriptor slot inside a heap where the UAV table starts (after 18 SRVs).
const UAV_OFFSET: usize = 24;
const SRVS: u32 = 18;
const UAVS: u32 = 20;
const CONSTANTS: u32 = 16;

/// Whether the image-based extrapolator is asked for in this run.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FG_XFG")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false)
    })
}

#[derive(Clone, Copy)]
struct Tuning {
    max_disp: f32,
    err_lo: f32,
    err_hi: f32,
    static_lo: f32,
    static_hi: f32,
    flow_tol: f32,
    edge_px: f32,
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn tuning() -> Tuning {
    static TUNING: OnceLock<Tuning> = OnceLock::new();
    *TUNING.get_or_init(|| Tuning {
        max_disp: env_f32("LARP_FG_XFG_MAXDISP", 160.0).max(1.0),
        err_lo: env_f32("LARP_FG_XFG_ERR_LO", 0.05).clamp(0.0, 1.0),
        err_hi: env_f32("LARP_FG_XFG_ERR_HI", 0.14).clamp(0.001, 1.0),
        static_lo: env_f32("LARP_FG_XFG_STATIC_LO", 0.015).clamp(0.0, 1.0),
        static_hi: env_f32("LARP_FG_XFG_STATIC_HI", 0.04).clamp(0.0, 1.0),
        flow_tol: env_f32("LARP_FG_XFG_FLOW_TOL", 3.0).max(0.1),
        edge_px: env_f32("LARP_FG_XFG_EDGE_PX", 12.0).max(0.0),
    })
}

/// What one generation is given. `previous` and `current` are in
/// NON_PIXEL_SHADER_RESOURCE; `outputs` in UNORDERED_ACCESS; internal
/// resources start and end in UNORDERED_ACCESS.
pub(crate) struct Frame<'a> {
    pub previous: &'a ID3D12Resource,
    pub current: &'a ID3D12Resource,
    pub outputs: &'a [ID3D12Resource],
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    pub reset: bool,
}

/// `Constants` in xfg.hlsl: 16 dwords, register b0.
#[repr(C)]
#[derive(Clone, Copy)]
struct Constants {
    size_x: u32,
    size_y: u32,
    flow_w: u32,
    flow_h: u32,
    t: f32,
    max_disp: f32,
    out_idx: u32,
    flags: u32,
    err_lo: f32,
    err_hi: f32,
    static_lo: f32,
    static_hi: f32,
    flow_tol: f32,
    edge_px: f32,
    pad0: u32,
    pad1: u32,
}
const _: () = assert!(std::mem::size_of::<Constants>() == CONSTANTS as usize * 4);

struct Shared {
    root: ID3D12RootSignature,
    luma_full: ID3D12PipelineState,
    /// Level 1..3 at index level-1.
    luma_down: Vec<ID3D12PipelineState>,
    clear: ID3D12PipelineState,
    /// `level * 2 + rev`: rev 0 = flow0 -> flow0, rev 1 = flow1 -> flow0.
    upsample: Vec<ID3D12PipelineState>,
    /// `level * 2 + rev`: rev 0 = flow0 -> flow1, rev 1 = flow1 -> flow0.
    lk: Vec<ID3D12PipelineState>,
    warp: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded; the shared pipelines are immutable.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| Shared::new(device)).as_ref().map_err(Clone::clone)
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let started = std::time::Instant::now();
        let root = (|| -> windows::core::Result<ID3D12RootSignature> {
            let srvs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: SRVS,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let uavs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: UAVS,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: CONSTANTS },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &srvs },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &uavs },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                },
            ];
            let sampler = D3D12_STATIC_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ShaderRegister: 0,
                RegisterSpace: 0,
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                ..Default::default()
            };
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            };
            // SAFETY: the description points at live parameters/ranges/sampler;
            // the blob bytes are consumed before it is dropped.
            unsafe {
                let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
                D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
                let blob = blob.ok_or_else(windows::core::Error::empty)?;
                let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
                device.CreateRootSignature(0, bytes)
            }
        })()
        .map_err(|e| format!("its root signature ({e})"))?;

        let build = |pass: u32, lev: u32, rev: u32| -> Result<ID3D12PipelineState, String> {
            let source = format!("#define XFG_PASS {pass}\n#define XFG_LEV {lev}\n#define XFG_REV {rev}\n{SOURCE}");
            let code = compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
                .map_err(|e| format!("pass {pass} (level {lev}, rev {rev}) did not compile ({e})"))?;
            // SAFETY: a live root signature and bytecode through the call.
            unsafe {
                device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                        ..Default::default()
                    })
                    .map_err(|e| format!("pass {pass} (level {lev}, rev {rev}) pipeline ({e})"))
            }
        };
        let luma_full = build(0, 0, 0)?;
        let mut luma_down = Vec::with_capacity(LEVELS - 1);
        for lev in 1..LEVELS as u32 {
            luma_down.push(build(1, lev, 0)?);
        }
        let clear = build(2, 0, 0)?;
        let mut upsample = Vec::with_capacity(6);
        for lev in 0..3u32 {
            for rev in 0..2u32 {
                upsample.push(build(3, lev, rev)?);
            }
        }
        let mut lk = Vec::with_capacity(8);
        for lev in 0..4u32 {
            for rev in 0..2u32 {
                lk.push(build(4, lev, rev)?);
            }
        }
        let warp = build(5, 0, 0)?;
        tracing::info!(ms = started.elapsed().as_millis() as u64, "XFG frame generation: passes compiled");
        Ok(Shared { root, luma_full, luma_down, clear, upsample, lk, warp })
    }
}

struct HeapSlot {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
}

pub(crate) struct Context {
    shared: &'static Shared,
    levels: [[u32; 2]; LEVELS],
    luma_a: Vec<ID3D12Resource>,
    luma_b: Vec<ID3D12Resource>,
    flow0: Vec<ID3D12Resource>,
    flow1: Vec<ID3D12Resource>,
    heaps: Vec<HeapSlot>,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded; access is serialized by the caller.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

fn levels_for(size: [u32; 2]) -> [[u32; 2]; LEVELS] {
    let mut lev = [[0u32; 2]; LEVELS];
    lev[0] = [size[0].div_ceil(4).max(1), size[1].div_ceil(4).max(1)];
    for i in 1..LEVELS {
        lev[i] = [lev[i - 1][0].div_ceil(2).max(1), lev[i - 1][1].div_ceil(2).max(1)];
    }
    lev
}

fn read_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB | DXGI_FORMAT_R8G8B8A8_TYPELESS => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8A8_TYPELESS => DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    }
}

fn write_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match read_format(format) {
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => DXGI_FORMAT_B8G8R8A8_UNORM,
        other => other,
    }
}

fn texture_desc(size: [u32; 2], format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    }
}

fn make_resource(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC, what: &str) -> Result<ID3D12Resource, String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain committed resource creation in the default heap.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                desc,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                None,
                &mut made,
            )
            .map_err(|e| format!("{what} ({e})"))?;
    }
    made.ok_or_else(|| format!("{what} (no resource)"))
}

fn srv_texture(device: &ID3D12Device, resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: a live resource and a slot of a shader-visible heap.
    unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu) };
}

fn uav_texture(device: &ID3D12Device, resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    // SAFETY: a live resource and a slot of a shader-visible heap.
    unsafe { device.CreateUnorderedAccessView(resource, None::<&ID3D12Resource>, Some(&desc), cpu) };
}

impl Context {
    pub(crate) fn make(size: [u32; 2], format: DXGI_FORMAT) -> Result<Context, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let shared = shared(device)?;
        let levels = levels_for(size);
        let mut luma_a = Vec::with_capacity(LEVELS);
        let mut luma_b = Vec::with_capacity(LEVELS);
        let mut flow0 = Vec::with_capacity(LEVELS);
        let mut flow1 = Vec::with_capacity(LEVELS);
        for (i, &lev) in levels.iter().enumerate() {
            let ld = texture_desc(lev, DXGI_FORMAT_R32_FLOAT);
            luma_a.push(make_resource(device, &ld, &format!("XFG luma A level {i}"))?);
            luma_b.push(make_resource(device, &ld, &format!("XFG luma B level {i}"))?);
            let fd = texture_desc(lev, DXGI_FORMAT_R32G32_FLOAT);
            flow0.push(make_resource(device, &fd, &format!("XFG flow0 level {i}"))?);
            flow1.push(make_resource(device, &fd, &format!("XFG flow1 level {i}"))?);
        }
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain query of a live device.
        let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) };
        let mut heaps = Vec::with_capacity(HEAPS);
        for i in 0..HEAPS {
            // SAFETY: plain descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: DESCS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .map_err(|e| format!("XFG descriptor heap {i} ({e})"))?;
            // SAFETY: plain handle queries on a live heap.
            let (cpu, gpu) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr as usize,
                    heap.GetGPUDescriptorHandleForHeapStart().ptr,
                )
            };
            heaps.push(HeapSlot { _heap: heap, cpu, gpu });
        }
        let memory: u64 = levels.iter().map(|s| u64::from(s[0]) * u64::from(s[1])).sum::<u64>() * 24;
        let tun = tuning();
        tracing::info!(
            picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
            flow = format_args!("{}x{}", levels[0][0], levels[0][1]),
            memory_mb = memory / (1 << 20),
            max_disp = tun.max_disp,
            err_lo = tun.err_lo,
            err_hi = tun.err_hi,
            static_lo = tun.static_lo,
            static_hi = tun.static_hi,
            flow_tol = tun.flow_tol,
            edge_px = tun.edge_px,
            "XFG frame generation: context made"
        );
        Ok(Context { shared, levels, luma_a, luma_b, flow0, flow1, heaps, step, next: AtomicU32::new(0) })
    }

    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &Frame) -> Result<(), String> {
        let count = f.outputs.len();
        if count == 0 || count > MOST as usize || f.size[0] == 0 || f.size[1] == 0 {
            return Err(format!("unusable frame: {count} outputs, {}x{}", f.size[0], f.size[1]));
        }
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let shared = self.shared;
        let tun = tuning();
        let slot = &self.heaps[(self.next.fetch_add(1, Ordering::Relaxed) as usize) % self.heaps.len()];
        let cpu_at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: slot.cpu + (i as usize * self.step as usize) };
        let cpu_uav = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: slot.cpu + ((UAV_OFFSET as u32 + i) as usize * self.step as usize),
        };
        let pfmt = read_format(f.format);
        let ofmt = write_format(f.format);
        srv_texture(device, f.previous, pfmt, cpu_at(0));
        srv_texture(device, f.current, pfmt, cpu_at(1));
        for i in 0..LEVELS {
            let i = i as u32;
            srv_texture(device, &self.luma_a[i as usize], DXGI_FORMAT_R32_FLOAT, cpu_at(2 + i));
            srv_texture(device, &self.luma_b[i as usize], DXGI_FORMAT_R32_FLOAT, cpu_at(6 + i));
            srv_texture(device, &self.flow0[i as usize], DXGI_FORMAT_R32G32_FLOAT, cpu_at(10 + i));
            srv_texture(device, &self.flow1[i as usize], DXGI_FORMAT_R32G32_FLOAT, cpu_at(14 + i));
            uav_texture(device, &self.luma_a[i as usize], DXGI_FORMAT_R32_FLOAT, cpu_uav(i));
            uav_texture(device, &self.luma_b[i as usize], DXGI_FORMAT_R32_FLOAT, cpu_uav(4 + i));
            uav_texture(device, &self.flow0[i as usize], DXGI_FORMAT_R32G32_FLOAT, cpu_uav(8 + i));
            uav_texture(device, &self.flow1[i as usize], DXGI_FORMAT_R32G32_FLOAT, cpu_uav(12 + i));
        }
        for i in 0..4u32 {
            let out = &f.outputs[(i as usize).min(count - 1)];
            uav_texture(device, out, ofmt, cpu_uav(16 + i));
        }
        let mut c = Constants {
            size_x: f.size[0],
            size_y: f.size[1],
            flow_w: self.levels[0][0],
            flow_h: self.levels[0][1],
            t: 0.0,
            max_disp: tun.max_disp,
            out_idx: 0,
            flags: u32::from(f.reset),
            err_lo: tun.err_lo,
            err_hi: tun.err_hi,
            static_lo: tun.static_lo,
            static_hi: tun.static_hi,
            flow_tol: tun.flow_tol,
            edge_px: tun.edge_px,
            pad0: 0,
            pad1: 0,
        };
        let internals: Vec<&ID3D12Resource> = self
            .luma_a
            .iter()
            .chain(self.luma_b.iter())
            .chain(self.flow0.iter())
            .chain(self.flow1.iter())
            .collect();
        let mut states = [D3D12_RESOURCE_STATE_UNORDERED_ACCESS; 16];
        let all_uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        // SAFETY: an open list of ours; our heap/root signature/pipelines live
        // for the run; descriptors were just written into a ring slot.
        unsafe {
            list.SetDescriptorHeaps(&[Some(slot._heap.clone())]);
            list.SetComputeRootSignature(&shared.root);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: slot.gpu });
            list.SetComputeRootDescriptorTable(
                2,
                D3D12_GPU_DESCRIPTOR_HANDLE { ptr: slot.gpu + u64::from(UAV_OFFSET as u32 * self.step) },
            );
        }
        let set_state = |list: &ID3D12GraphicsCommandList,
                         states: &mut [D3D12_RESOURCE_STATES; 16],
                         idx: usize,
                         want: D3D12_RESOURCE_STATES| {
            if states[idx] != want {
                // SAFETY: a live internal resource in its tracked state.
                unsafe { list.ResourceBarrier(&[crate::host::transition(internals[idx], states[idx], want)]) };
                states[idx] = want;
            }
        };
        let dispatch = |list: &ID3D12GraphicsCommandList, pso: &ID3D12PipelineState, dims: [u32; 2], c: &Constants| {
            // SAFETY: a live pipeline of our root signature, live heap table
            // bound, constant buffer written in the heap-root slot.
            unsafe {
                list.SetPipelineState(pso);
                list.SetComputeRoot32BitConstants(0, CONSTANTS, (c as *const Constants).cast(), 0);
                list.Dispatch(dims[0].div_ceil(8), dims[1].div_ceil(8), 1);
                list.ResourceBarrier(std::slice::from_ref(&all_uav));
            }
        };

        // Luma pyramid: full -> quarter, then 2x2 downsamples.
        dispatch(list, &shared.luma_full, self.levels[0], &c);
        for lev in 1..LEVELS {
            let la = lev - 1;
            let lb = 4 + lev - 1;
            set_state(list, &mut states, la, read);
            set_state(list, &mut states, lb, read);
            dispatch(list, &shared.luma_down[lev - 1], self.levels[lev], &c);
            set_state(list, &mut states, la, uav);
            set_state(list, &mut states, lb, uav);
        }
        // Clear coarsest flow (flow0 level 3).
        dispatch(list, &shared.clear, self.levels[3], &c);

        // Coarse-to-fine LK; each level starts in flow0 (set 0).
        let mut final_set = 0u32;
        for (lev, iters) in [(3usize, 4usize), (2, 3), (1, 3), (0, 3)] {
            if lev < 3 {
                let src = if final_set == 0 { 8 + lev + 1 } else { 12 + lev + 1 };
                let rev = final_set;
                set_state(list, &mut states, src, read);
                dispatch(list, &shared.upsample[lev * 2 + rev as usize], self.levels[lev], &c);
                set_state(list, &mut states, src, uav);
                final_set = 0;
            }
            let la = lev;
            let lb = 4 + lev;
            set_state(list, &mut states, la, read);
            set_state(list, &mut states, lb, read);
            let mut cur = 0u32;
            for it in 0..iters {
                let rev = (it & 1) as u32;
                debug_assert_eq!(cur, rev);
                let in_idx = if cur == 0 { 8 + lev } else { 12 + lev };
                set_state(list, &mut states, in_idx, read);
                dispatch(list, &shared.lk[lev * 2 + rev as usize], self.levels[lev], &c);
                set_state(list, &mut states, in_idx, uav);
                final_set = 1 - cur;
                cur = final_set;
            }
            set_state(list, &mut states, la, uav);
            set_state(list, &mut states, lb, uav);
        }
        // Each level starts set 0 and 3 iterates (odd) at levels 2,1,0; level 3
        // is even, so the final flow at level 0 is always flow1 (set 1).
        if final_set != 1 {
            return Err(format!("XFG flow ended in set {final_set}, expected 1"));
        }
        // Resolve one predicted picture per output at t = (k+1)/(count+1).
        set_state(list, &mut states, 12, read);
        for (k, _) in f.outputs.iter().enumerate() {
            c.t = (k + 1) as f32 / (count + 1) as f32;
            c.out_idx = k as u32;
            dispatch(list, &shared.warp, f.size, &c);
        }
        set_state(list, &mut states, 12, uav);
        Ok(())
    }
}
