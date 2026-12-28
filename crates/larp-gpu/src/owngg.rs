//! LARP's own motion-compensated frame generator (no FSR / DLSS / Tensor cores).
//!
//! Enabled with `LARP_FG_OWN=1` (and `frame_generation` asked).  It writes up
//! to three intermediate pictures between the previous and the current title
//! pictures using the title's motion vectors, collected by `dlssfg`.  The few
//! D3D12 objects (root signature, two compute pipelines for 2- or 4-channel
//! motion vectors, a ring of descriptor heaps) are made once per feature.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::compile;

const SOURCE: &str = include_str!("owngg.hlsl");
const HEAPS: usize = 8;
const DESCS: u32 = 6;

/// Whether the layer's own frame generator is asked for in this run.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_FG_OWN")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
            .unwrap_or(false)
    })
}

/// One frame's inputs to the generator.  `previous` and `current` are output
/// pictures in `PICTURE_REST`/`NON_PIXEL_SHADER_RESOURCE` as `dlssfg` sets
/// them; `outputs` are `count` UAV pictures, in unordered-access state.
pub(crate) struct OwnFrame<'a> {
    pub previous: &'a ID3D12Resource,
    pub current: &'a ID3D12Resource,
    pub vectors: &'a ID3D12Resource,
    pub outputs: &'a [ID3D12Resource],
    pub size: [u32; 2],
    pub format: DXGI_FORMAT,
    pub vectors_size: [u32; 2],
    pub vectors_scale: [f32; 2],
    pub reset: bool,
}

struct HeapSlot {
    _heap: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded; the generator is called under the
// presenting lock.
unsafe impl Send for HeapSlot {}
unsafe impl Sync for HeapSlot {}

pub(crate) struct Generator {
    root: ID3D12RootSignature,
    pso2: ID3D12PipelineState,
    pso4: ID3D12PipelineState,
    heaps: Vec<HeapSlot>,
    step: u32,
    next: AtomicU32,
    said: OnceLock<()>,
}

// SAFETY: as `HeapSlot`; the pipelines and root signature are immutable.
unsafe impl Send for Generator {}
unsafe impl Sync for Generator {}

fn srv_texture(resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE, device: &ID3D12Device) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
        },
    };
    // SAFETY: a live resource and a slot of a shader-visible heap; plain view creation.
    unsafe { device.CreateShaderResourceView(resource, Some(&desc), cpu) };
}

fn uav_texture(resource: &ID3D12Resource, format: DXGI_FORMAT, cpu: D3D12_CPU_DESCRIPTOR_HANDLE, device: &ID3D12Device) {
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 },
        },
    };
    // SAFETY: as above.
    unsafe { device.CreateUnorderedAccessView(resource, None, Some(&desc), cpu) };
}

fn is_two_channel(format: DXGI_FORMAT) -> bool {
    matches!(format, DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R32G32_FLOAT | DXGI_FORMAT_R16G16_UNORM | DXGI_FORMAT_R16G16_SNORM)
}

impl Generator {
    pub(crate) fn make() -> Result<Generator, String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let (code2, code4) = {
            // LARP_FG_OWN_HLSL lets the shader be edited and the game restarted
            // without rebuilding this exe (the embedded copy is the fallback).
            let source = std::env::var("LARP_FG_OWN_HLSL")
                .ok()
                .and_then(|path| std::fs::read_to_string(path).ok())
                .unwrap_or_else(|| SOURCE.to_owned());
            let one = compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_0"))
                .map_err(|e| format!("shader did not compile: {e}"))?;
            let src4 = format!("#define MV4 1\n{source}");
            let four = compile(&src4, windows::core::s!("main"), windows::core::s!("cs_5_0"))
                .map_err(|e| format!("4-channel shader did not compile: {e}"))?;
            (one, four)
        };
        // Root signature: b0 (8 dwords), SRV table t0..t2, UAV table u0..u2,
        // static linear-clamp sampler s0.
        let root = (|| -> windows::core::Result<ID3D12RootSignature> {
            let srvs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let uavs = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let params = [
                D3D12_ROOT_PARAMETER {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                    Anonymous: D3D12_ROOT_PARAMETER_0 {
                        Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: 8 },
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
        .map_err(|e| format!("root signature: {e}"))?;

        let pso = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                ..Default::default()
            };
            // SAFETY: a live root signature and bytecode through the call.
            unsafe { device.CreateComputePipelineState(&desc) }
        };
        let pso2 = pso(&code2).map_err(|e| format!("pipeline (2-channel): {e}"))?;
        let pso4 = pso(&code4).map_err(|e| format!("pipeline (4-channel): {e}"))?;

        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let step = unsafe { device.GetDescriptorHandleIncrementSize(kind) };
        let mut heaps = Vec::with_capacity(HEAPS);
        for _ in 0..HEAPS {
            // SAFETY: plain descriptor heap creation.
            let heap: ID3D12DescriptorHeap = unsafe {
                device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: DESCS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .map_err(|e| format!("descriptor heap: {e}"))?;
            // SAFETY: plain handle queries on a live heap.
            let (cpu, gpu) = unsafe {
                (
                    heap.GetCPUDescriptorHandleForHeapStart().ptr as usize,
                    heap.GetGPUDescriptorHandleForHeapStart().ptr,
                )
            };
            heaps.push(HeapSlot { _heap: heap, cpu, gpu });
        }
        Ok(Generator { root, pso2, pso4, heaps, step, next: AtomicU32::new(0), said: OnceLock::new() })
    }

    pub(crate) fn generate(&self, list: &ID3D12GraphicsCommandList, f: &OwnFrame) -> Result<(), String> {
        let host = crate::host::host().ok_or("no host device")?;
        let device = &host.device;
        let count = f.outputs.len();
        if !(1..=3).contains(&count) || f.size[0] == 0 || f.size[1] == 0 {
            return Err(format!("unusable frame: {} outputs, {}x{}", count, f.size[0], f.size[1]));
        }
        // SAFETY: live textures; plain descriptor queries.
        let vectors_desc = unsafe { f.vectors.GetDesc() };
        let two = is_two_channel(vectors_desc.Format);
        let pso = if two { &self.pso2 } else { &self.pso4 };
        let slot = &self.heaps[(self.next.fetch_add(1, Ordering::Relaxed) as usize) % self.heaps.len()];
        let cpu_at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: slot.cpu + (i * self.step) as usize };
        srv_texture(f.previous, f.format, cpu_at(0), device);
        srv_texture(f.current, f.format, cpu_at(1), device);
        srv_texture(f.vectors, vectors_desc.Format, cpu_at(2), device);
        for i in 0..3usize {
            let out = &f.outputs[i.min(count - 1)];
            uav_texture(out, f.format, cpu_at(3 + i as u32), device);
        }
        let scale = |v: f32| if v == 0.0 { 1.0 } else { v };
        // FSR's runtime divides the title's vectors_scale by the motion-vector
        // target size, so raw * vectors_scale is in target-grid pixels; the UV
        // shader needs raw * vectors_scale / target_size.
        let sign = std::env::var("LARP_FG_OWN_SIGN").ok().and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
        let mv_scale = [
            sign * scale(f.vectors_scale[0]) / f.vectors_size[0].max(1) as f32,
            sign * scale(f.vectors_scale[1]) / f.vectors_size[1].max(1) as f32,
        ];
        let constants: [u32; 8] = [
            f.size[0],
            f.size[1],
            count as u32,
            u32::from(f.reset),
            mv_scale[0].to_bits(),
            mv_scale[1].to_bits(),
            f.vectors_size[0].max(1),
            f.vectors_size[1].max(1),
        ];
        let _ = self.said.get_or_init(|| {
            tracing::info!(
                size = format_args!("{}x{}", f.size[0], f.size[1]),
                count,
                vectors = format_args!("{}x{} format {} ({} channel shader), scale {:.6} {:.6}", vectors_desc.Width, vectors_desc.Height, vectors_desc.Format.0, if two { 2 } else { 4 }, mv_scale[0], mv_scale[1]),
                reset = f.reset,
                "own frame generation: first dispatch"
            );
        });
        // SAFETY: an open list of ours; live root signature, heap and pipeline;
        // resources in the states the caller set.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetDescriptorHeaps(&[Some(slot._heap.clone())]);
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: slot.gpu });
            list.SetComputeRootDescriptorTable(2, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: slot.gpu + u64::from(3 * self.step) });
            list.SetPipelineState(pso);
            list.Dispatch(f.size[0].div_ceil(8), f.size[1].div_ceil(8), 1);
        }
        Ok(())
    }
}
