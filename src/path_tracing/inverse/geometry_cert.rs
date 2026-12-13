//! Terrain-only shadow-boundary certificates on one receiver slice.
//! The producer proves the ideal-real event set; the post-dispatch audit then
//! conditionally certifies the executed WGSL branches and records numerical
//! discrepancies from the actual f32 inputs reported by the GPU.

use crate::core::resource_tracker::{tracked_host_allocation, ResourceHandle};
use crate::util::{
    outward_down_f32 as f32_next_down, outward_down_f64 as down, outward_up_f32 as f32_next_up,
    outward_up_f64 as up,
};
use std::{alloc::{alloc, Layout}, ops::{Deref, DerefMut}, ptr};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Iv {
    pub lo: f64,
    pub hi: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncertifiable {
    InvalidInput,
    UnresolvedRoot,
    CoincidentEvent,
    FirstHit,
    Camera,
    Density,
    Memory,
}

/// Owns the host-visible reservation for the exact backing capacity. Growth
/// reserves the replacement buffer while the previous buffer remains live.
/// No backing Vec escapes without its reservation.
#[derive(Debug)]
pub(crate) struct TrackedVec<T> {
    values: Vec<T>,
    allocation: Option<ResourceHandle>,
    label: &'static str,
}

impl<T> TrackedVec<T> {
    fn new(label: &'static str) -> Self {
        Self {
            values: Vec::new(),
            allocation: None,
            label,
        }
    }

    fn with_capacity(capacity: usize, label: &'static str) -> Result<Self, Uncertifiable> {
        let mut result = Self::new(label);
        result.reserve(capacity)?;
        Ok(result)
    }

    fn reserve(&mut self, needed: usize) -> Result<(), Uncertifiable> {
        return_if!(needed <= self.values.capacity() => Ok(()));
        let doubled = self
            .values
            .capacity()
            .checked_mul(2)
            .ok_or(Uncertifiable::Memory)?;
        let target = needed.max(doubled).max(1);
        let layout = Layout::array::<T>(target).map_err(|_| Uncertifiable::Memory)?;
        let bytes = u64::try_from(layout.size()).map_err(|_| Uncertifiable::Memory)?;
        let replacement =
            tracked_host_allocation(bytes, self.label).map_err(|_| Uncertifiable::Memory)?;
        // Vec::reserve_exact is permitted to overallocate. Allocate the
        // exact Layout instead, so the reservation precedes and equals the
        // backing allocation. T is nonzero-sized for every use in this file;
        // zero-sized T already has Vec::capacity()==usize::MAX above.
        let ptr = unsafe { alloc(layout) } as *mut T;
        reject_if!(ptr.is_null() => Uncertifiable::Memory);
        let len = self.values.len();
        // SAFETY: `ptr` is a fresh global-allocator block with exactly the
        // alignment and size for `target` T values; target>old capacity>=len.
        // Copying initialized values then setting the old Vec length to zero
        // transfers ownership without dropping either value twice. Both Vec
        // allocations use the same global allocator and exact layouts.
        unsafe {
            ptr::copy_nonoverlapping(self.values.as_ptr(), ptr, len);
            self.values.set_len(0);
            let old = std::mem::replace(&mut self.values, Vec::from_raw_parts(ptr, len, target));
            drop(old);
        }
        self.allocation = Some(replacement);
        Ok(())
    }

    fn push(&mut self, value: T) -> Result<(), Uncertifiable> {
        self.reserve(
            self.values
                .len()
                .checked_add(1)
                .ok_or(Uncertifiable::Memory)?,
        )?;
        self.values.push(value);
        Ok(())
    }

    fn pop(&mut self) -> Option<T> {
        self.values.pop()
    }
}

impl<T> Deref for TrackedVec<T> {
    type Target = [T];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl<T> DerefMut for TrackedVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

// Each basic IEEE-754 operation rounds to nearest. Moving its finite result
// one representable f64 outward encloses the corresponding exact real value.
// The module requires gradual underflow and no fast-math reassociation.
impl Iv {
    fn bounds(lo: f64, hi: f64) -> Self {
        Self { lo, hi }
    }

    fn p(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn expanded(self, radius: f64) -> Self {
        Self::bounds(down(self.lo - radius), up(self.hi + radius))
    }

    fn finite(self) -> Result<Self, Uncertifiable> {
        result_if!(
            self.lo.is_finite() && self.hi.is_finite() => self,
            Uncertifiable::UnresolvedRoot,
        )
    }
    fn add(self, b: Self) -> Result<Self, Uncertifiable> {
        // Zero is exactly representable.  Retaining an f64 outward-rounding
        // subnormal around two exact zero operands would manufacture an
        // impossible f32 sign ambiguity in a later WGSL operation.
        return_if!(self.lo == 0.0 && self.hi == 0.0 && b.lo == 0.0 && b.hi == 0.0 => Ok(Self::p(0.0)));
        Self::bounds(down(self.lo + b.lo), up(self.hi + b.hi)).finite()
    }
    fn neg(self) -> Self {
        Self::bounds(-self.hi, -self.lo)
    }
    fn sub(self, b: Self) -> Result<Self, Uncertifiable> {
        self.add(b.neg())
    }
    fn mul(self, b: Self) -> Result<Self, Uncertifiable> {
        // As above, a point-zero operand has an exact zero product for every
        // value in the other interval; no f64 rounding enclosure is needed.
        return_if!((self.lo == 0.0 && self.hi == 0.0) || (b.lo == 0.0 && b.hi == 0.0) =>
            Ok(Self::p(0.0)));
        let p = [
            self.lo * b.lo,
            self.lo * b.hi,
            self.hi * b.lo,
            self.hi * b.hi,
        ];
        reject_if!(p.iter().any(|v| !v.is_finite()) => Uncertifiable::UnresolvedRoot);
        Self {
            lo: down(p.iter().copied().fold(f64::INFINITY, f64::min)),
            hi: up(p.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        }
        .finite()
    }
    fn inv(self) -> Result<Self, Uncertifiable> {
        reject_if!(self.lo <= 0.0 && self.hi >= 0.0 => Uncertifiable::UnresolvedRoot);
        Self::bounds(down(1.0 / self.hi), up(1.0 / self.lo)).finite()
    }
    fn div(self, b: Self) -> Result<Self, Uncertifiable> {
        self.mul(b.inv()?)
    }
    fn sqrt(self) -> Result<Self, Uncertifiable> {
        reject_if!(self.lo <= 0.0 => Uncertifiable::UnresolvedRoot);
        Self::bounds(down(self.lo.sqrt()).max(0.0), up(self.hi.sqrt())).finite()
    }
    fn sign(self) -> Option<i8> {
        select_value! { self.lo > 0.0 => Some(1), self.hi < 0.0 => Some(-1); otherwise None }
    }
    fn abs(self) -> Self {
        select_value! {
            self.lo >= 0.0 => self,
            self.hi <= 0.0 => self.neg();
            otherwise Self {
                lo: 0.0,
                hi: self.lo.abs().max(self.hi.abs()),
            },
        }
    }
    fn interior_contains(self, b: Self) -> bool {
        self.lo < b.lo && b.hi < self.hi
    }
}

// Derivative indices: dependent receiver coordinate, free receiver coordinate,
// ray parameter t, and the three independent sun-direction components.
#[derive(Clone, Copy)]
struct Ad {
    v: Iv,
    d: [Iv; 6],
}
impl Ad {
    fn c(v: Iv) -> Self {
        Self {
            v,
            d: [Iv::p(0.0); 6],
        }
    }
    fn var(v: Iv, k: usize) -> Self {
        let mut a = Self::c(v);
        a.d[k] = Iv::p(1.0);
        a
    }
    fn add(self, b: Self) -> Result<Self, Uncertifiable> {
        let mut d = [Iv::p(0.0); 6];
        for (k, v) in d.iter_mut().enumerate() {
            *v = self.d[k].add(b.d[k])?
        }
        Ok(Self {
            v: self.v.add(b.v)?,
            d,
        })
    }
    fn neg(self) -> Self {
        let mut a = self;
        a.v = a.v.neg();
        for x in &mut a.d {
            *x = x.neg()
        }
        a
    }
    fn sub(self, b: Self) -> Result<Self, Uncertifiable> {
        self.add(b.neg())
    }
    fn mul(self, b: Self) -> Result<Self, Uncertifiable> {
        let mut d = [Iv::p(0.0); 6];
        for (k, v) in d.iter_mut().enumerate() {
            *v = self.d[k].mul(b.v)?.add(self.v.mul(b.d[k])?)?
        }
        Ok(Self {
            v: self.v.mul(b.v)?,
            d,
        })
    }
    fn inv(self) -> Result<Self, Uncertifiable> {
        let v = self.v.inv()?;
        let q = v.mul(v)?;
        let mut d = [Iv::p(0.0); 6];
        for (k, x) in d.iter_mut().enumerate() {
            *x = self.d[k].mul(q)?.neg()
        }
        Ok(Self { v, d })
    }
    fn div(self, b: Self) -> Result<Self, Uncertifiable> {
        self.mul(b.inv()?)
    }
    fn sqrt(self) -> Result<Self, Uncertifiable> {
        let v = self.v.sqrt()?;
        let den = v.add(v)?;
        let mut d = [Iv::p(0.0); 6];
        for (k, x) in d.iter_mut().enumerate() {
            *x = self.d[k].div(den)?
        }
        Ok(Self { v, d })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Chart {
    DependentX,
    DependentZ,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EventClass {
    SmoothGrazing,
    CreaseX,
    CreaseZ,
    PerimeterX,
    PerimeterZ,
    Cutoff,
    CellEntryX,
    CellEntryZ,
}

#[derive(Clone, Copy)]
pub(crate) struct Dem<'a> {
    pub width: usize,
    pub height: usize,
    pub x0: f64,
    pub z0: f64,
    pub sx: f64,
    pub sz: f64,
    pub heights: &'a [f64],
}
#[derive(Clone, Copy)]
struct Cell {
    x0: Iv,
    z0: Iv,
    sx: f64,
    sz: f64,
    h: [f64; 4],
}
impl Dem<'_> {
    fn validate(&self) -> Result<(), Uncertifiable> {
        let n = self
            .width
            .checked_mul(self.height)
            .ok_or(Uncertifiable::InvalidInput)?;
        reject_if! {
            self.width < 2
                || self.height < 2
                || n != self.heights.len()
                || self.sx <= 0.0
                || self.sz <= 0.0
                || ![self.x0, self.z0, self.sx, self.sz]
                    .into_iter()
                    .all(f64::is_finite)
                || !self.heights.iter().all(|v| v.is_finite()) => Uncertifiable::InvalidInput,
        }
        Ok(())
    }
    fn cell(&self, cx: usize, cz: usize) -> Result<Cell, Uncertifiable> {
        let x0 = Iv::p(self.x0).add(Iv::p(self.sx).mul(Iv::p(cx as f64))?)?;
        let z0 = Iv::p(self.z0).add(Iv::p(self.sz).mul(Iv::p(cz as f64))?)?;
        Ok(Cell {
            x0,
            z0,
            sx: self.sx,
            sz: self.sz,
            h: crate::terrain::masked_height::cell_corners(self.heights, self.width, cx, cz),
        })
    }
    fn max_h(&self) -> f64 {
        self.heights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    }
}
impl Cell {
    fn h(self, x: Ad, z: Ad) -> Result<Ad, Uncertifiable> {
        let u = x.sub(Ad::c(self.x0))?.div(Ad::c(Iv::p(self.sx)))?;
        let v = z.sub(Ad::c(self.z0))?.div(Ad::c(Iv::p(self.sz)))?;
        let a = Iv::p(self.h[1]).sub(Iv::p(self.h[0]))?;
        let b = Iv::p(self.h[2]).sub(Iv::p(self.h[0]))?;
        let c = Iv::p(self.h[3])
            .sub(Iv::p(self.h[1]))?
            .sub(Iv::p(self.h[2]))?
            .add(Iv::p(self.h[0]))?;
        Ad::c(Iv::p(self.h[0]))
            .add(u.mul(Ad::c(a))?)?
            .add(v.mul(Ad::c(b))?)?
            .add(u.mul(v)?.mul(Ad::c(c))?)
    }
    fn hx(self, z: Ad) -> Result<Ad, Uncertifiable> {
        let v = z.sub(Ad::c(self.z0))?.div(Ad::c(Iv::p(self.sz)))?;
        let a = Iv::p(self.h[1]).sub(Iv::p(self.h[0]))?;
        let c = Iv::p(self.h[3])
            .sub(Iv::p(self.h[1]))?
            .sub(Iv::p(self.h[2]))?
            .add(Iv::p(self.h[0]))?;
        Ad::c(a).add(v.mul(Ad::c(c))?)?.div(Ad::c(Iv::p(self.sx)))
    }
    fn hz(self, x: Ad) -> Result<Ad, Uncertifiable> {
        let u = x.sub(Ad::c(self.x0))?.div(Ad::c(Iv::p(self.sx)))?;
        let b = Iv::p(self.h[2]).sub(Iv::p(self.h[0]))?;
        let c = Iv::p(self.h[3])
            .sub(Iv::p(self.h[1]))?
            .sub(Iv::p(self.h[2]))?
            .add(Iv::p(self.h[0]))?;
        Ad::c(b).add(u.mul(Ad::c(c))?)?.div(Ad::c(Iv::p(self.sz)))
    }
    fn strict_contains(self, x: Iv, z: Iv) -> Result<bool, Uncertifiable> {
        let x1 = self.x0.add(Iv::p(self.sx))?;
        let z1 = self.z0.add(Iv::p(self.sz))?;
        Ok(x.lo > self.x0.hi && x.hi < x1.lo && z.lo > self.z0.hi && z.hi < z1.lo)
    }
    fn may_contain(self, x: Iv, z: Iv) -> Result<bool, Uncertifiable> {
        let x1 = self.x0.add(Iv::p(self.sx))?;
        let z1 = self.z0.add(Iv::p(self.sz))?;
        Ok(x.hi >= self.x0.lo && x.lo <= x1.hi && z.hi >= self.z0.lo && z.lo <= z1.hi)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    pub origin: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
    /// Actual f32 projection operands captured from the replay UBO/preflight.
    pub fov_y: f64,
    pub half_h: f64,
    pub half_w: f64,
    pub aspect: f64,
    pub camera_exposure: f64,
    pub width: u32,
    pub height: u32,
    pub pixel_x: u32,
    pub pixel_y: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GpuEdgeProvenance {
    pub camera: Camera,
    pub sun_direction: [f32; 3],
    pub reused_lighting: bool,
    pub reservoir_wh: [f32; 2],
    /// The independently keyed edge-IBL draws, captured before the probe
    /// early-return so each final audit must use the same f32 random inputs.
    pub ibl_random: [f32; 2],
    /// Exact frame-UBO seed and event ids that generated `ibl_random`.
    pub seed: [u32; 2],
    pub frame: u32,
    pub sample: u32,
    /// The terrain/light UBO operands used by the source-chain replay.
    pub terrain_dimensions: [u32; 2],
    pub terrain_flags: u32,
    pub env_width: u32,
    pub env_height: f32,
    pub light_direction: [f32; 3],
    pub light_color: [f32; 3],
    pub turbidity_excess: f32,
    pub env_intensity: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CameraProposal {
    pub jitter_x: Iv,
    pub jitter_y: Iv,
    pub tent_pdf_x: Iv,
    pub tent_pdf_y: Iv,
    pub jacobian: Iv,
    pub density: Iv,
}
pub(crate) struct SliceInput<'a> {
    pub dem: Dem<'a>,
    pub receiver_cell: (usize, usize),
    pub chart: Chart,
    pub free: f64,
    pub dependent: Iv,
    pub omega: [f64; 3],
    pub tmin: f64,
    pub tmax: f64,
    pub normal_offset: f64,
    pub camera: Camera,
}

/// One draw over the whole DEM: chart probability 1/2 and a free coordinate
/// uniform on that chart's complete world-space extent. The host must call
/// this once per pixel/replicate/frame draw and must not preselect a receiver
/// cell, because that would change the proposal density.
pub(crate) struct SceneSliceInput<'a> {
    pub dem: Dem<'a>,
    pub chart: Chart,
    pub free: f64,
    pub omega: [f64; 3],
    pub camera: Camera,
    pub tmin: f64,
    pub tmax: f64,
    pub normal_offset: f64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CertifiedEvent {
    #[allow(dead_code)] // event class is retained for diagnostics and GPU fixture coverage
    pub class: EventClass,
    pub receiver: Iv,
    pub receiver_xyz: [Iv; 3],
    /// The DEM cell whose bilinear patch certified this receiver. The bounds
    /// retain outward rounding of the original DEM origin and spacing.
    pub receiver_cell: (usize, usize),
    pub receiver_cell_world: [Iv; 4], // x0, x1, z0, z1
    pub normal_xyz: [Iv; 3],
    pub pixel: [u32; 2],
    pub signed_sun_weight: [Iv; 3],
    pub camera_proposal: CameraProposal,
    pub sun_direction: [f64; 3],
    #[cfg(test)]
    pub lit_on_lower_side: bool,
    /// Exact camera inputs used for the support, first-hit, and density proof.
    pub camera: Camera,
}

/// One discrete draw is uniform over all pixels, replicates, frames, and
/// camera samples. The caller draws the chart with probability 1/2 and the
/// free coordinate uniformly over the entire corresponding DEM extent.
/// `replicate` is implicit in the destination replay dispatch.
#[derive(Clone, Copy)]
pub(crate) struct DiscreteDraw {
    pub replicate_count: u32,
    pub frame_count: u32,
    pub samples_per_frame: u32,
    pub frame: u32,
    pub sample: u32,
}

/// Matches the 64-byte WGSL `InvEdgeEvent` layout. `ids.w=1` is the shader's
/// certification marker. Conversion to f32 is accompanied by `absolute_error`
/// below; a projected record alone is not an ideal-real certificate.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct InvEdgeEvent {
    pub ids: [u32; 4],
    pub receiver: [f32; 4],
    pub normal: [f32; 4],
    pub grad_weight: [f32; 4],
}
const _: [(); 64] = [(); std::mem::size_of::<InvEdgeEvent>()];

#[derive(Clone, Copy, Debug)]
pub(crate) struct ProjectedEvent {
    pub record: InvEdgeEvent,
    /// Upper bounds on |ideal-real value - uploaded f32 value|, ordered as
    /// receiver xyz, normal xyz, then sun-gradient weight xyz.
    #[allow(dead_code)] // retained for numerical projection diagnostics
    pub absolute_error: [f64; 9],
    /// Ideal-real metadata retained until the GPU audit has proved that the
    /// actual f32 camera ray stayed on the certified receiver patch.
    pub receiver_xyz: [Iv; 3],
    pub receiver_cell: (usize, usize),
    pub receiver_cell_world: [Iv; 4],
    pub camera: Camera,
    pub camera_proposal: CameraProposal,
    pub sun_direction: [f64; 3],
    #[cfg(test)]
    pub class: EventClass,
}

/// Host-shareable mirror of `InvEdgeAudit` in `pt_edge_sample.wgsl`.
///
/// These are observations, not certificates.  In particular, a finite flag
/// in this record is accepted only after [`validate_gpu_audits`] proves the
/// corresponding terrain branch from the actual reported f32 ray.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct GpuAuditRecord {
    pub camera_ray: [f32; 4],
    pub camera_hit: [f32; 4],
    pub ibl_ray: [f32; 4],
    pub ibl_origin: [f32; 4],
    pub lit_linear: [f32; 4],
    pub shadow_linear: [f32; 4],
    pub loss_jump: [f32; 4],
    pub gradient: [f32; 4],
    pub radiance_base: [f32; 4],
    pub radiance_sun: [f32; 4],
    pub radiance_ibl: [f32; 4],
    pub target_raw: [f32; 4],
    pub mean_linear: [f32; 4],
    pub original_linear: [f32; 4],
    pub camera_origin: [f32; 4],
    pub camera_right: [f32; 4],
    pub camera_up: [f32; 4],
    pub camera_forward: [f32; 4],
    pub camera_projection: [f32; 4],
    pub camera_dimensions: [u32; 4],
    pub sun_provenance: [f32; 4],
    pub reservoir_provenance: [f32; 4],
    pub source_seed: [u32; 4],
    pub source_terrain: [u32; 4],
    pub source_light_direction: [f32; 4],
    pub source_lighting: [f32; 4],
    pub source_environment: [f32; 4],
    pub environment_lookup: [u32; 4],
    pub surface_albedo: [f32; 4],
    pub surface_weights: [f32; 4],
    pub surface_texels: [u32; 4],
    pub environment_effective: [f32; 4],
    pub sampled_spectrum: [f32; 4],
}
const _: [(); 528] = [(); std::mem::size_of::<GpuAuditRecord>()];

/// Borrowed views of the values actually uploaded for a certified edge replay.
/// `heights` are the shared R32Float texels before the shader's f32
/// multiplication by `height_exaggeration`. Audited target values are captured
/// immediately after the shader textureLoad, so later target re-uploads remain
/// represented without retaining a duplicate host image.
#[derive(Debug)]
pub(crate) struct GpuAuditContext<'a> {
    pub terrain_width: usize,
    pub terrain_height: usize,
    pub terrain_origin: [f32; 2],
    pub terrain_spacing: [f32; 2],
    pub height_exaggeration: f32,
    pub heights: &'a [f32],
    /// The exact linear RGB values uploaded to the mapped albedo texture.
    /// Inverse scenes always bind this map, even when all values are equal.
    pub albedo: &'a [f32],
    /// The exact source environment map, if the scene bound one. A map whose
    /// angular lookup cannot be proven is rejected rather than treated as a
    /// fallback environment.
    pub env_map: Option<(&'a [f32], u32, u32)>,
    pub terrain_flags: u32,
    pub env_dimensions: [u32; 2],
    pub light_direction: [f32; 3],
    pub light_color: [f32; 3],
    pub turbidity_excess: f32,
    pub env_intensity: f32,
    pub seed: [u32; 2],
    pub provenance: GpuEdgeProvenance,
    pub normal_offset: f32,
    pub ray_tmin: f32,
    pub ray_tmax: f32,
    pub struct_weight: f32,
    /// The two actual f32 uniform operands of
    /// `inv_rfs = inv_params.rsv0.x * inv_params.fl.w`.  Retaining them
    /// separately lets the audit prove the base-image subtraction from the
    /// same rounded scale the shader used, rather than treating the captured
    /// scale as an unexplained observation.
    pub mean_image_weight: f32,
    pub replay_sample_weight: f32,
    /// Actual shader operands in `(lit-shadow)*jump_numerator/jump_denominator`.
    pub jump_numerator: f32,
    pub jump_denominator: f32,
}

/// Runtime, input-dependent numerical evidence for one accepted audit batch.
///
/// Reference differences are observations, never labelled as error bounds.
/// `gradient_total_interval` is separately constructed with interval f32
/// operations and the WGSL transcendental error allowances documented below;
/// it includes upload and order-independent accumulation rounding error.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GpuAuditNumericalBound {
    pub event_count: usize,
    pub accepted_camera_witness_count: usize,
    pub ibl_clear_count: usize,
    pub ibl_occluded_count: usize,
    /// Conservative f32 inverse-camera projection displacement from the
    /// ideal event's continuous proposal coordinates. It is retained as a
    /// measured input perturbation, separately from the uploaded weight.
    pub max_camera_jitter_projection_error: f64,
    pub max_upload_weight_error: f64,
    /// Width of the full keyed-RNG/cosine/normalize source enclosure for the
    /// actual f32 IBL direction used in visibility traversal.
    pub max_ibl_direction_source_width: f64,
    /// Width of the source-derived sun/IBL radiance operands before they
    /// enter the mean-image reconstruction.
    pub max_source_radiance_width: f64,
    pub max_radiance_reconstruction_width: f64,
    pub max_loss_reference_difference: f64,
    pub max_jump_reference_difference: f64,
    pub max_gradient_multiply_difference: f64,
    pub max_loss_interval_width: f64,
    pub gradient_sum_f64: [f64; 3],
    pub replay_order_sum_f32: [f32; 3],
    pub atomic_sum_observed: [f32; 3],
    pub atomic_sum_difference: [f64; 3],
    pub accumulation_rounding_bound: [f64; 3],
    pub gradient_total_interval: [[f64; 2]; 3],
}

/// Host-order accumulation of edge chunks which have individually passed
/// [`validate_gpu_audits`]. `combined_interval` is a real-valued proof range:
/// it includes each chunk's projected-input quantization range as well as
/// shader arithmetic.  It therefore advances with outward f64 interval
/// addition, rather than pretending those ideal-input alternatives are f32
/// host operands.  The separately checked `combined_edge_sum` follows the
/// actual f32 host additions, and `host_add_rounding_bound` contains only
/// their operation-derived rounding envelope.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ValidatedEdgeAccumulator {
    pub chunk_count: usize,
    pub combined_edge_sum: [f32; 3],
    pub combined_interval: [[f64; 2]; 3],
    pub host_add_rounding_bound: [f64; 3],
}

impl ValidatedEdgeAccumulator {
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// Append one validated chunk in the exact order used by the host scalar
    /// reduction. Unknown, non-normal, or interval-inconsistent sums reject;
    /// no tolerance is introduced.
    pub(crate) fn push_chunk(
        &mut self,
        chunk: &GpuAuditNumericalBound,
    ) -> Result<(), Uncertifiable> {
        let mut next_sum = [0.0_f32; 3];
        let mut next_interval = [[0.0_f64; 2]; 3];
        let mut next_rounding = [0.0_f64; 3];
        for k in 0..3 {
            repeat_calls! { bind [record Iv; fields (lo, hi)];
                batch => (chunk.gradient_total_interval[k][0], chunk.gradient_total_interval[k][1]),
                prior => (self.combined_interval[k][0], self.combined_interval[k][1]),
            };
            let observed_batch = chunk.atomic_sum_observed[k];
            reject_if! {
                !batch.lo.is_finite()
                    || !batch.hi.is_finite()
                    || batch.lo > batch.hi
                    || !ordinary_f32(observed_batch)
                    || !iv_contains(batch, observed_batch) => Uncertifiable::UnresolvedRoot,
            }
            let observed = self.combined_edge_sum[k] + observed_batch;
            reject_if!(!ordinary_f32(observed) => Uncertifiable::UnresolvedRoot);
            // `prior` and `batch` contain an ideal-real upload range in
            // addition to actual f32 execution error.  They are proof sets,
            // not operands of the host `f32` addition below; using the
            // WGSL-result helper here would incorrectly reject a valid
            // zero-weight range merely because its real endpoints are
            // subnormal.  The actual host operands are checked separately.
            let combined = prior.add(batch)?;
            reject_if!(!iv_contains(combined, observed) => Uncertifiable::UnresolvedRoot);

            // Bound only this host addition's f32 rounding from its actual
            // finite operands, then accumulate those nonnegative bounds
            // outward in host order.
            let exact = f64::from(self.combined_edge_sum[k]) + f64::from(observed_batch);
            reject_if!(!exact.is_finite() => Uncertifiable::UnresolvedRoot);
            let rounded = wgsl_add(
                Iv::p(f64::from(self.combined_edge_sum[k])),
                Iv::p(f64::from(observed_batch)),
            )?;
            let add_error = (rounded.hi - exact).abs().max((exact - rounded.lo).abs());
            let rounding = up(self.host_add_rounding_bound[k] + up(add_error));
            reject_if!(!rounding.is_finite() => Uncertifiable::UnresolvedRoot);
            next_sum[k] = observed;
            next_interval[k] = [combined.lo, combined.hi];
            next_rounding[k] = rounding;
        }
        self.chunk_count = self
            .chunk_count
            .checked_add(1)
            .ok_or(Uncertifiable::UnresolvedRoot)?;
        self.combined_edge_sum = next_sum;
        self.combined_interval = next_interval;
        self.host_add_rounding_bound = next_rounding;
        Ok(())
    }
}

/// Combine the independently-produced smooth scalar with an edge sum whose
/// chunks have all passed GPU audit. This proves only the final host f32
/// addition; it makes no claim about the smooth path's internal arithmetic.
/// The returned bound is the operation-derived rounding envelope of that one
/// addition for each component.
pub(crate) fn combine_smooth_and_validated_edge(
    smooth: [f32; 3],
    edge: &ValidatedEdgeAccumulator,
) -> Result<([f32; 3], [f64; 3]), Uncertifiable> {
    let mut combined = [0.0_f32; 3];
    let mut rounding_bound = [0.0_f64; 3];
    for k in 0..3 {
        let edge_interval = Iv::bounds(edge.combined_interval[k][0], edge.combined_interval[k][1]);
        reject_if!(!ordinary_f32(smooth[k])
            || !ordinary_f32(edge.combined_edge_sum[k])
            || !edge_interval.lo.is_finite()
            || !edge_interval.hi.is_finite()
            || edge_interval.lo > edge_interval.hi
            || !iv_contains(edge_interval, edge.combined_edge_sum[k]) => Uncertifiable::UnresolvedRoot);
        let result = smooth[k] + edge.combined_edge_sum[k];
        reject_if!(!ordinary_f32(result) => Uncertifiable::UnresolvedRoot);
        let exact = f64::from(smooth[k]) + f64::from(edge.combined_edge_sum[k]);
        reject_if!(!exact.is_finite() => Uncertifiable::UnresolvedRoot);
        let enclosed = wgsl_add(
            Iv::p(f64::from(smooth[k])),
            Iv::p(f64::from(edge.combined_edge_sum[k])),
        )?;
        reject_if!(!iv_contains(enclosed, result) => Uncertifiable::UnresolvedRoot);
        let error = (enclosed.hi - exact).abs().max((exact - enclosed.lo).abs());
        reject_if!(!error.is_finite() => Uncertifiable::UnresolvedRoot);
        combined[k] = result;
        rounding_bound[k] = up(error);
    }
    Ok((combined, rounding_bound))
}

/// Apply the production replicate average to the three already-combined sun
/// scalars. The enclosure follows the actual host operations: conversion of
/// `reps` to the f32 divisor, one f32 reciprocal, then one f32 multiply per
/// component. The returned bounds include both operation envelopes relative
/// to the exact quotient of the captured f32 operands.
pub(crate) fn scale_validated_sun_gradient(
    combined: [f32; 3],
    reps: u32,
) -> Result<([f32; 3], [f64; 3]), Uncertifiable> {
    if reps == 0 {
        return Err(Uncertifiable::InvalidInput);
    }
    let divisor = reps as f32;
    reject_if!(!ordinary_f32(divisor) || divisor <= 0.0 => Uncertifiable::UnresolvedRoot);
    let reciprocal = 1.0_f32 / divisor;
    reject_if!(!ordinary_f32(reciprocal) || reciprocal <= 0.0 => Uncertifiable::UnresolvedRoot);
    let reciprocal_interval = wgsl_div(Iv::p(1.0), Iv::p(f64::from(divisor)))?;
    reject_if!(!iv_contains(reciprocal_interval, reciprocal) => Uncertifiable::UnresolvedRoot);
    let mut scaled = [0.0_f32; 3];
    let mut rounding_bound = [0.0_f64; 3];
    for k in 0..3 {
        reject_if!(!ordinary_f32(combined[k]) => Uncertifiable::UnresolvedRoot);
        let result = combined[k] * reciprocal;
        reject_if!(!ordinary_f32(result) => Uncertifiable::UnresolvedRoot);
        let enclosed = wgsl_mul(Iv::p(f64::from(combined[k])), reciprocal_interval)?;
        reject_if!(!iv_contains(enclosed, result) => Uncertifiable::UnresolvedRoot);
        let exact = f64::from(combined[k]) / f64::from(divisor);
        reject_if!(!exact.is_finite() => Uncertifiable::UnresolvedRoot);
        let error = (enclosed.hi - exact).abs().max((exact - enclosed.lo).abs());
        reject_if!(!error.is_finite() => Uncertifiable::UnresolvedRoot);
        scaled[k] = result;
        rounding_bound[k] = up(error);
    }
    Ok((scaled, rounding_bound))
}

/// Decode the exact storage-buffer stride without alignment casts or reading
/// padding. GPU storage values are little-endian on wgpu's supported hosts.
pub(crate) fn decode_gpu_audit_bytes(
    raw: &[u8],
) -> Result<TrackedVec<GpuAuditRecord>, Uncertifiable> {
    const STRIDE: usize = std::mem::size_of::<GpuAuditRecord>();
    reject_if!(!raw.len().is_multiple_of(STRIDE) => Uncertifiable::InvalidInput);
    let mut out = TrackedVec::with_capacity(raw.len() / STRIDE, "inverse-edge-audit-decode")?;
    for chunk in raw.chunks_exact(STRIDE) {
        let mut record = GpuAuditRecord::default();
        for (src, dst) in chunk
            .chunks_exact(4)
            .zip(bytemuck::bytes_of_mut(&mut record).chunks_exact_mut(4))
        {
            let word = u32::from_le_bytes(src.try_into().map_err(|_| Uncertifiable::InvalidInput)?);
            dst.copy_from_slice(&word.to_ne_bytes());
        }
        out.push(record)?;
    }
    Ok(out)
}

/// Decode and validate the exact shader inputs captured by one preflight
/// audit. No value is repaired or renormalized: this object is the provenance
/// token against which every later event audit is compared bit-for-bit.
pub(crate) fn gpu_edge_provenance(
    audit: &GpuAuditRecord,
) -> Result<GpuEdgeProvenance, Uncertifiable> {
    let float_rows = field_values!(audit;
        camera_origin, camera_right, camera_up, camera_forward, camera_projection, sun_provenance,
        reservoir_provenance, source_light_direction, source_lighting, source_environment,
    );
    reject_if!(!float_rows.iter().flatten().copied().all(ordinary_f32) => Uncertifiable::InvalidInput);
    let [width, height, pixel_x, pixel_y] = audit.camera_dimensions;
    let [jx, jy, half_h, half_w] = audit.camera_projection;
    let [wh_x, wh_y, env_u1, env_u2] = audit.reservoir_provenance;
    let reused = match audit.sun_provenance[3].to_bits() {
        bits if bits == 0.0_f32.to_bits() => false,
        bits if bits == 1.0_f32.to_bits() => true,
        _ => return Err(Uncertifiable::InvalidInput),
    };
    reject_if!(width == 0
        || height == 0
        || pixel_x >= width
        || pixel_y >= height
        || !(jx > -0.5 && jx < 0.5 && jy > -0.5 && jy < 0.5)
        || half_h <= 0.0
        || half_w <= 0.0
        || audit.camera_origin[3] <= 0.0
        || audit.camera_right[3] <= 0.0
        || audit.camera_up[3] <= 0.0
        || wh_x < 0.0
        || !(0.0..=3.0).contains(&wh_y)
        || wh_y.floor().to_bits() != wh_y.to_bits()
        || !(0.0..1.0).contains(&env_u1)
        || !(0.0..1.0).contains(&env_u2)
        || reused != (wh_y < 3.0)
        || audit.source_terrain[0] < 2
        || audit.source_terrain[1] < 2
        || (audit.source_terrain[3] == 0)
            != (audit.source_environment[1].to_bits() == 0.0_f32.to_bits())
        || audit.source_environment[1] < 0.0
        || audit.source_environment[1].floor().to_bits() != audit.source_environment[1].to_bits()
        || audit.source_light_direction[3].to_bits() != 0.0_f32.to_bits()
        || audit.source_lighting[3] < 0.0
        || audit.source_environment[0] < 0.0
        || audit.source_environment[2].to_bits() != 0.0_f32.to_bits()
        || audit.source_environment[3].to_bits() != 0.0_f32.to_bits() => Uncertifiable::InvalidInput);
    let xyz = |[x, y, z, _]: [f32; 4]| [x, y, z];
    let sun_direction = xyz(audit.sun_provenance);
    reject_if!(sun_direction.iter().all(|v| *v == 0.0) => Uncertifiable::InvalidInput);
    Ok(GpuEdgeProvenance {
        camera: Camera {
            origin: xyz(audit.camera_origin).map(f64::from),
            right: xyz(audit.camera_right).map(f64::from),
            up: xyz(audit.camera_up).map(f64::from),
            forward: xyz(audit.camera_forward).map(f64::from),
            fov_y: f64::from(audit.camera_origin[3]),
            half_h: f64::from(half_h),
            half_w: f64::from(half_w),
            aspect: f64::from(audit.camera_right[3]),
            camera_exposure: f64::from(audit.camera_up[3]),
            width,
            height,
            pixel_x,
            pixel_y,
        },
        sun_direction,
        reused_lighting: reused,
        reservoir_wh: [wh_x, wh_y],
        ibl_random: [env_u1, env_u2],
        seed: [audit.source_seed[0], audit.source_seed[1]],
        frame: audit.source_seed[2],
        sample: audit.source_seed[3],
        terrain_dimensions: [audit.source_terrain[0], audit.source_terrain[1]],
        terrain_flags: audit.source_terrain[2],
        env_width: audit.source_terrain[3],
        env_height: audit.source_environment[1],
        light_direction: xyz(audit.source_light_direction),
        light_color: xyz(audit.source_lighting),
        turbidity_excess: audit.source_lighting[3],
        env_intensity: audit.source_environment[0],
    })
}

fn same_f32(a: f64, b: f32) -> bool {
    (a as f32).to_bits() == b.to_bits() && f64::from(b).to_bits() == a.to_bits()
}

fn audit_matches_provenance(audit: &GpuAuditRecord, expected: &GpuEdgeProvenance) -> bool {
    use crate::util::with_w;
    let camera = &expected.camera;
    let camera_rows = [
        (camera.origin, camera.fov_y, audit.camera_origin),
        (camera.right, camera.aspect, audit.camera_right),
        (camera.up, camera.camera_exposure, audit.camera_up),
        (camera.forward, 0.0, audit.camera_forward),
    ];
    let exact_row = |recorded: [f32; 4], reference: [f32; 4]| {
        recorded.map(f32::to_bits) == reference.map(f32::to_bits)
    };
    let [wh_x, wh_y] = expected.reservoir_wh;
    let [u1, u2] = expected.ibl_random;
    let [sx, sy] = expected.seed;
    let [tw, th] = expected.terrain_dimensions;
    camera_rows.into_iter().all(|(axis, w, recorded)| {
        with_w(axis, w)
            .into_iter()
            .zip(recorded)
            .all(|(a, b)| same_f32(a, b))
    }) && same_f32(camera.half_h, audit.camera_projection[2])
        && same_f32(camera.half_w, audit.camera_projection[3])
        && audit.camera_dimensions == [camera.width, camera.height, camera.pixel_x, camera.pixel_y]
        && exact_row(
            audit.sun_provenance,
            with_w(expected.sun_direction, f32::from(expected.reused_lighting)),
        )
        && exact_row(audit.reservoir_provenance, [wh_x, wh_y, u1, u2])
        && audit.source_seed == [sx, sy, expected.frame, expected.sample]
        && audit.source_terrain == [tw, th, expected.terrain_flags, expected.env_width]
        && exact_row(
            audit.source_light_direction,
            with_w(expected.light_direction, 0.0),
        )
        && exact_row(
            audit.source_lighting,
            with_w(expected.light_color, expected.turbidity_excess),
        )
        && exact_row(
            audit.source_environment,
            [expected.env_intensity, expected.env_height, 0.0, 0.0],
        )
}

fn project_f32(v: Iv) -> Result<(f32, f64), Uncertifiable> {
    let m = v.lo * 0.5 + v.hi * 0.5;
    if !m.is_finite() {
        return Err(Uncertifiable::Density);
    }
    let f = m as f32;
    reject_if!(!f.is_finite() => Uncertifiable::Density);
    let error = v.sub(Iv::p(f64::from(f)))?.abs().hi;
    reject_if!(!error.is_finite() => Uncertifiable::Density);
    Ok((f, error))
}

fn exact_f32_cell_index(index: usize) -> Result<f32, Uncertifiable> {
    let projected = index as f32;
    // Compare in a wider integer type so Rust's saturating float-to-usize
    // conversion cannot make usize::MAX look exactly representable.
    reject_if!(!projected.is_finite() || projected as u128 != index as u128 => Uncertifiable::Density);
    Ok(projected)
}

fn receiver_stays_in_cell(event: &CertifiedEvent, projected: [f32; 4]) -> bool {
    let [x0, x1, z0, z1] = event.receiver_cell_world;
    let x = event.receiver_xyz[0];
    let z = event.receiver_xyz[2];
    let px = f64::from(projected[0]);
    let pz = f64::from(projected[2]);
    x.lo > x0.hi
        && x.hi < x1.lo
        && z.lo > z0.hi
        && z.hi < z1.lo
        && px > x0.hi
        && px < x1.lo
        && pz > z0.hi
        && pz < z1.lo
}

/// Project certified ideal-real events into replay records for one uniformly
/// sampled discrete tuple. The returned length is exact and may be zero;
/// there is no hidden truncation or event-count limit. `absolute_error`
/// bounds only upload quantization and root-box width, not the shader's own
/// arithmetic, visibility, or loss error. Those require measured replay
/// validation against the ideal-real certificate before accepting a run.
pub(crate) fn project_gpu_events(
    events: &[CertifiedEvent],
    camera: &Camera,
    draw: DiscreteDraw,
) -> Result<TrackedVec<ProjectedEvent>, Uncertifiable> {
    reject_if! {
        camera.width == 0
            || camera.height == 0
            || draw.replicate_count == 0
            || draw.frame_count == 0
            || draw.samples_per_frame == 0
            || draw.frame >= draw.frame_count
            || draw.sample >= draw.samples_per_frame => Uncertifiable::InvalidInput,
    }
    let pixel_count = Iv::p(f64::from(camera.width)).mul(Iv::p(f64::from(camera.height)))?;
    let discrete_mass = pixel_count
        .mul(Iv::p(f64::from(draw.replicate_count)))?
        .mul(Iv::p(f64::from(draw.frame_count)))?
        .mul(Iv::p(f64::from(draw.samples_per_frame)))?;
    let mut out = TrackedVec::with_capacity(events.len(), "inverse-cert-projected-events")?;
    for event in events {
        reject_if! {
            event.camera != *camera => Uncertifiable::InvalidInput,
            event.pixel[0] >= camera.width || event.pixel[1] >= camera.height =>
                Uncertifiable::InvalidInput,
        }
        let pixel = event.pixel[1]
            .checked_mul(camera.width)
            .and_then(|v| v.checked_add(event.pixel[0]))
            .ok_or(Uncertifiable::InvalidInput)?;
        let mut record = InvEdgeEvent {
            ids: [pixel, draw.frame, draw.sample, 1],
            receiver: [0.0; 4],
            normal: [0.0; 4],
            grad_weight: [0.0; 4],
        };
        let mut absolute_error = [0.0; 9];
        for k in 0..3 {
            (record.receiver[k], absolute_error[k]) = project_f32(event.receiver_xyz[k])?;
            (record.normal[k], absolute_error[3 + k]) = project_f32(event.normal_xyz[k])?;
            (record.grad_weight[k], absolute_error[6 + k]) =
                project_f32(event.signed_sun_weight[k].mul(discrete_mass)?)?;
        }
        reject_if!(!receiver_stays_in_cell(event, record.receiver) => Uncertifiable::Density);
        record.receiver[3] = exact_f32_cell_index(event.receiver_cell.0)?;
        record.normal[3] = exact_f32_cell_index(event.receiver_cell.1)?;
        let n2 = record.normal[0] * record.normal[0]
            + record.normal[1] * record.normal[1]
            + record.normal[2] * record.normal[2];
        reject_if!(!n2.is_finite() || n2 == 0.0 => Uncertifiable::Density);
        out.push(ProjectedEvent {
            record,
            absolute_error,
            receiver_xyz: event.receiver_xyz,
            receiver_cell: event.receiver_cell,
            receiver_cell_world: event.receiver_cell_world,
            camera: event.camera,
            camera_proposal: event.camera_proposal,
            sun_direction: event.sun_direction,
            #[cfg(test)]
            class: event.class,
        })?;
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AuditRayBranch {
    Clear,
    Occluded,
}

fn ordinary_f32(v: f32) -> bool {
    v == 0.0 || v.is_normal()
}

/// One-representable-value neighborhood of `v`, derived entirely from its
/// f32 bit pattern. WGSL requires correct rounding here but does not prescribe
/// a rounding direction.
fn f32_rounding_cell(v: f32) -> Result<Iv, Uncertifiable> {
    reject_if!(!ordinary_f32(v) => Uncertifiable::UnresolvedRoot);
    Ok(Iv::bounds(f64::from(f32_next_down(v)), f64::from(f32_next_up(v))))
}

/// Enclose `a * b + c` when the shader keeps the multiply and add separate.
/// Each captured operand is f32.  Start from the host's IEEE correctly-rounded
/// product, admit its two adjacent f32 rounding outcomes, then do the same
/// for each following addition.  This represents the finite set of permitted
/// basic-operation outcomes without turning cancellation near zero into an
/// f64 interval ambiguity.
fn f32_separate_mad_cell(a: f32, b: f32, c: f32) -> Result<Iv, Uncertifiable> {
    reject_if!(!ordinary_f32(a) || !ordinary_f32(b) || !ordinary_f32(c) => Uncertifiable::Camera);
    let product = a * b;
    reject_if!(!ordinary_f32(product) => Uncertifiable::Camera);
    let products = select_value!(product == 0.0 =>
        [product; 3]; otherwise [f32_next_down(product), product, f32_next_up(product)]);
    let mut result = Iv::bounds(f64::INFINITY, f64::NEG_INFINITY);
    for product in products {
        reject_if!(!ordinary_f32(product) => Uncertifiable::Camera);
        let sum = product + c;
        let cell = f32_rounding_cell(sum).map_err(|_| Uncertifiable::Camera)?;
        result = iv_hull(result, cell);
    }
    result_if!(
        result.lo.is_finite() && result.hi.is_finite() && result.lo <= result.hi => result,
        Uncertifiable::Camera,
    )
}

fn iv_hull(a: Iv, b: Iv) -> Iv {
    Iv::bounds(a.lo.min(b.lo), a.hi.max(b.hi))
}

fn audit_context_valid(ctx: &GpuAuditContext<'_>, _count: usize) -> bool {
    let_or!(Some(texels) = ctx.terrain_width.checked_mul(ctx.terrain_height) => return false);
    ctx.terrain_width >= 2
        && ctx.terrain_height >= 2
        && texels == ctx.heights.len()
        && ctx.albedo.len() == texels.saturating_mul(3)
        && ctx
            .terrain_spacing
            .into_iter()
            .all(|v| ordinary_f32(v) && v > 0.0)
        && ctx.terrain_origin.into_iter().all(ordinary_f32)
        && ordinary_f32(ctx.height_exaggeration)
        && ctx.height_exaggeration > 0.0
        && ctx.heights.iter().copied().all(ordinary_f32)
        && ctx
            .albedo
            .iter()
            .copied()
            .all(|v| ordinary_f32(v) && v >= 0.0)
        && ctx.terrain_flags & 2 != 0
        && ((ctx.env_dimensions[0] == 0) == (ctx.env_dimensions[1] == 0))
        && ctx.light_direction.into_iter().all(ordinary_f32)
        && ctx.light_direction.into_iter().any(|v| v != 0.0)
        && ctx
            .light_color
            .into_iter()
            .all(|v| ordinary_f32(v) && v >= 0.0)
        && ordinary_f32(ctx.turbidity_excess)
        && ctx.turbidity_excess >= 0.0
        && ordinary_f32(ctx.env_intensity)
        && ctx.env_intensity >= 0.0
        && match ctx.env_map {
            Some((texels, width, height)) => {
                width == ctx.env_dimensions[0]
                    && height == ctx.env_dimensions[1]
                    && width > 0
                    && height > 0
                    && texels.len()
                        == (width as usize)
                            .checked_mul(height as usize)
                            .and_then(|n| n.checked_mul(3))
                            .unwrap_or(usize::MAX)
                    && texels.iter().copied().all(ordinary_f32)
            }
            None => ctx.env_dimensions == [0, 0],
        }
        && ctx
            .provenance
            .camera
            .origin
            .into_iter()
            .all(|v| ordinary_f32(v as f32) && f64::from(v as f32).to_bits() == v.to_bits())
        && ordinary_f32(ctx.normal_offset)
        && ordinary_f32(ctx.ray_tmin)
        && ordinary_f32(ctx.ray_tmax)
        && ctx.normal_offset > 0.0
        && ctx.ray_tmin >= 0.0
        && ctx.ray_tmax > ctx.ray_tmin
        && ordinary_f32(ctx.provenance.camera.camera_exposure as f32)
        && ctx.provenance.camera.camera_exposure > 0.0
        && ordinary_f32(ctx.struct_weight)
        && ctx.struct_weight >= 0.0
        && ordinary_f32(ctx.mean_image_weight)
        && ordinary_f32(ctx.replay_sample_weight)
        && ctx.mean_image_weight > 0.0
        && ctx.replay_sample_weight > 0.0
        && ordinary_f32(ctx.jump_numerator)
        && ordinary_f32(ctx.jump_denominator)
        && ctx.jump_numerator > 0.0
        && ctx.jump_denominator > 0.0
}

fn audit_cell_bounds(ctx: &GpuAuditContext<'_>, cx: usize, cz: usize) -> [f64; 4] {
    let x0 = ctx.terrain_origin[0] + ctx.terrain_spacing[0] * cx as f32;
    let x1 = ctx.terrain_origin[0] + ctx.terrain_spacing[0] * (cx + 1) as f32;
    let z0 = ctx.terrain_origin[1] + ctx.terrain_spacing[1] * cz as f32;
    let z1 = ctx.terrain_origin[1] + ctx.terrain_spacing[1] * (cz + 1) as f32;
    [f64::from(x0), f64::from(x1), f64::from(z0), f64::from(z1)]
}

fn audit_cell_heights(
    ctx: &GpuAuditContext<'_>,
    cx: usize,
    cz: usize,
) -> Result<[Iv; 4], Uncertifiable> {
    let raw = crate::terrain::masked_height::cell_corners(ctx.heights, ctx.terrain_width, cx, cz);
    let mut out = [Iv::p(0.0); 4];
    for k in 0..4 {
        out[k] = wgsl_mul(
            Iv::p(f64::from(raw[k])),
            Iv::p(f64::from(ctx.height_exaggeration)),
        )?;
    }
    Ok(out)
}

fn audit_cell_gap(
    ctx: &GpuAuditContext<'_>,
    ray_origin: [f32; 3],
    ray_direction: [f32; 3],
    cx: usize,
    cz: usize,
    t: Iv,
) -> Result<Iv, Uncertifiable> {
    let bounds = audit_cell_bounds(ctx, cx, cz);
    let h = audit_cell_heights(ctx, cx, cz)?;
    let mut p = [Iv::p(0.0); 3];
    for k in 0..3 {
        p[k] = Iv::p(f64::from(ray_origin[k])).add(Iv::p(f64::from(ray_direction[k])).mul(t)?)?;
    }
    let u = p[0]
        .sub(Iv::p(bounds[0]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[0])))?;
    let v = p[2]
        .sub(Iv::p(bounds[2]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[1])))?;
    let a = h[1].sub(h[0])?;
    let b = h[2].sub(h[0])?;
    let c = h[3].sub(h[1])?.sub(h[2])?.add(h[0])?;
    let height = h[0]
        .add(a.mul(u)?)?
        .add(b.mul(v)?)?
        .add(c.mul(u)?.mul(v)?)?;
    p[1].sub(height)
}

fn ray_cell_span(
    bounds: [f64; 4],
    origin: [f32; 3],
    direction: [f32; 3],
    lo: f64,
    hi: f64,
) -> Option<(f64, f64)> {
    let mut enter = lo;
    let mut exit = hi;
    for (axis, b0, b1) in [(0, bounds[0], bounds[1]), (2, bounds[2], bounds[3])] {
        let o = f64::from(origin[axis]);
        let d = f64::from(direction[axis]);
        if d == 0.0 {
            return_if!(o < b0 || o > b1 => None);
        } else {
            let mut a = (b0 - o) / d;
            let mut b = (b1 - o) / d;
            apply_if!(a > b => std::mem::swap(&mut a, &mut b));
            enter = enter.max(a);
            exit = exit.min(b);
        }
    }
    (enter <= exit).then_some((enter, exit))
}

fn classify_cell_segment(
    ctx: &GpuAuditContext<'_>,
    origin: [f32; 3],
    direction: [f32; 3],
    cell: (usize, usize),
    lo: f64,
    hi: f64,
) -> Result<AuditRayBranch, Uncertifiable> {
    let mid = lo * 0.5 + hi * 0.5;
    let d0 = audit_cell_gap(ctx, origin, direction, cell.0, cell.1, Iv::p(lo))?;
    let dm = audit_cell_gap(ctx, origin, direction, cell.0, cell.1, Iv::p(mid))?;
    let d1 = audit_cell_gap(ctx, origin, direction, cell.0, cell.1, Iv::p(hi))?;
    return_if!(d0.hi < 0.0 || dm.hi < 0.0 || d1.hi < 0.0 => Ok(AuditRayBranch::Occluded));
    // Bernstein control intervals enclose the exact quadratic over [lo,hi].
    let b1 = Iv::p(2.0).mul(dm)?.sub(Iv::p(0.5).mul(d0.add(d1)?)?)?;
    return_if!(d0.lo > 0.0 && b1.lo > 0.0 && d1.lo > 0.0 => Ok(AuditRayBranch::Clear));
    // Refine only when arithmetic evidence demands it.  The stop condition is
    // f64 representability, not an invented iteration or tolerance limit.
    reject_if!(mid == lo || mid == hi => Uncertifiable::UnresolvedRoot);
    let left = classify_cell_segment(ctx, origin, direction, cell, lo, mid)?;
    return_if!(left == AuditRayBranch::Occluded => Ok(left));
    classify_cell_segment(ctx, origin, direction, cell, mid, hi)
}

fn classify_audit_ray(
    ctx: &GpuAuditContext<'_>,
    origin: [f32; 3],
    direction: [f32; 3],
    lo: f64,
    hi: f64,
    skip_cell: Option<(usize, usize)>,
) -> Result<AuditRayBranch, Uncertifiable> {
    let mut result = AuditRayBranch::Clear;
    for cz in 0..ctx.terrain_height - 1 {
        for cx in 0..ctx.terrain_width - 1 {
            continue_if!(skip_cell == Some((cx, cz)));
            let_or! {
                Some((a, b)) = ray_cell_span(audit_cell_bounds(ctx, cx, cz), origin, direction, lo, hi) =>
                    continue,
            }
            if a < b {
                let branch = classify_cell_segment(ctx, origin, direction, (cx, cz), a, b)?;
                return_if!(branch == AuditRayBranch::Occluded => Ok(branch));
                result = branch;
            }
        }
    }
    Ok(result)
}

fn validate_camera_first_hit(
    ctx: &GpuAuditContext<'_>,
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
) -> Result<(), Uncertifiable> {
    reject_if!(audit.camera_ray[3].to_bits() != 1.0_f32.to_bits() => Uncertifiable::Camera);
    let direction = [0, 1, 2].map(|i| audit.camera_ray[i]);
    let hit = [0, 1, 2].map(|i| audit.camera_hit[i]);
    let hit_t = audit.camera_hit[3];
    reject_if! {
        !direction.into_iter().all(ordinary_f32)
            || !hit.into_iter().all(ordinary_f32)
            || !ordinary_f32(hit_t)
            || hit_t <= ctx.ray_tmin
            || hit_t >= ctx.ray_tmax => Uncertifiable::Camera,
    }
    // Bind the replay uniforms to the camera used by the ideal-real support
    // proof. Signed zero is safely interchangeable for the subtraction; all
    // other values must have the exact host-uploaded f32 bit pattern, and the
    // original f64 value must lie in that result's permitted neighborhood.
    for k in 0..3 {
        let projected = event.camera.origin[k] as f32;
        let uploaded = ctx.provenance.camera.origin[k] as f32;
        let safely_equal =
            projected.to_bits() == uploaded.to_bits() || (projected == 0.0 && uploaded == 0.0);
        let upload_cell = f32_rounding_cell(uploaded)?;
        reject_if!(!safely_equal
            || event.camera.origin[k] < upload_cell.lo
            || event.camera.origin[k] > upload_cell.hi => Uncertifiable::Camera);
    }
    // Bind the uploaded receiver back to the certified ideal root box. The
    // stored upload error must contain the complete ideal interval, and the
    // f32 rounding neighborhood must intersect it; otherwise a same-cell but
    // different receiver could inherit this event's certificate.
    for k in 0..3 {
        let uploaded = f64::from(event.record.receiver[k]);
        let error = event.absolute_error[k];
        let permitted = Iv::p(uploaded).expanded(error);
        let ideal = event.receiver_xyz[k];
        let upload_cell = f32_rounding_cell(event.record.receiver[k])?;
        reject_if!(ideal.lo < permitted.lo
            || ideal.hi > permitted.hi
            || ideal.hi < upload_cell.lo
            || ideal.lo > upload_cell.hi => Uncertifiable::Camera);
    }
    // `validate_inverse_camera_mapping` runs before this guard and replays
    // `inv_cam_ray` from the captured jitter, projection, basis, and f32
    // operations.  Do not substitute `normalize(receiver-camera_origin)`:
    // the inverse mapping deliberately accepts the actual f32 pixel ray,
    // which can differ from that ideal geometric direction near nadir.
    let (cx, cz) = event.receiver_cell;
    reject_if!(cx >= ctx.terrain_width - 1 || cz >= ctx.terrain_height - 1 => Uncertifiable::Camera);
    let [x0, x1, z0, z1] = audit_cell_bounds(ctx, cx, cz);
    let hx = f64::from(hit[0]);
    let hz = f64::from(hit[2]);
    let [ix0, ix1, iz0, iz1] = event.receiver_cell_world;
    reject_if! {
        !(hx > x0
            && hx < x1
            && hz > z0
            && hz < z1
            && hx > ix0.hi
            && hx < ix1.lo
            && hz > iz0.hi
            && hz < iz1.lo) => Uncertifiable::Camera,
    }
    // The reported hit point must be a possible result of the shader's f32
    // origin + direction*t evaluation. WGSL may contract this expression, so
    // enclose both the separately rounded multiply/add and the one-ulp cell
    // around an IEEE fused multiply-add of the same captured f32 operands.
    // A binary64 interval of the three-term exact FMA can manufacture a
    // cross-zero halo on cancellation; `mul_add` gives the correctly rounded
    // f32 fused operation directly, and the cell retains the permitted
    // rounding direction without introducing a synthetic rejection.
    for k in 0..3 {
        let origin_f32 = ctx.provenance.camera.origin[k] as f32;
        let separate = f32_separate_mad_cell(direction[k], hit_t, origin_f32)?;
        let fused = f32_rounding_cell(direction[k].mul_add(hit_t, origin_f32))?;
        let possible = iv_hull(separate, fused);
        reject_if!(!iv_contains(possible, hit[k]) => Uncertifiable::Camera);
    }
    // `terrain_leaf_intersect` chooses an f32 quadratic root and then forms
    // the reported point. That point is not reprojected onto the bilinear
    // patch, so either side of the true root can be returned after f32
    // rounding. Bracket the crossing with the exact adjacent f32 values on
    // both sides of the reported t; these are operation-defined endpoints,
    // not a tolerance.
    let root_lower = f32_next_down(hit_t);
    let root_upper = f32_next_up(hit_t);
    if !ordinary_f32(root_lower)
        || !ordinary_f32(root_upper)
        || root_lower >= hit_t
        || root_upper <= hit_t
        || root_lower <= ctx.ray_tmin
        || root_upper >= ctx.ray_tmax
    {
        return Err(Uncertifiable::FirstHit);
    }
    let span = ray_cell_span(
        audit_cell_bounds(ctx, cx, cz),
        ctx.provenance.camera.origin.map(|v| v as f32),
        direction,
        f64::from(ctx.ray_tmin),
        f64::from(ctx.ray_tmax),
    )
    .ok_or(Uncertifiable::FirstHit)?;
    if span.0 >= f64::from(root_lower) || f64::from(root_upper) >= span.1 {
        return Err(Uncertifiable::FirstHit);
    }
    if classify_audit_ray(
        ctx,
        ctx.provenance.camera.origin.map(|v| v as f32),
        direction,
        f64::from(ctx.ray_tmin),
        span.0,
        Some((cx, cz)),
    )? != AuditRayBranch::Clear
    {
        return Err(Uncertifiable::FirstHit);
    }
    let camera_origin = ctx.provenance.camera.origin.map(|v| v as f32);
    let entry_gap = audit_cell_gap(ctx, camera_origin, direction, cx, cz, Iv::p(span.0))?;
    reject_if!(entry_gap.lo <= 0.0 => Uncertifiable::FirstHit);
    // Prove a strictly descending crossing throughout the accepted part of
    // this bilinear cell. This excludes a hidden earlier root in the cell.
    let bounds = audit_cell_bounds(ctx, cx, cz);
    let h = audit_cell_heights(ctx, cx, cz)?;
    let t = Iv::bounds(span.0, span.1);
    let x = Iv::p(ctx.provenance.camera.origin[0]).add(Iv::p(f64::from(direction[0])).mul(t)?)?;
    let z = Iv::p(ctx.provenance.camera.origin[2]).add(Iv::p(f64::from(direction[2])).mul(t)?)?;
    let u = x
        .sub(Iv::p(bounds[0]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[0])))?;
    let v = z
        .sub(Iv::p(bounds[2]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[1])))?;
    let du = Iv::p(f64::from(direction[0]) / f64::from(ctx.terrain_spacing[0]));
    let dv = Iv::p(f64::from(direction[2]) / f64::from(ctx.terrain_spacing[1]));
    let a = h[1].sub(h[0])?;
    let b = h[2].sub(h[0])?;
    let c = h[3].sub(h[1])?.sub(h[2])?.add(h[0])?;
    let dh = a
        .mul(du)?
        .add(b.mul(dv)?)?
        .add(c.mul(du.mul(v)?.add(dv.mul(u)?)?)?)?;
    let slope = Iv::p(f64::from(direction[1])).sub(dh)?;
    reject_if!(slope.hi >= 0.0 => Uncertifiable::FirstHit);
    repeat_calls! { bind [function audit_cell_gap; then (?)];
        root_lower_gap => (ctx, camera_origin, direction, cx, cz, Iv::p(f64::from(root_lower))),
        root_upper_gap => (ctx, camera_origin, direction, cx, cz, Iv::p(f64::from(root_upper))),
    };
    // A positive entry gap, a strictly negative slope over the entire cell,
    // and opposite signs at the exact-adjacent f32 bracket prove one and only
    // one physical crossing in this receiver cell. The preceding-cell proof
    // above then makes it the actual camera first hit.
    reject_if!(root_lower_gap.lo <= 0.0 || root_upper_gap.hi >= 0.0 => Uncertifiable::FirstHit);
    // The actual camera hit is only a guard: shader radiance and normal-offset
    // IBL are evaluated from the separately certified uploaded receiver below.
    // f32 inverse-camera reconstruction need not return to that exact point,
    // but its entire one-ULP root bracket must stay in the certified cell. A
    // cross-cell result could take a different camera support branch and is
    // rejected; a same-cell displacement is recorded by the inverse-mapping
    // audit and cannot alter this guard-only branch.
    let rp = try_components(|k| f32_rounding_cell(event.record.receiver[k]))?;
    let root_time = Iv::bounds(f64::from(root_lower), f64::from(root_upper));
    let root_position = [0, 1, 2].map(|k| {
        Iv::p(ctx.provenance.camera.origin[k]).add(Iv::p(f64::from(direction[k])).mul(root_time)?)
    });
    let root_position = [root_position[0]?, root_position[1]?, root_position[2]?];
    let [ix0, ix1, iz0, iz1] = event.receiver_cell_world;
    reject_if! {
        root_position[0].lo <= ix0.hi
            || root_position[0].hi >= ix1.lo
            || root_position[2].lo <= iz0.hi
            || root_position[2].hi >= iz1.lo => Uncertifiable::FirstHit,
    }
    let ru = rp[0]
        .sub(Iv::p(bounds[0]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[0])))?;
    let rv = rp[2]
        .sub(Iv::p(bounds[2]))?
        .div(Iv::p(f64::from(ctx.terrain_spacing[1])))?;
    let rh = h[0]
        .add(a.mul(ru)?)?
        .add(b.mul(rv)?)?
        .add(c.mul(ru)?.mul(rv)?)?;
    let receiver_residual = rp[1].sub(rh)?;
    reject_if!(receiver_residual.lo > 0.0 || receiver_residual.hi < 0.0 => Uncertifiable::FirstHit);
    Ok(())
}

fn srgb_f64(c: f64) -> f64 {
    select_value!(c <= 0.0031308 =>
        12.92 * c; otherwise 1.055 * c.max(1e-8).powf(1.0 / 2.4) - 0.055)
}

fn pixel_loss_f64(
    linear: [f32; 3],
    target: [f32; 3],
    exposure: f32,
    struct_weight: f32,
) -> Result<f64, Uncertifiable> {
    let mut diff = [0.0; 3];
    for k in 0..3 {
        let x = f64::from(linear[k]) * f64::from(exposure);
        let tm = x / (1.0 + x);
        diff[k] = srgb_f64(tm) - srgb_f64(f64::from(target[k]));
    }
    let ld = 0.2126 * diff[0] + 0.7152 * diff[1] + 0.0722 * diff[2];
    let value = diff.iter().map(|v| v * v).sum::<f64>() / 3.0 + f64::from(struct_weight) * ld * ld;
    result_if!(value.is_finite() => value, Uncertifiable::UnresolvedRoot)
}

fn outward_abs_difference(a: f64, b: f64) -> Result<f64, Uncertifiable> {
    let value = (a - b).abs();
    result_if!(value.is_finite() => up(value), Uncertifiable::UnresolvedRoot)
}

/// A conservative bound on the difference between any values admitted by two
/// finite intervals. This records f32 input movement without pretending that
/// it is a rounding bound on the separately uploaded edge weight.
fn outward_interval_difference(a: Iv, b: Iv) -> Result<f64, Uncertifiable> {
    reject_if!(!a.lo.is_finite() || !a.hi.is_finite() || !b.lo.is_finite() || !b.hi.is_finite() =>
        Uncertifiable::UnresolvedRoot);
    let difference = [
        (a.lo - b.lo).abs(),
        (a.lo - b.hi).abs(),
        (a.hi - b.lo).abs(),
        (a.hi - b.hi).abs(),
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);
    result_if!(difference.is_finite() => up(difference), Uncertifiable::UnresolvedRoot)
}

fn iv_contains(iv: Iv, value: f32) -> bool {
    let value = f64::from(value);
    value >= iv.lo && value <= iv.hi
}

fn f32_ulp(v: f32) -> Result<f64, Uncertifiable> {
    reject_if!(!ordinary_f32(v) => Uncertifiable::UnresolvedRoot);
    let center = f64::from(v);
    Ok((center - f64::from(f32_next_down(v)))
        .abs()
        .max((f64::from(f32_next_up(v)) - center).abs()))
}

fn max_endpoint_ulp(lo: f32, hi: f32) -> Result<f64, Uncertifiable> {
    reject_if!(!ordinary_f32(lo) || !ordinary_f32(hi) => Uncertifiable::UnresolvedRoot);
    Ok(f32_ulp(lo)?.max(f32_ulp(hi)?))
}

/// Enclose a correctly-rounded f32 result when WGSL leaves the rounding
/// direction unspecified. The adjacent representable value on each side is
/// included; subnormal/non-finite endpoints reject the audit.
fn wgsl_correct_result(exact: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(!exact.lo.is_finite() || !exact.hi.is_finite() || exact.lo > exact.hi =>
        Uncertifiable::UnresolvedRoot);
    // A singleton real result that is itself an ordinary f32 is exact under
    // every permitted rounding direction. Preserve that fact rather than
    // widening an identity such as `x * 1.0` into adjacent values, which can
    // create a synthetic cross-zero subtraction in the audited mean-image
    // reconstruction.
    if exact.lo == exact.hi {
        let rounded = exact.lo as f32;
        if ordinary_f32(rounded) && f64::from(rounded).to_bits() == exact.lo.to_bits() {
            return Ok(Iv::p(exact.lo));
        }
    }
    let lo = exact.lo as f32;
    let hi = exact.hi as f32;
    reject_if!(!lo.is_finite() || !hi.is_finite() => Uncertifiable::UnresolvedRoot);
    return_if!(exact.lo == 0.0 && exact.hi == 0.0 => Ok(Iv::p(0.0)));
    let min_normal = f64::from(f32::MIN_POSITIVE);
    // Intermediate source expressions may legitimately cancel through zero
    // (the Frisvad basis has exactly that shape for an upright normal).  A
    // real interval can represent zero and the surrounding normal outcomes;
    // rejecting it would turn a documented rounding alternative into a false
    // proof failure.  Subnormal endpoints are widened only to the adjacent
    // normal/zero cell.  Final audited values still require `ordinary_f32`.
    let lower = f64::from(f32_next_down(lo));
    let upper = f64::from(f32_next_up(hi));
    let result = Iv {
        lo: if lower != 0.0 && lower.abs() < min_normal {
            select_value!(lower < 0.0 => -min_normal; otherwise 0.0)
        } else {
            lower
        },
        hi: if upper != 0.0 && upper.abs() < min_normal {
            select_value!(upper > 0.0 => min_normal; otherwise 0.0)
        } else {
            upper
        },
    };
    reject_if!(result.lo > result.hi || !result.lo.is_finite() || !result.hi.is_finite() =>
        Uncertifiable::UnresolvedRoot);
    Ok(result)
}

fn wgsl_add(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    // Every finite f32 pair has an exactly representable f64 sum (including
    // cancellation), so a point-pair needs no host outward-rounding halo
    // before the WGSL rounding enclosure is applied.
    let exact = select_value!(a.lo == a.hi && b.lo == b.hi =>
        Iv::p(a.lo + b.lo); otherwise a.add(b)?);
    wgsl_correct_result(exact)
}
fn wgsl_sub(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    let exact = select_value!(a.lo == a.hi && b.lo == b.hi =>
        Iv::p(a.lo - b.lo); otherwise a.sub(b)?);
    wgsl_correct_result(exact)
}
fn wgsl_mul(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    // A binary32 product has at most 48 significand bits, all of which fit
    // in binary64; preserve the exact point product before modelling its
    // subsequent f32 rounding.
    let exact = select_value!(a.lo == a.hi && b.lo == b.hi =>
        Iv::p(a.lo * b.lo); otherwise a.mul(b)?);
    wgsl_correct_result(exact)
}
fn wgsl_div(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    // WGSL specifies the 2.5-ULP division bound only for a finite,
    // sign-stable divisor whose magnitude is in [2^-126, 2^126].  A finite
    // source input outside that domain is not a numerical certificate: reject
    // the event rather than treating the host quotient as a bounded replay.
    let min_divisor = f64::from(f32::MIN_POSITIVE);
    let max_divisor = 2.0_f64.powi(126);
    let negative_domain = b.hi <= -min_divisor && b.lo >= -max_divisor;
    let positive_domain = b.lo >= min_divisor && b.hi <= max_divisor;
    reject_if!(!(b.lo.is_finite() && b.hi.is_finite() && (negative_domain || positive_domain)) =>
        Uncertifiable::UnresolvedRoot);
    let rounded = wgsl_correct_result(a.div(b)?)?;
    // IEEE-754 division of an exact zero numerator by a finite nonzero
    // denominator is exactly signed zero.  The interval represents real
    // values, so its sign is immaterial; do not manufacture a subnormal
    // cross-zero range by applying the generic operation allowance below.
    if rounded.lo == 0.0 && rounded.hi == 0.0 {
        return Ok(Iv::p(0.0));
    }
    let lo = rounded.lo as f32;
    let hi = rounded.hi as f32;
    let radius = 2.5 * f32_ulp(lo)?.max(f32_ulp(hi)?);
    Ok(rounded.expanded(radius))
}

/// Enclose WGSL inverseSqrt.  The correctly-rounded neighborhood accounts
/// for the unspecified rounding direction of the reference result, then the
/// documented 2-ULP built-in allowance is applied at the finite normal
/// endpoint scale.  This intentionally over-encloses a half-ULP overlap; it
/// never assumes a host transcendental result is the device result.
fn wgsl_inverse_sqrt(x: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(x.lo <= 0.0 => Uncertifiable::UnresolvedRoot);
    let exact = Iv::p(1.0).div(x.sqrt()?)?;
    let rounded = wgsl_correct_result(exact)?;
    let lo = rounded.lo as f32;
    let hi = rounded.hi as f32;
    reject_if!(!ordinary_f32(lo) || !ordinary_f32(hi) || lo <= 0.0 || hi <= 0.0 =>
        Uncertifiable::UnresolvedRoot);
    let radius = 2.0 * f32_ulp(lo)?.max(f32_ulp(hi)?);
    let result = rounded.expanded(radius);
    reject_if!(result.lo <= 0.0 || !result.lo.is_finite() || !result.hi.is_finite() =>
        Uncertifiable::UnresolvedRoot);
    Ok(result)
}

/// `sqrt` is specified in WGSL through `1 / inverseSqrt`.  Reusing that
/// documented 2-ULP allowance, instead of treating the host's sqrt as the
/// device result, keeps the source-chain replay conservative.
fn wgsl_sqrt(x: Iv) -> Result<Iv, Uncertifiable> {
    wgsl_div(Iv::p(1.0), wgsl_inverse_sqrt(x)?)
}

fn wgsl_min(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(!a.lo.is_finite() || !a.hi.is_finite() || !b.lo.is_finite() || !b.hi.is_finite() =>
        Uncertifiable::UnresolvedRoot);
    Ok(Iv::bounds(a.lo.min(b.lo), a.hi.min(b.hi)))
}

fn wgsl_max(a: Iv, b: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(!a.lo.is_finite() || !a.hi.is_finite() || !b.lo.is_finite() || !b.hi.is_finite() =>
        Uncertifiable::UnresolvedRoot);
    Ok(Iv::bounds(a.lo.max(b.lo), a.hi.max(b.hi)))
}

/// The WGSL `mix` definition is `x * (1 - a) + y * a`.  Arithmetic may be
/// reassociated or contracted, so retain both parenthesizations and a single
/// fused real expression.  The inputs are finite f32-source enclosures.
fn wgsl_mix(x: Iv, y: Iv, a: Iv) -> Result<Iv, Uncertifiable> {
    let one_minus_a = wgsl_sub(Iv::p(1.0), a)?;
    let defined = wgsl_add(wgsl_mul(x, one_minus_a)?, wgsl_mul(y, a)?)?;
    let reassociated = wgsl_add(x, wgsl_mul(a, wgsl_sub(y, x)?)?)?;
    let fused = wgsl_correct_result(x.mul(Iv::p(1.0).sub(a)?)?.add(y.mul(a)?)?)?;
    Ok(iv_hull(iv_hull(defined, reassociated), fused))
}

/// A representation-derived alternating-series enclosure for atan(x) on
/// [0, 1/5].  Machin's identity below uses only this range.  There is no
/// empirical iteration cap: termination requires the proven alternating
/// remainder to be no wider than accumulated outward f64 rounding.
fn atan_small_interval(x: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.is_finite() || !(0.0..=0.2).contains(&x) => Uncertifiable::UnresolvedRoot);
    atan_series_interval(x)
}

/// A rigorous PI enclosure from Machin's formula.  The WGSL constant is
/// separately rounded to binary32 at each use; this reference only bounds
/// the mathematical trigonometric series below.
fn pi_interval() -> Result<Iv, Uncertifiable> {
    Iv::p(16.0)
        .mul(atan_small_interval(0.2)?)?
        .sub(Iv::p(4.0).mul(atan_small_interval(1.0 / 239.0)?)?)
}

/// Positive-magnitude Taylor enclosure for sin/cos.  The alternating-tail
/// bound is used only once term magnitudes have begun to decrease; before
/// then it simply advances.  Inputs are restricted to [-pi, pi], exactly the
/// documented WGSL sin/cos accuracy domain used by `inv_edge_cosine_dir`.
fn trig_point_interval(x: f64, cosine: bool) -> Result<Iv, Uncertifiable> {
    let pi = pi_interval()?;
    reject_if!(!x.is_finite() || x < -pi.lo || x > pi.hi => Uncertifiable::UnresolvedRoot);
    let magnitude = x.abs();
    let x2 = Iv::p(magnitude).mul(Iv::p(magnitude))?;
    let mut degree = if cosine { 0_u64 } else { 1_u64 };
    let mut term = if cosine { Iv::p(1.0) } else { Iv::p(magnitude) };
    let mut sum = term;
    let mut subtract = true;
    let mut decreasing = false;
    loop {
        let d1 = degree.checked_add(1).ok_or(Uncertifiable::UnresolvedRoot)?;
        let d2 = degree.checked_add(2).ok_or(Uncertifiable::UnresolvedRoot)?;
        let next = term.mul(x2)?.div(Iv::p(d1 as f64).mul(Iv::p(d2 as f64))?)?;
        decreasing |= next.hi <= term.lo;
        let candidate = select_value!(subtract => sum.sub(next)?; otherwise sum.add(next)?);
        let d3 = d2.checked_add(1).ok_or(Uncertifiable::UnresolvedRoot)?;
        let d4 = d2.checked_add(2).ok_or(Uncertifiable::UnresolvedRoot)?;
        let omitted = next.mul(x2)?.div(Iv::p(d3 as f64).mul(Iv::p(d4 as f64))?)?;
        let tail = omitted.abs().hi;
        let width = up(candidate.hi - candidate.lo);
        if decreasing && tail <= width {
            let result = candidate.expanded(tail);
            return Ok(select_value!(cosine || x >= 0.0 => result; otherwise result.neg()));
        }
        reject_if!(next == term || candidate == sum => Uncertifiable::UnresolvedRoot);
        degree = d2;
        term = next;
        sum = candidate;
        subtract = !subtract;
    }
}

fn trig_interval(x: Iv, cosine: bool) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.lo.is_finite() || !x.hi.is_finite() || x.lo > x.hi => Uncertifiable::UnresolvedRoot);
    let endpoints = iv_hull(
        trig_point_interval(x.lo, cosine)?,
        trig_point_interval(x.hi, cosine)?,
    );
    // Both sin and cos are globally 1-Lipschitz.  This enclosure remains
    // valid even if the tiny operation interval happens to straddle an
    // extremum, without using host libm as a mathematical oracle.
    let radius = up(x.hi - x.lo);
    Ok(endpoints.expanded(radius))
}

/// WGSL §15.7 gives sin/cos absolute error <= 2^-11 for [-pi, pi].
fn wgsl_trig(x: Iv, cosine: bool) -> Result<Iv, Uncertifiable> {
    let raw = trig_interval(x, cosine)?;
    let error = 0.000_488_281_25_f64; // exactly 2^-11
    Ok(raw.expanded(error))
}

fn wgsl_sin(x: Iv) -> Result<Iv, Uncertifiable> {
    wgsl_trig(x, false)
}

fn wgsl_cos(x: Iv) -> Result<Iv, Uncertifiable> {
    wgsl_trig(x, true)
}

/// Alternating Taylor enclosure for atan on [0, 2/3].  Its term magnitudes
/// decrease from the first term, so the first omitted term bounds the
/// remainder.  This is used by the equirectangular environment-map proof,
/// not by host libm.
fn atan_series_interval(x: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.is_finite() || !(0.0..=(2.0 / 3.0)).contains(&x) => Uncertifiable::UnresolvedRoot);
    return_if!(x == 0.0 => Ok(Iv::p(0.0)));
    let x2 = Iv::p(x).mul(Iv::p(x))?;
    let mut degree = 1_u64;
    let mut term = Iv::p(x);
    let mut sum = term;
    let mut subtract = true;
    loop {
        let next_degree = degree.checked_add(2).ok_or(Uncertifiable::UnresolvedRoot)?;
        let next = term
            .mul(x2)?
            .mul(Iv::p(degree as f64))?
            .div(Iv::p(next_degree as f64))?;
        let candidate = select_value!(subtract => sum.sub(next)?; otherwise sum.add(next)?);
        let omitted_degree = next_degree
            .checked_add(2)
            .ok_or(Uncertifiable::UnresolvedRoot)?;
        let omitted = next
            .mul(x2)?
            .mul(Iv::p(next_degree as f64))?
            .div(Iv::p(omitted_degree as f64))?;
        let tail = omitted.abs().hi;
        let width = up(candidate.hi - candidate.lo);
        return_if!(tail <= width => Ok(candidate.expanded(tail)));
        reject_if!(next == term || candidate == sum => Uncertifiable::UnresolvedRoot);
        degree = next_degree;
        term = next;
        sum = candidate;
        subtract = !subtract;
    }
}

fn atan_point_interval(x: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.is_finite() || x.abs() > 1.0 => Uncertifiable::UnresolvedRoot);
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let magnitude = x.abs();
    let positive = if magnitude <= 0.2 {
        atan_series_interval(magnitude)?
    } else {
        // atan(r) = pi/4 + atan((r-1)/(r+1)), with the latter magnitude
        // <= 2/3 for r in [1/5, 1].
        let reduced = (magnitude - 1.0) / (magnitude + 1.0);
        let pi_quarter = pi_interval()?.div(Iv::p(4.0))?;
        pi_quarter.add(atan_series_interval(reduced.abs())?.neg())?
    };
    Ok(if sign < 0.0 { positive.neg() } else { positive })
}

fn atan_interval(x: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.lo.is_finite() || !x.hi.is_finite() || x.lo < -1.0 || x.hi > 1.0 =>
        Uncertifiable::UnresolvedRoot);
    let endpoints = iv_hull(atan_point_interval(x.lo)?, atan_point_interval(x.hi)?);
    let radius = up(x.hi - x.lo);
    Ok(endpoints.expanded(radius))
}

/// Mathematical atan2 enclosure with explicit quadrant and ratio separation.
/// A component/ratio boundary that cannot be proven chooses no texel; the
/// audit rejects rather than guessing an equirectangular seam side.
fn rigorous_atan2(y: Iv, x: Iv) -> Result<Iv, Uncertifiable> {
    let sx = x.sign().ok_or(Uncertifiable::UnresolvedRoot)?;
    let sy = y.sign().ok_or(Uncertifiable::UnresolvedRoot)?;
    let ax = x.abs();
    let ay = y.abs();
    let pi = pi_interval()?;
    if ay.hi <= ax.lo {
        let base = atan_interval(y.div(x)?)?;
        select_value! { sx > 0 => Ok(base), sy > 0 => pi.add(base); otherwise pi.neg().add(base) }
    } else if ay.lo > ax.hi {
        let base = atan_interval(x.div(y)?)?;
        let half_pi = pi.div(Iv::p(2.0))?;
        select_value!(sy > 0 => half_pi.sub(base); otherwise half_pi.neg().sub(base))
    } else {
        Err(Uncertifiable::UnresolvedRoot)
    }
}

fn wgsl_atan2(y: Iv, x: Iv) -> Result<Iv, Uncertifiable> {
    // WGSL specifies the 4096-ULP atan2 bound only for a normal finite y and
    // an x magnitude in its normal range.  Enforce that domain explicitly.
    let min_normal = f64::from(f32::MIN_POSITIVE);
    reject_if! {
        y.lo.abs().min(y.hi.abs()) < min_normal
            || x.lo.abs().min(x.hi.abs()) < min_normal
            || x.abs().hi > f64::from(f32::MAX) => Uncertifiable::UnresolvedRoot,
    }
    let raw = rigorous_atan2(y, x)?;
    let lo = raw.lo as f32;
    let hi = raw.hi as f32;
    let error = 4096.0 * max_endpoint_ulp(lo, hi)?;
    Ok(raw.expanded(error))
}

fn wgsl_acos(x: Iv) -> Result<Iv, Uncertifiable> {
    let clamped = wgsl_clamp(x, -1.0, 1.0)?;
    let one_minus_square = Iv::p(1.0).sub(clamped.mul(clamped)?)?;
    reject_if!(one_minus_square.lo <= 0.0 => Uncertifiable::UnresolvedRoot);
    let raw = rigorous_atan2(one_minus_square.sqrt()?, clamped)?;
    let lo = raw.lo as f32;
    let hi = raw.hi as f32;
    // WGSL §15.7 gives acos a 6.77e-5 absolute allowance or the inherited
    // atan2/sqrt path allowance, whichever is larger.
    let inherited = 4096.0 * max_endpoint_ulp(lo, hi)?;
    let error = 6.77e-5_f64.max(inherited);
    Ok(raw.expanded(error))
}

/// Evaluate components from x to z, stopping at the first uncertain result.
fn try_components<T>(
    component: impl Fn(usize) -> Result<T, Uncertifiable>,
) -> Result<[T; 3], Uncertifiable> {
    Ok([component(0)?, component(1)?, component(2)?])
}

/// Cover both association orders allowed for a three-term sum.
fn wgsl_sum3([x, y, z]: [Iv; 3]) -> Result<Iv, Uncertifiable> {
    let left = wgsl_add(wgsl_add(x, y)?, z)?;
    let right = wgsl_add(x, wgsl_add(y, z)?)?;
    Ok(iv_hull(left, right))
}

fn wgsl_dot3(a: [Iv; 3], b: [Iv; 3]) -> Result<Iv, Uncertifiable> {
    let sum = wgsl_sum3(try_components(|k| wgsl_mul(a[k], b[k]))?)?;
    let contracted =
        wgsl_correct_result(a[0].mul(b[0])?.add(a[1].mul(b[1])?)?.add(a[2].mul(b[2])?)?)?;
    Ok(iv_hull(sum, contracted))
}

fn wgsl_cross3(a: [Iv; 3], b: [Iv; 3]) -> Result<[Iv; 3], Uncertifiable> {
    Ok([
        wgsl_sub(wgsl_mul(a[1], b[2])?, wgsl_mul(a[2], b[1])?)?,
        wgsl_sub(wgsl_mul(a[2], b[0])?, wgsl_mul(a[0], b[2])?)?,
        wgsl_sub(wgsl_mul(a[0], b[1])?, wgsl_mul(a[1], b[0])?)?,
    ])
}

fn wgsl_normalize3(v: [Iv; 3]) -> Result<[Iv; 3], Uncertifiable> {
    let dot = wgsl_dot3(v, v)?;
    reject_if!(dot.lo <= 0.0 => Uncertifiable::UnresolvedRoot);
    let inverse_length = wgsl_inverse_sqrt(dot)?;
    let length = wgsl_div(Iv::p(1.0), inverse_length)?;
    reject_if!(length.lo <= 0.0 => Uncertifiable::UnresolvedRoot);
    try_components(|k| wgsl_div(v[k], length))
}

fn exact_u32_f32(v: u32) -> Result<Iv, Uncertifiable> {
    let f = v as f32;
    reject_if!(f as u32 != v => Uncertifiable::Camera);
    Ok(Iv::p(f64::from(f)))
}

/// Transform a camera or cosine sample into the world basis. Compute all
/// three enclosed coordinates before normalizing, in the shader's sum order.
fn wgsl_world_direction(
    local: [Iv; 3],
    x: [Iv; 3],
    y: [Iv; 3],
    z: [Iv; 3],
) -> Result<[Iv; 3], Uncertifiable> {
    let world = [0, 1, 2].map(|k| {
        wgsl_add(
            wgsl_add(wgsl_mul(local[0], x[k])?, wgsl_mul(local[1], y[k])?)?,
            wgsl_mul(local[2], z[k])?,
        )
    });
    wgsl_normalize3([world[0]?, world[1]?, world[2]?])
}

fn projected_jitter(offset: Iv, size: Iv, pixel: Iv) -> Result<Iv, Uncertifiable> {
    let scaled = wgsl_mul(wgsl_mul(offset, Iv::p(0.5))?, size)?;
    wgsl_sub(scaled, wgsl_add(pixel, Iv::p(0.5))?)
}

fn absolute_jitter(jitter: f32, interval: Iv) -> Result<Iv, Uncertifiable> {
    if jitter > 0.0 {
        Ok(interval)
    } else if jitter < 0.0 {
        Ok(interval.neg())
    } else {
        Err(Uncertifiable::Density)
    }
}

fn tent_pdf(absolute: Iv) -> Result<Iv, Uncertifiable> {
    let doubled = wgsl_mul(Iv::p(2.0), absolute)?;
    wgsl_mul(Iv::p(2.0), wgsl_sub(Iv::p(1.0), doubled)?)
}

fn replay_ndc(pixel: Iv, jitter: Iv, size: Iv, flip_y: bool) -> Result<Iv, Uncertifiable> {
    let center = wgsl_add(wgsl_add(pixel, Iv::p(0.5))?, jitter)?;
    let fraction = wgsl_div(center, size)?;
    let value = if flip_y { wgsl_sub(Iv::p(1.0), fraction)? } else { fraction };
    wgsl_sub(wgsl_mul(value, Iv::p(2.0))?, Iv::p(1.0))
}

/// Re-evaluate the shader's captured receiver-to-pixel projection and the
/// corresponding `inv_cam_ray` entirely with WGSL operation enclosures.
fn validate_inverse_camera_mapping(
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
) -> Result<[f64; 2], Uncertifiable> {
    let p = event.record.receiver.map(|v| Iv::p(f64::from(v)));
    let basis = |v: [f32; 4]| [0, 1, 2].map(|k| Iv::p(f64::from(v[k])));
    let o = basis(audit.camera_origin);
    let right = basis(audit.camera_right);
    let up = basis(audit.camera_up);
    let forward = basis(audit.camera_forward);
    let delta = try_components(|k| wgsl_sub(p[k], o[k]))?;
    let up_cross_forward = wgsl_cross3(up, forward)?;
    let determinant = wgsl_dot3(right, up_cross_forward)?;
    reject_if!(determinant.sign().is_none() => Uncertifiable::Camera);
    let x = wgsl_dot3(delta, up_cross_forward)?;
    let y = wgsl_dot3(delta, wgsl_cross3(forward, right)?)?;
    let z = wgsl_dot3(delta, wgsl_cross3(right, up)?)?;
    let depth = wgsl_div(z, determinant)?;
    reject_if!(depth.lo <= 0.0 => Uncertifiable::Camera);
    let half_h = Iv::p(f64::from(audit.camera_projection[2]));
    let half_w = Iv::p(f64::from(audit.camera_projection[3]));
    let ndc_x = wgsl_div(wgsl_div(x, z)?, half_w)?;
    let ndc_y = wgsl_div(wgsl_div(y, z)?, half_h)?;
    let width = exact_u32_f32(audit.camera_dimensions[0])?;
    let height = exact_u32_f32(audit.camera_dimensions[1])?;
    let pixel_x = exact_u32_f32(audit.camera_dimensions[2])?;
    let pixel_y = exact_u32_f32(audit.camera_dimensions[3])?;
    let jx = projected_jitter(wgsl_add(ndc_x, Iv::p(1.0))?, width, pixel_x)?;
    let jy = projected_jitter(wgsl_sub(Iv::p(1.0), ndc_y)?, height, pixel_y)?;
    let actual_jx = audit.camera_projection[0];
    let actual_jy = audit.camera_projection[1];
    let ideal_jx = event.camera_proposal.jitter_x;
    let ideal_jy = event.camera_proposal.jitter_y;
    reject_if! {
        !iv_contains(jx, actual_jx)
            || !iv_contains(jy, actual_jy)
            || jx.lo <= -0.5
            || jx.hi >= 0.5
            || jy.lo <= -0.5
            || jy.hi >= 0.5
            || jx.sign().is_none()
            || jy.sign().is_none()
            || ideal_jx.sign().is_none()
            || ideal_jy.sign().is_none()
            || jx.sign() != ideal_jx.sign()
            || jy.sign() != ideal_jy.sign() => Uncertifiable::Density,
    }

    let actual_x = Iv::p(f64::from(actual_jx));
    let actual_y = Iv::p(f64::from(actual_jy));
    let abs_x = absolute_jitter(actual_jx, actual_x)?;
    let abs_y = absolute_jitter(actual_jy, actual_y)?;
    let pdf_x = tent_pdf(abs_x)?;
    let pdf_y = tent_pdf(abs_y)?;
    reject_if! {
        pdf_x.lo <= 0.0
            || pdf_y.lo <= 0.0
            || event.camera_proposal.tent_pdf_x.lo <= 0.0
            || event.camera_proposal.tent_pdf_y.lo <= 0.0
            || event.camera_proposal.jacobian.lo <= 0.0
            || event.camera_proposal.density.lo <= 0.0 => Uncertifiable::Density,
    }

    // Replay `inv_cam_ray` with the captured jitter and projection operands.
    let ndc_x = replay_ndc(pixel_x, actual_x, width, false)?;
    let ndc_y = replay_ndc(pixel_y, actual_y, height, true)?;
    let camera_ray = wgsl_normalize3([
        wgsl_mul(ndc_x, half_w)?,
        wgsl_mul(ndc_y, half_h)?,
        Iv::p(-1.0),
    ])?;
    let world = wgsl_world_direction(camera_ray, right, up, forward.map(Iv::neg))?;
    reject_if!(!(0..3).all(|k| iv_contains(world[k], audit.camera_ray[k])) => Uncertifiable::Camera);
    Ok([
        outward_interval_difference(actual_x, ideal_jx)?,
        outward_interval_difference(actual_y, ideal_jy)?,
    ])
}

/// Rigorous enclosure of ln(m), 1 <= m <= 2, using
/// ln(m)=2*sum(y^(2k+1)/(2k+1)), y=(m-1)/(m+1). After degree d the positive
/// remainder is bounded by 2*y^(d+2)/((d+2)*(1-y^2)). Iteration stops only
/// when that proven remainder is no wider than accumulated f64 interval
/// rounding; there is no empirical tolerance or iteration cap.
fn ln_unit_interval(m: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!m.is_finite() || !(1.0..=2.0).contains(&m) => Uncertifiable::UnresolvedRoot);
    return_if!(m == 1.0 => Ok(Iv::p(0.0)));
    let y = Iv::p(m).sub(Iv::p(1.0))?.div(Iv::p(m).add(Iv::p(1.0))?)?;
    let y2 = y.mul(y)?;
    reject_if!(y.lo < 0.0 || y2.hi >= 1.0 => Uncertifiable::UnresolvedRoot);
    let mut power = y;
    let mut sum = y;
    let mut degree = 1_u64;
    loop {
        let next_power = power.mul(y2)?;
        let next_degree = degree.checked_add(2).ok_or(Uncertifiable::UnresolvedRoot)?;
        let next_term = next_power.div(Iv::p(next_degree as f64))?;
        let next_sum = sum.add(next_term)?;
        let after_power = next_power.mul(y2)?;
        let after_degree = next_degree
            .checked_add(2)
            .ok_or(Uncertifiable::UnresolvedRoot)?;
        let tail = Iv::p(2.0)
            .mul(after_power)?
            .div(Iv::p(after_degree as f64).mul(Iv::p(1.0).sub(y2)?)?)?;
        let width = up(next_sum.hi - next_sum.lo);
        return_if!(tail.hi <= width =>
            Ok(Iv::bounds(down(2.0 * next_sum.lo), up(2.0 * next_sum.hi + tail.hi))));
        reject_if!(next_power == power || next_sum == sum => Uncertifiable::UnresolvedRoot);
        power = next_power;
        sum = next_sum;
        degree = next_degree;
    }
}

fn ln_two_interval() -> Result<Iv, Uncertifiable> {
    ln_unit_interval(2.0)
}

/// Exact bit decomposition x=m*2^e followed by the rigorous ln series above.
fn log2_point_interval(x: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.is_normal() || x <= 0.0 => Uncertifiable::UnresolvedRoot);
    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let exponent = raw_exp - 1023;
    let mantissa = f64::from_bits((bits & ((1_u64 << 52) - 1)) | (1023_u64 << 52));
    Iv::p(exponent as f64).add(ln_unit_interval(mantissa)?.div(ln_two_interval()?)?)
}

fn rigorous_log2(x: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(x.lo <= 0.0 || x.lo > x.hi => Uncertifiable::UnresolvedRoot);
    let lo = log2_point_interval(x.lo)?;
    let hi = log2_point_interval(x.hi)?;
    Ok(Iv::bounds(lo.lo, hi.hi))
}

/// Rigorous enclosure of exp(z), 0 <= z < ln(2), using its positive Taylor
/// series. After term k, the remaining term ratios are bounded by
/// z/(k+2), yielding next_term/(1-z/(k+2)). Termination is representation-
/// derived exactly as for `ln_unit_interval`.
fn exp_unit_interval(z: Iv) -> Result<Iv, Uncertifiable> {
    reject_if!(z.lo < 0.0 || z.hi >= 1.0 => Uncertifiable::UnresolvedRoot);
    let mut sum = Iv::p(1.0);
    let mut term = Iv::p(1.0);
    let mut degree = 0_u64;
    loop {
        let next_degree = degree.checked_add(1).ok_or(Uncertifiable::UnresolvedRoot)?;
        let next_term = term.mul(z)?.div(Iv::p(next_degree as f64))?;
        let next_sum = sum.add(next_term)?;
        let ratio_den = next_degree
            .checked_add(1)
            .ok_or(Uncertifiable::UnresolvedRoot)?;
        let ratio = z.div(Iv::p(ratio_den as f64))?;
        let following = next_term.mul(z)?.div(Iv::p(ratio_den as f64))?;
        let tail = following.div(Iv::p(1.0).sub(ratio)?)?;
        let width = up(next_sum.hi - next_sum.lo);
        return_if!(tail.hi <= width =>
            Ok(Iv::bounds(next_sum.lo, up(next_sum.hi + tail.hi))));
        reject_if!(next_term == term || next_sum == sum => Uncertifiable::UnresolvedRoot);
        term = next_term;
        sum = next_sum;
        degree = next_degree;
    }
}

fn exact_power_of_two(exponent: i32) -> Result<f64, Uncertifiable> {
    reject_if!(!(-1022..=1023).contains(&exponent) => Uncertifiable::UnresolvedRoot);
    Ok(f64::from_bits(((exponent + 1023) as u64) << 52))
}

fn exp2_point_interval(x: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!x.is_finite() => Uncertifiable::UnresolvedRoot);
    let n = x.floor();
    reject_if!(n < f64::from(i32::MIN) || n > f64::from(i32::MAX) => Uncertifiable::UnresolvedRoot);
    let exponent = n as i32;
    let remainder = Iv::p(x).sub(Iv::p(n))?;
    let z = remainder.mul(ln_two_interval()?)?;
    exp_unit_interval(z)?.mul(Iv::p(exact_power_of_two(exponent)?))
}

fn rigorous_exp2(x: Iv) -> Result<Iv, Uncertifiable> {
    let lo = exp2_point_interval(x.lo)?;
    let hi = exp2_point_interval(x.hi)?;
    Ok(Iv::bounds(lo.lo, hi.hi))
}

/// WGSL §15.7 allowances used here: log2 has absolute error 2^-21 on
/// [0.5,2] and otherwise 3 ULP; exp2 has (3+2*|x|) ULP. The mathematical
/// endpoint references above use no host transcendental functions.
fn wgsl_log2(x: Iv) -> Result<Iv, Uncertifiable> {
    let raw = rigorous_log2(x)?;
    let error = if x.lo >= 0.5 && x.hi <= 2.0 {
        4.768_371_582_031_25e-7_f64 // exactly 2^-21
    } else {
        let lo = raw.lo as f32;
        let hi = raw.hi as f32;
        3.0 * max_endpoint_ulp(lo, hi)?
    };
    Ok(raw.expanded(error))
}

fn wgsl_exp2(x: Iv) -> Result<Iv, Uncertifiable> {
    let raw = rigorous_exp2(x)?;
    let lo = raw.lo as f32;
    let hi = raw.hi as f32;
    let ulp = max_endpoint_ulp(lo, hi)?;
    let error = (3.0 + 2.0 * x.lo.abs().max(x.hi.abs())) * ulp;
    Ok(raw.expanded(error))
}

/// WGSL §15.7 gives `exp` the same `(3 + 2*abs(x))` ULP form used for
/// `exp2`.  Convert the mathematical reference through the rigorous ln(2)
/// and exp2 enclosures; never use host libm as the claimed device result.
fn wgsl_exp(x: Iv) -> Result<Iv, Uncertifiable> {
    let raw = rigorous_exp2(x.div(ln_two_interval()?)?)?;
    let lo = raw.lo as f32;
    let hi = raw.hi as f32;
    reject_if!(!ordinary_f32(lo) || !ordinary_f32(hi) || lo <= 0.0 || hi <= 0.0 =>
        Uncertifiable::UnresolvedRoot);
    let ulp = f32_ulp(lo)?.max(f32_ulp(hi)?);
    let error = (3.0 + 2.0 * x.lo.abs().max(x.hi.abs())) * ulp;
    Ok(raw.expanded(error))
}

fn wgsl_pow_srgb(x: Iv) -> Result<Iv, Uncertifiable> {
    let exponent = wgsl_div(Iv::p(1.0), Iv::p(f64::from(2.4_f32)))?;
    wgsl_exp2(wgsl_mul(exponent, wgsl_log2(x)?)?)
}

fn wgsl_srgb(x: Iv) -> Result<Iv, Uncertifiable> {
    let threshold = f64::from(0.0031308_f32);
    if x.hi <= threshold {
        wgsl_mul(Iv::p(f64::from(12.92_f32)), x)
    } else if x.lo > threshold {
        let floor = f64::from(1e-8_f32);
        let base = Iv::bounds(x.lo.max(floor), x.hi.max(floor));
        wgsl_sub(
            wgsl_mul(Iv::p(f64::from(1.055_f32)), wgsl_pow_srgb(base)?)?,
            Iv::p(f64::from(0.055_f32)),
        )
    } else {
        Err(Uncertifiable::UnresolvedRoot)
    }
}

fn wgsl_loss_interval(
    linear: [Iv; 3],
    target: [f32; 3],
    exposure: f32,
    struct_weight: f32,
) -> Result<Iv, Uncertifiable> {
    let mut diff = [Iv::p(0.0); 3];
    for k in 0..3 {
        let exposed = wgsl_mul(linear[k], Iv::p(f64::from(exposure)))?;
        // `tm = exposed / (1 + exposed)`; spell it directly after proving the
        // denominator interval excludes zero.
        let tm = wgsl_div(exposed, wgsl_add(Iv::p(1.0), exposed)?)?;
        diff[k] = wgsl_sub(wgsl_srgb(tm)?, wgsl_srgb(Iv::p(f64::from(target[k])))?)?;
    }
    let rgb_sum = wgsl_sum3(try_components(|k| wgsl_mul(diff[k], diff[k]))?)?;
    let mse = wgsl_div(rgb_sum, Iv::p(3.0))?;
    let lum_term = [
        wgsl_mul(Iv::p(f64::from(0.2126_f32)), diff[0])?,
        wgsl_mul(Iv::p(f64::from(0.7152_f32)), diff[1])?,
        wgsl_mul(Iv::p(f64::from(0.0722_f32)), diff[2])?,
    ];
    let lum = wgsl_sum3(lum_term)?;
    let structural = wgsl_mul(wgsl_mul(Iv::p(f64::from(struct_weight)), lum)?, lum)?;
    wgsl_add(mse, structural)
}

fn iv_width(iv: Iv) -> Result<f64, Uncertifiable> {
    let width = up(iv.hi - iv.lo);
    result_if!(width.is_finite() && width >= 0.0 => width, Uncertifiable::UnresolvedRoot)
}

fn exact_u32_as_f32(value: u32) -> Result<f32, Uncertifiable> {
    let projected = value as f32;
    reject_if!(!ordinary_f32(projected) || projected as u32 != value => Uncertifiable::UnresolvedRoot);
    Ok(projected)
}

fn wgsl_u32_to_f32(value: u32) -> Result<Iv, Uncertifiable> {
    wgsl_correct_result(Iv::p(f64::from(value)))
}

fn terrain_seed_hash_u32(value: u32) -> u32 {
    let mut x = value;
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

fn inv_seed_u32(seed: [u32; 2], pixel: u32, frame: u32) -> u32 {
    let result = terrain_seed_hash_u32(
        seed[0]
            ^ seed[1]
            ^ terrain_seed_hash_u32(pixel)
            ^ terrain_seed_hash_u32(frame.wrapping_add(1)),
    );
    select_value!(result == 0 => 0x6d2b_79f5; otherwise result)
}

fn xorshift_u32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Bind every final audit to the values actually uploaded for this selected
/// replica.  The matching preflight token prevents a later replay from
/// swapping any source UBO field while retaining a plausible downstream
/// loss/gradient tuple.
fn validate_source_snapshot(
    ctx: &GpuAuditContext<'_>,
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
) -> Result<(), Uncertifiable> {
    let env_height = exact_u32_as_f32(ctx.env_dimensions[1])?;
    reject_if!(audit.source_seed
        != [
            ctx.seed[0],
            ctx.seed[1],
            event.record.ids[1],
            event.record.ids[2],
        ]
        || audit.source_terrain
            != [
                ctx.terrain_width as u32,
                ctx.terrain_height as u32,
                ctx.terrain_flags,
                ctx.env_dimensions[0],
            ]
        || !ctx
            .light_direction
            .iter()
            .zip(audit.source_light_direction[..3].iter())
            .all(|(expected, observed)| expected.to_bits() == observed.to_bits())
        || audit.source_light_direction[3].to_bits() != 0.0_f32.to_bits()
        || !ctx
            .light_color
            .iter()
            .zip(audit.source_lighting[..3].iter())
            .all(|(expected, observed)| expected.to_bits() == observed.to_bits())
        || audit.source_lighting[3].to_bits() != ctx.turbidity_excess.to_bits()
        || audit.source_environment[0].to_bits() != ctx.env_intensity.to_bits()
        || audit.source_environment[1].to_bits() != env_height.to_bits()
        || audit.source_environment[2].to_bits() != 0.0_f32.to_bits()
        || audit.source_environment[3].to_bits() != 0.0_f32.to_bits() => Uncertifiable::InvalidInput);
    Ok(())
}

fn validate_source_omega(
    ctx: &GpuAuditContext<'_>,
    audit: &GpuAuditRecord,
) -> Result<[Iv; 3], Uncertifiable> {
    let raw = ctx.light_direction.map(|v| Iv::p(f64::from(v)));
    let mut omega = wgsl_normalize3(raw)?;
    apply_if!(audit.reservoir_provenance[1] < 3.0 => omega = wgsl_normalize3(omega)?);
    reject_if!(!(0..3).all(|k| iv_contains(omega[k], audit.sun_provenance[k])) =>
        Uncertifiable::UnresolvedRoot);
    Ok(omega)
}

/// Replay the independent keyed random stream and the complete local cosine
/// construction used only by `main_inverse_edge_certified`.  The host has no
/// latitude to substitute a reported IBL ray: unknown phase branch, intrinsic
/// domain, or f32 result rejects before terrain visibility is classified.
fn validate_ibl_direction_source(
    ctx: &GpuAuditContext<'_>,
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
) -> Result<[Iv; 3], Uncertifiable> {
    let [pixel, frame, sample] = [0, 1, 2].map(|i| event.record.ids[i]);
    let mut state = terrain_seed_hash_u32(
        inv_seed_u32(ctx.seed, pixel, frame) ^ terrain_seed_hash_u32(sample) ^ 0xa511_e9b3,
    );
    apply_if!(state == 0 => state = 0x6d2b_79f5);
    let mut sample_unit = || {
        let word = wgsl_u32_to_f32(xorshift_u32(&mut state))?;
        wgsl_div(word, Iv::p(4_294_967_296.0))
    };
    let u1 = sample_unit()?;
    let u2 = sample_unit()?;
    reject_if! {
        !iv_contains(u1, audit.reservoir_provenance[2])
            || !iv_contains(u2, audit.reservoir_provenance[3]) => Uncertifiable::UnresolvedRoot,
    }
    let n = [0, 1, 2].map(|k| Iv::p(f64::from(event.record.normal[k])));
    let sign = Iv::p(select_value!(event.record.normal[2] < 0.0 => -1.0; otherwise 1.0));
    // Frisvad tangent and bitangent. Preserve the grouping of each product.
    let a = wgsl_div(Iv::p(-1.0), wgsl_add(sign, n[2])?)?;
    let b = wgsl_mul(wgsl_mul(n[0], n[1])?, a)?;
    let signed_xx = wgsl_mul(wgsl_mul(sign, n[0])?, n[0])?;
    let t = [
        wgsl_add(Iv::p(1.0), wgsl_mul(signed_xx, a)?)?,
        wgsl_mul(sign, b)?,
        wgsl_mul(sign.neg(), n[0])?,
    ];
    let bt = [b, wgsl_add(sign, wgsl_mul(wgsl_mul(n[1], n[1])?, a)?)?, n[1].neg()];
    let pi = Iv::p(f64::from(std::f32::consts::PI));
    let two_pi = wgsl_mul(Iv::p(2.0), pi)?;
    let raw_phi = wgsl_mul(two_pi, u2)?;
    let phi = if raw_phi.hi <= pi.lo {
        raw_phi
    } else if raw_phi.lo > pi.hi {
        wgsl_sub(raw_phi, two_pi)?
    } else {
        return Err(Uncertifiable::UnresolvedRoot);
    };
    let radial = wgsl_sqrt(u1)?;
    let local = [
        wgsl_mul(radial, wgsl_cos(phi)?)?,
        wgsl_mul(radial, wgsl_sin(phi)?)?,
        wgsl_sqrt(wgsl_max(Iv::p(0.0), wgsl_sub(Iv::p(1.0), u1)?)?)?,
    ];
    let direction = wgsl_world_direction(local, t, bt, n)?;
    reject_if!(!(0..3).all(|k| iv_contains(direction[k], audit.ibl_ray[k])) =>
        Uncertifiable::UnresolvedRoot);
    Ok(direction)
}

fn wgsl_clamp(x: Iv, lo: f64, hi: f64) -> Result<Iv, Uncertifiable> {
    reject_if!(!lo.is_finite() || !hi.is_finite() || lo > hi => Uncertifiable::UnresolvedRoot);
    select_value! {
        x.hi <= lo => Ok(Iv::p(lo)),
        x.lo >= hi => Ok(Iv::p(hi));
        otherwise Ok(Iv {
            lo: x.lo.max(lo),
            hi: x.hi.min(hi),
        }),
    }
}

fn stable_floor_fraction(coordinate: Iv, base: u32, extent: u32) -> Result<Iv, Uncertifiable> {
    reject_if!(base >= extent => Uncertifiable::UnresolvedRoot);
    let base_f = wgsl_u32_to_f32(base)?;
    if base + 1 < extent {
        let next_f = wgsl_u32_to_f32(base + 1)?;
        reject_if!(coordinate.lo < base_f.lo || coordinate.hi >= next_f.hi =>
            Uncertifiable::UnresolvedRoot);
    } else if coordinate.lo < base_f.lo || coordinate.hi > base_f.hi {
        // The clamp makes the final texel exactly integral.  A wider result
        // cannot prove which side of the f32 clamp/floor boundary executed.
        return Err(Uncertifiable::UnresolvedRoot);
    }
    wgsl_sub(coordinate, base_f)
}

/// Validate the live mapped-albedo texture load, bilinear weights, and two
/// nested WGSL `mix` operations.  An unstable floor/clamp result rejects; no
/// host-side re-sampling is substituted for the shader's texels.
fn validate_surface_albedo_source(
    ctx: &GpuAuditContext<'_>,
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
) -> Result<[Iv; 3], Uncertifiable> {
    reject_if!(ctx.terrain_flags & 2 == 0 => Uncertifiable::UnresolvedRoot);
    let width = u32::try_from(ctx.terrain_width).map_err(|_| Uncertifiable::UnresolvedRoot)?;
    let height = u32::try_from(ctx.terrain_height).map_err(|_| Uncertifiable::UnresolvedRoot)?;
    let texel_count = width
        .checked_mul(height)
        .ok_or(Uncertifiable::UnresolvedRoot)?;
    reject_if!(audit.surface_texels[0] >= texel_count => Uncertifiable::UnresolvedRoot);
    let p = event.record.receiver;
    let tx = wgsl_clamp(
        wgsl_div(
            wgsl_sub(
                Iv::p(f64::from(p[0])),
                Iv::p(f64::from(ctx.terrain_origin[0])),
            )?,
            Iv::p(f64::from(ctx.terrain_spacing[0])),
        )?,
        0.0,
        f64::from(exact_u32_as_f32(width)? - 1.0),
    )?;
    let tz = wgsl_clamp(
        wgsl_div(
            wgsl_sub(
                Iv::p(f64::from(p[2])),
                Iv::p(f64::from(ctx.terrain_origin[1])),
            )?,
            Iv::p(f64::from(ctx.terrain_spacing[1])),
        )?,
        0.0,
        f64::from(exact_u32_as_f32(height)? - 1.0),
    )?;
    let x0 = audit.surface_texels[0] % width;
    let z0 = audit.surface_texels[0] / width;
    let x1 = (x0 + 1).min(width - 1);
    let z1 = (z0 + 1).min(height - 1);
    let expected_texels = [
        z0 * width + x0,
        z0 * width + x1,
        z1 * width + x0,
        z1 * width + x1,
    ];
    reject_if!(audit.surface_texels != expected_texels => Uncertifiable::UnresolvedRoot);
    let fx = stable_floor_fraction(tx, x0, width)?;
    let fz = stable_floor_fraction(tz, z0, height)?;
    let weights = [
        wgsl_mul(wgsl_sub(Iv::p(1.0), fx)?, wgsl_sub(Iv::p(1.0), fz)?)?,
        wgsl_mul(fx, wgsl_sub(Iv::p(1.0), fz)?)?,
        wgsl_mul(wgsl_sub(Iv::p(1.0), fx)?, fz)?,
        wgsl_mul(fx, fz)?,
    ];
    reject_if!(!(0..4).all(|k| iv_contains(weights[k], audit.surface_weights[k])) =>
        Uncertifiable::UnresolvedRoot);
    let mut albedo = [Iv::p(0.0); 3];
    for channel in 0..3 {
        let sample = |texel: u32| -> Result<Iv, Uncertifiable> {
            let offset = usize::try_from(texel)
                .ok()
                .and_then(|v| v.checked_mul(3))
                .and_then(|v| v.checked_add(channel))
                .ok_or(Uncertifiable::UnresolvedRoot)?;
            ctx.albedo
                .get(offset)
                .copied()
                .filter(|value| ordinary_f32(*value) && *value >= 0.0)
                .map(|value| Iv::p(f64::from(value)))
                .ok_or(Uncertifiable::UnresolvedRoot)
        };
        let row0 = wgsl_mix(sample(expected_texels[0])?, sample(expected_texels[1])?, fx)?;
        let row1 = wgsl_mix(sample(expected_texels[2])?, sample(expected_texels[3])?, fx)?;
        albedo[channel] = wgsl_mix(row0, row1, fz)?;
        reject_if!(!iv_contains(albedo[channel], audit.surface_albedo[channel]) =>
            Uncertifiable::UnresolvedRoot);
    }
    Ok(albedo)
}

fn atmosphere_terms(
    ctx: &GpuAuditContext<'_>,
    omega_y: Iv,
) -> Result<(Iv, [Iv; 3]), Uncertifiable> {
    let turbidity = wgsl_add(
        wgsl_max(Iv::p(f64::from(ctx.turbidity_excess)), Iv::p(0.0))?,
        Iv::p(1.0),
    )?;
    let excess = wgsl_sub(turbidity, Iv::p(1.0))?;
    let haze = wgsl_add(Iv::p(1.0), wgsl_mul(Iv::p(f64::from(0.12_f32)), excess)?)?;
    let air_mass = wgsl_div(Iv::p(1.0), wgsl_max(omega_y, Iv::p(f64::from(0.05_f32)))?)?;
    let beta = [0.10_f32, 0.16_f32, 0.26_f32];
    let mut transmit = [Iv::p(0.0); 3];
    for k in 0..3 {
        transmit[k] = wgsl_exp(wgsl_mul(
            Iv::p(-f64::from(beta[k])),
            wgsl_mul(excess, air_mass)?,
        )?)?;
    }
    Ok((haze, transmit))
}

fn stable_environment_texel(coordinate: Iv, extent: u32) -> Result<u32, Uncertifiable> {
    reject_if!(extent == 0 || coordinate.lo < 0.0 || coordinate.hi > 1.0 =>
        Uncertifiable::UnresolvedRoot);
    let scaled = wgsl_mul(coordinate, wgsl_u32_to_f32(extent)?)?;
    reject_if!(scaled.lo < 0.0 || scaled.hi > f64::from(extent) => Uncertifiable::UnresolvedRoot);
    let lo = scaled.lo.floor();
    let hi = scaled.hi.floor();
    reject_if!(lo < 0.0 || hi < 0.0 || lo > f64::from(u32::MAX) || hi > f64::from(u32::MAX) =>
        Uncertifiable::UnresolvedRoot);
    let lower = (lo as u32).min(extent - 1);
    let upper = (hi as u32).min(extent - 1);
    reject_if!(lower != upper => Uncertifiable::UnresolvedRoot);
    Ok(lower)
}

fn validate_environment_source(
    ctx: &GpuAuditContext<'_>,
    audit: &GpuAuditRecord,
    omega_y: Iv,
) -> Result<[Iv; 3], Uncertifiable> {
    let (haze, _) = atmosphere_terms(ctx, omega_y)?;
    reject_if!(audit.environment_effective[3].to_bits() != 0.0_f32.to_bits() =>
        Uncertifiable::UnresolvedRoot);
    let mut environment = [Iv::p(0.0); 3];
    match ctx.env_map {
        None => {
            reject_if!(audit.environment_lookup != [0, 0, 0, 0] => Uncertifiable::UnresolvedRoot);
            for k in 0..3 {
                environment[k] = wgsl_mul(Iv::p(f64::from(ctx.env_intensity)), haze)?;
            }
        }
        Some((texels, width, height)) => {
            reject_if!(audit.environment_lookup[2] != width || audit.environment_lookup[3] != height =>
                Uncertifiable::UnresolvedRoot);
            // `terrain_env_radiance` normalizes the actual f32 edge ray a
            // second time.  That ray was already source-validated above; we
            // now replay the map lookup from those exact shader operands.
            let d = wgsl_normalize3([0, 1, 2].map(|i| Iv::p(f64::from(audit.ibl_ray[i]))))?;
            let pi = Iv::p(f64::from(std::f32::consts::PI));
            let uu = wgsl_add(
                wgsl_div(wgsl_atan2(d[2], d[0])?, wgsl_mul(Iv::p(2.0), pi)?)?,
                Iv::p(0.5),
            )?;
            let vv = wgsl_div(wgsl_acos(d[1])?, pi)?;
            let px = stable_environment_texel(uu, width)?;
            let py = stable_environment_texel(vv, height)?;
            reject_if!(audit.environment_lookup[0] != px || audit.environment_lookup[1] != py =>
                Uncertifiable::UnresolvedRoot);
            let texel = usize::try_from(py)
                .ok()
                .and_then(|row| row.checked_mul(width as usize))
                .and_then(|row| row.checked_add(px as usize))
                .and_then(|index| index.checked_mul(3))
                .ok_or(Uncertifiable::UnresolvedRoot)?;
            for k in 0..3 {
                let sample = *texels.get(texel + k).ok_or(Uncertifiable::UnresolvedRoot)?;
                reject_if!(!ordinary_f32(sample) => Uncertifiable::UnresolvedRoot);
                environment[k] = wgsl_mul(
                    wgsl_mul(
                        Iv::p(f64::from(sample)),
                        Iv::p(f64::from(ctx.env_intensity)),
                    )?,
                    haze,
                )?;
            }
        }
    }
    reject_if!(for k in 0..3; !iv_contains(environment[k], audit.environment_effective[k]) =>
            Uncertifiable::UnresolvedRoot);
    Ok(environment)
}

fn validate_source_radiances(
    ctx: &GpuAuditContext<'_>,
    event: &ProjectedEvent,
    audit: &GpuAuditRecord,
    omega: [Iv; 3],
    ibl_branch: AuditRayBranch,
) -> Result<([Iv; 3], [Iv; 3]), Uncertifiable> {
    reject_if!(audit.sampled_spectrum[3].to_bits() != 0.0_f32.to_bits()
        || audit.surface_albedo[3] < 0.0
        || audit.radiance_sun[3].to_bits() != 0.0_f32.to_bits() => Uncertifiable::UnresolvedRoot);
    let albedo = validate_surface_albedo_source(ctx, event, audit)?;
    let (haze, transmit) = atmosphere_terms(ctx, omega[1])?;
    let spectrum = [0, 1, 2].map(|k| wgsl_mul(Iv::p(f64::from(ctx.light_color[k])), transmit[k]));
    let spectrum = [spectrum[0]?, spectrum[1]?, spectrum[2]?];
    let baseline = wgsl_min(wgsl_min(spectrum[0], spectrum[1])?, spectrum[2])?;
    let residual = [0, 1, 2].map(|k| wgsl_max(wgsl_sub(spectrum[k], baseline)?, Iv::p(0.0)));
    let residual = [residual[0]?, residual[1]?, residual[2]?];
    let sampled = if audit.reservoir_provenance[1] < 3.0 {
        let channel = audit.reservoir_provenance[1] as usize;
        [0, 1, 2].map(|k| {
            let mask = Iv::p(if channel == k { 1.0 } else { 0.0 });
            wgsl_add(
                baseline,
                wgsl_mul(
                    wgsl_mul(mask, residual[k])?,
                    Iv::p(f64::from(audit.reservoir_provenance[0])),
                )?,
            )
        })
    } else {
        spectrum.map(Ok)
    };
    let sampled = [sampled[0]?, sampled[1]?, sampled[2]?];
    reject_if!(!(0..3).all(|k| iv_contains(sampled[k], audit.sampled_spectrum[k])) =>
        Uncertifiable::UnresolvedRoot);
    let n = [0, 1, 2].map(|k| Iv::p(f64::from(event.record.normal[k])));
    let nd = wgsl_max(wgsl_dot3(n, omega)?, Iv::p(0.0))?;
    reject_if!(!iv_contains(nd, audit.surface_albedo[3]) => Uncertifiable::UnresolvedRoot);
    let environment = validate_environment_source(ctx, audit, omega[1])?;
    // `haze` is retained here to make the exact environment/sun shared
    // atmosphere dependency explicit; `validate_environment_source` repeats
    // the same source arithmetic before comparing the audited value.
    let _ = haze;
    let mut sun = [Iv::p(0.0); 3];
    let mut ibl = [Iv::p(0.0); 3];
    for k in 0..3 {
        sun[k] = wgsl_mul(wgsl_mul(albedo[k], sampled[k])?, nd)?;
        ibl[k] = select_value!(ibl_branch == AuditRayBranch::Clear =>
            wgsl_mul(albedo[k], environment[k])?; otherwise Iv::p(0.0));
        reject_if!(!iv_contains(sun[k], audit.radiance_sun[k])
            || !iv_contains(ibl[k], audit.radiance_ibl[k]) => Uncertifiable::UnresolvedRoot);
    }
    Ok((sun, ibl))
}

/// Validate every captured GPU event against its retained ideal-real event.
/// Unknown terrain branches, grazing camera roots, malformed flags, and
/// unresolved arithmetic are rejected rather than counted as validated.
pub(crate) fn validate_gpu_audits(
    ctx: &GpuAuditContext<'_>,
    events: &[ProjectedEvent],
    audits: &[GpuAuditRecord],
    atomic_edge_sum: [f32; 3],
) -> Result<GpuAuditNumericalBound, Uncertifiable> {
    reject_if! {
        events.len() != audits.len() || !audit_context_valid(ctx, events.len()) =>
            Uncertifiable::InvalidInput,
        !atomic_edge_sum.into_iter().all(ordinary_f32) => Uncertifiable::UnresolvedRoot,
    }
    let mut summary = GpuAuditNumericalBound {
        event_count: events.len(),
        atomic_sum_observed: atomic_edge_sum,
        ..GpuAuditNumericalBound::default()
    };
    let mut total_gradient = [Iv::p(0.0); 3];
    let mut sum_abs_gradient = [0.0_f64; 3];
    for (event, audit) in events.iter().zip(audits) {
        let all = field_values!(audit;
            camera_ray, camera_hit, ibl_ray, ibl_origin, lit_linear, shadow_linear, loss_jump,
            gradient, radiance_base, radiance_sun, radiance_ibl, target_raw, mean_linear,
            original_linear, camera_origin, camera_right, camera_up, camera_forward,
            camera_projection, sun_provenance, reservoir_provenance, source_light_direction,
            source_lighting, source_environment, surface_albedo, surface_weights,
            environment_effective, sampled_spectrum,
        );
        reject_if!(!all.iter().flatten().copied().all(ordinary_f32)
            || audit.ibl_ray[3].to_bits() != 0.0_f32.to_bits()
                && audit.ibl_ray[3].to_bits() != 1.0_f32.to_bits() => Uncertifiable::UnresolvedRoot);
        let actual_provenance = gpu_edge_provenance(audit)?;
        reject_if! {
            actual_provenance != ctx.provenance
                || !audit_matches_provenance(audit, &ctx.provenance)
                || event.camera != ctx.provenance.camera
                || !(0..3).all(|k| {
                    (event.sun_direction[k] as f32).to_bits()
                        == ctx.provenance.sun_direction[k].to_bits()
                        && f64::from(ctx.provenance.sun_direction[k]).to_bits()
                            == event.sun_direction[k].to_bits()
                }) => Uncertifiable::InvalidInput,
        }
        validate_source_snapshot(ctx, event, audit)?;
        let source_omega = validate_source_omega(ctx, audit)?;
        let camera_projection_error = validate_inverse_camera_mapping(event, audit)?;
        summary.max_camera_jitter_projection_error = summary
            .max_camera_jitter_projection_error
            .max(camera_projection_error[0])
            .max(camera_projection_error[1]);
        validate_camera_first_hit(ctx, event, audit)?;
        summary.accepted_camera_witness_count += 1;
        let p = event.record.receiver;
        let n = event.record.normal;
        for k in 0..3 {
            // The shader forms `p + n * 1e-3`.  A backend may retain those
            // two basic f32 operations or contract them, so admit only the
            // operation-defined cells for both forms.  This binds the
            // branch proof below to the reported, actual offset origin;
            // ambiguity in its terrain traversal still rejects there.
            let separate = f32_separate_mad_cell(n[k], ctx.normal_offset, p[k])?;
            let fused = f32_rounding_cell(n[k].mul_add(ctx.normal_offset, p[k]))?;
            let possible = iv_hull(separate, fused);
            reject_if!(!iv_contains(possible, audit.ibl_origin[k]) => Uncertifiable::UnresolvedRoot);
        }
        let source_ibl_direction = validate_ibl_direction_source(ctx, event, audit)?;
        for component in source_ibl_direction {
            summary.max_ibl_direction_source_width = summary
                .max_ibl_direction_source_width
                .max(iv_width(component)?);
        }
        let ibl_branch = classify_audit_ray(
            ctx,
            [0, 1, 2].map(|k| audit.ibl_origin[k]),
            [0, 1, 2].map(|k| audit.ibl_ray[k]),
            f64::from(ctx.ray_tmin),
            f64::from(ctx.ray_tmax),
            None,
        )?;
        let reported_occluded = audit.ibl_ray[3] == 1.0;
        reject_if!(reported_occluded != (ibl_branch == AuditRayBranch::Occluded) =>
            Uncertifiable::UnresolvedRoot);
        match ibl_branch {
            AuditRayBranch::Clear => summary.ibl_clear_count += 1,
            AuditRayBranch::Occluded => summary.ibl_occluded_count += 1,
        }
        let (source_sun, source_ibl) =
            validate_source_radiances(ctx, event, audit, source_omega, ibl_branch)?;
        for component in source_sun.into_iter().chain(source_ibl) {
            let width = iv_width(component)?;
            summary.max_source_radiance_width = summary.max_source_radiance_width.max(width);
            summary.max_radiance_reconstruction_width =
                summary.max_radiance_reconstruction_width.max(width);
        }
        let ibl_visible = audit.radiance_ibl[3];
        reject_if!((ibl_visible.to_bits() != 0.0_f32.to_bits()
            && ibl_visible.to_bits() != 1.0_f32.to_bits())
            || (ibl_visible == 1.0) != (ibl_branch == AuditRayBranch::Clear) =>
            Uncertifiable::UnresolvedRoot);
        let target = [0, 1, 2].map(|i| audit.target_raw[i]);
        let zero_padding = field_values!(audit;
            target_raw, ibl_origin, mean_linear, original_linear, radiance_sun,
            lit_linear, shadow_linear, loss_jump, gradient,
        );
        reject_if!(zero_padding.iter().any(|v| v[3].to_bits() != 0.0_f32.to_bits())
            || target
                .into_iter()
                .any(|v| !ordinary_f32(v) || !(0.0..=1.0).contains(&v)) =>
            Uncertifiable::UnresolvedRoot);
        let scale = audit.radiance_base[3];
        reject_if!(scale <= 0.0 => Uncertifiable::UnresolvedRoot);
        let scale_interval = wgsl_mul(
            Iv::p(f64::from(ctx.mean_image_weight)),
            Iv::p(f64::from(ctx.replay_sample_weight)),
        )?;
        reject_if!(!iv_contains(scale_interval, scale) => Uncertifiable::UnresolvedRoot);
        summary.max_radiance_reconstruction_width = summary
            .max_radiance_reconstruction_width
            .max(iv_width(scale_interval)?);
        let scale = Iv::p(f64::from(scale));
        let mut lit_reconstructed = [Iv::p(0.0); 3];
        let mut shadow_reconstructed = [Iv::p(0.0); 3];
        for k in 0..3 {
            // The audited source values are the exact f32 operands read by
            // the replay: the running mean and the selected primal sample.
            // Reconstruct `mean - original * inv_rfs` in the shader's order
            // before using it in either nonlinear-loss branch.
            let base = wgsl_sub(
                Iv::p(f64::from(audit.mean_linear[k])),
                wgsl_mul(Iv::p(f64::from(audit.original_linear[k])), scale)?,
            )?;
            reject_if!(!iv_contains(base, audit.radiance_base[k]) => Uncertifiable::UnresolvedRoot);
            let sun = source_sun[k];
            let ibl = source_ibl[k];
            lit_reconstructed[k] = wgsl_add(base, wgsl_mul(wgsl_add(sun, ibl)?, scale)?)?;
            shadow_reconstructed[k] = wgsl_add(base, wgsl_mul(ibl, scale)?)?;
            reject_if!(!iv_contains(lit_reconstructed[k], audit.lit_linear[k])
                || !iv_contains(shadow_reconstructed[k], audit.shadow_linear[k]) =>
                Uncertifiable::UnresolvedRoot);
            summary.max_radiance_reconstruction_width = summary
                .max_radiance_reconstruction_width
                .max(iv_width(base)?)
                .max(iv_width(lit_reconstructed[k])?)
                .max(iv_width(shadow_reconstructed[k])?);
        }
        let lit_rgb = [0, 1, 2].map(|i| audit.lit_linear[i]);
        let shadow_rgb = [0, 1, 2].map(|i| audit.shadow_linear[i]);
        if lit_rgb.into_iter().chain(shadow_rgb).any(|v| v < 0.0) {
            return Err(Uncertifiable::UnresolvedRoot);
        }
        let lit_interval = wgsl_loss_interval(
            lit_reconstructed,
            target,
            ctx.provenance.camera.camera_exposure as f32,
            ctx.struct_weight,
        )?;
        let shadow_interval = wgsl_loss_interval(
            shadow_reconstructed,
            target,
            ctx.provenance.camera.camera_exposure as f32,
            ctx.struct_weight,
        )?;
        reject_if!(!iv_contains(lit_interval, audit.loss_jump[0])
            || !iv_contains(shadow_interval, audit.loss_jump[1]) => Uncertifiable::UnresolvedRoot);
        summary.max_loss_interval_width = summary
            .max_loss_interval_width
            .max(iv_width(lit_interval)?)
            .max(iv_width(shadow_interval)?);
        let lit_ref = pixel_loss_f64(
            lit_rgb,
            target,
            ctx.provenance.camera.camera_exposure as f32,
            ctx.struct_weight,
        )?;
        let shadow_ref = pixel_loss_f64(
            shadow_rgb,
            target,
            ctx.provenance.camera.camera_exposure as f32,
            ctx.struct_weight,
        )?;
        let reported_lit = f64::from(audit.loss_jump[0]);
        let reported_shadow = f64::from(audit.loss_jump[1]);
        let reported_jump = f64::from(audit.loss_jump[2]);
        let jump_ref = (lit_ref - shadow_ref) * f64::from(ctx.jump_numerator)
            / f64::from(ctx.jump_denominator);
        let jump_interval = wgsl_div(
            wgsl_mul(
                wgsl_sub(lit_interval, shadow_interval)?,
                Iv::p(f64::from(ctx.jump_numerator)),
            )?,
            Iv::p(f64::from(ctx.jump_denominator)),
        )?;
        reject_if!(!iv_contains(jump_interval, audit.loss_jump[2]) => Uncertifiable::UnresolvedRoot);
        let loss_difference = outward_abs_difference(lit_ref, reported_lit)?
            .max(outward_abs_difference(shadow_ref, reported_shadow)?);
        let jump_difference = outward_abs_difference(jump_ref, reported_jump)?;
        summary.max_loss_reference_difference =
            summary.max_loss_reference_difference.max(loss_difference);
        summary.max_jump_reference_difference =
            summary.max_jump_reference_difference.max(jump_difference);
        for k in 0..3 {
            let weight = f64::from(event.record.grad_weight[k]);
            let observed = f64::from(audit.gradient[k]);
            let multiply_difference = outward_abs_difference(observed, reported_jump * weight)?;
            let upload_error = event.absolute_error[6 + k];
            let actual_gradient = wgsl_mul(jump_interval, Iv::p(weight))?;
            reject_if!(!iv_contains(actual_gradient, audit.gradient[k]) =>
                Uncertifiable::UnresolvedRoot);
            // Preserve an exactly-zero uploaded weight. Applying f64 outward
            // rounding to `0 ± 0` would manufacture a subnormal sign range
            // even though WGSL multiplies by an exact zero on this channel.
            let ideal_weight = select_value!(weight == 0.0 && upload_error == 0.0 =>
                Iv::p(0.0); otherwise Iv::p(weight).expanded(upload_error));
            total_gradient[k] = total_gradient[k].add(jump_interval.mul(ideal_weight)?)?;
            summary.max_upload_weight_error = summary.max_upload_weight_error.max(upload_error);
            summary.max_gradient_multiply_difference = summary
                .max_gradient_multiply_difference
                .max(multiply_difference);
            summary.gradient_sum_f64[k] += observed;
            summary.replay_order_sum_f32[k] += audit.gradient[k];
            reject_if!(!ordinary_f32(summary.replay_order_sum_f32[k]) => Uncertifiable::UnresolvedRoot);
            sum_abs_gradient[k] = up(sum_abs_gradient[k] + observed.abs());
        }
    }
    for k in 0..3 {
        // Every event executes `old + value`, including the first addition to
        // zero. Any partial sum is bounded by the sum of input magnitudes.
        let additions = events.len() as f64;
        let rounding = if sum_abs_gradient[k] == 0.0 {
            0.0
        } else {
            let magnitude = sum_abs_gradient[k] as f32;
            reject_if!(!ordinary_f32(magnitude) => Uncertifiable::UnresolvedRoot);
            up(additions * f32_ulp(magnitude)?)
        };
        summary.accumulation_rounding_bound[k] = rounding;
        let exact_observed_sum = summary.gradient_sum_f64[k];
        let accumulation = Iv::p(exact_observed_sum).expanded(rounding);
        reject_if!(!iv_contains(accumulation, atomic_edge_sum[k]) => Uncertifiable::UnresolvedRoot);
        total_gradient[k] = total_gradient[k].expanded(rounding);
        reject_if!(!iv_contains(total_gradient[k], atomic_edge_sum[k]) => Uncertifiable::UnresolvedRoot);
        summary.gradient_total_interval[k] = [total_gradient[k].lo, total_gradient[k].hi];
        summary.atomic_sum_difference[k] =
            up((f64::from(atomic_edge_sum[k]) - f64::from(summary.replay_order_sum_f32[k])).abs());
    }
    Ok(summary)
}

/// Source-provenance regression seam.  Each mutation leaves the reported
/// branch/loss/gradient/atomic witnesses untouched, so passing it would mean
/// a downstream-consistent fabrication could bypass the source replay.
#[cfg(test)]
pub(crate) fn assert_gpu_audit_source_corruptions_reject(
    ctx: &GpuAuditContext<'_>,
    events: &[ProjectedEvent],
    audits: &[GpuAuditRecord],
    atomic_edge_sum: [f32; 3],
) {
    let Some(first) = audits.first() else {
        return;
    };
    let mut altered_ray = audits.to_vec();
    altered_ray[0].ibl_ray[0] = if first.ibl_ray[0].abs() < 0.5 {
        0.75
    } else {
        -0.75
    };
    assert!(
        validate_gpu_audits(ctx, events, &altered_ray, atomic_edge_sum).is_err(),
        "a changed IBL ray with unchanged visibility/loss/gradient must reject"
    );

    let mut altered_material = audits.to_vec();
    altered_material[0].surface_albedo[0] = if first.surface_albedo[0] < 0.5 {
        0.75
    } else {
        0.25
    };
    assert!(
        validate_gpu_audits(ctx, events, &altered_material, atomic_edge_sum).is_err(),
        "a changed source albedo with unchanged radiance/loss/gradient must reject"
    );

    let mut altered_environment = audits.to_vec();
    altered_environment[0].environment_effective[0] = if first.environment_effective[0] < 0.5 {
        0.75
    } else {
        0.25
    };
    assert!(
        validate_gpu_audits(ctx, events, &altered_environment, atomic_edge_sum).is_err(),
        "a changed source environment with unchanged radiance/loss/gradient must reject"
    );

    if let Some((_, width, _)) = ctx.env_map {
        if width > 1 {
            let mut altered_lookup = audits.to_vec();
            altered_lookup[0].environment_lookup[0] = (first.environment_lookup[0] + 1) % width;
            assert!(
                validate_gpu_audits(ctx, events, &altered_lookup, atomic_edge_sum).is_err(),
                "a changed angular environment texel with unchanged radiance/loss/gradient must reject"
            );
        }
    }
}

fn receiver_point_normal(
    input: &SliceInput<'_>,
    dep: Iv,
) -> Result<([Iv; 3], [Iv; 3]), Uncertifiable> {
    let cell = input
        .dem
        .cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let (x, z) = coords(input, dep);
    let h = cell.h(x, z)?;
    let hx = cell.hx(z)?;
    let hz = cell.hz(x)?;
    let norm = Ad::c(Iv::p(1.0))
        .add(hx.mul(hx)?)?
        .add(hz.mul(hz)?)?
        .sqrt()?;
    let nx = hx.neg().div(norm)?.v;
    let ny = Ad::c(Iv::p(1.0)).div(norm)?.v;
    let nz = hz.neg().div(norm)?.v;
    Ok(([x.v, h.v, z.v], [nx, ny, nz]))
}

struct Context<'a> {
    input: &'a SliceInput<'a>,
    receiver: Cell,
    blocker: Cell,
}
fn coords(input: &SliceInput<'_>, d: Iv) -> (Ad, Ad) {
    let a = Ad::var(d, 0);
    let b = Ad::var(Iv::p(input.free), 1);
    match input.chart {
        Chart::DependentX => (a, b),
        Chart::DependentZ => (b, a),
    }
}
fn origin(ctx: &Context<'_>, d: Iv) -> Result<[Ad; 3], Uncertifiable> {
    let (x, z) = coords(ctx.input, d);
    let h = ctx.receiver.h(x, z)?;
    let hx = ctx.receiver.hx(z)?;
    let hz = ctx.receiver.hz(x)?;
    let one = Ad::c(Iv::p(1.0));
    let norm = one.add(hx.mul(hx)?)?.add(hz.mul(hz)?)?.sqrt()?;
    let eps = Ad::c(Iv::p(ctx.input.normal_offset));
    Ok([
        x.sub(eps.mul(hx.div(norm)?)?)?,
        h.add(eps.div(norm)?)?,
        z.sub(eps.mul(hz.div(norm)?)?)?,
    ])
}
fn omega(input: &SliceInput<'_>) -> [Ad; 3] {
    std::array::from_fn(|k| Ad::var(Iv::p(input.omega[k]), 3 + k))
}
fn ray(ctx: &Context<'_>, d: Iv, t: Ad) -> Result<[Ad; 3], Uncertifiable> {
    let o = origin(ctx, d)?;
    let w = omega(ctx.input);
    try_components(|k| o[k].add(t.mul(w[k])?))
}
fn gap(ctx: &Context<'_>, d: Iv, t: Ad) -> Result<Ad, Uncertifiable> {
    let p = ray(ctx, d, t)?;
    p[1].sub(ctx.blocker.h(p[0], p[2])?)
}
fn gap_t(ctx: &Context<'_>, d: Iv, t: Ad) -> Result<Ad, Uncertifiable> {
    let p = ray(ctx, d, t)?;
    let w = omega(ctx.input);
    w[1].sub(ctx.blocker.hx(p[2])?.mul(w[0])?)?
        .sub(ctx.blocker.hz(p[0])?.mul(w[2])?)
}

fn midpoint(a: f64, b: f64) -> Option<f64> {
    let m = select_value!(a.signum() != b.signum() =>
        a * 0.5 + b * 0.5; otherwise a + (b - a) * 0.5);
    (m > a && m < b).then_some(m)
}

// A completed queue is a covering certificate: every rejected box has a
// strict range or monotonic-face exclusion, and every accepted box has one
// interior regular root. No finite scan count or iteration cap is assumed.
fn isolate_1d<F>(domain: Iv, f: F) -> Result<TrackedVec<Iv>, Uncertifiable>
where
    F: Fn(Iv) -> Result<Ad, Uncertifiable>,
{
    let mut todo = TrackedVec::new("inverse-cert-scalar-queue");
    todo.push(domain)?;
    let mut roots = TrackedVec::new("inverse-cert-scalar-roots");
    while let Some(b) = todo.pop() {
        let y = f(b)?;
        continue_if!(y.v.sign().is_some());
        if y.d[0].sign().is_some() {
            let left = f(Iv::p(b.lo))?.v.sign();
            let right = f(Iv::p(b.hi))?.v.sign();
            match (left, right) {
                (Some(a), Some(c)) if a == c => continue,
                (Some(a), Some(c)) if a != c => {
                    roots.push(refine_scalar(b, &f)?)?;
                    continue;
                }
                _ => {}
            }
        }
        let m = midpoint(b.lo, b.hi).ok_or(Uncertifiable::UnresolvedRoot)?;
        todo.push(Iv { lo: m, hi: b.hi })?;
        todo.push(Iv { lo: b.lo, hi: m })?;
    }
    Ok(roots)
}

fn refine_scalar<F>(mut box_: Iv, f: &F) -> Result<Iv, Uncertifiable>
where
    F: Fn(Iv) -> Result<Ad, Uncertifiable>,
{
    loop {
        let m = value_or!(midpoint(box_.lo, box_.hi), v => return Ok(box_));
        let derivative = f(box_)?.d[0];
        return_if!(derivative.sign().is_none() => Ok(box_));
        let n = Iv::p(m).sub(f(Iv::p(m))?.v.div(derivative)?)?;
        let smaller = Iv::bounds(box_.lo.max(n.lo), box_.hi.min(n.hi));
        reject_if!(smaller.lo > smaller.hi => Uncertifiable::UnresolvedRoot);
        return_if!(smaller.lo <= box_.lo && smaller.hi >= box_.hi => Ok(box_));
        box_ = smaller;
    }
}

fn isolate_2d<F>(dep: Iv, time: Iv, f: F) -> Result<TrackedVec<(Iv, Iv)>, Uncertifiable>
where
    F: Fn(Iv, Iv) -> Result<(Ad, Ad), Uncertifiable>,
{
    let mut todo = TrackedVec::new("inverse-cert-smooth-queue");
    todo.push((dep, time))?;
    let mut roots = TrackedVec::new("inverse-cert-smooth-roots");
    while let Some((x, t)) = todo.pop() {
        let (y0, y1) = f(x, t)?;
        continue_if!(y0.v.sign().is_some() || y1.v.sign().is_some());
        let mx = midpoint(x.lo, x.hi).ok_or(Uncertifiable::UnresolvedRoot)?;
        let mt = midpoint(t.lo, t.hi).ok_or(Uncertifiable::UnresolvedRoot)?;
        let (c0, c1) = f(Iv::p(mx), Iv::p(mt))?;
        let j = [[y0.d[0], y0.d[2]], [y1.d[0], y1.d[2]]];
        // An approximate inverse is only a preconditioner. All Krawczyk
        // enclosure and contraction inequalities use outward intervals.
        let a = j[0][0].lo * 0.5 + j[0][0].hi * 0.5;
        let b = j[0][1].lo * 0.5 + j[0][1].hi * 0.5;
        let c = j[1][0].lo * 0.5 + j[1][0].hi * 0.5;
        let d = j[1][1].lo * 0.5 + j[1][1].hi * 0.5;
        let det = a * d - b * c;
        if det.is_finite() && det != 0.0 {
            let q = [[d / det, -b / det], [-c / det, a / det]];
            if q.iter().flatten().all(|v| v.is_finite()) {
                let mut m = [[Iv::p(0.0); 2]; 2];
                for (i, k) in crate::util::grid_indices(0..2, 0..2) {
                    m[i][k] = Iv::p(if i == k { 1.0 } else { 0.0 }).sub(
                        Iv::p(q[i][0])
                            .mul(j[0][k])?
                            .add(Iv::p(q[i][1]).mul(j[1][k])?)?,
                    )?;
                }
                let contraction =
                    (0..2).all(|i| m[i][0].abs().add(m[i][1].abs()).is_ok_and(|v| v.hi < 1.0));
                if contraction {
                    let delta = [x.sub(Iv::p(mx))?, t.sub(Iv::p(mt))?];
                    let fc = [c0.v, c1.v];
                    let mut k = [Iv::p(0.0); 2];
                    for i in 0..2 {
                        k[i] = Iv::p(if i == 0 { mx } else { mt })
                            .sub(Iv::p(q[i][0]).mul(fc[0])?.add(Iv::p(q[i][1]).mul(fc[1])?)?)?
                            .add(m[i][0].mul(delta[0])?.add(m[i][1].mul(delta[1])?)?)?;
                    }
                    if x.interior_contains(k[0]) && t.interior_contains(k[1]) {
                        // A unique ideal-real root is proved, but the replay
                        // uploads f32. Keep contracting its enclosure until
                        // each coordinate lies in one f32 rounding cell.
                        // This criterion comes from the upload format, not
                        // an iteration or geometric tolerance. If f64 can
                        // no longer contract enough, reject the slice.
                        if (k[0].lo as f32) == (k[0].hi as f32)
                            && (k[1].lo as f32) == (k[1].hi as f32)
                        {
                            roots.push((k[0], k[1]))?;
                        } else if k[0].lo > x.lo
                            || k[0].hi < x.hi
                            || k[1].lo > t.lo
                            || k[1].hi < t.hi
                        {
                            todo.push((k[0], k[1]))?;
                        } else {
                            return Err(Uncertifiable::UnresolvedRoot);
                        }
                        continue;
                    }
                }
            }
        }
        let wx = x.hi - x.lo;
        let wt = t.hi - t.lo;
        if wx >= wt {
            todo.push((Iv { lo: mx, hi: x.hi }, t))?;
            todo.push((Iv { lo: x.lo, hi: mx }, t))?;
        } else {
            todo.push((x, Iv { lo: mt, hi: t.hi }))?;
            todo.push((x, Iv { lo: t.lo, hi: mt }))?;
        }
    }
    Ok(roots)
}

#[derive(Clone, Copy)]
enum Kind {
    Smooth,
    Cutoff,
    EdgeX(Iv),
    EdgeZ(Iv),
    EntryX(Iv),
    EntryZ(Iv),
}
#[derive(Clone, Copy)]
struct Raw {
    kind: Kind,
    dep: Iv,
    t: Iv,
    cell: Cell,
    class: EventClass,
}

fn edge_time(ctx: &Context<'_>, dep: Iv, kind: Kind) -> Result<Ad, Uncertifiable> {
    let o = origin(ctx, dep)?;
    let w = omega(ctx.input);
    match kind {
        Kind::EdgeX(edge) => Ad::c(edge).sub(o[0])?.div(w[0]),
        Kind::EdgeZ(edge) => Ad::c(edge).sub(o[2])?.div(w[2]),
        _ => Err(Uncertifiable::InvalidInput),
    }
}
fn isolate_edge(
    ctx: &Context<'_>,
    domain: Iv,
    kind: Kind,
) -> Result<TrackedVec<Iv>, Uncertifiable> {
    let (axis, edge, component) = match kind {
        Kind::EdgeX(e) => (0, e, ctx.input.omega[0]),
        Kind::EdgeZ(e) => (2, e, ctx.input.omega[2]),
        _ => return Err(Uncertifiable::InvalidInput),
    };
    if component == 0.0 {
        let o = origin(ctx, domain)?[axis].v;
        return_if!(o.hi < edge.lo || o.lo > edge.hi => Ok(TrackedVec::new("inverse-cert-edge-roots")));
        return Err(Uncertifiable::CoincidentEvent);
    }
    isolate_1d(domain, |d| Ok(scalar_event(ctx, d, kind)?.0))
}
fn scalar_event(ctx: &Context<'_>, dep: Iv, kind: Kind) -> Result<(Ad, Iv), Uncertifiable> {
    let t = match kind {
        Kind::Cutoff => Ad::c(Iv::p(ctx.input.tmin)),
        Kind::EdgeX(_) | Kind::EdgeZ(_) => edge_time(ctx, dep, kind)?,
        Kind::EntryX(edge) => {
            let t = Ad::c(Iv::p(ctx.input.tmin));
            let p = ray(ctx, dep, t)?;
            return Ok((p[0].sub(Ad::c(edge))?, t.v));
        }
        Kind::EntryZ(edge) => {
            let t = Ad::c(Iv::p(ctx.input.tmin));
            let p = ray(ctx, dep, t)?;
            return Ok((p[2].sub(Ad::c(edge))?, t.v));
        }
        Kind::Smooth => return Err(Uncertifiable::InvalidInput),
    };
    let f = gap(ctx, dep, t)?;
    Ok((f, t.v))
}
fn event_position(ctx: &Context<'_>, dep: Iv, t: Iv) -> Result<[Iv; 3], Uncertifiable> {
    let p = ray(ctx, dep, Ad::c(t))?;
    Ok([p[0].v, p[1].v, p[2].v])
}
fn root_in_cell(raw: Raw, input: &SliceInput<'_>) -> Result<bool, Uncertifiable> {
    let ctx = Context {
        input,
        receiver: input
            .dem
            .cell(input.receiver_cell.0, input.receiver_cell.1)?,
        blocker: raw.cell,
    };
    let p = event_position(&ctx, raw.dep, raw.t)?;
    let start = Iv::p(input.tmin);
    let end = Iv::p(input.tmax);
    return_if!(raw.t.hi <= start.lo || raw.t.lo >= end.hi => Ok(false));
    reject_if!(raw.t.lo <= start.hi || raw.t.hi >= end.lo => Uncertifiable::UnresolvedRoot);
    let c = raw.cell;
    match raw.kind {
        Kind::Smooth | Kind::Cutoff => {
            select_value! {
                c.strict_contains(p[0], p[2])? => Ok(true),
                c.may_contain(p[0], p[2])? => Err(Uncertifiable::CoincidentEvent);
                otherwise Ok(false),
            }
        }
        Kind::EdgeX(_) | Kind::EntryX(_) => {
            let z1 = c.z0.add(Iv::p(c.sz))?;
            select_value! {
                p[2].lo > c.z0.hi && p[2].hi < z1.lo => Ok(true),
                p[2].hi < c.z0.lo || p[2].lo > z1.hi => Ok(false);
                otherwise Err(Uncertifiable::CoincidentEvent),
            }
        }
        Kind::EdgeZ(_) | Kind::EntryZ(_) => {
            let x1 = c.x0.add(Iv::p(c.sx))?;
            select_value! {
                p[0].lo > c.x0.hi && p[0].hi < x1.lo => Ok(true),
                p[0].hi < c.x0.lo || p[0].lo > x1.hi => Ok(false);
                otherwise Err(Uncertifiable::CoincidentEvent),
            }
        }
    }
}

fn enumerate(input: &SliceInput<'_>) -> Result<TrackedVec<Raw>, Uncertifiable> {
    let dem = &input.dem;
    let receiver = dem.cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let o = origin(
        &Context {
            input,
            receiver,
            blocker: receiver,
        },
        input.dependent,
    )?;
    let ymax = Iv::p(dem.max_h())
        .sub(Iv::p(o[1].v.lo))?
        .div(Iv::p(input.omega[1]))?;
    let t_bound = up(ymax.hi).min(input.tmax);
    let mut out = TrackedVec::new("inverse-cert-candidates");
    for cz in 0..dem.height - 1 {
        for cx in 0..dem.width - 1 {
            let cell = dem.cell(cx, cz)?;
            let ctx = Context {
                input,
                receiver,
                blocker: cell,
            };
            for d in isolate_1d(input.dependent, |d| {
                Ok(scalar_event(&ctx, d, Kind::Cutoff)?.0)
            })?
            .iter()
            .copied()
            {
                let raw = Raw {
                    kind: Kind::Cutoff,
                    dep: d,
                    t: Iv::p(input.tmin),
                    cell,
                    class: EventClass::Cutoff,
                };
                // tmin is a boundary event, not an admissible hit itself.
                apply_if!(cutoff_in_cell(raw, input)? => out.push(raw)?)
            }
            if t_bound > input.tmin {
                for (d, t) in isolate_2d(
                    input.dependent,
                    Iv::bounds(input.tmin, t_bound),
                    |d, t| {
                        let tv = Ad::var(t, 2);
                        Ok((gap(&ctx, d, tv)?, gap_t(&ctx, d, tv)?))
                    },
                )?
                .iter()
                .copied()
                {
                    let raw = Raw {
                        kind: Kind::Smooth,
                        dep: d,
                        t,
                        cell,
                        class: EventClass::SmoothGrazing,
                    };
                    apply_if!(root_in_cell(raw, input)? => out.push(raw)?)
                }
            }
            // Each grid edge is enumerated once: left/bottom edges of every cell,
            // plus the right/top DEM perimeter of the final row/column.
            let mut append_edge = |kind, class| -> Result<(), Uncertifiable> {
                for d in isolate_edge(&ctx, input.dependent, kind)?.iter().copied() {
                    let (_, t) = scalar_event(&ctx, d, kind)?;
                    let raw = Raw {
                        kind,
                        dep: d,
                        t,
                        cell,
                        class,
                    };
                    apply_if!(root_in_cell(raw, input)? => out.push(raw)?)
                }
                Ok(())
            };
            let x_class = select_value!(cx == 0 =>
                EventClass::PerimeterX; otherwise EventClass::CreaseX);
            append_edge(Kind::EdgeX(cell.x0), x_class)?;
            let z_class = select_value!(cz == 0 =>
                EventClass::PerimeterZ; otherwise EventClass::CreaseZ);
            append_edge(Kind::EdgeZ(cell.z0), z_class)?;
            apply_if! {
                cx == dem.width - 2 => append_edge(
                    Kind::EdgeX(cell.x0.add(Iv::p(cell.sx))?),
                    EventClass::PerimeterX,
                )?,
                cz == dem.height - 2 => append_edge(
                    Kind::EdgeZ(cell.z0.add(Iv::p(cell.sz))?),
                    EventClass::PerimeterZ,
                )?,
            }
            // The strict tmin test on the conservative below-surface entry
            // creates a separate boundary where an edge's entry time equals
            // tmin while the ray is below that edge. F=0 edge roots alone do
            // not cover it.
            let entry_edges = [
                Some(Kind::EntryX(cell.x0)),
                Some(Kind::EntryZ(cell.z0)),
                option_if!(cx == dem.width - 2 => Kind::EntryX(cell.x0.add(Iv::p(cell.sx))?)),
                option_if!(cz == dem.height - 2 => Kind::EntryZ(cell.z0.add(Iv::p(cell.sz))?)),
            ];
            for kind in entry_edges.into_iter().flatten() {
                for d in isolate_1d(input.dependent, |d| Ok(scalar_event(&ctx, d, kind)?.0))?
                    .iter()
                    .copied()
                {
                    let (_, t) = scalar_event(&ctx, d, kind)?;
                    let class = match kind {
                        Kind::EntryX(_) => EventClass::CellEntryX,
                        Kind::EntryZ(_) => EventClass::CellEntryZ,
                        _ => unreachable!(),
                    };
                    let raw = Raw {
                        kind,
                        dep: d,
                        t,
                        cell,
                        class,
                    };
                    apply_if!(entry_in_cell(raw, input)? => out.push(raw)?)
                }
            }
        }
    }
    let mut inside = TrackedVec::with_capacity(out.len(), "inverse-cert-inside-roots")?;
    for raw in out.iter().copied() {
        apply_if!(receiver_root_in_cell(raw, input)? => inside.push(raw)?)
    }
    let mut out = inside;
    out.sort_unstable_by(|a, b| a.dep.lo.total_cmp(&b.dep.lo));
    reject_if!(for pair in out.windows(2);
        pair[0].dep.hi >= pair[1].dep.lo => Uncertifiable::CoincidentEvent);
    Ok(out)
}

fn receiver_root_in_cell(raw: Raw, input: &SliceInput<'_>) -> Result<bool, Uncertifiable> {
    let cell = input
        .dem
        .cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let (low, high) = match input.chart {
        Chart::DependentX => (cell.x0, cell.x0.add(Iv::p(cell.sx))?),
        Chart::DependentZ => (cell.z0, cell.z0.add(Iv::p(cell.sz))?),
    };
    select_value! {
        raw.dep.lo > low.hi && raw.dep.hi < high.lo => Ok(true),
        raw.dep.hi < low.lo || raw.dep.lo > high.hi => Ok(false);
        otherwise Err(Uncertifiable::CoincidentEvent),
    }
}

fn cutoff_in_cell(raw: Raw, input: &SliceInput<'_>) -> Result<bool, Uncertifiable> {
    let ctx = Context {
        input,
        receiver: input
            .dem
            .cell(input.receiver_cell.0, input.receiver_cell.1)?,
        blocker: raw.cell,
    };
    let p = event_position(&ctx, raw.dep, raw.t)?;
    select_value! {
        raw.cell.strict_contains(p[0], p[2])? => Ok(true),
        raw.cell.may_contain(p[0], p[2])? => Err(Uncertifiable::CoincidentEvent);
        otherwise Ok(false),
    }
}

fn entry_in_cell(raw: Raw, input: &SliceInput<'_>) -> Result<bool, Uncertifiable> {
    let ctx = Context {
        input,
        receiver: input
            .dem
            .cell(input.receiver_cell.0, input.receiver_cell.1)?,
        blocker: raw.cell,
    };
    let p = event_position(&ctx, raw.dep, raw.t)?;
    let c = raw.cell;
    let segment = match raw.kind {
        Kind::EntryX(_) => {
            let end = c.z0.add(Iv::p(c.sz))?;
            return_if!(p[2].hi < c.z0.lo || p[2].lo > end.hi => Ok(false));
            p[2].lo > c.z0.hi && p[2].hi < end.lo
        }
        Kind::EntryZ(_) => {
            let end = c.x0.add(Iv::p(c.sx))?;
            return_if!(p[0].hi < c.x0.lo || p[0].lo > end.hi => Ok(false));
            p[0].lo > c.x0.hi && p[0].hi < end.lo
        }
        _ => return Err(Uncertifiable::InvalidInput),
    };
    reject_if!(!segment => Uncertifiable::CoincidentEvent);
    let f = gap(&ctx, raw.dep, Ad::c(raw.t))?.v;
    select_value! {
        f.hi < 0.0 => Ok(true),
        f.lo > 0.0 => Ok(false);
        otherwise Err(Uncertifiable::CoincidentEvent),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Visibility {
    Lit,
    Shadow,
}

fn axis_span(
    o: Iv,
    a: Iv,
    b: Iv,
    w: f64,
    tmin: f64,
    tmax: f64,
) -> Result<Option<(Iv, Iv)>, Uncertifiable> {
    if w == 0.0 {
        return_if! {
            o.lo > a.hi && o.hi < b.lo => Ok(Some((Iv::p(tmin), Iv::p(tmax)))),
            o.hi < a.lo || o.lo > b.hi => Ok(None),
        }
        return Err(Uncertifiable::FirstHit);
    }
    let t0 = a.sub(o)?.div(Iv::p(w))?;
    let t1 = b.sub(o)?.div(Iv::p(w))?;
    Ok(Some(if w > 0.0 { (t0, t1) } else { (t1, t0) }))
}

fn classify(input: &SliceInput<'_>, dep: f64) -> Result<Visibility, Uncertifiable> {
    let receiver = input
        .dem
        .cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let base = Context {
        input,
        receiver,
        blocker: receiver,
    };
    let o = origin(&base, Iv::p(dep))?;
    for cz in 0..input.dem.height - 1 {
        for cx in 0..input.dem.width - 1 {
            let blocker = input.dem.cell(cx, cz)?;
            let x1 = blocker.x0.add(Iv::p(blocker.sx))?;
            let z1 = blocker.z0.add(Iv::p(blocker.sz))?;
            let_or! {
                Some((xe, xx)) = axis_span(
                    o[0].v,
                    blocker.x0,
                    x1,
                    input.omega[0],
                    input.tmin,
                    input.tmax,
                )? => continue,
                Some((ze, zx)) = axis_span(
                    o[2].v,
                    blocker.z0,
                    z1,
                    input.omega[2],
                    input.tmin,
                    input.tmax,
                )? => continue,
            }
            repeat_calls! { bind [record Iv; fields (lo, hi)];
                enter => (xe.lo.max(ze.lo).max(input.tmin), xe.hi.max(ze.hi).max(input.tmin)),
                exit => (xx.lo.min(zx.lo).min(input.tmax), xx.hi.min(zx.hi).min(input.tmax)),
            };
            continue_if!(enter.lo > exit.hi);
            let ctx = Context {
                input,
                receiver,
                blocker,
            };
            let full = Iv::bounds(enter.lo, exit.hi);
            continue_if!(gap(&ctx, Iv::p(dep), Ad::c(full))?.v.lo > 0.0);
            reject_if!(enter.hi >= exit.lo => Uncertifiable::FirstHit);
            let admissible_entry = if enter.lo > input.tmin && enter.hi < input.tmax {
                true
            } else if enter.hi == input.tmin {
                false
            } else {
                return Err(Uncertifiable::FirstHit);
            };
            let entry_gap = gap(&ctx, Iv::p(dep), Ad::c(enter))?.v;
            return_if!(admissible_entry && entry_gap.hi < 0.0 => Ok(Visibility::Shadow));
            let mut todo = TrackedVec::new("inverse-cert-first-hit-queue");
            todo.push(full)?;
            let mut interior_sign = None;
            while let Some(t) = todo.pop() {
                let g = gap(&ctx, Iv::p(dep), Ad::c(t))?.v;
                if let Some(s) = g.sign() {
                    let a = t.lo.max(enter.hi);
                    let b = t.hi.min(exit.lo);
                    if a < b {
                        return_if! {
                            s < 0 && admissible_entry => Ok(Visibility::Shadow),
                            interior_sign.is_some_and(|prev| prev != s) => Ok(Visibility::Shadow),
                        }
                        interior_sign = Some(s);
                    }
                    continue;
                }
                let a = t.lo.max(enter.hi);
                let b = t.hi.min(exit.lo);
                if let Some(m) = midpoint(a, b) {
                    if let Some(s) = gap(&ctx, Iv::p(dep), Ad::c(Iv::p(m)))?.v.sign() {
                        if interior_sign.is_some_and(|prev| prev != s) {
                            // Two strict interior samples with opposite signs
                            // force an admissible root inside this bilinear cell.
                            return Ok(Visibility::Shadow);
                        }
                        interior_sign = Some(s);
                    }
                }
                let m = midpoint(t.lo, t.hi).ok_or(Uncertifiable::FirstHit)?;
                todo.push(Iv { lo: m, hi: t.hi })?;
                todo.push(Iv { lo: t.lo, hi: m })?;
            }
            reject_if!(admissible_entry && entry_gap.sign().is_none() => Uncertifiable::FirstHit);
        }
    }
    Ok(Visibility::Lit)
}

fn cross_iv(a: [Iv; 3], b: [Iv; 3]) -> Result<[Iv; 3], Uncertifiable> {
    Ok([
        a[1].mul(b[2])?.sub(a[2].mul(b[1])?)?,
        a[2].mul(b[0])?.sub(a[0].mul(b[2])?)?,
        a[0].mul(b[1])?.sub(a[1].mul(b[0])?)?,
    ])
}
fn dot_iv(a: [Ad; 3], b: [Iv; 3]) -> Result<Ad, Uncertifiable> {
    a[0].mul(Ad::c(b[0]))?
        .add(a[1].mul(Ad::c(b[1]))?)?
        .add(a[2].mul(Ad::c(b[2]))?)
}

fn ad_abs(a: Ad) -> Result<Ad, Uncertifiable> {
    match a.v.sign() {
        Some(1) => Ok(a),
        Some(-1) => Ok(a.neg()),
        _ => Err(Uncertifiable::Density),
    }
}

fn camera_density(
    input: &SliceInput<'_>,
    dep: Iv,
) -> Result<Option<CameraProposal>, Uncertifiable> {
    let cam = &input.camera;
    reject_if! {
        cam.width == 0
            || cam.height == 0
            || cam.pixel_x >= cam.width
            || cam.pixel_y >= cam.height
            || cam.fov_y <= 0.0
            || cam.half_h <= 0.0
            || cam.half_w <= 0.0
            || cam.aspect <= 0.0
            || cam.camera_exposure <= 0.0
            || !field_values!(cam; fov_y, half_h, half_w, aspect, camera_exposure)
            .into_iter()
            .chain(cam.origin)
            .chain(cam.right)
            .chain(cam.up)
            .chain(cam.forward)
            .all(f64::is_finite) => Uncertifiable::InvalidInput,
    }
    let receiver = input
        .dem
        .cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let (x, z) = coords(input, dep);
    let h = receiver.h(x, z)?;
    let p = [x, h, z];
    let delta = try_components(|k| p[k].sub(Ad::c(Iv::p(cam.origin[k]))))?;
    reject_if!(cam.origin[1] <= input.dem.max_h() => Uncertifiable::Camera);
    // Along camera-to-receiver t in [0,1], the gap is strictly decreasing
    // across every DEM cell. With the origin above the global height maximum,
    // the receiver is its unique first terrain intersection.
    for cz in 0..input.dem.height - 1 {
        for cx in 0..input.dem.width - 1 {
            let c = input.dem.cell(cx, cz)?;
            let z1 = c.z0.add(Iv::p(c.sz))?;
            let x1 = c.x0.add(Iv::p(c.sx))?;
            let hx = c
                .hx(Ad::c(Iv::bounds(c.z0.lo, z1.hi)))?
                .v;
            let hz = c
                .hz(Ad::c(Iv::bounds(c.x0.lo, x1.hi)))?
                .v;
            let slope = delta[1]
                .v
                .sub(hx.mul(delta[0].v)?)?
                .sub(hz.mul(delta[2].v)?)?;
            reject_if!(slope.hi >= 0.0 => Uncertifiable::Camera);
        }
    }
    let r = cam.right.map(Iv::p);
    let u = cam.up.map(Iv::p);
    let f = cam.forward.map(Iv::p);
    let nr = dot_iv(delta, cross_iv(u, f)?)?;
    let nu = dot_iv(delta, cross_iv(f, r)?)?;
    let nf = dot_iv(delta, cross_iv(r, u)?)?;
    let determinant = dot_iv([Ad::c(r[0]), Ad::c(r[1]), Ad::c(r[2])], cross_iv(u, f)?)?.v;
    reject_if!(determinant.sign().is_none() || nf.v.div(determinant)?.lo <= 0.0 =>
        Uncertifiable::Camera);
    let ndcx = nr.div(nf)?.div(Ad::c(Iv::p(cam.half_w)))?;
    let ndcy = nu.div(nf)?.div(Ad::c(Iv::p(cam.half_h)))?;
    let two = Ad::c(Iv::p(2.0));
    let one = Ad::c(Iv::p(1.0));
    let jx = ndcx
        .add(one)?
        .div(two)?
        .mul(Ad::c(Iv::p(cam.width as f64)))?
        .sub(Ad::c(Iv::p(cam.pixel_x as f64 + 0.5)))?;
    let jy = one
        .sub(ndcy)?
        .div(two)?
        .mul(Ad::c(Iv::p(cam.height as f64)))?
        .sub(Ad::c(Iv::p(cam.pixel_y as f64 + 0.5)))?;
    return_if!(jx.v.hi <= -0.5 || jx.v.lo >= 0.5 || jy.v.hi <= -0.5 || jy.v.lo >= 0.5 => Ok(None));
    reject_if!(jx.v.lo <= -0.5 || jx.v.hi >= 0.5 || jy.v.lo <= -0.5 || jy.v.hi >= 0.5 =>
        Uncertifiable::Density);
    // The tent proposal has a kink at jitter zero; a straddling interval is
    // rejected instead of hiding an undefined derivative branch.
    let ax = ad_abs(jx)?;
    let ay = ad_abs(jy)?;
    let px = Iv::p(2.0).mul(Iv::p(1.0).sub(Iv::p(2.0).mul(ax.v)?)?)?;
    let py = Iv::p(2.0).mul(Iv::p(1.0).sub(Iv::p(2.0).mul(ay.v)?)?)?;
    reject_if!(px.lo <= 0.0 || py.lo <= 0.0 => Uncertifiable::Density);
    let (ix, iz) = match input.chart {
        Chart::DependentX => (0, 1),
        Chart::DependentZ => (1, 0),
    };
    let jac = jx.d[ix].mul(jy.d[iz])?.sub(jx.d[iz].mul(jy.d[ix])?)?;
    reject_if!(jac.sign().is_none() => Uncertifiable::Density);
    let jacobian = jac.abs();
    Ok(Some(CameraProposal {
        jitter_x: jx.v,
        jitter_y: jy.v,
        tent_pdf_x: px,
        tent_pdf_y: py,
        jacobian,
        density: px.mul(py)?.mul(jacobian)?,
    }))
}

fn validate_slice(input: &SliceInput<'_>) -> Result<(), Uncertifiable> {
    input.dem.validate()?;
    reject_if! {
        input.receiver_cell.0 >= input.dem.width - 1
            || input.receiver_cell.1 >= input.dem.height - 1
            || ![input.free, input.tmin, input.tmax, input.normal_offset]
                .into_iter()
                .chain(input.omega)
                .all(f64::is_finite)
            || input.omega[1] <= 0.0
            || input.tmin != 0.001
            || input.tmax != 1e30
            || input.normal_offset != 0.001
            || !input.dependent.lo.is_finite()
            || !input.dependent.hi.is_finite()
            || input.dependent.lo >= input.dependent.hi => Uncertifiable::InvalidInput,
    }
    let cell = input
        .dem
        .cell(input.receiver_cell.0, input.receiver_cell.1)?;
    let x1 = cell.x0.add(Iv::p(cell.sx))?;
    let z1 = cell.z0.add(Iv::p(cell.sz))?;
    match input.chart {
        Chart::DependentX
            if input.dependent.lo < cell.x0.lo
                || input.dependent.hi > x1.hi
                || input.free <= cell.z0.hi
                || input.free >= z1.lo =>
        {
            return Err(Uncertifiable::InvalidInput)
        }
        Chart::DependentZ
            if input.dependent.lo < cell.z0.lo
                || input.dependent.hi > z1.hi
                || input.free <= cell.x0.hi
                || input.free >= x1.lo =>
        {
            return Err(Uncertifiable::InvalidInput)
        }
        _ => {}
    }
    // The finite ray cutoff is not otherwise an enumerated event family.
    // Prove that every sun ray on this receiver tile is strictly above the
    // entire DEM before tmax, so F(tmax)=0 is impossible. This also bounds
    // every smooth-grazing time used by the isolator.
    let ctx = Context {
        input,
        receiver: cell,
        blocker: cell,
    };
    let oy = origin(&ctx, input.dependent)?[1].v;
    let escape = Iv::p(input.dem.max_h())
        .sub(Iv::p(oy.lo))?
        .div(Iv::p(input.omega[1]))?;
    reject_if!(escape.hi >= input.tmax => Uncertifiable::InvalidInput);
    Ok(())
}

/// Exhaustively enumerate and certify the events of one sampled receiver
/// slice. An empty successful result is a valid zero-event result. Any unresolved root,
/// first-hit ordering, camera support, or density rejects the whole slice.
pub(crate) fn certify_slice(
    input: &SliceInput<'_>,
) -> Result<TrackedVec<CertifiedEvent>, Uncertifiable> {
    validate_slice(input)?;
    // Pixel jitter has compact support. An entire receiver cell projecting
    // outside this pixel cannot contribute an event, even if its geometry has
    // unrelated degeneracies. This range exclusion is certified before the
    // expensive root search and cannot hide an in-support root.
    match camera_density(input, input.dependent) {
        Ok(None) => return Ok(TrackedVec::new("inverse-cert-slice-events")),
        Ok(Some(_)) | Err(Uncertifiable::Density) => {
            // A whole receiver cell can straddle a pixel-support edge or a
            // tent-density kink even when each event is regular. Only the
            // strict outside proof may cull it; certify density at each root.
        }
        Err(e) => return Err(e),
    }
    let roots = enumerate(input)?;
    let mut output = TrackedVec::new("inverse-cert-slice-events");
    let free_span = match input.chart {
        Chart::DependentX => Iv::p(input.dem.sz).mul(Iv::p((input.dem.height - 1) as f64))?,
        Chart::DependentZ => Iv::p(input.dem.sx).mul(Iv::p((input.dem.width - 1) as f64))?,
    };
    let q = Iv::p(0.5).div(free_span)?;
    reject_if!(q.lo <= 0.0 => Uncertifiable::Density);
    for (i, raw) in roots.iter().copied().enumerate() {
        let left_bound = select_value!(i == 0 => input.dependent.lo; otherwise roots[i - 1].dep.hi);
        let right_bound = select_value!(i + 1 == roots.len() =>
            input.dependent.hi; otherwise roots[i + 1].dep.lo);
        let left = midpoint(left_bound, raw.dep.lo).ok_or(Uncertifiable::FirstHit)?;
        let right = midpoint(raw.dep.hi, right_bound).ok_or(Uncertifiable::FirstHit)?;
        let receiver = input
            .dem
            .cell(input.receiver_cell.0, input.receiver_cell.1)?;
        let (edge0, edge1) = match input.chart {
            Chart::DependentX => (receiver.x0, receiver.x0.add(Iv::p(receiver.sx))?),
            Chart::DependentZ => (receiver.z0, receiver.z0.add(Iv::p(receiver.sz))?),
        };
        reject_if!(left <= edge0.hi || right >= edge1.lo => Uncertifiable::FirstHit);
        let lower = classify(input, left)?;
        let upper = classify(input, right)?;
        continue_if!(lower == upper);
        let ctx = Context {
            input,
            receiver: input
                .dem
                .cell(input.receiver_cell.0, input.receiver_cell.1)?,
            blocker: raw.cell,
        };
        let equation = match raw.kind {
            Kind::Smooth => gap(&ctx, raw.dep, Ad::var(raw.t, 2))?,
            _ => scalar_event(&ctx, raw.dep, raw.kind)?.0,
        };
        let du = equation.d[0];
        let ds = equation.d[1];
        reject_if!(du.sign().is_none() => Uncertifiable::Density);
        let au = du.abs();
        let as_ = ds.abs();
        let selected = match input.chart {
            Chart::DependentX if au.lo >= as_.hi => true,
            Chart::DependentX if au.hi < as_.lo => false,
            Chart::DependentZ if au.lo > as_.hi => true,
            Chart::DependentZ if au.hi <= as_.lo => false,
            _ => return Err(Uncertifiable::Density),
        };
        continue_if!(!selected);
        let_or!(Some(camera_proposal) = camera_density(input, raw.dep)? => continue);
        let density = camera_proposal.density;
        reject_if!(density.lo <= 0.0 => Uncertifiable::Density);
        // The consumer multiplies this by (loss_lit - loss_shadow). Growing
        // the lower-coordinate side contributes (loss_lower-loss_upper)*du/dθ,
        // where du/dθ=-Gθ/G_u. Keep G_u signed and orient by the proven side
        // classification; using |G_u| here would reverse some events.
        let orientation = select_value!(lower == Visibility::Lit =>
            Iv::p(1.0); otherwise Iv::p(-1.0));
        let factor = density.div(q)?.div(du)?.mul(orientation)?;
        let mut weight = [Iv::p(0.0); 3];
        for (k, v) in weight.iter_mut().enumerate() {
            *v = equation.d[3 + k].neg().mul(factor)?
        }
        let (receiver_xyz, normal_xyz) = receiver_point_normal(input, raw.dep)?;
        let receiver_cell = input
            .dem
            .cell(input.receiver_cell.0, input.receiver_cell.1)?;
        output.push(CertifiedEvent {
            class: raw.class,
            receiver: raw.dep,
            receiver_xyz,
            receiver_cell: input.receiver_cell,
            receiver_cell_world: [
                receiver_cell.x0,
                receiver_cell.x0.add(Iv::p(receiver_cell.sx))?,
                receiver_cell.z0,
                receiver_cell.z0.add(Iv::p(receiver_cell.sz))?,
            ],
            normal_xyz,
            pixel: [input.camera.pixel_x, input.camera.pixel_y],
            signed_sun_weight: weight,
            camera_proposal,
            sun_direction: input.omega,
            #[cfg(test)]
            lit_on_lower_side: lower == Visibility::Lit,
            camera: input.camera,
        })?;
    }
    Ok(output)
}

/// Scene-level producer for one globally drawn free coordinate. Every
/// receiver cell intersected by the sampled line is visited exactly once;
/// event boxes near an uncertain receiver-cell boundary reject the draw.
pub(crate) fn certify_scene_slice(
    input: &SceneSliceInput<'_>,
) -> Result<TrackedVec<CertifiedEvent>, Uncertifiable> {
    input.dem.validate()?;
    reject_if!(!input.free.is_finite() => Uncertifiable::InvalidInput);
    let (global0, global1) = match input.chart {
        Chart::DependentX => (
            Iv::p(input.dem.z0),
            Iv::p(input.dem.z0)
                .add(Iv::p(input.dem.sz).mul(Iv::p((input.dem.height - 1) as f64))?)?,
        ),
        Chart::DependentZ => (
            Iv::p(input.dem.x0),
            Iv::p(input.dem.x0)
                .add(Iv::p(input.dem.sx).mul(Iv::p((input.dem.width - 1) as f64))?)?,
        ),
    };
    reject_if!(input.free <= global0.hi || input.free >= global1.lo => Uncertifiable::InvalidInput);
    let mut events = TrackedVec::new("inverse-cert-scene-events");
    for cz in 0..input.dem.height - 1 {
        for cx in 0..input.dem.width - 1 {
            let cell = input.dem.cell(cx, cz)?;
            let (lo, hi) = match input.chart {
                Chart::DependentX => (cell.z0, cell.z0.add(Iv::p(cell.sz))?),
                Chart::DependentZ => (cell.x0, cell.x0.add(Iv::p(cell.sx))?),
            };
            continue_if!(input.free <= lo.lo || input.free >= hi.hi);
            reject_if!(input.free <= lo.hi || input.free >= hi.lo => Uncertifiable::CoincidentEvent);
            let (d0, d1) = match input.chart {
                Chart::DependentX => (cell.x0, cell.x0.add(Iv::p(cell.sx))?),
                Chart::DependentZ => (cell.z0, cell.z0.add(Iv::p(cell.sz))?),
            };
            let slice = record_fields! { SliceInput;
                (fields
                    dem: input.dem,
                    receiver_cell: (cx, cz),
                    chart: input.chart,
                    free: input.free,
                    dependent: Iv {
                        lo: d0.lo,
                        hi: d1.hi,
                    },
                )
                (from input; omega, tmin, tmax, normal_offset, camera)
            };
            let slice_events = certify_slice(&slice)?;
            try_each!(event in slice_events.iter().copied() => events.push(event));
        }
    }
    events.sort_unstable_by(|a, b| a.receiver.lo.total_cmp(&b.receiver.lo));
    reject_if!(for pair in events.windows(2);
        pair[0].receiver.hi >= pair[1].receiver.lo => Uncertifiable::CoincidentEvent);
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nadir_camera(pixel_x: u32, pixel_y: u32, width: u32, height: u32) -> Camera {
        let fov_y = 38.0_f64.to_radians();
        let half_h = (fov_y * 0.5).tan();
        let aspect = width as f64 / height as f64;
        Camera {
            origin: [0.0, 42.0, 0.001],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, -1.0],
            forward: [0.0, -1.0, 0.0],
            fov_y,
            half_h,
            half_w: half_h * aspect,
            aspect,
            camera_exposure: 1.0,
            width,
            height,
            pixel_x,
            pixel_y,
        }
    }

    fn gaussian_heights() -> Vec<f64> {
        let mut heights = Vec::with_capacity(16 * 16);
        for z in 0..16 {
            for x in 0..16 {
                let xx = -1.0 + 2.0 * x as f64 / 15.0;
                let zz = -1.0 + 2.0 * z as f64 / 15.0;
                let h = 8.0 * (-((xx - 0.35).powi(2) + (zz + 0.2).powi(2)) / 0.08).exp()
                    + 6.0 * (-((xx + 0.45).powi(2) + (zz - 0.4).powi(2)) / 0.06).exp()
                    + 4.0 * (-((xx + 0.1).powi(2) + (zz + 0.55).powi(2)) / 0.05).exp()
                    + 1.2 * (0.5 + 0.5 * xx);
                heights.push(f64::from(h as f32));
            }
        }
        heights
    }

    #[test]
    fn gaussian_scene_certifies_smooth_and_crease_without_planar_cells() {
        let heights = gaussian_heights();
        let spacing = f64::from(32.0_f32 / 15.0);
        let origin = f64::from(-(15.0_f32) * spacing as f32 * 0.5);
        let dem = Dem {
            width: 16,
            height: 16,
            x0: origin,
            z0: origin,
            sx: spacing,
            sz: spacing,
            heights: &heights,
        };
        let az = 215.0_f64.to_radians();
        let el = 30.0_f64.to_radians();
        let omega = [az.cos() * el.cos(), el.sin(), az.sin() * el.cos()];
        for (free, camera, expected) in [
            (
                -2.5,
                nadir_camera(39, 68, 96, 96),
                EventClass::SmoothGrazing,
            ),
            (10.0, nadir_camera(82, 61, 96, 96), EventClass::CreaseX),
        ] {
            let input = SceneSliceInput {
                dem,
                chart: Chart::DependentZ,
                free,
                omega,
                camera,
                tmin: 0.001,
                tmax: 1e30,
                normal_offset: 0.001,
            };
            let events = certify_scene_slice(&input).expect("Gaussian slice must certify");
            assert!(events.iter().any(|e| e.class == expected));
            let projected = project_gpu_events(
                &events,
                &camera,
                DiscreteDraw {
                    replicate_count: 2,
                    frame_count: 4,
                    samples_per_frame: 4,
                    frame: 1,
                    sample: 2,
                },
            )
            .expect("accepted interval events must project");
            assert!(projected
                .iter()
                .all(|e| e.absolute_error.iter().all(|v| v.is_finite())));
            // An ideal interior receiver can round onto a cell edge in f32.
            // Reject that projection before the GPU can take another branch.
            let mut edge_rounded = events[0];
            edge_rounded.receiver_cell = (0, 0);
            edge_rounded.receiver_cell_world = [Iv::p(0.0), Iv::p(1.0), Iv::p(0.0), Iv::p(1.0)];
            edge_rounded.receiver_xyz[0] = Iv::p(1.0 - 2.0_f64.powi(-25));
            edge_rounded.receiver_xyz[2] = Iv::p(0.5);
            assert_eq!(
                project_gpu_events(
                    &[edge_rounded],
                    &camera,
                    DiscreteDraw {
                        replicate_count: 2,
                        frame_count: 4,
                        samples_per_frame: 4,
                        frame: 1,
                        sample: 2,
                    }
                )
                .unwrap_err(),
                Uncertifiable::Density
            );
            let wrong_camera = Camera {
                origin: [0.0, 43.0, 0.001],
                ..camera
            };
            assert_eq!(
                project_gpu_events(
                    &events,
                    &wrong_camera,
                    DiscreteDraw {
                        replicate_count: 2,
                        frame_count: 4,
                        samples_per_frame: 4,
                        frame: 1,
                        sample: 2,
                    }
                )
                .unwrap_err(),
                Uncertifiable::InvalidInput
            );
        }
    }

    fn event_camera(half_span: f64) -> Camera {
        Camera {
            origin: [0.0, 10.0, 0.0],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, -1.0],
            forward: [0.0, -1.0, 0.0],
            fov_y: 2.0 * half_span.atan(),
            half_h: half_span,
            half_w: half_span,
            aspect: 1.0,
            camera_exposure: 1.0,
            width: 1,
            height: 1,
            pixel_x: 0,
            pixel_y: 0,
        }
    }

    fn event_slice(
        [width, height]: [usize; 2],
        heights: &[f64],
        spacing: f64,
        chart: Chart,
        free: f64,
        omega: [f64; 3],
        camera: Camera,
    ) -> SliceInput<'_> {
        SliceInput {
            dem: Dem {
                width,
                height,
                x0: 0.0,
                z0: 0.0,
                sx: spacing,
                sz: spacing,
                heights,
            },
            receiver_cell: (0, 0),
            chart,
            free,
            dependent: Iv {
                lo: 0.0,
                hi: spacing,
            },
            omega,
            tmin: 0.001,
            tmax: 1e30,
            normal_offset: 0.001,
            camera,
        }
    }

    #[test]
    fn bilinear_dem_perimeter_events_are_certified_in_both_charts() {
        let x_heights = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let z_heights = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
        let camera = event_camera(0.1);
        for (width, height, heights, chart, omega, expected) in [
            (
                3,
                2,
                &x_heights[..],
                Chart::DependentX,
                [3.0_f64.sqrt() / 2.0, 0.5, 0.0],
                EventClass::PerimeterX,
            ),
            (
                2,
                3,
                &z_heights[..],
                Chart::DependentZ,
                [0.0, 0.5, 3.0_f64.sqrt() / 2.0],
                EventClass::PerimeterZ,
            ),
        ] {
            let input = event_slice([width, height], heights, 1.0, chart, 0.5, omega, camera);
            let events = certify_slice(&input).expect("perimeter fixture must certify");
            assert_eq!(events.len(), 1);
            assert_eq!(events[0].class, expected);
            assert!(events[0]
                .signed_sun_weight
                .iter()
                .all(|v| v.lo.is_finite() && v.hi.is_finite()));
        }
    }

    #[test]
    fn strict_tmin_cutoff_and_below_entry_events_are_certified() {
        let cutoff = [
            0.0, 0.0, 0.0, 0.0, 0.004, 0.002, 0.0, 0.0, 0.0, 0.0, 0.0, 0.004, 0.002, 0.0,
        ];
        let entry_x = [0.0, 0.0, 0.004, 0.004, 0.0, 0.0, 0.004, 0.004];
        let entry_z = [0.0, 0.0, 0.0, 0.0, 0.004, 0.004, 0.004, 0.004];
        let camera = event_camera(0.0005);
        let c = 3.0_f64.sqrt() / 2.0;
        for (width, height, spacing, heights, chart, free, omega, expected) in [
            (
                7,
                2,
                0.0002,
                &cutoff[..],
                Chart::DependentX,
                0.0001,
                [c, 0.5, 0.0],
                EventClass::Cutoff,
            ),
            (
                4,
                2,
                0.0006,
                &entry_x[..],
                Chart::DependentX,
                0.0003,
                [c, 0.5, 0.0],
                EventClass::CellEntryX,
            ),
            (
                2,
                4,
                0.0006,
                &entry_z[..],
                Chart::DependentZ,
                0.0003,
                [0.0, 0.5, c],
                EventClass::CellEntryZ,
            ),
        ] {
            let input = event_slice(
                [width, height],
                heights,
                spacing,
                chart,
                free,
                omega,
                camera,
            );
            let events = certify_slice(&input).expect("strict ray interval fixture must certify");
            assert_eq!(events.len(), 1, "{expected:?}");
            assert_eq!(events[0].class, expected);
            assert!(!events[0].lit_on_lower_side);
            assert!(events[0].signed_sun_weight.iter().any(|v| v.lo > 0.0));
        }
    }

    #[test]
    fn environment_lookup_rejects_f32_texel_boundary_ambiguity() {
        assert_eq!(
            stable_environment_texel(Iv::p(0.25), 2).expect("interior texel"),
            0
        );
        assert_eq!(
            stable_environment_texel(
                Iv {
                    lo: 0.499_999_9,
                    hi: 0.500_000_1,
                },
                2,
            )
            .unwrap_err(),
            Uncertifiable::UnresolvedRoot,
        );
    }

    #[test]
    fn high_exposure_reinhard_loss_rejects_outside_wgsl_division_accuracy_domain() {
        // This exposure is finite in f32, but `1 + linear * exposure` is
        // larger than WGSL's documented 2^126 division-divisor ceiling.  A
        // loss certificate must fail closed instead of assigning it a 2.5-ULP
        // error budget.
        assert_eq!(
            wgsl_loss_interval([Iv::p(1.0); 3], [0.0; 3], 1.0e38_f32, 0.0).unwrap_err(),
            Uncertifiable::UnresolvedRoot,
        );
    }
}
