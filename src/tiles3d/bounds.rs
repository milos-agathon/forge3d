//! Bounding volume types for 3D Tiles
//!
//! World-space math here is f64 end to end (MENSURA): geodetic regions go
//! through the full-precision geocentric conversion and are never truncated
//! to f32 — ECEF magnitudes are ~6.38e6 m, where an f32 mantissa costs ≈0.5 m.

use glam::{DMat4, DVec3};
use serde::{Deserialize, Serialize};

use crate::geo::units::{Ellipsoidal, Height};

/// Bounding volume for a 3D Tile
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum BoundingVolume {
    /// Axis-aligned bounding box
    Box(BoundingBox),
    /// Bounding sphere
    Sphere(BoundingSphere),
    /// Geographic region (WGS84)
    Region(BoundingRegion),
}

/// Oriented bounding box defined by center and half-axes
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundingBox {
    /// 12 world-space coordinates: [cx, cy, cz, xx, xy, xz, yx, yy, yz, zx, zy, zz]
    /// center (3) + x-axis half-length (3) + y-axis (3) + z-axis (3)
    #[serde(rename = "box")]
    pub data: [f64; 12],
}

/// Bounding sphere defined by center and radius
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundingSphere {
    /// 4 world-space coordinates: [cx, cy, cz, radius]
    pub sphere: [f64; 4],
}

/// Geographic bounding region in WGS84
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundingRegion {
    /// 6 floats: [west, south, east, north, min_height, max_height]
    /// Longitude/latitude in radians, heights in meters
    pub region: [f64; 6],
}

impl BoundingVolume {
    /// Get the center point of the bounding volume, in f64 world space.
    pub fn center(&self) -> DVec3 {
        match self {
            Self::Box(b) => DVec3::new(b.data[0], b.data[1], b.data[2]),
            Self::Sphere(s) => DVec3::new(s.sphere[0], s.sphere[1], s.sphere[2]),
            Self::Region(r) => {
                let span = select_value! {
                    r.region[2] < r.region[0] => r.region[2] - r.region[0] + std::f64::consts::TAU;
                    otherwise r.region[2] - r.region[0],
                };
                let lon = (r.region[0] + span / 2.0 + std::f64::consts::PI)
                    .rem_euclid(std::f64::consts::TAU)
                    - std::f64::consts::PI;
                let lat = (r.region[1] + r.region[3]) / 2.0;
                // 3D Tiles region heights are ellipsoidal metres per spec §8.
                let height = Height::<Ellipsoidal>::new((r.region[4] + r.region[5]) / 2.0);
                wgs84_to_ecef(lon, lat, height)
            }
        }
    }

    /// Get approximate radius for SSE calculation, in metres (f64).
    pub fn radius(&self) -> f64 {
        match self {
            Self::Box(b) => {
                let x_len = DVec3::new(b.data[3], b.data[4], b.data[5]).length();
                let y_len = DVec3::new(b.data[6], b.data[7], b.data[8]).length();
                let z_len = DVec3::new(b.data[9], b.data[10], b.data[11]).length();
                (x_len * x_len + y_len * y_len + z_len * z_len).sqrt()
            }
            Self::Sphere(s) => s.sphere[3],
            Self::Region(r) => {
                // region[] is [west, south, east, north] in RADIANS. The
                // east-west arc shrinks with cos(latitude); use the region's
                // central latitude and the half-diagonal of the box.
                const R: f64 = 6_378_137.0;
                let d_lon = select_value! {
                    r.region[2] < r.region[0] => r.region[2] - r.region[0] + std::f64::consts::TAU;
                    otherwise r.region[2] - r.region[0],
                };
                let d_lat = (r.region[3] - r.region[1]).abs();
                let d_h = (r.region[5] - r.region[4]).abs();
                let lat_c = (r.region[1] + r.region[3]) / 2.0;
                let half_ew = d_lon / 2.0 * R * lat_c.cos();
                let half_ns = d_lat / 2.0 * R;
                let half_h = d_h / 2.0;
                (half_ew * half_ew + half_ns * half_ns + half_h * half_h).sqrt()
            }
        }
    }

    /// Transform the bounding volume by a matrix
    pub fn transform(&self, matrix: &DMat4) -> Self {
        match self {
            Self::Box(b) => {
                let center = matrix.transform_point3(DVec3::new(b.data[0], b.data[1], b.data[2]));
                let x_axis = matrix.transform_vector3(DVec3::new(b.data[3], b.data[4], b.data[5]));
                let y_axis = matrix.transform_vector3(DVec3::new(b.data[6], b.data[7], b.data[8]));
                let z_axis =
                    matrix.transform_vector3(DVec3::new(b.data[9], b.data[10], b.data[11]));
                Self::Box(BoundingBox {
                    data: [
                        center.x, center.y, center.z, x_axis.x, x_axis.y, x_axis.z, y_axis.x,
                        y_axis.y, y_axis.z, z_axis.x, z_axis.y, z_axis.z,
                    ],
                })
            }
            Self::Sphere(s) => {
                let center =
                    matrix.transform_point3(DVec3::new(s.sphere[0], s.sphere[1], s.sphere[2]));
                let scale = matrix.to_scale_rotation_translation().0;
                let max_scale = scale.x.max(scale.y).max(scale.z);
                Self::Sphere(BoundingSphere {
                    sphere: [center.x, center.y, center.z, s.sphere[3] * max_scale],
                })
            }
            Self::Region(_) => self.clone(),
        }
    }

    /// Check if this volume intersects a frustum (simplified AABB check).
    /// Clip-space math runs in f64 so ECEF-magnitude centers keep precision.
    pub fn intersects_frustum(&self, view_proj: &DMat4) -> bool {
        let center = self.center();
        let radius = self.radius();
        // wgpu clip space: -w <= x,y <= w and 0 <= z <= w.
        // Pull each half-space back to world space before comparing its radius.
        let rows = view_proj.transpose();
        let x = rows.x_axis;
        let y = rows.y_axis;
        let z = rows.z_axis;
        let w = rows.w_axis;
        [w + x, w - x, w + y, w - y, z, w - z]
            .iter()
            .all(|plane| plane.dot(center.extend(1.0)) >= -radius * plane.truncate().length())
    }

    /// True unless this is a `Region` carrying a non-finite or out-of-range
    /// coordinate. 3D-Tiles regions are `[west, south, east, north, minH,
    /// maxH]` with west/east in [-π, π] and south/north in [-π/2, π/2] radians
    /// (west > east is allowed for antimeridian crossings). Validating this at
    /// tileset ingest keeps [`Self::center`]'s typed WGS84→ECEF conversion
    /// panic-free on untrusted `tileset.json` data.
    pub fn region_is_well_formed(&self) -> bool {
        use core::f64::consts::{FRAC_PI_2, PI};
        match self {
            BoundingVolume::Region(r) => {
                r.region.iter().all(|v| v.is_finite())
                    && (-FRAC_PI_2..=FRAC_PI_2).contains(&r.region[1])
                    && (-FRAC_PI_2..=FRAC_PI_2).contains(&r.region[3])
                    && (-PI..=PI).contains(&r.region[0])
                    && (-PI..=PI).contains(&r.region[2])
            }
            BoundingVolume::Box(_) | BoundingVolume::Sphere(_) => true,
        }
    }
}

/// Convert WGS84 geodetic coordinates (radians) to ECEF, full f64.
///
/// The height parameter is TYPED: only an ellipsoidal height is accepted.
/// Orthometric DEM heights must first go through
/// `crate::geo::geoid::orthometric_to_ellipsoidal`.
pub fn wgs84_to_ecef(lon_rad: f64, lat_rad: f64, height: Height<Ellipsoidal>) -> DVec3 {
    crate::geo::projections::geocentric::wgs84_geodetic_to_ecef(
        lon_rad.to_degrees(),
        lat_rad.to_degrees(),
        height,
    )
    .expect("finite geodetic inputs")
}

impl Default for BoundingVolume {
    fn default() -> Self {
        Self::Sphere(BoundingSphere {
            sphere: [0.0, 0.0, 0.0, 1.0],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(r: [f64; 6]) -> BoundingVolume {
        BoundingVolume::Region(BoundingRegion { region: r })
    }

    #[test]
    fn scaled_frustum_retains_intersecting_sphere() {
        let projection = DMat4::from_scale(DVec3::new(10.0, 1.0, 1.0));
        let sphere = |x| {
            BoundingVolume::Sphere(BoundingSphere {
                sphere: [x, 0.0, 0.5, 0.15],
            })
        };
        assert!(sphere(0.2).intersects_frustum(&projection));
        assert!(!sphere(0.3).intersects_frustum(&projection));
    }

    #[test]
    fn dateline_region_uses_short_eastward_span() {
        let r = region([
            179_f64.to_radians(),
            0.0,
            -179_f64.to_radians(),
            0.0,
            0.0,
            0.0,
        ]);
        assert!((r.center().x + 6_378_137.0).abs() < 1e-8);
        assert!((r.radius() - 1_f64.to_radians() * 6_378_137.0).abs() < 1e-8);
    }

    #[test]
    fn region_well_formedness_gates_the_ecef_center_conversion() {
        // A valid WGS84 region (radians) is well-formed and centers finitely.
        let ok = region([-0.1, -0.2, 0.1, 0.2, 0.0, 100.0]);
        assert!(ok.region_is_well_formed());
        assert!(ok.center().is_finite());

        // Non-finite and out-of-range coordinates are rejected BEFORE center()
        // would feed them to the typed WGS84->ECEF conversion and panic.
        assert!(!region([f64::NAN, 0.0, 0.1, 0.2, 0.0, 1.0]).region_is_well_formed());
        assert!(!region([0.0, 0.0, 0.1, 2.0, 0.0, 1.0]).region_is_well_formed()); // north > pi/2
        assert!(!region([-4.0, 0.0, 0.1, 0.2, 0.0, 1.0]).region_is_well_formed()); // west < -pi
        assert!(!region([0.0, 0.0, 0.1, 0.2, f64::INFINITY, 1.0]).region_is_well_formed());

        // Box/Sphere volumes are always well-formed (no region coordinates).
        assert!(BoundingVolume::default().region_is_well_formed());
    }
}
