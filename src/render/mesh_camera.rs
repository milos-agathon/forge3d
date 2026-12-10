// src/render/mesh_camera.rs
// Caller-controlled camera for the instanced mesh renderer
// Exists so a mesh composited over a terrain still can share the terrain's orbit
// RELEVANT FILES: src/render/instancing.rs, src/camera/mod.rs, python/forge3d/geometry.py
//! The camera contract of `geometry.instance_mesh_gpu_render(..., camera=...)`.
//!
//! The conventions are the engine's own camera conventions: a right-handed
//! look-at view (`Mat4::look_at_rh`, the camera looks down -Z of its view
//! space) and the wgpu clip space (`perspective_wgpu`, depth 0..1). The
//! vertical field of view is in degrees; `aspect` is width / height. NDC +X is
//! image right and NDC +Y is image up, so a world point projects to the pixel
//! `((x + 1) / 2 * width, (1 - y) / 2 * height)` with the origin at the image's
//! top-left corner.
//!
//! An omitted camera keeps the renderer's original fixed view exactly:
//! eye (3, 2, 3), target 0, up +Y, 45 degrees, near 0.1, far 100.

use glam::{Mat4, Vec3};

/// The renderer's historical fixed eye.
pub const DEFAULT_EYE: Vec3 = Vec3::new(3.0, 2.0, 3.0);
/// The renderer's historical fixed target.
pub const DEFAULT_TARGET: Vec3 = Vec3::ZERO;
/// The renderer's historical up vector.
pub const DEFAULT_UP: Vec3 = Vec3::Y;
/// The renderer's historical vertical field of view, in degrees.
pub const DEFAULT_FOV_DEG: f32 = 45.0;
/// The renderer's historical near plane.
pub const DEFAULT_NEAR: f32 = 0.1;
/// The renderer's historical far plane.
pub const DEFAULT_FAR: f32 = 100.0;

/// Largest accepted vertical field of view (exclusive of 180 degrees).
pub const MAX_FOV_DEG: f32 = 179.0;
/// Smallest accepted vertical field of view.
pub const MIN_FOV_DEG: f32 = 0.01;

/// One validated orbit camera for the instanced mesh pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshCamera {
    pub eye: Vec3,
    pub target: Vec3,
    pub up: Vec3,
    pub fov_deg: f32,
    pub aspect: f32,
    pub near: f32,
    pub far: f32,
}

/// Why a camera was refused. Every refusal happens before any GPU work.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshCameraError(pub String);

impl std::fmt::Display for MeshCameraError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MeshCameraError {}

fn refuse(message: impl Into<String>) -> MeshCameraError {
    MeshCameraError(message.into())
}

impl MeshCamera {
    /// The renderer's original fixed camera at the given aspect ratio.
    pub fn legacy(aspect: f32) -> Self {
        Self {
            eye: DEFAULT_EYE,
            target: DEFAULT_TARGET,
            up: DEFAULT_UP,
            fov_deg: DEFAULT_FOV_DEG,
            aspect,
            near: DEFAULT_NEAR,
            far: DEFAULT_FAR,
        }
    }

    /// Check every field; the camera is only usable when this returns `Ok`.
    pub fn validate(&self) -> Result<(), MeshCameraError> {
        for (name, value) in [("eye", self.eye), ("target", self.target), ("up", self.up)] {
            if !value.is_finite() {
                return Err(refuse(format!("camera {name} must be finite")));
            }
        }
        for (name, value) in [
            ("fov_deg", self.fov_deg),
            ("aspect", self.aspect),
            ("near", self.near),
            ("far", self.far),
        ] {
            if !value.is_finite() {
                return Err(refuse(format!("camera {name} must be finite")));
            }
        }
        if !(MIN_FOV_DEG..=MAX_FOV_DEG).contains(&self.fov_deg) {
            return Err(refuse(format!(
                "camera fov_deg must be in [{MIN_FOV_DEG}, {MAX_FOV_DEG}] degrees, got {}",
                self.fov_deg
            )));
        }
        if self.aspect <= 0.0 {
            return Err(refuse(format!(
                "camera aspect must be positive, got {}",
                self.aspect
            )));
        }
        if self.near <= 0.0 {
            return Err(refuse(format!(
                "camera near must be positive, got {}",
                self.near
            )));
        }
        if self.near >= self.far {
            return Err(refuse(format!(
                "camera near ({}) must be less than far ({})",
                self.near, self.far
            )));
        }
        let forward = self.target - self.eye;
        let forward_length = forward.length();
        if !(forward_length.is_finite()
            && forward_length > f32::EPSILON * self.eye.length().max(1.0))
        {
            return Err(refuse("camera eye and target must be distinct"));
        }
        let up_length = self.up.length();
        if !(up_length.is_finite() && up_length > 0.0) {
            return Err(refuse("camera up must be a nonzero vector"));
        }
        let sine = (forward / forward_length)
            .cross(self.up / up_length)
            .length();
        if !sine.is_finite() || sine <= 1e-4 {
            return Err(refuse(
                "camera up must not be parallel to the view direction (eye -> target)",
            ));
        }
        Ok(())
    }

    /// The right-handed view and wgpu projection for this camera.
    pub fn view_proj(&self) -> Result<(Mat4, Mat4), MeshCameraError> {
        self.validate()?;
        let view = Mat4::look_at_rh(self.eye, self.target, self.up);
        let proj = crate::camera::perspective_wgpu(
            self.fov_deg.to_radians(),
            self.aspect,
            self.near,
            self.far,
        );
        if !(view.is_finite() && proj.is_finite()) {
            return Err(refuse("camera produced a non-finite view or projection"));
        }
        Ok((view, proj))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    fn orbit() -> MeshCamera {
        MeshCamera {
            eye: Vec3::new(0.0, -20.0, 10.0),
            target: Vec3::ZERO,
            up: Vec3::Z,
            fov_deg: 50.0,
            aspect: 2.0,
            near: 0.5,
            far: 500.0,
        }
    }

    /// Clip -> image pixel with the documented top-left origin.
    fn to_pixel(view: Mat4, proj: Mat4, world: Vec3, width: f32, height: f32) -> (f32, f32, f32) {
        let clip = proj * view * Vec4::new(world.x, world.y, world.z, 1.0);
        let ndc = clip.truncate() / clip.w;
        (
            (ndc.x + 1.0) * 0.5 * width,
            (1.0 - ndc.y) * 0.5 * height,
            ndc.z,
        )
    }

    #[test]
    fn legacy_camera_is_the_original_fixed_view() {
        let (view, proj) = MeshCamera::legacy(1.5).view_proj().unwrap();
        let expected_view = Mat4::look_at_rh(Vec3::new(3.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y);
        let expected_proj = crate::camera::perspective_wgpu(45.0f32.to_radians(), 1.5, 0.1, 100.0);
        assert_eq!(view.to_cols_array(), expected_view.to_cols_array());
        assert_eq!(proj.to_cols_array(), expected_proj.to_cols_array());
    }

    #[test]
    fn matrices_are_column_major_with_translation_in_the_last_column() {
        let camera = orbit();
        let (view, _) = camera.view_proj().unwrap();
        let cols = view.to_cols_array();
        // The view maps the eye to the view-space origin; in column-major
        // storage the translation occupies elements 12..15.
        let eye_view = view.transform_point3(camera.eye);
        assert!(eye_view.length() < 1e-4, "{eye_view:?}");
        assert_eq!(cols[15], 1.0);
        assert_eq!([cols[3], cols[7], cols[11]], [0.0, 0.0, 0.0]);
        // The target lies straight ahead on view -Z (right-handed look-at).
        let target_view = view.transform_point3(camera.target);
        assert!(target_view.x.abs() < 1e-4 && target_view.y.abs() < 1e-4);
        assert!(target_view.z < 0.0);
    }

    #[test]
    fn projection_matches_an_independent_pinhole_model() {
        let camera = orbit();
        let (view, proj) = camera.view_proj().unwrap();
        let (width, height) = (512.0, 256.0);
        // Independent camera basis (no glam look-at).
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let tan_half = (camera.fov_deg.to_radians() * 0.5).tan();
        for world in [
            Vec3::ZERO,
            Vec3::new(3.0, 1.0, 0.5),
            Vec3::new(-4.0, 2.0, -1.0),
            Vec3::new(1.0, -5.0, 3.0),
        ] {
            let offset = world - camera.eye;
            let depth = offset.dot(forward);
            let x = offset.dot(right) / (depth * tan_half * camera.aspect);
            let y = offset.dot(up) / (depth * tan_half);
            let expected = ((x + 1.0) * 0.5 * width, (1.0 - y) * 0.5 * height);
            let (px, py, z) = to_pixel(view, proj, world, width, height);
            assert!(
                (px - expected.0).abs() < 1e-2,
                "{world:?}: {px} vs {}",
                expected.0
            );
            assert!(
                (py - expected.1).abs() < 1e-2,
                "{world:?}: {py} vs {}",
                expected.1
            );
            assert!((0.0..=1.0).contains(&z), "wgpu depth range: {z}");
        }
    }

    #[test]
    fn the_field_of_view_scales_the_projection() {
        let point = Vec3::new(3.0, 0.0, 0.0);
        let offset = |fov: f32| {
            let camera = MeshCamera {
                fov_deg: fov,
                aspect: 1.0,
                ..orbit()
            };
            let (view, proj) = camera.view_proj().unwrap();
            to_pixel(view, proj, point, 256.0, 256.0).0 - 128.0
        };
        let (narrow, wide) = (offset(40.0), offset(70.0));
        assert!(
            narrow > 0.0 && wide > 0.0,
            "same side of centre: {narrow} {wide}"
        );
        // tan(20)/tan(35) is the exact ratio of the two offsets.
        let ratio = (35.0f32.to_radians().tan()) / (20.0f32.to_radians().tan());
        assert!((narrow / wide - ratio).abs() < 1e-3, "{narrow} {wide}");
    }

    #[test]
    fn the_projection_scale_follows_near_and_far_without_moving_points() {
        let point = Vec3::new(2.0, 3.0, 1.0);
        let pixel = |near: f32, far: f32| {
            let camera = MeshCamera {
                near,
                far,
                ..orbit()
            };
            let (view, proj) = camera.view_proj().unwrap();
            to_pixel(view, proj, point, 400.0, 200.0)
        };
        let (ax, ay, az) = pixel(0.5, 500.0);
        let (bx, by, bz) = pixel(1.0, 40_000.0);
        assert!((ax - bx).abs() < 1e-3 && (ay - by).abs() < 1e-3);
        assert!(az != bz, "near/far must reach the depth mapping");
    }

    #[test]
    fn invalid_cameras_are_refused_before_drawing() {
        let base = orbit();
        let cases = [
            MeshCamera {
                eye: Vec3::new(f32::NAN, 0.0, 0.0),
                ..base
            },
            MeshCamera {
                target: Vec3::new(0.0, f32::INFINITY, 0.0),
                ..base
            },
            MeshCamera {
                up: Vec3::ZERO,
                ..base
            },
            MeshCamera {
                up: Vec3::new(0.0, 2.0, -1.0),
                ..base
            },
            MeshCamera {
                target: base.eye,
                ..base
            },
            MeshCamera {
                fov_deg: 0.0,
                ..base
            },
            MeshCamera {
                fov_deg: 180.0,
                ..base
            },
            MeshCamera {
                fov_deg: f32::NAN,
                ..base
            },
            MeshCamera {
                aspect: 0.0,
                ..base
            },
            MeshCamera {
                aspect: -1.0,
                ..base
            },
            MeshCamera { near: 0.0, ..base },
            MeshCamera {
                near: 10.0,
                far: 10.0,
                ..base
            },
            MeshCamera {
                near: 10.0,
                far: 5.0,
                ..base
            },
            MeshCamera {
                far: f32::INFINITY,
                ..base
            },
        ];
        for camera in cases {
            assert!(camera.view_proj().is_err(), "accepted {camera:?}");
        }
    }
}
