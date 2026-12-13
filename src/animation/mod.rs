//! Camera animation module for keyframe-based camera paths.
//!
//! Provides `CameraKeyframe` storage and `CameraAnimation` with cubic Hermite
//! interpolation for smooth camera flyovers. Used by the offline render queue
//! for frame export.

pub mod interpolation;
pub mod render_queue;

#[cfg(feature = "extension-module")]
use pyo3::{prelude::*, types::PyAny};

fn cubic_hermite_f64(p0: f64, p1: f64, p2: f64, p3: f64, t: f32) -> f64 {
    let t = f64::from(t);
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

struct_with_constructor! {
    /// A single camera keyframe with position and timing.
    #[derive(Debug, Clone, Copy)]
    #[cfg_attr(
        feature = "extension-module",
        pyclass(module = "forge3d._forge3d", name = "CameraKeyframe")
    )]
    pub struct CameraKeyframe {
        /// Time in seconds from animation start.
        pub time: f32,
        /// Azimuth angle in degrees (horizontal rotation).
        pub phi_deg: f32,
        /// Polar angle in degrees measured down from the vertical axis.
        pub theta_deg: f32,
        /// Distance from target/center.
        pub radius: f64,
        /// Field of view in degrees.
        pub fov_deg: f32,
        /// Optional explicit terrain target in world space.
        pub target: Option<[f64; 3]>,
    }
    pub fn new;
}

#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
#[error("keyframe time must be finite and representable as f32")]
pub struct InvalidKeyframeTime;


fn checked_time(time: f64) -> Result<f32, InvalidKeyframeTime> {
    if !time.is_finite() || !(time as f32).is_finite() {
        return Err(InvalidKeyframeTime);
    }
    Ok(time as f32)
}

#[cfg(feature = "extension-module")]
macro_rules! camera_pose_properties {
    ($class:ident, $($field:ident),+) => {
        #[pymethods]
        impl $class {
            $(
                #[getter]
                fn $field(&self) -> f64 {
                    f64::from(self.$field)
                }
            )+

            #[getter]
            fn radius(&self) -> f64 {
                self.radius
            }

            #[getter]
            fn target(&self) -> Option<(f64, f64, f64)> {
                self.target.map(|[x, y, z]| (x, y, z))
            }
        }
    };
}

#[cfg(feature = "extension-module")]
camera_pose_properties!(CameraKeyframe, time, phi_deg, theta_deg, fov_deg);

#[cfg(feature = "extension-module")]
fn target_repr(target: Option<[f64; 3]>) -> String {
    match target {
        Some([x, y, z]) => format!("({x:.2}, {y:.2}, {z:.2})"),
        None => "None".to_owned(),
    }
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl CameraKeyframe {
    #[new]
    #[pyo3(signature = (time, phi, theta, radius, fov, target=None))]
    fn py_new(
        time: f64,
        phi: f64,
        theta: f64,
        radius: f64,
        fov: f64,
        target: Option<(f64, f64, f64)>,
    ) -> PyResult<Self> {
        Ok(Self::new(
            checked_time(time)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
            phi as f32,
            theta as f32,
            radius,
            fov as f32,
            target.map(|value| [value.0, value.1, value.2]),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "CameraKeyframe(time={:.2}, phi={:.2}, theta={:.2}, radius={:.2}, fov={:.2}, target={})",
            self.time, self.phi_deg, self.theta_deg, self.radius, self.fov_deg, target_repr(self.target)
        )
    }
}

/// Interpolated camera state at a given time.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(
    feature = "extension-module",
    pyclass(module = "forge3d._forge3d", name = "CameraState")
)]
pub struct CameraState {
    pub phi_deg: f32,
    pub theta_deg: f32,
    pub radius: f64,
    pub fov_deg: f32,
    pub target: Option<[f64; 3]>,
}

#[cfg(feature = "extension-module")]
camera_pose_properties!(CameraState, phi_deg, theta_deg, fov_deg);

#[cfg(feature = "extension-module")]
#[pymethods]
impl CameraState {
    fn __repr__(&self) -> String {
        format!(
            "CameraState(phi={:.2}, theta={:.2}, radius={:.2}, fov={:.2}, target={})",
            self.phi_deg, self.theta_deg, self.radius, self.fov_deg, target_repr(self.target)
        )
    }
}

/// Camera animation with keyframe storage and interpolation.
#[derive(Debug, Clone)]
#[cfg_attr(
    feature = "extension-module",
    pyclass(module = "forge3d._forge3d", name = "CameraAnimation")
)]
pub struct CameraAnimation {
    keyframes: Vec<CameraKeyframe>,
}

default_from_constructor!(CameraAnimation => new());

impl CameraAnimation {
    pub fn new() -> Self {
        Self {
            keyframes: Vec::new(),
        }
    }

    fn sort_keyframes(keyframes: &mut [CameraKeyframe]) {
        keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// Add a keyframe. Keyframes are sorted by time automatically.
    pub fn add_keyframe(&mut self, keyframe: CameraKeyframe) -> Result<(), InvalidKeyframeTime> {
        checked_time(f64::from(keyframe.time))?;
        self.keyframes.push(keyframe);
        Self::sort_keyframes(&mut self.keyframes);
        Ok(())
    }

    /// Replace all keyframes. The new list is sorted by time automatically.
    pub fn replace_keyframes(
        &mut self,
        mut keyframes: Vec<CameraKeyframe>,
    ) -> Result<(), InvalidKeyframeTime> {
        try_each!(keyframe in &keyframes => checked_time(f64::from(keyframe.time)));
        Self::sort_keyframes(&mut keyframes);
        self.keyframes = keyframes;
        Ok(())
    }

    /// Remove all keyframes.
    pub fn clear_keyframes(&mut self) {
        self.keyframes.clear();
    }

    /// Get all keyframes (sorted by time).
    pub fn keyframes(&self) -> &[CameraKeyframe] {
        &self.keyframes
    }

    /// Get animation duration (time of last keyframe).
    pub fn duration(&self) -> f32 {
        self.keyframes.last().map(|k| k.time).unwrap_or(0.0)
    }

    /// Get total frame count for given fps.
    pub fn frame_count(&self, fps: u32) -> u32 {
        let duration = self.duration();
        if duration <= 0.0 || fps == 0 {
            return 0;
        }
        (duration * fps as f32).ceil() as u32 + 1
    }

    fn interpolate_target(
        k0: CameraKeyframe,
        k1: CameraKeyframe,
        k2: CameraKeyframe,
        k3: CameraKeyframe,
        t: f32,
    ) -> Option<[f64; 3]> {
        let p1 = k1.target?;
        let p2 = k2.target?;
        let p0 = k0.target.unwrap_or(p1);
        let p3 = k3.target.unwrap_or(p2);

        Some(std::array::from_fn(|i| cubic_hermite_f64(p0[i], p1[i], p2[i], p3[i], t)))
    }

    /// Evaluate camera state at a given time using cubic Hermite interpolation.
    pub fn evaluate(&self, time: f32) -> Option<CameraState> {
        let time = time.clamp(self.keyframes.first()?.time, self.duration());
        let (k0, k1, k2, k3, t) = self.find_keyframes_for_time(time);
        let interpolate_angle = |angle: fn(&CameraKeyframe) -> f32| {
            interpolation::cubic_hermite(angle(&k0), angle(&k1), angle(&k2), angle(&k3), t)
        };

        Some(CameraState {
            phi_deg: interpolate_angle(|k| k.phi_deg),
            theta_deg: interpolate_angle(|k| k.theta_deg),
            radius: cubic_hermite_f64(k0.radius, k1.radius, k2.radius, k3.radius, t),
            fov_deg: interpolate_angle(|k| k.fov_deg),
            target: Self::interpolate_target(k0, k1, k2, k3, t),
        })
    }

    /// Find the 4 keyframes surrounding a given time for Catmull-Rom interpolation.
    fn find_keyframes_for_time(
        &self,
        time: f32,
    ) -> (
        CameraKeyframe,
        CameraKeyframe,
        CameraKeyframe,
        CameraKeyframe,
        f32,
    ) {
        let n = self.keyframes.len();

        if n == 1 {
            let k = self.keyframes[0];
            return (k, k, k, k, 0.0);
        }

        let next = self.keyframes.iter().position(|k| k.time > time).unwrap_or(n);
        let idx = next.saturating_sub(1).min(n - 2);

        let k1 = self.keyframes[idx];
        let k2 = self.keyframes[idx + 1];
        let k0 = self.keyframes[idx.saturating_sub(1)];
        let k3 = self.keyframes[(idx + 2).min(n - 1)];

        let segment_duration = k2.time - k1.time;
        let t = select_value!(segment_duration > 0.0 =>
            (time - k1.time) / segment_duration; otherwise 0.0);

        (k0, k1, k2, k3, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn earth_scale_targets_keep_submillimetre_offsets() {
        let mut animation = CameraAnimation::new();
        animation
            .add_keyframe(CameraKeyframe::new(
                0.0,
                0.0,
                45.0,
                1_000.000_25,
                45.0,
                Some([6_378_137.000_25, 0.0, 0.0]),
            ))
            .unwrap();
        let state = animation.evaluate(0.0).unwrap();
        assert_eq!(state.radius, 1_000.000_25);
        let recovered = state.target.unwrap()[0] - 6_378_137.0;
        assert!((recovered - 0.000_25).abs() < 1e-9, "{recovered}");
    }
}

#[cfg(feature = "extension-module")]
#[pymethods]
impl CameraAnimation {
    #[new]
    pub fn py_new() -> Self {
        Self::new()
    }

    /// Add a keyframe to the animation.
    #[pyo3(name = "add_keyframe", signature = (time, phi, theta, radius, fov, target=None))]
    pub fn add_keyframe_py(
        &mut self,
        time: f64,
        phi: f64,
        theta: f64,
        radius: f64,
        fov: f64,
        target: Option<(f64, f64, f64)>,
    ) -> PyResult<()> {
        self.add_keyframe(CameraKeyframe::new(
            checked_time(time)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
            phi as f32,
            theta as f32,
            radius,
            fov as f32,
            target.map(|value| [value.0, value.1, value.2]),
        ))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Return a copy of the keyframes in sorted time order.
    #[pyo3(name = "get_keyframes")]
    pub fn get_keyframes_py(&self, py: Python<'_>) -> PyResult<Vec<Py<CameraKeyframe>>> {
        crate::util::map_collect(self.keyframes.iter().copied(), |keyframe| Py::new(py, keyframe))
    }

    /// Replace all keyframes from a Python iterable of CameraKeyframe objects.
    #[pyo3(name = "replace_keyframes")]
    pub fn replace_keyframes_py(&mut self, keyframes: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut updated = Vec::new();
        for item in keyframes.iter()? {
            let item = item?;
            let keyframe = item.extract::<PyRef<'_, CameraKeyframe>>()?;
            updated.push(*keyframe);
        }
        self.replace_keyframes(updated).map_err(crate::core::error::value_error)
    }

    /// Remove all keyframes.
    #[pyo3(name = "clear_keyframes")]
    pub fn clear_keyframes_py(&mut self) {
        self.clear_keyframes();
    }

    /// Get animation duration in seconds.
    #[getter]
    pub fn get_duration(&self) -> f64 {
        f64::from(self.duration())
    }

    /// Get number of keyframes.
    #[getter]
    pub fn keyframe_count(&self) -> usize {
        self.keyframes.len()
    }

    /// Get total frame count for given fps.
    pub fn get_frame_count(&self, fps: u32) -> u32 {
        self.frame_count(fps)
    }

    /// Evaluate camera state at given time.
    #[pyo3(name = "evaluate")]
    pub fn evaluate_py(&self, time: f64) -> Option<CameraState> {
        self.evaluate(time as f32)
    }

    fn __repr__(&self) -> String {
        format!(
            "CameraAnimation(keyframes={}, duration={:.2}s)",
            self.keyframes.len(),
            self.duration()
        )
    }
}

#[cfg(test)]
mod time_validation_tests {
    use super::*;
    #[test]
    fn invalid_times_leave_animation_unchanged() {
        let frame = |t| CameraKeyframe::new(t, 0.0, 45.0, 100.0, 60.0, None);
        let mut animation = CameraAnimation::new();
        animation.add_keyframe(frame(2.0)).unwrap();
        for time in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(animation.add_keyframe(frame(time)).is_err());
            assert!(animation
                .replace_keyframes(vec![frame(1.0), frame(time)])
                .is_err());
            assert_eq!(animation.keyframes().len(), 1);
            assert_eq!(animation.keyframes()[0].time, 2.0);
        }
        assert!(checked_time(f64::MAX).is_err());
        animation.add_keyframe(frame(1.0)).unwrap();
        assert_eq!(animation.keyframes()[0].time, 1.0);
    }
}
