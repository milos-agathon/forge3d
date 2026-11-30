use super::{Scene, Swath, View};
use anyhow::{ensure, Context, Result};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;

const SCHEMA: &str = "forge3d.japan-section/1";

#[derive(Clone, Deserialize, Serialize)]
pub(super) struct Selection {
    schema: String,
    catalog_sha256: String,
    a_xz_km: [f64; 2],
    b_xz_km: [f64; 2],
    endpoints_lonlat: Option<[[f64; 2]; 2]>,
    width_km: f64,
    depth_km: [f64; 2],
    event_id: Option<String>,
    members_sha256: String,
}

fn catalog_hash(scene: &Scene) -> Result<&str> {
    scene.sources["print_catalog_sha256"]
        .as_str()
        .context("Prepare this scene with native_data.py to enable print handoff")
}

fn members(scene: &Scene, swath: Swath) -> String {
    let mut ids: Vec<_> = scene
        .events
        .iter()
        .filter(|q| swath.contains(q.position))
        .map(|q| q.id.as_str())
        .collect();
    ids.sort_unstable();
    format!("{:x}", Sha256::digest(ids.join("\n").as_bytes()))
}

impl Selection {
    pub fn apply(self, view: &mut View, scene: &Scene) -> Result<()> {
        ensure!(
            self.schema == SCHEMA && self.catalog_sha256 == catalog_hash(scene)?,
            "Selection format or catalog fingerprint mismatch"
        );
        let [a, b] = [self.a_xz_km, self.b_xz_km].map(|xy| Vec2::from_array(xy.map(|v| v as f32)));
        let axis = b - a;
        let swath = Swath {
            center: (a + b) * 0.5,
            heading: axis.y.atan2(axis.x),
            length: axis.length(),
            width: self.width_km as f32,
            depth: self.depth_km,
            clip: true,
        };
        ensure!(
            swath.center.is_finite()
                && swath.length.is_finite()
                && swath.length > 0.0
                && swath.width.is_finite()
                && swath.width > 0.0
                && swath
                    .depth
                    .iter()
                    .all(|v| v.is_finite() && (*v as f32).is_finite())
                && swath.depth[0] < swath.depth[1],
            "Invalid section endpoints, width or depth range"
        );
        ensure!(
            members(scene, swath) == self.members_sha256,
            "Native and print catalog membership differ"
        );
        let selected = if let Some(id) = self.event_id.as_deref() {
            let pick = scene
                .id(Some(id))
                .context("Selection names an unknown earthquake")?;
            ensure!(
                swath.contains(scene.pick(pick).unwrap().position),
                "The selected event is outside the section"
            );
            pick
        } else {
            0
        };
        view.swath = swath;
        view.selected = selected;
        view.camera = super::Camera::preset(swath, 4);
        view.imported = Some((swath, self));
        Ok(())
    }

    pub fn capture(view: &View, scene: &Scene) -> Result<Self> {
        let swath = view.swath;
        ensure!(swath.clip, "Press 4 to open a finite section for printing");
        let event = scene.pick(view.selected);
        ensure!(
            event.is_none_or(|q| swath.contains(q.position)),
            "Selected event is clipped. Move the swath to include it before printing."
        );
        let along = swath.direction() * swath.length * 0.5;
        let mut state = Self {
            schema: SCHEMA.into(),
            catalog_sha256: catalog_hash(scene)?.into(),
            a_xz_km: (swath.center - along).as_dvec2().to_array(),
            b_xz_km: (swath.center + along).as_dvec2().to_array(),
            endpoints_lonlat: None,
            width_km: f64::from(swath.width),
            depth_km: swath.depth,
            event_id: event.map(|q| q.id.clone()),
            members_sha256: members(scene, swath),
        };
        // Keep the desktop's original double-precision endpoints and width when
        // only the pick, camera or depth range changed in the GPU viewer.
        if let Some((old, original)) = &view.imported {
            if (old.center, old.heading, old.length) == (swath.center, swath.heading, swath.length)
            {
                state.a_xz_km = original.a_xz_km;
                state.b_xz_km = original.b_xz_km;
                state.endpoints_lonlat = original.endpoints_lonlat;
            }
            if old.width == swath.width {
                state.width_km = original.width_km;
            }
        }
        Ok(state)
    }

    pub fn open_print(&self, scene_dir: &Path) -> Result<()> {
        let folder = scene_dir.join("JapanPrint");
        let binary = folder.join(if cfg!(windows) {
            "JapanPrint.exe"
        } else {
            "JapanPrint"
        });
        Command::new(&binary)
            .arg("view")
            .arg("--selection-json")
            .arg(serde_json::to_string(self)?)
            .spawn()
            .with_context(|| format!("Opening the print companion at {}", binary.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::Selection;

    #[test]
    fn desktop_endpoint_survives_native_json_round_trip() {
        let selection: Selection = serde_json::from_str(r#"{
            "schema":"forge3d.japan-section/1", "catalog_sha256":"test",
            "a_xz_km":[0,0], "b_xz_km":[1,0],
            "endpoints_lonlat":[[146.00670998983367,38.510614345442356],[134.9978167343528,39.10904821034875]],
            "width_km":108, "depth_km":[7,470], "event_id":"usp000k0x0", "members_sha256":"test"
        }"#).unwrap();
        let encoded = serde_json::to_string(&selection).unwrap();
        let decoded: Selection = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.endpoints_lonlat.unwrap()[0][1], 38.510614345442356);
    }
}
