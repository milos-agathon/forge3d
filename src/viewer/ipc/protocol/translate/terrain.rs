use crate::viewer::viewer_enums::{
    ViewerCmd, ViewerTerrainScatterBatchConfig, ViewerTerrainScatterLevelConfig,
};

#[cfg(feature = "enable-gpu-instancing")]
use super::super::payloads::IpcScatterWind;
use super::super::payloads::{
    IpcDenoiseConfig, IpcDofConfig, IpcHeightAoConfig, IpcLensEffectsConfig,
    IpcMaterialLayerConfig, IpcMotionBlurConfig, IpcSkyConfig, IpcSunVisConfig,
    IpcTerrainScatterBatch, IpcTerrainScatterBlend, IpcTerrainScatterContact,
    IpcTerrainScatterLevel, IpcTonemapConfig, IpcVectorOverlayConfig, IpcVolumetricsConfig,
};
use super::super::request::IpcRequest;

pub(super) fn to_viewer_cmd(req: &IpcRequest) -> Result<Option<ViewerCmd>, String> {
    match req {
        IpcRequest::LoadTerrain { path } => {
            crate::viewer::terrain::ViewerTerrainScene::preflight_terrain_path(path)
                .map_err(|err| err.to_string())?;
            Ok(Some(ViewerCmd::LoadTerrain(path.clone())))
        }
        IpcRequest::SetTerrainSun {
            azimuth_deg,
            elevation_deg,
            intensity,
            source,
        } => {
            reject_if!(!matches!(source.as_deref(), None | Some("manual_angles" | "solar_time")) =>
                "terrain sun source must be 'manual_angles' or 'solar_time'".into());
            Ok(Some(ViewerCmd::SetTerrainSun {
                azimuth_deg: *azimuth_deg,
                elevation_deg: *elevation_deg,
                intensity: *intensity,
                source: source.clone(),
            }))
        }
        IpcRequest::SetMedia {
            media,
            homogeneous_reach,
            ambient_radiance,
            froxel_depth_slices,
        } => {
            let Some(value) = media else {
                reject_if!(for (given, name) in [
                    (homogeneous_reach.is_some(), "homogeneous_reach"),
                    (ambient_radiance.is_some(), "ambient_radiance"),
                    (froxel_depth_slices.is_some(), "froxel_depth_slices"),
                ]; given => format!("{name} requires a medium"));
                return Ok(Some(ViewerCmd::SetMedia {
                    medium: None,
                    version: 0,
                    options: crate::terrain::realtime_media::ViewerMediaOptions::default(),
                }));
            };
            let mut value = value.clone();
            let version = match value
                .as_object_mut()
                .and_then(|object| object.remove("version"))
            {
                None => 0,
                Some(value) => value.as_u64().ok_or_else(|| {
                    "invalid participating medium: version must be a non-negative integer"
                        .to_string()
                })?,
            };
            let medium = serde_json::from_value::<crate::media::Medium>(value)
                .map_err(|error| format!("invalid participating medium: {error}"))?;
            let defaults = crate::terrain::realtime_media::ViewerMediaOptions::default();
            Ok(Some(ViewerCmd::SetMedia {
                medium: Some(medium),
                version,
                options: crate::terrain::realtime_media::ViewerMediaOptions {
                    homogeneous_reach: *homogeneous_reach,
                    ambient_radiance: ambient_radiance.unwrap_or(defaults.ambient_radiance),
                    froxel_depth_slices: froxel_depth_slices
                        .unwrap_or(defaults.froxel_depth_slices),
                },
            }))
        }
        IpcRequest::SetTerrainScatter { batches } => Ok(Some(ViewerCmd::SetTerrainScatter {
            batches: crate::util::try_map_vec(
                batches.iter().enumerate(),
                |(batch_index, batch)| map_terrain_scatter_batch(batch, batch_index),
            )?,
        })),
        IpcRequest::SetTerrainPbr {
            enabled,
            hdr_path,
            ibl_intensity,
            hdr_rotate_deg,
            shadow_technique,
            shadow_map_res,
            exposure,
            msaa,
            normal_strength,
            height_ao,
            sun_visibility,
            materials,
            vector_overlay,
            tonemap,
            dof,
            motion_blur,
            lens_effects,
            denoise,
            volumetrics,
            sky,
            debug_mode,
        } => Ok(Some(ViewerCmd::SetTerrainPbr {
            enabled: *enabled,
            hdr_path: hdr_path.clone(),
            ibl_intensity: *ibl_intensity,
            hdr_rotate_deg: *hdr_rotate_deg,
            shadow_technique: shadow_technique.clone(),
            shadow_map_res: *shadow_map_res,
            exposure: *exposure,
            msaa: *msaa,
            normal_strength: *normal_strength,
            height_ao: Box::new(height_ao.as_ref().map(IpcHeightAoConfig::to_viewer)),
            sun_visibility: Box::new(sun_visibility.as_ref().map(IpcSunVisConfig::to_viewer)),
            materials: Box::new(materials.as_ref().map(IpcMaterialLayerConfig::to_viewer)),
            vector_overlay: Box::new(
                vector_overlay
                    .as_ref()
                    .map(IpcVectorOverlayConfig::to_viewer),
            ),
            tonemap: tonemap.as_ref().map(IpcTonemapConfig::to_viewer),
            dof: Box::new(dof.as_ref().map(IpcDofConfig::to_viewer)),
            motion_blur: motion_blur.as_ref().map(IpcMotionBlurConfig::to_viewer),
            lens_effects: lens_effects.as_ref().map(IpcLensEffectsConfig::to_viewer),
            denoise: denoise.as_ref().map(IpcDenoiseConfig::to_viewer),
            volumetrics: Box::new(volumetrics.as_ref().map(IpcVolumetricsConfig::to_viewer)),
            sky: sky.as_ref().map(IpcSkyConfig::to_viewer),
            debug_mode: *debug_mode,
        })),
        _ => Ok(None),
    }
}

pub(super) fn map_terrain_scatter_batch(
    config: &IpcTerrainScatterBatch,
    batch_index: usize,
) -> Result<ViewerTerrainScatterBatchConfig, String> {
    Ok(ViewerTerrainScatterBatchConfig {
        name: config.name.clone(),
        color: config.color.unwrap_or([0.85, 0.85, 0.85, 1.0]),
        max_draw_distance: config.max_draw_distance,
        terrain_blend: config
            .terrain_blend
            .as_ref()
            .map(IpcTerrainScatterBlend::to_viewer)
            .unwrap_or_default(),
        terrain_contact: config
            .terrain_contact
            .as_ref()
            .map(IpcTerrainScatterContact::to_viewer)
            .unwrap_or_default(),
        transforms: config.transforms.clone(),
        levels: crate::util::map_collect(config.levels.iter(), map_terrain_scatter_level),
        #[cfg(feature = "enable-gpu-instancing")]
        wind: config
            .wind
            .as_ref()
            .map(|wind| {
                map_scatter_wind(wind).map_err(|e| format!("scatter batch {batch_index}: {e}"))
            })
            .transpose()?
            .unwrap_or_default(),
        #[cfg(feature = "enable-gpu-instancing")]
        hlod_config: config
            .hlod
            .as_ref()
            .map(|h| record_fields!(crate::terrain::scatter::HlodConfig; (from h;
                hlod_distance, cluster_radius, simplify_ratio,
            ))),
    })
}

#[cfg(feature = "enable-gpu-instancing")]
fn map_scatter_wind(
    w: &IpcScatterWind,
) -> Result<crate::terrain::scatter::ScatterWindSettingsNative, String> {
    let settings = record_fields!(crate::terrain::scatter::ScatterWindSettingsNative; (from w;
        enabled, direction_deg, speed, amplitude, rigidity, bend_start, bend_extent, gust_strength,
        gust_frequency, fade_start, fade_end,
    ));
    settings.validate().map_err(|e| e.to_string())?;
    Ok(settings)
}

fn map_terrain_scatter_level(config: &IpcTerrainScatterLevel) -> ViewerTerrainScatterLevelConfig {
    ViewerTerrainScatterLevelConfig {
        mesh: crate::geometry::MeshBuffers {
            positions: config.positions.clone(),
            normals: config.normals.clone(),
            uvs: Vec::new(),
            tangents: Vec::new(),
            indices: config.indices.clone(),
        },
        max_distance: config.max_distance,
    }
}
