use super::decode_atmosphere::*;
use super::decode_effects::*;
use super::decode_lighting::*;
use super::decode_materials::*;
use super::decode_postfx::*;
use super::decode_probes::*;
use super::decode_vt::*;
use super::parse::*;
use super::*;

pub(super) struct NestedTerrainInputs {
    pub(super) chronos_frame: Option<Arc<crate::terrain::frame_compiler::CompiledFrame>>,
    pub(super) overlays: Vec<Py<crate::core::overlay_layer::OverlayLayer>>,
    pub(super) light: Py<PyAny>,
    pub(super) ibl: Py<PyAny>,
    pub(super) shadows: Py<PyAny>,
    pub(super) triplanar: Py<PyAny>,
    pub(super) pom: Py<PyAny>,
    pub(super) lod: Py<PyAny>,
    pub(super) sampling: Py<PyAny>,
    pub(super) clamp: Py<PyAny>,
    pub(super) media: Option<Py<crate::media_py::PyMedium>>,
    pub(super) anamnesis_input_snapshot: Option<Vec<u8>>,
    pub(super) decoded: DecodedTerrainSettings,
    pub(super) water_optics: WaterOpticsSettingsNative,
}

impl NestedTerrainInputs {
    pub(super) fn read(
        params: &Bound<'_, PyAny>,
        chronos_frame_json: Option<&str>,
        aa_seed: Option<u64>,
        aa_samples: u32,
    ) -> PyResult<Self> {
        let light = params.getattr("light")?;
        let ibl = params.getattr("ibl")?;
        let shadows = params.getattr("shadows")?;
        let triplanar = params.getattr("triplanar")?;
        let pom = params.getattr("pom")?;
        let lod = params.getattr("lod")?;
        let sampling = params.getattr("sampling")?;
        let clamp = params.getattr("clamp")?;
        let media_value = params.getattr("media")?;
        let media = option_if!(
            unless media_value.is_none() => media_value
                .getattr("_native")?
                .extract::<Py<crate::media_py::PyMedium>>()?,
        );

        let water_optics = super::native_water::parse_water_optics(params)?;
        let decoded = DecodedTerrainSettings {
            light: parse_light_settings(&light)?,
            triplanar: parse_triplanar_settings(&triplanar)?,
            pom: parse_pom_settings(&pom)?,
            lod: parse_lod_settings(&lod)?,
            clamp: parse_clamp_settings(&clamp)?,
            sampling: parse_sampling_settings(&sampling)?,
            shadow: parse_shadow_settings(&shadows)?,
            fog: parse_fog_settings(params),
            reflection: parse_reflection_settings(params),
            detail: parse_detail_settings(params)?,
            height_ao: parse_height_ao_settings(params),
            sun_visibility: parse_sun_visibility_settings(params),
            bloom: parse_bloom_settings(params),
            materials: parse_material_layer_settings(params),
            vector_overlay: parse_vector_overlay_settings(params),
            tonemap: parse_tonemap_settings(params),
            aov: parse_aov_settings(params),
            screen_space: parse_screen_space_settings(params),
            dof: parse_dof_settings(params),
            motion_blur: parse_motion_blur_settings(params),
            lens_effects: parse_lens_effects_settings(params),
            denoise: parse_denoise_settings(params),
            volumetrics: parse_volumetrics_settings(params),
            sky: parse_sky_settings(params)?,
            probes: parse_probe_settings(params),
            reflection_probes: parse_reflection_probe_settings(params),
            vt: parse_vt_settings(params),
        };

        let overlays = extract_overlays(params.getattr("overlays")?.as_gil_ref())?;

        let chronos_frame = match chronos_frame_json {
            Some(json) => {
                let compiled = crate::terrain::frame_compiler::CompiledFrame::from_canonical(json)
                    .map_err(PyValueError::new_err)?;
                reject_if! {
                    aa_seed != Some(compiled.frame_seed()) => PyValueError::new_err(format!(
                        "chronos frame mismatch: aa_seed {:?} != compiled frame_seed {}",
                        aa_seed,
                        compiled.frame_seed()
                    )),
                    aa_samples != compiled.samples() => PyValueError::new_err(format!(
                        "chronos frame mismatch: aa_samples {} != compiled samples {}",
                        aa_samples,
                        compiled.samples()
                    )),
                }
                Some(Arc::new(compiled))
            }
            None => None,
        };

        // Preserve the public Python reference and rendering behavior. Unknown
        // custom input types remain renderable but cannot safely enter the cache.
        let anamnesis_input_snapshot = params
            .py()
            .import_bound("forge3d._anamnesis_params")
            .and_then(|module| module.getattr("input_snapshot"))
            .and_then(|snapshot| snapshot.call1((params,)))
            .and_then(|snapshot| snapshot.extract::<Vec<u8>>())
            .ok();

        Ok(Self {
            chronos_frame,
            overlays,
            light: light.unbind(),
            ibl: ibl.unbind(),
            shadows: shadows.unbind(),
            triplanar: triplanar.unbind(),
            pom: pom.unbind(),
            lod: lod.unbind(),
            sampling: sampling.unbind(),
            clamp: clamp.unbind(),
            media,
            anamnesis_input_snapshot,
            decoded,
            water_optics,
        })
    }
}

impl TerrainRenderParams {
    pub(crate) fn decoded(&self) -> &DecodedTerrainSettings {
        &self.decoded
    }
}
