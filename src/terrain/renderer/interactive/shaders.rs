//! CONCORDIA specializes the authoritative forward shaders. The ordinary
//! terrain assembly and its pinned determinism hash remain byte-identical.
use crate::core::error::OrError as _;
use anyhow::{bail, Result};

fn replace_once(source: String, before: &str, after: &str) -> Result<String> {
    let count = source.matches(before).count();
    if count != 1 {
        bail!("CONCORDIA shader contract: expected one {before:?}, found {count}");
    }
    Ok(source.replacen(before, after, 1))
}

pub(crate) fn terrain_source(bindless: bool) -> Result<String> {
    let mut source = select_value!(bindless =>
        crate::shader_sources::terrain_bindless(); otherwise crate::shader_sources::terrain());
    source = replace_once(
        source,
        "    @location(4) source_id : u32,",
        concat!(
            "    @location(4) source_id : u32,\n",
            "    @location(6) concordia_normal_roughness : vec4<f32>,\n",
            "    @location(7) concordia_metallic : f32,"
        ),
    )?;
    source = replace_once(
        source,
        "    out.aov_albedo = vec4<f32>(albedo, 1.0);",
        concat!(
            "    out.aov_albedo = vec4<f32>(albedo, 1.0);\n",
            "    out.concordia_normal_roughness = vec4<f32>(select(n_dd, shading_normal, is_water), roughness);\n",
            "    out.concordia_metallic = metallic;"
        ),
    )?;
    // The terrain shader's shadow height after the TERRA-DETERMINATA rewrite
    // (the determinism barrier and the domain-relative form). The contract
    // names the *current* spelling; the replacement is CONCORDIA's own,
    // domain-centred and range-scaled shadow height.
    source = replace_once(
        source,
        "let shadow_z = det_barrier((h_curved - 0.5) * h_range) * h_exag;",
        "let shadow_z = (h_curved - 0.5) * h_range * h_exag;",
    )?;
    source = replace_once(
        source,
        "shaded = apply_atmospheric_fog(",
        "shaded = concordia_defer_atmosphere(",
    )?;
    source.push_str(r#"
fn concordia_defer_atmosphere(color: vec3<f32>, world: vec3<f32>, camera: vec3<f32>, pixel: vec2<f32>) -> vec3<f32> { return color; }
"#);
    source = replace_once(source,
        "let combined_shadow = shadow_clamped * sun_vis_clamped;",
        "let combined_shadow = shadow_clamped * sun_vis_clamped * concordia_cloud_visibility(input.world_position);",
    )?;
    source.push_str(include_str!("../../../shaders/concordia_surface.wgsl"));
    source.push_str(
        r#"
@fragment
fn fs_concordia(input: VertexOutput) -> ConcordiaSurface {
    det_seed(input.clip_position.x);
    let shaded = forward_shade_with_feedback(input);
    return concordia_surface(input.world_position,
        shaded.concordia_normal_roughness.xyz,
        shaded.concordia_normal_roughness.w,
        shaded.aov_albedo.rgb, shaded.concordia_metallic, shaded.color, input.clip_position, 1u);
}
"#,
    );
    Ok(source)
}

pub(crate) fn scatter_source() -> Result<String> {
    let source = include_str!("../../../shaders/mesh_instanced.wgsl").replace("\r\n", "\n");
    let mut source = replace_once(
        source,
        "var ndotl = max(dot(n, -l), 0.0);",
        "var ndotl = max(dot(n, l), 0.0);",
    )?;
    source = replace_once(source,
        "let direct_shadow = mix(0.20, 1.0, shadow_visibility);",
        "let direct_shadow = mix(0.20, 1.0, shadow_visibility) * concordia_cloud_visibility(in.world_pos);",
    )?;
    source = replace_once(
        source,
        "let shaded = lit * (1.0 - contact);",
        "let shaded = lit * bitcast<f32>(concordia_frame.effects.w);",
    )?;
    source.push_str(
        &include_str!("../../../shaders/concordia_surface.wgsl").replace("@group(7)", "@group(3)"),
    );
    source.push_str(
        r#"
@fragment
fn fs_concordia(in: VsOut) -> ConcordiaSurface {
    let shaded = shade_scatter(in);
    // The scalar scatter material is an opaque dielectric. Its published
    // color is linear base color; it has no authored metallic/roughness map.
    return concordia_surface(in.world_pos, in.n_ws, 1.0,
        U.color.rgb, 0.0, shaded, in.pos, 2u);
}
"#,
    );
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_scatter_coordinate_shader_validates() {
        let source = include_str!("../../../shaders/mesh_instanced.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("ordinary scatter shader validates");
    }

    #[test]
    fn concordia_terrain_and_scatter_have_the_same_geometry_outputs() {
        let terrain = terrain_source(false).expect("terrain source anchors");
        let scatter = scatter_source().expect("scatter source anchors");
        for (name, source) in [("terrain", terrain), ("scatter", scatter)] {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            let entry = module
                .entry_points
                .iter()
                .find(|entry| entry.name == "fs_concordia")
                .expect("shared geometry entry point");
            let result = entry.function.result.as_ref().expect("surface output");
            let naga::TypeInner::Struct { members, .. } = &module.types[result.ty].inner else {
                panic!("{name} must return the shared surface struct")
            };
            assert_eq!(
                members.len(),
                6,
                "{name} has HDR, four GBuffer outputs and surface kind"
            );
            assert_eq!(members[3].name.as_deref(), Some("depth"));
            assert_eq!(members[4].name.as_deref(), Some("velocity"));
        }
    }
}

#[cfg(test)]
mod composition_tests {
    #[test]
    fn concordia_hdr_and_label_composition_modules_validate() {
        for (name, source, entries) in [
            (
                "HDR",
                include_str!("../../../shaders/concordia_compose.wgsl"),
                5,
            ),
            (
                "label fade",
                include_str!("../../../shaders/concordia_label_fade.wgsl"),
                1,
            ),
            (
                "cloud layer",
                include_str!("../../../shaders/concordia_clouds.wgsl"),
                3,
            ),
        ] {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
            assert_eq!(module.entry_points.len(), entries);
        }
    }
}

#[cfg(test)]
mod cloud_contract_tests {
    #[test]
    fn concordia_existing_cloud_generator_validates() {
        let source = include_str!("../../../shaders/cloud_shadows.wgsl");
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|error| panic!("{error:?}"));
        assert!(module
            .entry_points
            .iter()
            .any(|entry| entry.name == "cs_generate_cloud_shadows"));
    }
}

/// Use the existing terrain atmosphere evaluator as a full-frame HDR post.
/// Forward geometry defers this function so terrain and buildings share it.
pub(crate) fn atmosphere_source() -> Result<String> {
    let mut source = crate::shader_sources::terrain();
    source = replace_once(
        source,
        "fog_uniforms.sky_params0.x < 0.5 || water_reflection_uniforms.enable_flags.y > 0.5",
        "fog_uniforms.sky_params0.x < 0.5",
    )?;
    source.push_str(include_str!("../../../shaders/concordia_surface.wgsl"));
    source.push_str(
        r#"
@group(7) @binding(3) var concordia_atmosphere_input: texture_2d<f32>;
@group(7) @binding(4) var concordia_atmosphere_depth: texture_2d<f32>;
@group(7) @binding(5) var concordia_atmosphere_output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_concordia_atmosphere(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(concordia_atmosphere_input);
    if (any(gid.xy >= dims)) { return; }
    det_seed(f32(gid.x)+0.5);
    let color = textureLoad(concordia_atmosphere_input, gid.xy, 0);
    let depth = textureLoad(concordia_atmosphere_depth, gid.xy, 0).r;
    if (depth <= 0.0) {
        textureStore(concordia_atmosphere_output, gid.xy, color);
        return;
    }
    let uv = (vec2<f32>(gid.xy)+0.5) / vec2<f32>(dims);
    let ndc = uv*vec2<f32>(2.0,-2.0)+vec2<f32>(-1.0,1.0);
    let near_h = concordia_frame.inv_proj*vec4<f32>(ndc,0.0,1.0);
    let far_h = concordia_frame.inv_proj*vec4<f32>(ndc,1.0,1.0);
    let near = near_h.xyz/near_h.w;
    let far = far_h.xyz/far_h.w;
    let view = mix(near,far,(depth+near.z)/(near.z-far.z));
    let world = (concordia_frame.inv_view*vec4<f32>(view,1.0)).xyz;
    let eye = concordia_frame.inv_view[3].xyz;
    let pixel = vec2<f32>(gid.xy)+0.5;
    let transported = apply_atmospheric_fog(color.rgb, world, eye, pixel);
    let inscatter = apply_atmospheric_fog(vec3<f32>(0.0), world, eye, pixel);
    let cloud = concordia_cloud_visibility(world);
    textureStore(concordia_atmosphere_output, gid.xy,
        vec4<f32>(max(transported-inscatter+inscatter*cloud,vec3<f32>(0.0)),color.a));
}
"#,
    );
    Ok(source)
}

#[cfg(test)]
mod shared_depth_tests {
    #[test]
    fn concordia_shared_depth_and_atmosphere_bindings_validate() {
        let modules = [
            (
                "authoritative height horizon",
                include_str!("../../../shaders/heightfield_ao.wgsl").to_owned(),
            ),
            (
                "partitioned GTAO",
                crate::core::screen_space_effects::SsaoRenderer::shared_contacts_source()
                    .expect("contact GTAO anchors"),
            ),
            (
                "authoritative GTAO",
                crate::core::screen_space_effects::ao_shader(crate::core::screen_space_effects::GTAO_ENTRY),
            ),
            (
                "linear HZB",
                crate::core::screen_space_effects::hzb::linear_depth_source(),
            ),
            (
                "cartography",
                crate::core::overlays::shared_depth_source().expect("overlay anchors"),
            ),
            (
                "atmosphere",
                super::atmosphere_source().expect("atmosphere anchors"),
            ),
            ("froxels", super::froxel_source().expect("froxel anchors")),
            (
                "transparent points",
                crate::vector::PointRenderer::shared_depth_source().expect("point anchors"),
            ),
        ];
        for (name, source) in modules {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        }
    }
}

pub(crate) fn froxel_source() -> Result<String> {
    let mut source = include_str!("../../../shaders/volumetric.wgsl").replace("\r\n", "\n");
    source = replace_once(
        source,
        "    let height = world_pos.y;",
        "    let height = world_pos.z - bitcast<f32>(params._pad0);",
    )?;
    source = replace_once(source, "    let view_ray = normalize(vec3<f32>(froxel_ndc.xy, 1.0));",
        "    let uv = vec2<f32>((froxel_ndc.x+1.0)*0.5,(froxel_ndc.y+1.0)*0.5);\n    let view_ray = normalize(reconstruct_world_pos(uv,1.0)-camera.eye_position);")?;
    source = source.replace(
        "sample_shadow(world_pos);",
        "sample_shadow(world_pos) * concordia_cloud_visibility(world_pos);",
    );
    source = replace_once(
        source,
        "    let depth = light_ndc.z * 0.5 + 0.5;",
        "    let depth = light_ndc.z;",
    )?;
    source = replace_once(
        source,
        "    let uv = light_ndc.xy * 0.5 + vec2<f32>(0.5, 0.5);",
        "    let uv = light_ndc.xy * vec2<f32>(0.5,-0.5) + vec2<f32>(0.5, 0.5);",
    )?;
    let begin = source
        .find("fn reconstruct_world_pos(").or_failure("fog projection anchor missing")?;
    let end = source[begin..]
        .find("\n}\n")
        .map(|offset| begin + offset + 3).or_failure("fog projection end missing")?;
    source.replace_range(
        begin..end,
        r#"fn reconstruct_world_pos(uv: vec2<f32>, linear: f32) -> vec3<f32> {
    let ndc = uv*vec2<f32>(2.0,-2.0)+vec2<f32>(-1.0,1.0);
    let a_h = camera.inv_proj*vec4<f32>(ndc,0.0,1.0);
    let b_h = camera.inv_proj*vec4<f32>(ndc,1.0,1.0);
    let a = a_h.xyz/a_h.w;
    let b = b_h.xyz/b_h.w;
    let depth = select(linear,camera.far,linear <= 0.0);
    let view = mix(a,b,(depth+a.z)/(a.z-b.z));
    return (camera.inv_view*vec4<f32>(view,1.0)).xyz;
}"#,
    );
    source = source.replace("textureSampleLevel(depth_texture, depth_sampler, uv, 0.0).r",
        "textureLoad(depth_texture, min(vec2<u32>(uv*vec2<f32>(textureDimensions(depth_texture))),textureDimensions(depth_texture)-1u),0).r");
    source.push_str(
        &include_str!("../../../shaders/concordia_surface.wgsl").replace("@group(7)", "@group(4)"),
    );
    Ok(source)
}

#[cfg(test)]
mod specialized_effect_tests {
    #[test]
    fn concordia_specialized_effect_sources_validate() {
        use crate::core::screen_space_effects::{concordia_reconstruction, SsaoRenderer};
        let mut sources = vec![
            ("height AO", crate::shader_sources::concordia_height_ao().unwrap()),
            ("GTAO", SsaoRenderer::concordia_gtao_source().unwrap()),
        ];
        for (name, source, camera) in [
            (
                "SSGI",
                crate::core::screen_space_effects::SSGI_TRACE_SRC,
                "uCam",
            ),
            (
                "SSR trace",
                crate::core::screen_space_effects::SSR_TRACE_SRC,
                "camera",
            ),
            (
                "SSR shade",
                crate::core::screen_space_effects::SSR_SHADE_SRC,
                "camera",
            ),
            (
                "SSR fallback",
                crate::core::screen_space_effects::SSR_FALLBACK_ENV_SRC,
                "camera",
            ),
        ] {
            sources.push((
                name,
                concordia_reconstruction(source, camera, "reconstruct_view_position").unwrap(),
            ));
        }
        for (name, source) in sources {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{name}: {}", error.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        }
    }
}
