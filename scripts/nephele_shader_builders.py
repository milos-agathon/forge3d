"""Execute the renderer's pure Rust shader builders for static Naga evidence.

No GPU objects are constructed. Function bodies and includes come from the
current tree; substitutions only provide their original module/type context.
Both values of the terrain, HZB, overlay and categorical inputs are emitted.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import tempfile


def execute_builders(root: Path, balanced, assignment) -> dict[str, list[str]]:
    def read(path):
        return (root / path).read_text(encoding="utf-8")

    def absolute_includes(text, path):
        return re.sub(r'include_str!\(\s*"([^"]+)"\s*\)',
                      lambda m: 'include_str!(' + json.dumps((root / path).parent.joinpath(m[1]).resolve().as_posix()) + ')', text)

    def function(path, name):
        text = read(path)
        matches = list(re.finditer(r'\b(?:pub(?:\([^)]*\))?\s+)?fn\s+' + re.escape(name) + r'(?:<[^()]*>)?\s*\(', text))
        if len(matches) != 1:
            raise ValueError(f"expected one pure builder {path}::{name}")
        start = matches[0].start()
        _, after = balanced(text, text.index('(', matches[0].start()))
        opening = text.index('{', after)
        _, end = balanced(text, opening, '{', '}')
        return absolute_includes(text[start:end], path)

    ssao_path = 'src/core/screen_space_effects/ssao/constructor.rs'
    configure = function(ssao_path, 'configure_concordia_gtao')
    filter_prefix = configure[configure.index('let filter_source ='):configure.index('let filter =')]
    ssao = '\n'.join(function(ssao_path, n) for n in ('shared_contacts_source', 'concordia_gtao_source'))
    effects_path = 'src/core/screen_space_effects.rs'
    effects = '\n'.join(function(effects_path, name) for name in (
        'concordia_reconstruction', 'ao_entry', 'ao_shader', 'bilateral_shader',
    ))
    ssgi = function('src/core/screen_space_effects/ssgi.rs', 'configure_concordia_projection')
    ssr = function('src/core/screen_space_effects/ssr.rs', 'configure_concordia_projection')
    ssgi_projection = assignment(ssgi, 'source', ssgi.index('self.pipelines.trace_pipeline ='))
    ssr_projection = assignment(ssr, 'source', ssr.index('super::concordia_effect_pipeline('))
    if ssgi_projection is None or ssr_projection is None:
        raise ValueError('missing CONCORDIA screen-space projection source')
    hzb = function('src/core/screen_space_effects/hzb.rs', 'linear_depth_source')
    taa = function('src/core/taa.rs', 'shared_geometry_source')
    point = function('src/vector/point/renderer/shared.rs', 'shared_depth_source')
    overlay_path = 'src/core/overlays.rs'
    overlay = '\n'.join(function(overlay_path, name) for name in ('shared_depth_source', 'overlay_shader_source'))
    text_overlay_path = 'src/core/text_overlay.rs'
    text_overlay = function(text_overlay_path, 'linear_text_overlay_source')
    text_overlay_setup = function(text_overlay_path, 'new_with_color_mode')
    text_overlay_source = assignment(text_overlay_setup, 'source', text_overlay_setup.index('let shader ='))
    if text_overlay_source is None:
        raise ValueError('missing text overlay source selection')
    pipeline_path = 'src/terrain/renderer/pipeline_cache.rs'
    forward_preprocess = '\n'.join(function(pipeline_path, name) for name in (
        'preprocess_terrain_shader', 'preprocess_terrain_shader_with_orbis', 'assemble_terrain_source',
    ))
    forward_specialize = function(pipeline_path, 'specialize')
    sdf_specializer_path = 'src/path_tracing/hybrid_compute/sdf_scene.rs'
    sdf_registry = read('src/sdf/mod.rs')
    sdf_type_start = sdf_registry.index('#[derive(Clone, Debug)]\npub struct SdfScene')
    sdf_type_end = sdf_registry.index('#[cfg(test)]', sdf_type_start)
    sdf_types = sdf_registry[sdf_type_start:sdf_type_end]
    # Reuse the production specializer's six-primitive fixture. Its emitted
    # scene exercises every primitive helper and the common CSG call graph.
    sdf_fixture = function(sdf_specializer_path, 'all_six_primitives_generate_valid_wgsl')
    sdf_fixture = sdf_fixture[sdf_fixture.index('{') + 1:sdf_fixture.index('validate_wgsl(&source);')]

    def macros(path, names=None):
        text = read(path)
        found = []
        for match in re.finditer(r'macro_rules!\s+([A-Za-z_]\w*)\s*\{', text):
            if names is not None and match[1] not in names:
                continue
            _, end = balanced(text, text.index('{', match.start()), '{', '}')
            found.append((match[1], text[match.start():end]))
        if names is not None and sorted(n for n, _ in found) != sorted(names):
            raise ValueError(f'expected macros {sorted(names)} in {path}')
        if not found:
            raise ValueError(f'expected crate macros in {path}')
        return '\n'.join(body for _, body in found)

    def without_python_methods(block):
        # The pure builders never construct Python exceptions; drop those helpers.
        out, cursor = [], 0
        for match in re.finditer(r'(?:#\[cfg\([^\]]*\)\]\s*)?fn\s+[A-Za-z_]\w*\s*(?:<[^>]*>)?\s*\(', block):
            if match.start() < cursor:
                continue
            _, after = balanced(block, block.index('(', match.start()))
            opening = block.index('{', after)
            semicolon = block.find(';', after)
            if 0 <= semicolon < opening:
                end = semicolon + 1
            else:
                _, end = balanced(block, opening, '{', '}')
            if re.search(r'\bPy[A-Z]\w*', block[match.start():opening]):
                out.append(block[cursor:match.start()])
                cursor = end
        out.append(block[cursor:])
        return ''.join(out)

    def item(path, pattern):
        text = read(path)
        found = list(re.finditer(pattern, text))
        if len(found) != 1:
            raise ValueError(f'expected one item {pattern!r} in {path}')
        _, end = balanced(text, text.index('{', found[0].start()), '{', '}')
        return text[found[0].start():end]

    crate_macros = macros('src/lib_native.rs') + '\n' + macros('src/lighting/mod.rs', ['named_lighting_mode'])
    error_path = 'src/core/error.rs'
    or_error = '\n'.join([
        without_python_methods(item(error_path, r'pub\(crate\)\s+trait\s+OrError<T>')),
        item(error_path, r'impl<T>\s+OrError<T>\s+for\s+Option<T>'),
        item(error_path, r'impl<T,\s*F>\s+OrError<T>\s+for\s+Result<T,\s*F>'),
    ])
    util = '\n'.join(item('src/util/mod.rs', r'\bpub\(crate\)\s+fn\s+' + name + r'\s*<')
                     for name in ('map_collect', 'map_vec'))

    def constant(path, name):
        source=read(path)
        value=assignment(source,name,len(source))
        if value is None:
            raise ValueError(f'missing builder constant {path}::{name}')
        return absolute_includes(value,path)
    def included(path):
        return 'include_str!(' + json.dumps((root / path).as_posix()) + ')'

    geometry_path = 'src/viewer/init/gbuffer_init.rs'

    # Keep module nesting so Self/super/crate references execute unchanged.
    harness = '''#![allow(dead_code, unexpected_cfgs, unused_macros, unused_imports)]
CRATE_MACROS
mod util { UTIL_FUNCTIONS }
#[path = SHADER_SOURCES] mod shader_sources;
#[path = INTERACTIVE] mod interactive;
#[path = SDF_SPECIALIZER] mod sdf_scene;
mod sdf {
  #[path = SDF_PRIMITIVES] pub mod primitives;
  #[path = SDF_OPERATIONS] pub mod operations;
  pub use operations::{CsgOperation, CsgResult, CsgTree};
  pub use primitives::SdfPrimitive;
  SDF_TYPES
}
fn specialized_sdf_source() -> String {
  use glam::Vec3;
  use sdf::SdfSceneBuilder;
  use sdf_scene::specialize;
  SDF_FIXTURE
  source
}
mod core {
  pub mod error {
    #[derive(Debug)] pub enum RenderError { Render(String), Budget(String) }
    impl RenderError {
      pub fn render<T: ToString>(message: T) -> Self { Self::Render(message.to_string()) }
      pub fn budget<T: ToString>(message: T) -> Self { Self::Budget(message.to_string()) }
    }
    pub type RenderResult<T> = Result<T, RenderError>;
    OR_ERROR
  }
  pub mod screen_space_effects {
    use crate::core::error::OrError as _;
    pub(crate) const SSAO_ENTRY: &str = SSAO_ENTRY_SOURCE;
    pub(crate) const GTAO_ENTRY: &str = GTAO_ENTRY_SOURCE;
    EFFECTS_FUNCTIONS
    pub mod projection {
      use crate::core::error::RenderResult;
      const SSGI_TRACE_SRC: &str = SSGI_TRACE_SOURCE;
      pub const SSR_TRACE_SRC: &str = SSR_TRACE_SOURCE;
      pub const SSR_SHADE_SRC: &str = SSR_SHADE_SOURCE;
      pub const SSR_FALLBACK_ENV_SRC: &str = SSR_FALLBACK_SOURCE;
      pub fn ssgi() -> RenderResult<String> { Ok(SSGI_PROJECTION) }
      pub fn ssr(source: &str) -> RenderResult<String> { Ok(SSR_PROJECTION) }
    }
    pub mod hzb { const HZB_BUILD_SOURCE: &str = HZB; HZB_FUNCTION }
    pub mod ssao { pub mod constructor {
      use super::super::*; use crate::core::error::RenderResult;
      pub struct SsaoRenderer;
      impl SsaoRenderer { SSAO_FUNCTIONS }
      pub fn filter_source() -> RenderResult<String> { FILTER_PREFIX Ok(filter_source) }
    }}
  }
  pub mod taa {
    use super::error::RenderResult;
    const TAA_SHADER_SRC: &str = TAA;
    pub struct TaaRenderer; impl TaaRenderer { TAA_FUNCTION }
  }
  pub mod overlays { use super::error::{OrError as _, RenderResult}; OVERLAY_FUNCTION }
  pub mod text_overlay {
    use super::error::{RenderError, RenderResult};
    TEXT_OVERLAY_FUNCTION
    pub fn source(linear_light: bool) -> RenderResult<String> {
      let linear_source;
      let source = TEXT_OVERLAY_SELECTION;
      Ok(source.to_owned())
    }
  }
}
mod point {
  use crate::core::error::RenderError;
  pub struct PointRenderer; impl PointRenderer { POINT_FUNCTION }
}
#[path = SHADOW_TYPES] mod shadow;
mod terrain_forward {
  use super::shadow::ShadowTechnique;
  type Result<T> = anyhow::Result<T>;
  mod wgpu { pub struct Device(pub bool); }
  use wgpu::Device;
  struct TerrainScene;
  impl TerrainScene {
    // The device only supplies its atlas capability to the production source assembly.
    fn terrain_atlas_is_bindless(device: &wgpu::Device) -> bool { device.0 }
    FORWARD_PREPROCESS
  }
  #[derive(PartialEq, Eq)]
  enum ForwardShader { General, Local(Option<ShadowTechnique>) }
  impl ForwardShader { FORWARD_SPECIALIZE }
  pub fn sources() -> Vec<(String, String)> {
    let mut sources = Vec::new();
    for bindless in [false, true] {
      use ShadowTechnique::*;
      let device = Device(bindless);
      let orbis = TerrainScene::preprocess_terrain_shader_with_orbis(&device, false, true);
      sources.push((format!("terrain-orbis-{bindless}"), orbis));
      for mrt in [false, true] {
        let source = TerrainScene::preprocess_terrain_shader(&device, mrt);
        let mut emit = |label: &str, shader: ForwardShader| {
          let wgsl = shader.specialize(source.clone()).unwrap();
          if mrt {
            let history = crate::shader_sources::with_terrain_categorical_history(wgsl.clone()).unwrap();
            sources.push((format!("terrain-history-{bindless}-{label}"), history));
          }
          sources.push((format!("terrain-forward-{bindless}-{mrt}-{label}"), wgsl));
        };
        emit("general", ForwardShader::General);
        for filter in [None, Some(Hard), Some(PCF), Some(PCSS), Some(VSM), Some(EVSM), Some(MSM)] {
          let label = filter.map_or("off".to_owned(), |f| format!("{f:?}"));
          emit(&label, ForwardShader::Local(filter));
        }
      }
    }
    sources
  }
}
mod viewer_pbr {
  const TERRAIN_PBR_SHADER: &str = VIEWER_PBR;
  const SMOOTH_NORMALS_LINE: &str = VIEWER_SMOOTH_LINE;
  const RIDGE_GAIN_LINE: &str = VIEWER_RIDGE_LINE;
  VIEWER_FUNCTIONS
  pub fn sources() -> Vec<(String, String)> {
    let mut sources = vec![("viewer-pbr-live".to_owned(), terrain_pbr_shader_source().into_owned())];
    // Ridge gain changes a numeric literal, not the shader call graph. Cover
    // the default and documented disabled paths for both normal switches.
    for smooth in [false, true] {
      for (label, ridge) in [("default", None), ("disabled", Some(0.0))] {
        sources.push((format!("viewer-pbr-{smooth}-{label}"), apply_switches(smooth, ridge).into_owned()));
      }
    }
    sources
  }
}
mod viewer_geometry {
  GEOMETRY_MACRO
  pub const GBUFFER: &str = GBUFFER_SOURCE;
  pub const OVERLAY: &str = OBJECT_OVERLAY_SOURCE;
}
fn main() {
  use core::screen_space_effects::{ao_shader, bilateral_shader, projection, GTAO_ENTRY, SSAO_ENTRY};
  let out = std::path::PathBuf::from(std::env::args().nth(1).unwrap());
  let records = [
    ("terrain-false", interactive::terrain_source(false).unwrap()),
    ("terrain-true", interactive::terrain_source(true).unwrap()),
    ("scatter", interactive::scatter_source().unwrap()),
    ("atmosphere", interactive::atmosphere_source().unwrap()),
    ("height-ao", shader_sources::concordia_height_ao().unwrap()),
    ("froxels", interactive::froxel_source().unwrap()),
    ("hzb-linear", core::screen_space_effects::hzb::linear_depth_source()),
    ("hzb-legacy", HZB.to_owned()),
    ("contacts", core::screen_space_effects::ssao::constructor::SsaoRenderer::shared_contacts_source().unwrap()),
    ("gtao", core::screen_space_effects::ssao::constructor::SsaoRenderer::concordia_gtao_source().unwrap()),
    ("ao-filter", core::screen_space_effects::ssao::constructor::filter_source().unwrap()),
    ("ssao-kernel", ao_shader(SSAO_ENTRY)),
    ("gtao-kernel", ao_shader(GTAO_ENTRY)),
    ("bilateral-kernel", bilateral_shader()),
    ("ssgi-projection", projection::ssgi().unwrap()),
    ("ssr-trace-projection", projection::ssr(projection::SSR_TRACE_SRC).unwrap()),
    ("ssr-shade-projection", projection::ssr(projection::SSR_SHADE_SRC).unwrap()),
    ("ssr-fallback-projection", projection::ssr(projection::SSR_FALLBACK_ENV_SRC).unwrap()),
    ("viewer-gbuffer", viewer_geometry::GBUFFER.to_owned()),
    ("viewer-object-overlay", viewer_geometry::OVERLAY.to_owned()),
    ("text-overlay-legacy", core::text_overlay::source(false).unwrap()),
    ("text-overlay-linear", core::text_overlay::source(true).unwrap()),
    ("taa", core::taa::TaaRenderer::shared_geometry_source().unwrap()),
    ("points", point::PointRenderer::shared_depth_source().unwrap()),
    ("fog-legacy", FOG.to_owned()),
    ("fused-kernel", shader_sources::fused_kernel().unwrap()),
  ];
  for (name, source) in records { std::fs::write(out.join(format!("{name}.wgsl")), source).unwrap(); }
  for (name, source) in terrain_forward::sources() { std::fs::write(out.join(format!("{name}.wgsl")), source).unwrap(); }
  for (name, source) in viewer_pbr::sources() { std::fs::write(out.join(format!("{name}.wgsl")), source).unwrap(); }
  for shared_depth in [false, true] {
    for linear_light in [false, true] {
      let source = core::overlays::overlay_shader_source(shared_depth, linear_light).unwrap();
      std::fs::write(out.join(format!("overlays-{shared_depth}-{linear_light}.wgsl")), source).unwrap();
    }
  }
  for (name, base) in [("plain", shader_sources::hybrid_kernel()), ("sdf", specialized_sdf_source())] {
    for unlit in [false, true] {
      let source = shader_sources::hybrid_categorical_terrain(base.clone(), unlit).unwrap();
      std::fs::write(out.join(format!("terrain-class-{name}-{unlit}.wgsl")), source).unwrap();
    }
  }
}
'''
    substitutions = dict(CRATE_MACROS=crate_macros, UTIL_FUNCTIONS=util, OR_ERROR=or_error,
                         SHADER_SOURCES=json.dumps((root/'src/shader_sources.rs').as_posix()),
                         INTERACTIVE=json.dumps((root/'src/terrain/renderer/interactive/shaders.rs').as_posix()),
                         SHADOW_TYPES=json.dumps((root/'src/lighting/shadow.rs').as_posix()),
                         FORWARD_PREPROCESS=forward_preprocess, FORWARD_SPECIALIZE=forward_specialize,
                         EFFECTS_FUNCTIONS=effects, HZB_FUNCTION=hzb, SSAO_FUNCTIONS=ssao,
                         FILTER_PREFIX=filter_prefix, TAA_FUNCTION=taa, POINT_FUNCTION=point, OVERLAY_FUNCTION=overlay,
                         TEXT_OVERLAY_FUNCTION=text_overlay, TEXT_OVERLAY_SELECTION=text_overlay_source,
                         SSAO_ENTRY_SOURCE=constant(effects_path, 'SSAO_ENTRY'),
                         GTAO_ENTRY_SOURCE=constant(effects_path, 'GTAO_ENTRY'),
                         SSGI_TRACE_SOURCE=constant(effects_path, 'SSGI_TRACE_SRC'),
                         SSR_TRACE_SOURCE=constant(effects_path, 'SSR_TRACE_SRC'),
                         SSR_SHADE_SOURCE=constant(effects_path, 'SSR_SHADE_SRC'),
                         SSR_FALLBACK_SOURCE=constant(effects_path, 'SSR_FALLBACK_ENV_SRC'),
                         SSGI_PROJECTION=ssgi_projection, SSR_PROJECTION=ssr_projection,
                         GEOMETRY_MACRO=macros(geometry_path, ['geometry_shader']),
                         GBUFFER_SOURCE=constant(geometry_path, 'GBUFFER_GEOM_SHADER'),
                         OBJECT_OVERLAY_SOURCE=constant(geometry_path, 'OBJECT_OVERLAY_SHADER'),
                         HZB=constant('src/core/screen_space_effects/hzb.rs','HZB_BUILD_SOURCE'),
                         TAA=constant('src/core/taa.rs','TAA_SHADER_SRC'), FOG=included('src/shaders/volumetric.wgsl'),
                         SDF_SPECIALIZER=json.dumps((root/sdf_specializer_path).as_posix()),
                         SDF_PRIMITIVES=json.dumps((root/'src/sdf/primitives.rs').as_posix()),
                         SDF_OPERATIONS=json.dumps((root/'src/sdf/operations.rs').as_posix()),
                         SDF_TYPES=sdf_types, SDF_FIXTURE=sdf_fixture,
                         VIEWER_PBR=constant('src/viewer/terrain/shader_pbr.rs','TERRAIN_PBR_SHADER'),
                         VIEWER_SMOOTH_LINE=constant('src/viewer/terrain/shader_pbr.rs','SMOOTH_NORMALS_LINE'),
                         VIEWER_RIDGE_LINE=constant('src/viewer/terrain/shader_pbr.rs','RIDGE_GAIN_LINE'),
                         VIEWER_FUNCTIONS='\n'.join(function('src/viewer/terrain/shader_pbr.rs', name)
                                                   for name in ('env_flag', 'env_ridge_gain', 'terrain_pbr_shader_source', 'apply_switches')))
    harness = re.sub(r'\b('+'|'.join(substitutions)+r')\b', lambda m: substitutions[m[0]], harness)
    # The isolated executable uses the same versions as the renderer.
    lock = read('Cargo.lock')
    versions = {name: re.search(r'\[\[package\]\]\nname = "' + name + r'"\nversion = "([^"]+)"', lock)[1]
                for name in ('anyhow', 'glam', 'bytemuck')}
    with tempfile.TemporaryDirectory(prefix='nephele-builders-') as directory:
        temporary = Path(directory)
        (temporary/'src').mkdir()
        (temporary/'src/main.rs').write_text(harness, encoding='utf-8')
        manifest = '[package]\nname="nephele_builder_sources"\nversion="0.0.0"\nedition="2021"\n[dependencies]\n'
        manifest += ''.join(f'{name} = "={versions[name]}"\n' for name in ('anyhow', 'glam'))
        manifest += f'bytemuck = {{ version = "={versions["bytemuck"]}", features = ["derive"] }}\n'
        # The published wheel enables splat-fusion, so its fused kernel is a live assembly.
        manifest += '[features]\nsplat-fusion = []\n'
        (temporary/'Cargo.toml').write_text(manifest, encoding='utf-8')
        completed = subprocess.run(['cargo','run','--offline','--quiet','--features','splat-fusion','--manifest-path',str(temporary/'Cargo.toml'),'--',str(temporary)], cwd=temporary, capture_output=True, text=True)
        if completed.returncode:
            raise ValueError('pure Rust shader builders failed: '+completed.stderr)
        sources={p.stem:p.read_text(encoding='utf-8') for p in temporary.glob('*.wgsl')}
    filters = ('off', 'Hard', 'PCF', 'PCSS', 'VSM', 'EVSM', 'MSM')
    local_variants = [f'{mrt}-{mode}' for mrt in ('false', 'true') for mode in filters]
    return {name:[sources[k] for k in keys] for name,keys in {
        'terrain_source': ['terrain-false','terrain-true'],
        'orbis_terrain_source': ['terrain-orbis-false', 'terrain-orbis-true'],
        'forward_terrain_source': [f'terrain-forward-{atlas}-{variant}' for atlas in ('false', 'true')
                                   for variant in ('false-general', *local_variants)],
        'aov_terrain_source': [name for atlas in ('false', 'true') for mode in ('general', *filters)
                               for name in (f'terrain-forward-{atlas}-true-{mode}', f'terrain-history-{atlas}-{mode}')],
        'scatter_source':['scatter'], 'fused_kernel':['fused-kernel'],
        'atmosphere_source':['atmosphere'], 'concordia_height_ao':['height-ao'],
        'shared_contacts_source':['contacts'], 'concordia_gtao_source':['gtao'],
        'ssao_kernel_source': ['ssao-kernel'], 'gtao_kernel_source': ['gtao-kernel'],
        'bilateral_kernel_source': ['bilateral-kernel'],
        'concordia_ssgi_projection': ['ssgi-projection'],
        'concordia_ssr_projection': ['ssr-trace-projection', 'ssr-shade-projection', 'ssr-fallback-projection'],
        'viewer_gbuffer_source': ['viewer-gbuffer'], 'viewer_object_overlay_source': ['viewer-object-overlay'],
        'text_overlay_source': ['text-overlay-legacy', 'text-overlay-linear'],
        'shared_geometry_source':['taa'], 'shared_depth_source':['points'],
        'hzb_sources':['hzb-linear','hzb-legacy'], 'filter_source':['ao-filter'],
        'fog_sources':['froxels','fog-legacy'],
        'overlay_sources': ['overlays-true-false', 'overlays-false-false'],
        'overlay_shader_source': [f'overlays-{depth}-{linear}' for depth in ('false', 'true')
                                  for linear in ('false', 'true')],
        'hybrid_categorical_terrain': [f'terrain-class-{base}-{unlit}' for base in ('plain', 'sdf')
                                       for unlit in ('false', 'true')],
        'terrain_pbr_shader_source': ['viewer-pbr-live', 'viewer-pbr-false-default',
                                      'viewer-pbr-true-default', 'viewer-pbr-false-disabled',
                                      'viewer-pbr-true-disabled'],
    }.items()}


def _traced_categorical_source(text, before, assignment, balanced, split_args) -> bool:
    """Bind the executed categorical factory to its production tuple consumer."""
    inner_start = text.rfind("fn render_terrain_reference_inner(", 0, before)
    dispatch_start = text.rfind("let categorical_dispatch", 0, before)
    if inner_start < 0 or dispatch_start < inner_start:
        return False

    def compact(value):
        return re.sub(r"\s+", "", value or "")

    consumer = text[dispatch_start:before]
    closure = "letcategorical_dispatch=categorical.zip(categorical_resources.as_ref()).map(|((_,source),resources)|{"
    if not compact(consumer).startswith(closure) or re.search(r"\bsource\s*=", consumer):
        return False
    call = re.match(r"create_labeled_shader_module\s*\(", text[before:])
    if not call:
        return False
    args, _ = balanced(text, before + call.end() - 1)
    if split_args(args) != ["device", '"hybrid-pt-terrain-categorical-kernel"', "source"]:
        return False

    categorical_callers = []
    for caller in re.finditer(r"\.render_terrain_reference_inner\s*\(", text):
        args, _ = balanced(text, caller.end() - 1)
        fields = split_args(args)
        if len(fields) != 4:
            return False
        optional = compact(fields[-1])
        if optional == "Some((albedo,&categorical_source))":
            categorical_callers.append(caller.start())
        elif optional != "None":
            return False

    if len(categorical_callers) != 1:
        return False
    caller = categorical_callers[0]
    start = text.rfind("fn render_terrain_reference_categorical(", 0, caller)
    if start < 0 or text.rfind("fn ", 0, caller) != start:
        return False
    body = text[start:caller]
    return (
        compact(assignment(body, "source", len(body))) ==
        "match&desc.sdf_scene{Some(scene)=>super::sdf_scene::specialize(scene)?,"
        "None=>crate::shader_sources::hybrid_kernel(),}"
        and compact(assignment(body, "categorical_source", len(body))) ==
        "crate::shader_sources::hybrid_categorical_terrain(source.clone(),albedo.unlit)?"
    )


def builder_variants(expr, path, text, before, assignment, sources, balanced, split_args):
    """Resolve pure factories and their executed structural source variants."""
    bare=expr.strip().lstrip('&').strip()
    if path.as_posix().endswith('/src/viewer/init/gbuffer_init.rs'):
        geometry_sources = {
            'GBUFFER_GEOM_SHADER': 'viewer_gbuffer_source',
            'OBJECT_OVERLAY_SHADER': 'viewer_object_overlay_source',
        }
        key = geometry_sources.get(bare)
        definition = assignment(text, bare, before) if key else None
        if definition and definition.startswith('geometry_shader!('):
            return sources[key]
    if (bare == 'source'
            and path.as_posix().endswith('/src/path_tracing/hybrid_compute/render_terrain.rs')
            and _traced_categorical_source(text, before, assignment, balanced, split_args)):
        return sources['hybrid_categorical_terrain']
    if re.fullmatch(r'[A-Za-z_]\w*',bare):
        value=assignment(text,bare,before)
        if value is not None:
            bare = value.strip()
    if (path.as_posix().endswith('/src/terrain/renderer/pipeline_cache.rs')
            and re.fullmatch(
                r'forward_shader\s*\.specialize\(\s*Self::preprocess_terrain_shader\(device,\s*use_mrt_entry\)\s*\)\s*\?',
                bare,
            )):
        return sources['forward_terrain_source']
    if (path.as_posix().endswith('/src/terrain/renderer/pipeline_cache.rs')
            and re.sub(r'\s+', '', bare) == 'shader.specialize(Self::preprocess_terrain_shader(device,true))?'):
        start = text.rfind("let mut shader_source", 0, before)
        writes = re.findall(r'\bshader_source\s*=\s*([^;]+);', text[start:before])
        if len(writes) == 2 and re.sub(r'\s+', '', writes[1]) == (
                'crate::shader_sources::with_terrain_categorical_history(shader_source)?'):
            return sources['aov_terrain_source']
    if (path.as_posix().endswith('/src/terrain/renderer/orbis_capture.rs')
            and re.sub(r'\s+', '', bare).removesuffix('.into()') ==
            'Self::preprocess_terrain_shader_with_orbis(self.device.as_ref(),false,true)'):
        return sources['orbis_terrain_source']
    if path.as_posix().endswith('/src/core/screen_space_effects/ssao/pipelines.rs'):
        ao_sources = {
            'ao_shader(SSAO_ENTRY)': 'ssao_kernel_source',
            'ao_shader(GTAO_ENTRY)': 'gtao_kernel_source',
            'bilateral_shader()': 'bilateral_kernel_source',
        }
        key = ao_sources.get(re.sub(r'\s+', '', bare))
        if key is not None:
            return sources[key]
    if (path.as_posix().endswith('/src/core/screen_space_effects/ssgi.rs')
            and re.sub(r'\s+', '', bare) ==
            'super::concordia_reconstruction(SSGI_TRACE_SRC,"uCam","reconstruct_view_position",)?'):
        return sources['concordia_ssgi_projection']
    if (path.as_posix().endswith('/src/core/screen_space_effects/ssr.rs')
            and re.match(r'super::concordia_reconstruction\(source,\s*"camera",\s*"reconstruct_view_position"\)\?', bare)):
        projection_calls = re.findall(r'=\s*build\(\s*(\w+),', text[before:])
        if projection_calls == ['SSR_TRACE_SRC', 'SSR_SHADE_SRC', 'SSR_FALLBACK_ENV_SRC']:
            return sources['concordia_ssr_projection']
    if (path.as_posix().endswith('/src/core/overlays.rs')
            and re.fullmatch(r'overlay_shader_source\s*\(\s*shared_depth\s*,\s*linear_light\s*\)\s*\?', bare)):
        return sources['overlay_shader_source']
    if (path.as_posix().endswith('/src/core/text_overlay.rs')
            and re.sub(r'\s+', '', bare) ==
            'iflinear_light{linear_source=linear_text_overlay_source()?;linear_source.as_str()}'
            'else{include_str!("../shaders/text_overlay.wgsl")}'):
        return sources['text_overlay_source']
    factory=re.fullmatch(r'(?:[A-Za-z_]\w*::)*(terrain_source|fused_kernel|scatter_source|atmosphere_source|concordia_height_ao|shared_contacts_source|concordia_gtao_source|shared_geometry_source|shared_depth_source|terrain_pbr_shader_source)\s*\((.*)\)\s*\??',bare,re.S)
    if factory:
        owners = {
            'terrain_source':'src/terrain/renderer/pipeline_cache.rs',
            'fused_kernel':'src/path_tracing/hybrid_compute/render_fused.rs',
            'scatter_source':'src/render/mesh_instanced.rs',
            'atmosphere_source':'src/terrain/renderer/interactive.rs',
            'concordia_height_ao':'src/terrain/renderer/interactive.rs',
            'shared_contacts_source':'src/core/screen_space_effects/ssao/constructor.rs',
            'concordia_gtao_source':'src/core/screen_space_effects/ssao/constructor.rs',
            'shared_geometry_source':'src/core/taa.rs',
            'shared_depth_source':'src/vector/point/renderer/shared.rs',
            'terrain_pbr_shader_source':'src/viewer/terrain/scene/pbr_compute.rs',
        }
        if not path.as_posix().endswith('/' + owners[factory[1]]):
            return []
        # Only terrain_source accepts an input, and both boolean values run.
        if factory[1] != 'terrain_source' and factory[2].strip():
            return []
        return sources[factory[1]]
    if path.as_posix().endswith('/src/core/screen_space_effects/hzb.rs') and (
            re.fullmatch(r'if\s+linear\s*\{\s*linear_depth_source\(\)\s*\}\s*else\s*\{\s*HZB_BUILD_SOURCE\.to_owned\(\)\s*\}',bare,re.S)
            or re.fullmatch(r'select_value!\(\s*linear\s*=>\s*linear_depth_source\(\)\s*;\s*otherwise\s+HZB_BUILD_SOURCE\.to_owned\(\)\s*\)',bare,re.S)):
        return sources['hzb_sources']
    if path.as_posix().endswith('/src/core/overlays.rs') and re.fullmatch(r'if\s+shared_depth\s*\{\s*shared_depth_source\(\)\?\s*\}\s*else\s*\{\s*include_str!\("../shaders/overlays.wgsl"\)\.to_owned\(\)\s*\}',bare,re.S):
        return sources['overlay_sources']
    if path.as_posix().endswith('/src/core/screen_space_effects/ssao/constructor.rs') and re.fullmatch(r'filter_source\.replace\(anchor,\s*"let result = clamp\(sum / weight_sum, 0.0, 1.0\);"\)',bare):
        return sources['filter_source']
    if path.as_posix().endswith('/src/viewer/init/fog_init.rs') and re.fullmatch(r'shared\s*\.map\(\|value\|\s*value\.0\)\s*\.unwrap_or\(include_str!\("../../shaders/volumetric.wgsl"\)\)',bare,re.S):
        return sources['fog_sources']
    return []
