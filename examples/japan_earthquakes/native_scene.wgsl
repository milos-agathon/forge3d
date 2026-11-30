struct Frame {
    view_projection: mat4x4<f32>,
    swath: vec4<f32>, // center X/Z, unit A-to-B X/Z
    extent: vec4<f32>, // half length, half width, viewport width/height
    eye: vec4<f32>, // world position, registered relief half extent
    depth_range: vec4<f32>, // min and max positive-down earthquake depth in km
    flags: vec4<u32>, // clip enabled, surface cutaway, selected catalog ID, reserved
}
@group(0) @binding(0) var<uniform> u: Frame;
@group(0) @binding(1) var elevation: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct Targets {
    @location(0) color: vec4<f32>,
    @location(1) pick: u32,
}

fn in_swath(p: vec2<f32>) -> bool {
    let xy = p - u.swath.xy;
    let right = vec2<f32>(-u.swath.w, u.swath.z);
    return abs(dot(xy, u.swath.zw)) <= u.extent.x && abs(dot(xy, right)) <= u.extent.y;
}

fn height(p: vec2<f32>) -> f32 {
    return textureSampleLevel(elevation, linear_sampler, p / (2.0 * max(u.eye.w, 1.0)) + 0.5, 0.0).r;
}

// Pixel-filtered contours avoid a solid band at grazing angles.
fn isoline(value: f32, interval: f32) -> f32 {
    let v = value / interval;
    let w = max(fwidth(v), 0.0001);
    let d = abs(fract(v + 0.5) - 0.5);
    return (1.0 - smoothstep(w * 0.18, w * 1.15, d)) * (1.0 - smoothstep(0.20, 0.65, w));
}

@vertex
fn sky_vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(corner * 2.0 - 1.0, 1.0, 1.0);
}

@fragment
fn sky_fs(@builtin(position) p: vec4<f32>) -> Targets {
    let uv = p.xy / u.extent.zw;
    let halo = exp(-3.1 * dot(uv - vec2<f32>(0.61, 0.38), uv - vec2<f32>(0.61, 0.38)));
    let c = mix(vec3<f32>(0.0022, 0.004, 0.009), vec3<f32>(0.011, 0.034, 0.046), halo * (1.0 - 0.55 * uv.y));
    return Targets(vec4<f32>(c, 1.0), 0u);
}

struct GeoOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) kind: u32,
}

@vertex
fn geo_vs(@location(0) p: vec3<f32>, @location(1) kind: u32) -> GeoOut {
    var world = p;
    if kind == 6u { world.y = height(p.xz); }
    return GeoOut(u.view_projection * vec4<f32>(world, 1.0), world, kind);
}

@vertex
fn line_vs(@builtin(vertex_index) i: u32, @location(0) a: vec3<f32>, @location(1) kind: u32,
           @location(2) b: vec3<f32>) -> GeoOut {
    var ca = u.view_projection * vec4(a,1.);
    var cb = u.view_projection * vec4(b,1.);
    if max(ca.z,cb.z) <= 0.0 { return GeoOut(vec4(0.,0.,-1.,1.),a,kind); }
    if ca.z < 0.0 { ca = mix(ca,cb,ca.z/(ca.z-cb.z)); }
    if cb.z < 0.0 { cb = mix(cb,ca,cb.z/(cb.z-ca.z)); }
    let pixels = (cb.xy/cb.w-ca.xy/ca.w)*u.extent.zw;
    let normal = vec2(-pixels.y,pixels.x)/max(length(pixels),0.001);
    let last = i==1u || i==2u || i==4u;
    var clip=select(ca,cb,last);
    let sign = select(-1.,1.,i==2u || i==4u || i==5u);
    let thickness = select(0.80,1.85,kind==3u || kind==4u || kind==5u)*u.extent.w/950.;
    let offset = normal * sign * thickness / u.extent.zw * clip.w;
    clip=vec4(clip.xy+offset,clip.zw);
    return GeoOut(clip,select(a,b,last),kind);
}

@fragment
fn geo_fs(in: GeoOut) -> Targets {
    let p = in.world;
    let inside = in_swath(p.xz);
    let relative = p.xz - u.swath.xy;
    let cross_axis = vec2<f32>(-u.swath.w,u.swath.z);
    let camera_side = sign(dot(u.eye.xz - u.swath.xy,cross_axis));
    let open_front = u.flags.w != 0u && abs(dot(relative,u.swath.zw)) <= u.extent.x
        && camera_side * dot(relative,cross_axis) >= -u.extent.y;
    let cut = u.flags.x != 0u && u.flags.y != 0u && (inside || open_front);
    let h = height(p.xz);
    let pixel_km = max(2.0 * u.eye.w / f32(textureDimensions(elevation).x), 0.001);
    let step = vec2<f32>(pixel_km, 0.0);
    let dx = (height(p.xz + step) - height(p.xz - step)) / (2.0 * pixel_km);
    let dz = (height(p.xz + step.yx) - height(p.xz - step.yx)) / (2.0 * pixel_km);
    let land_light = clamp(0.56 - 3.2 * dx - 2.8 * dz, 0.10, 1.0);
    let slope = normalize(cross(dpdx(p), dpdy(p)));
    let depth = max(-p.y, 0.0);
    let slab_contour = isoline(depth, 25.0);
    let slab_major = isoline(depth, 100.0);
    let bathy_contour = isoline(h, 0.5);
    let land_contour = isoline(h, 0.4);
    let across = dot(p.xz - u.swath.xy, vec2<f32>(-u.swath.w,u.swath.z));
    let strike_grid = isoline(across, 25.0);
    let far = smoothstep(750.0, 2200.0, length(p.xz - u.swath.xy));
    var c = vec3<f32>(0.1);
    switch in.kind {
        case 0u, 6u: {
            if cut { discard; }
            if in.kind == 0u && u.eye.w > 0.0 && h > 0.0 && all(abs(p.xz) < vec2<f32>(u.eye.w)) { discard; }
            if in.kind == 6u && h < 0.0 {
                // Show the offshore isobaths as engraved lines. Open water between
                // the lines lets the viewer follow the descending slab at a low angle.
                if bathy_contour < 0.34 { discard; }
                let shelf = exp(min(h, 0.0) * 0.47);
                c = mix(vec3<f32>(0.008,0.021,0.029), vec3<f32>(0.033,0.082,0.090), shelf) * (0.45 + 0.55 * bathy_contour);
            } else {
                let upland = smoothstep(0.0, 2.35, max(h, 0.0));
                let low = vec3<f32>(0.17,0.242,0.213);
                let high = vec3<f32>(0.70,0.66,0.45);
                c = mix(low, high, upland) * (0.23 + 1.12 * land_light);
                c *= 1.0 - 0.16 * land_contour * smoothstep(0.1, 0.55, h);
                if u.eye.y < p.y { c *= vec3<f32>(0.39,0.53,0.58); }
            }
            c = mix(c, vec3<f32>(0.014,0.03,0.038), 0.86 * far);
        }
        case 1u: {
            if u.flags.x != 0u && !inside { discard; }
            let t = clamp(depth / 560.0, 0.0, 1.0);
            c = mix(vec3<f32>(0.015,0.205,0.22), vec3<f32>(0.016,0.046,0.098), t);
            c *= 0.58 + 0.60 * abs(dot(slope,normalize(vec3<f32>(-1.0,0.87,-0.42))));
            c += (vec3<f32>(0.045,0.135,0.15)*slab_contour + vec3<f32>(0.06,0.24,0.22)*slab_major + vec3<f32>(0.012,0.055,0.063)*strike_grid);
        }
        case 2u: { c = vec3<f32>(0.065, 0.125, 0.134); }
        case 3u: { c = vec3<f32>(1.0, 0.87, 0.49); }
        case 4u: { c = vec3<f32>(0.95, 0.28, 0.38); }
        case 5u: { c = vec3<f32>(1.0, 0.87, 0.49); }
        case 7u: { c = vec3<f32>(0.34,0.57,0.54); }
        default: {}
    }
    return Targets(vec4<f32>(c,1.0),0u);
}

struct EventOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) plane: vec3<f32>,
    @location(2) @interpolate(flat) center: vec3<f32>,
    @location(3) @interpolate(flat) radius: f32,
    @location(4) @interpolate(flat) pick: u32,
}

@vertex
fn event_vs(@builtin(vertex_index) vertex: u32, @location(0) center: vec3<f32>,
            @location(1) size: f32, @location(2) color: vec3<f32>, @location(3) pick: u32) -> EventOut {
    var corners = array<vec2<f32>,6>(vec2(-1.,-1.),vec2(1.,-1.),vec2(1.,1.),vec2(-1.,-1.),vec2(1.,1.),vec2(-1.,1.));
    let uv = corners[vertex];
    let n = normalize(u.eye.xyz-center);
    let reference_axis = select(vec3(0.,1.,0.),vec3(1.,0.,0.),abs(n.y)>0.995);
    let right = normalize(cross(reference_axis,n));
    let up = cross(n,right);
    // A hypocentre is a point. Keep nearby symbols within the size of a text
    // glyph so that approaching a cluster still reveals the space between events.
    let glyph_km = distance(u.eye.xyz,center)*0.767728 * select(6.0,12.0,pick==u.flags.z)/950.;
    let radius = min(size * select(0.60, 1.63, pick == u.flags.z), glyph_km);
    let plane = center + radius*(right*uv.x + up*uv.y);
    return EventOut(u.view_projection*vec4(plane,1.),uv,plane,center,radius,pick);
}

struct EventTargets {
    @location(0) color: vec4<f32>,
    @location(1) pick: u32,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn event_fs(in: EventOut) -> EventTargets {
    let r2 = dot(in.uv,in.uv);
    let depth_km = -in.center.y;
    if r2 > 1.0 || (u.flags.x != 0u && (!in_swath(in.center.xz) || depth_km < u.depth_range.x || depth_km > u.depth_range.y)) { discard; }
    let n = normalize(u.eye.xyz-in.center);
    let z = sqrt(max(1.0-r2,0.0));
    let surface = in.plane + n * z * in.radius;
    let projected = u.view_projection * vec4(surface,1.);
    let d = max(-in.center.y,0.0);
    let warm = mix(vec3(1.0,0.58,0.19),vec3(0.94,0.19,0.066),smoothstep(0.,150.,d));
    let color = mix(warm,vec3(0.57,0.17,0.56),smoothstep(150.,500.,d));
    let light = 0.17 + 0.67 * max(0., dot(vec3(in.uv,z), normalize(vec3(-0.42,0.62,0.80))));
    var c = color*light + vec3(0.42,0.31,0.16)*pow(z,9.);
    if in.pick == u.flags.z {
        c = mix(vec3(0.36,0.15,0.025),vec3(1.,0.96,0.72),smoothstep(0.0,0.58,z));
    }
    return EventTargets(vec4(c,1.),in.pick,clamp(projected.z/projected.w,0.,1.));
}
