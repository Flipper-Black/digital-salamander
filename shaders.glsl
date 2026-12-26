// How light behaves in the pictures. renderer.py cuts this file at the lines that start with //// and puts the
// parts together. Lengths in m, colours linear. Everything the parts share comes first.

//// base
#version 410 core
layout(std140) uniform Frame {
    mat4 to_screen, from_screen, to_shadow[3];
    vec4 eye;       // place of the camera, time in s
    vec4 sun;       // way to the sun, or to the moon at night; how soft its shadows are (tangent of its radius)
    vec4 sunlight;  // colour; 1 by day and 0 at night
    vec4 zenith;    // colour of the sky above; clouds
    vec4 horizon;   // colour of the sky far away; lightning
    vec4 bounce;    // light that comes back from the ground; wetness by rain
    vec4 water;     // height of its surface, murkiness, wind, rain
    vec4 air;       // fog per m, haze per m, height in which fog gets thin, 1 if only things above the water are drawn
    vec4 reach;     // half widths of the three shadow maps; their depth
    vec4 land;      // half size of the maps; 1 if there are maps; size of a pixel at a distance of 1 m
    vec4 on[3];     // the effects, each 1 or 0
};
#define NOISE on[0].x
#define NORMALS on[0].y
#define ROUGHNESS on[0].z
#define OCCLUSION on[0].w
#define SOFT on[1].x
#define SCATTER on[1].y
#define MIRROR on[1].z
#define CAUSTICS on[1].w
#define RIM on[2].x
#define FOG on[2].y
#define BLOOM on[2].z
#define FILMIC on[2].w
const float PI = 3.14159265;

uvec3 stir(uvec3 v) {  // pcg3d, Jarzynski and Olano 2020
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
vec3 random(ivec3 cell) { return vec3(stir(uvec3(cell + 100000))) / 4294967295.0; }

float corner(ivec3 i, int x, int y, int z) { return random(i + ivec3(x, y, z)).x; }
float noise(vec3 p) {  // smooth, 0 to 1
    vec3 f = fract(p);
    ivec3 i = ivec3(floor(p));
    f = f * f * f * (f * (f * 6 - 15) + 10);
    return mix(mix(mix(corner(i, 0, 0, 0), corner(i, 1, 0, 0), f.x), mix(corner(i, 0, 1, 0), corner(i, 1, 1, 0), f.x), f.y),
               mix(mix(corner(i, 0, 0, 1), corner(i, 1, 0, 1), f.x), mix(corner(i, 0, 1, 1), corner(i, 1, 1, 1), f.x), f.y), f.z);
}
float clouds(vec3 p, int octaves) {
    float sum = 0, size = .5;
    for (int n = 0; n < octaves; n++, size *= .5, p = p * 2.03 + 17.1) sum += size * noise(p);
    return sum / (1 - 2 * size);
}
float grain(vec2 pixel) { return fract(52.9829189 * fract(dot(pixel, vec2(.06711056, .00583715)))); }  // Jimenez 2014
vec2 spiral(int i, int n, float turn) {
    float a = 2.399963 * i + turn;
    return sqrt((i + .5) / n) * vec2(cos(a), sin(a));
}
float bright(vec3 c) { return dot(c, vec3(.2126, .7152, .0722)); }

vec3 sky(vec3 way, float detail) {
    float up = max(way.z, 0), near = max(dot(way, sun.xyz), 0);
    vec3 c = mix(horizon.rgb, zenith.rgb, pow(up, .55));
    c += sunlight.rgb * (.03 * pow(near, 6) + .10 * pow(near, 90)) * (1 - .8 * zenith.a);
    if (detail > 0 && way.z > 0) {
        vec3 at = vec3(way.xy / (way.z + .16) * 1.3 + eye.w * .004 * (1 + 2 * water.z), eye.w * .002);
        float thick = clouds(at + clouds(at * 2, 3), 5);
        float cover = smoothstep(.70 - .42 * zenith.a, .92 - .30 * zenith.a, thick + .12);
        vec3 lit = mix(horizon.rgb * 1.15 + .12 * sunlight.rgb * (1 - .8 * zenith.a), horizon.rgb * .55, smoothstep(.5, 1., thick) * (.35 + .5 * zenith.a));
        c = mix(c, lit, cover * smoothstep(0., .22, way.z) * .9 * detail);
    }
    c += horizon.a * vec3(1.5, 1.7, 2.1);
    return mix(bounce.rgb * .8, c, smoothstep(-.10, .015, way.z));
}

vec3 place_of(vec2 uv, float depth) {
    vec4 p = from_screen * vec4(vec3(uv, depth) * 2 - 1, 1);
    return p.xyz / p.w;
}

//// light
uniform sampler2D shadow_depth;
uniform sampler2DShadow shadow_test;
uniform sampler2D caustic_near, caustic_middle, caustic_deep, maps;
const vec3 CAUSTIC_DEPTH = vec3(.05, .14, .34);  // m, for which the three pictures are made
const float WAVE_TILE = 1.0;                     // m, after which the waves repeat

vec4 map_at(vec2 p) { return land.z > 0 && all(lessThan(abs(p), land.xy)) ? texture(maps, .5 + .5 * p / land.xy) : vec4(0, 0, .15, 0); }

vec2 atlas(vec2 uv, int c) { return vec2((clamp(uv.x, .001, .999) + c) / 3., uv.y); }  // the three maps lie side by side

vec3 to_shadow_way(int c, int axis) { return normalize(vec3(to_shadow[c][0][axis], to_shadow[c][1][axis], to_shadow[c][2][axis])); }

// The share of the sun that reaches a place. The further away the thing that casts the shadow, the softer its edge
// (percentage closer soft shadows, Fernando 2005).
float shadow(vec3 p, vec3 n, float turn) {
    for (int c = 0; c < 3; c++) {
        float width = reach[c], pixel = 2 * width / textureSize(shadow_depth, 0).y;
        vec3 q = (to_shadow[c] * vec4(p + n * pixel * 1.6, 1)).xyz;
        if (any(greaterThan(abs(q.xy), vec2(.97 - .10 * turn)))) continue;
        q = q * .5 + .5;
        float gap = .5 * pixel / reach.w, most = .07, blockers = 0, sum = 0;
        if (SOFT < .5) return texture(shadow_test, vec3(atlas(q.xy, c), q.z - gap));
        // How the depth of the surface itself changes from one place in the map to the next.
        vec3 a = vec3(dot(to_shadow_way(c, 0), n), dot(to_shadow_way(c, 1), n), max(dot(sun.xyz, n), .12));
        vec2 tilt = clamp(a.xy / a.z, -6, 6) * 2 * width / reach.w;
        float search = clamp(sun.w * 2.5 / (2 * width), 2 * pixel / (2 * width), most);
        for (int i = 0; i < 14; i++) {
            vec2 off = search * spiral(i, 14, turn * 2 * PI);
            float d = textureLod(shadow_depth, atlas(q.xy + off, c), 0).r;
            if (d < q.z + dot(tilt, off) - gap - .02 * search * 2 * width / reach.w) { sum += d; blockers++; }
        }
        if (blockers == 0) return 1;
        float far = (q.z - sum / blockers) * reach.w;
        float radius = clamp(far * sun.w / (2 * width), .9 * pixel / (2 * width), most), lit = 0;
        for (int i = 0; i < 24; i++) {
            vec2 off = radius * spiral(i, 24, turn * 2 * PI + 1);
            lit += texture(shadow_test, vec3(atlas(q.xy + off, c), q.z + dot(tilt, off) - gap - .02 * radius * 2 * width / reach.w));
        }
        return lit / 24;
    }
    return 1;
}

float shadow_in_air(vec3 p) {  // one look is enough for a place in the fog
    for (int c = 0; c < 3; c++) {
        vec3 q = (to_shadow[c] * vec4(p, 1)).xyz;
        if (all(lessThan(abs(q.xy), vec2(.98)))) return texture(shadow_test, vec3(atlas(q.xy * .5 + .5, c), q.z * .5 + .5));
    }
    return 1;
}

// How much body lies between a place and the sun, in m.
float thickness(vec3 p, vec3 n, float turn) {
    for (int c = 0; c < 3; c++) {
        float width = reach[c], pixel = 2 * width / textureSize(shadow_depth, 0).y;
        vec3 q = (to_shadow[c] * vec4(p - n * pixel, 1)).xyz;
        if (any(greaterThan(abs(q.xy), vec2(.95)))) continue;
        q = q * .5 + .5;
        float sum = 0;
        for (int i = 0; i < 6; i++) sum += max(q.z - textureLod(shadow_depth, atlas(q.xy + 2.5 * pixel / (2 * width) * spiral(i, 6, turn * 2 * PI), c), 0).r, 0);
        return sum / 6 * reach.w;
    }
    return 1;
}

vec3 murk(float cloudy) { return vec3(1.5, 1.9, 3.3) * water.y * (1 + 1.6 * cloudy); }  // light that gets lost per m, brown like tea
vec3 murk_color(float cloudy) { return mix(vec3(.011, .014, .007), vec3(.038, .033, .019), clamp(cloudy, 0, 1)); }

// Sunlight that waves have gathered into bright lines on the way to a place under water.
vec3 caustic(vec3 p, float depth) {
    vec3 down = refract(-sun.xyz, vec3(0, 0, 1), 1 / 1.333);
    vec2 uv = (p.xy + down.xy / down.z * depth) / WAVE_TILE;
    float t = log(max(depth, .001) / CAUSTIC_DEPTH.x) / log(CAUSTIC_DEPTH.y / CAUSTIC_DEPTH.x);
    vec3 a = texture(caustic_near, uv).rgb, b = texture(caustic_middle, uv).rgb;
    vec3 c = t < 1 ? mix(a, b, clamp(t, 0, 1)) : mix(b, texture(caustic_deep, uv).rgb, clamp((t - 1) * 1.16, 0, 1));
    return mix(vec3(1), c, CAUSTICS * smoothstep(.002, .05, depth));
}

// What is left of sun (x) and sky (y) at a place under water.
void sink(vec3 p, out vec3 direct, out vec3 around) {
    float depth = water.x - p.z;
    direct = around = vec3(1);
    if (depth > 0) {
        vec3 lost = murk(map_at(p.xy).z);
        direct = .97 * exp(-lost * depth * 1.12) * caustic(p, depth);
        around = .93 * exp(-lost * depth * 1.45);
    }
}

vec3 around(vec3 n) {  // light from the whole sky and the ground
    vec3 above = .55 * horizon.rgb + .45 * zenith.rgb + horizon.a * vec3(1.2, 1.35, 1.7);
    float up = .5 + .5 * n.z;
    return mix(bounce.rgb, above, up * up * .5 + up * .5);
}

struct Surface {
    vec3 color, normal;
    float rough, shine, scatter, through, hollow, glow;  // shine: mirror strength seen from the front, scatter: mm that light travels under the skin
    vec3 smooth_normal;
    float film;  // slime or water on top, that lies smoothly over the bumps
};

float highlight(float nh, float nl, float nv, float rough) {  // GGX with Smith shadowing
    float a = rough * rough, a2 = a * a, d = nh * nh * (a2 - 1) + 1, k = a * .5;
    return a2 / (d * d) * .25 / ((nl * (1 - k) + k) * (nv * (1 - k) + k));  // without pi, because the colour of the sun is given without it as well
}

// Light that leaves a surface towards the camera: from under the skin (soft) and from its surface (hard).
void shine(Surface s, vec3 p, vec3 v, float lit, float thick, float open, out vec3 soft, out vec3 hard) {
    vec3 n = s.normal, l = sun.xyz, h = normalize(l + v), direct, dim;
    sink(p, direct, dim);
    float nl = dot(n, l), nv = max(abs(dot(n, v)), .02), fresnel = pow(1 - nv, 5);
    vec3 light = sunlight.rgb * direct;
    float skin = SCATTER * clamp(s.scatter * 2.5, 0, 1);
    // Light wraps around soft things, red the furthest.
    vec3 wrap = vec3(.42, .22, .14) * skin, diffuse = clamp((nl + wrap) / ((1 + wrap) * (1 + wrap)), 0, 1);
    soft = s.color * light * diffuse * mix(lit, sqrt(lit), .5 * skin);
    // And it shines through what is thin: fingers, fins, leaves against the sun.
    vec3 deep = exp(-thick / (vec3(.0034, .0016, .0010) * max(s.scatter, .05)));
    soft += skin * s.color * vec3(1.15, .72, .55) * light * deep * clamp(.35 - nl, 0, 1) * .85;
    soft += SCATTER * s.through * pow(s.color, vec3(.72)) * vec3(.80, 1.0, .34) * light * lit * (.30 * clamp(-nl, 0, 1) + .55 * pow(clamp(dot(-l, v), 0, 1), 5) * step(nl * dot(n, v), 0));
    vec3 hidden = max(vec3(open), ((open * (2.0404 * s.color - .3324) + (-4.7951 * s.color + .6417)) * open + (2.7552 * s.color + .6903)) * open);  // Jimenez 2016
    vec3 sky_here = around(n) * dim;
    soft += s.color * sky_here * hidden * s.hollow;
    soft += SCATTER * s.through * s.color * around(-n) * dim * .30 * open;
    bool under = p.z < water.x;
    float shines = under ? s.shine * .1 : s.shine;  // in water a surface mirrors ten times less than in air
    float mirror = shines + (max(1 - s.rough, shines) - shines) * fresnel;
    vec3 r = reflect(-v, n);
    float seen = clamp(pow(nv + open, exp2(-16 * s.rough - 1)) - 1 + open, 0, 1) * s.hollow;  // Lagarde 2014
    vec3 mirrored = mix(sky(r, 0), around(r), smoothstep(.15, .75, s.rough)) * dim;
    if (under) mirrored *= mix(.12, 1, smoothstep(.62, .70, r.z));  // from below, the sky fits into a small window
    hard = mirrored * mirror * seen * (1 - .55 * s.rough);
    float vh = pow(1 - max(dot(v, h), 0), 5);
    if (nl > 0) hard += light * lit * nl * min(highlight(max(dot(n, h), 0), nl, nv, max(s.rough, .05)), 300) * (shines + (1 - shines) * vh);
    if (s.film > 0 && !under) {
        vec3 m = s.smooth_normal;
        float ml = max(dot(m, l), 0), mv = max(abs(dot(m, v)), .02), back = .025 + .975 * pow(1 - mv, 5);
        vec3 rm = reflect(-v, m);
        soft *= 1 - back * s.film;
        hard += s.film * (sky(rm, 0) * back * open * .8 + light * lit * ml * min(highlight(max(dot(m, h), 0), max(ml, .01), mv, .19 + .12 * smoothstep(.3, 3., length(p - eye.xyz))), 60) * (.025 + .975 * vh));
    }
    // Light from behind and from the sky runs along the edge of skin, hair and feathers.
    float edge = pow(1 - nv, 3.5) * open * RIM * clamp(s.scatter * 5, 0, 1) * (under ? 0 : 1);
    hard += edge * (.40 * around(n) + 1.5 * light * lit * pow(clamp(.5 - .5 * dot(l, v), 0, 1), 2)) * mix(vec3(1), s.color * 2.5, .5);
    soft += s.color * s.glow;
}

//// screen_vertex
out vec2 uv;
void main() {
    uv = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2;
    gl_Position = vec4(uv * 2 - 1, 0, 1);
}

//// thing_vertex
in vec3 in_place, in_up;
in vec2 in_uv;
in vec3 in_extra;
uniform sampler2D pieces;  // four pixels for every piece: the three rows of its matrix, then its colour
uniform int first;
uniform mat4 view;
out vec3 place, rest, up;
out vec2 uv;
out vec4 tint;
out vec3 extra;  // stones and wood: moss. Leaves: place along and across the blade, half its width (m)
vec4 row(int k) {
    int n = (first + gl_InstanceID) * 4 + k;
    return texelFetch(pieces, ivec2(n % 4096, n / 4096), 0);
}
void main() {
    vec4 a = row(0), b = row(1), c = row(2), p = vec4(in_place, 1);
    place = rest = vec3(dot(a, p), dot(b, p), dot(c, p));
    up = in_up;  // for a stretched piece the normal needs the inverse; its columns are at right angles
    vec3 x = vec3(a.x, b.x, c.x), y = vec3(a.y, b.y, c.y), z = vec3(a.z, b.z, c.z);
    up = x / dot(x, x) * in_up.x + y / dot(y, y) * in_up.y + z / dot(z, z) * in_up.z;
    tint = row(3);
    uv = in_uv;
    extra = in_extra;
    // A blade thinner than a pixel would break into dots and flicker. Make it as wide as a pixel.
    if (extra.z > 0) place += normalize(up) * max(.7 * land.w * distance(place, eye.xyz) - extra.z, 0);
    gl_Position = view * vec4(place, 1);
    gl_ClipDistance[0] = air.w > 0 ? place.z - water.x : 1;
}

//// skin_vertex
in vec3 in_rest, in_up;
in vec2 in_uv;
in uvec4 in_bones;
in vec4 in_weights;
uniform sampler2D bones;  // three pixels for every bone: the rows of the matrix that takes it from rest to where it is now
uniform float inflate;
uniform mat4 view;
out vec3 place, rest, up;
out vec2 uv;
out vec4 tint;
out vec3 extra;
void main() {
    vec4 rows[3] = vec4[3](vec4(0), vec4(0), vec4(0));
    for (int k = 0; k < 4; k++) for (int n = 0; n < 3; n++) {
        int at = int(in_bones[k]) * 3 + n;
        if (in_weights[k] > 0) rows[n] += in_weights[k] * texelFetch(bones, ivec2(at % 1024, at / 1024), 0);
    }
    vec4 p = vec4(in_rest, 1);
    up = vec3(dot(rows[0].xyz, in_up), dot(rows[1].xyz, in_up), dot(rows[2].xyz, in_up));
    place = vec3(dot(rows[0], p), dot(rows[1], p), dot(rows[2], p)) + inflate * normalize(up + 1e-12);
    rest = in_rest, uv = in_uv, tint = vec4(1), extra = vec3(0);
    gl_Position = view * vec4(place, 1);
    gl_ClipDistance[0] = air.w > 0 ? place.z - water.x : 1;
}

//// shadow_fragment
void main() {}

//// surface
// What a surface is like: colour, bumps, roughness. The maps with bumps are made by "bumps" below and laid on from three sides.
in vec3 place, rest, up;
in vec2 uv;
in vec4 tint;
in vec3 extra;
uniform sampler2DArray bumps;  // slope along u and v, height, roughness
uniform sampler2D picture;
uniform int kind, has_picture;
uniform vec4 color;    // of the whole thing; opacity
uniform vec4 look;     // roughness, shine, scatter in mm, through
uniform float film;    // slime on the skin
uniform vec4 pattern;  // number of the bump map, its size in m, strength of the bumps, stretched along z
uniform vec4 finer;    // the same for a second one: number, size, strength; how much the first one changes the colour
uniform float glow;
const int GROUND = 1, SOIL = 2, ROCK = 3, WOOD = 4, LEAF = 5, SCALES = 6, FEATHERS = 7, EYE = 8, FLOATS = 9;
const float SLOPE = 8;  // the steepest slope in a map, in units of its spread

vec3 rest_x, rest_y;  // how rest changes from pixel to pixel. Must be known before any branch

vec4 bump(vec2 p, vec2 px, vec2 py, float layer) {
    vec4 t = textureGrad(bumps, vec3(p, layer), px, py);
    t.xy = (t.xy * 2 - 1) * SLOPE;
    return t;
}
vec4 three_sides(float layer, vec3 p, vec3 scale, vec3 n, out vec3 slope) {
    vec3 w = pow(abs(n), vec3(5)), q = p * scale, x = rest_x * scale, y = rest_y * scale;
    w /= w.x + w.y + w.z;
    vec4 a = bump(q.yz, x.yz, y.yz, layer), b = bump(q.xz + .37, x.xz, y.xz, layer), c = bump(q.xy + .71, x.xy, y.xy, layer);
    slope = w.x * vec3(0, a.xy) + w.y * vec3(b.x, 0, b.y) + w.z * vec3(c.xy, 0);
    return w.x * a + w.y * b + w.z * c;
}
vec4 two_sides(float layer, vec3 p, vec3 scale, vec3 n, out vec3 slope) {  // for patterns with a direction: they run along x everywhere
    vec2 w = pow(abs(n.yz) + 1e-3, vec2(3));
    vec3 q = p * scale, x = rest_x * scale, y = rest_y * scale;
    w /= w.x + w.y;
    vec4 b = bump(q.xz, x.xz, y.xz, layer), c = bump(q.xy + .5, x.xy, y.xy, layer);
    slope = w.x * vec3(b.x, 0, b.y) + w.y * vec3(c.xy, 0);
    return w.x * b + w.y * c;
}
vec4 laid(float layer, vec3 p, vec3 scale, vec3 n, out vec3 slope) {  // from above is enough where the ground is flat
    if (n.z < .93) return three_sides(layer, p, scale, n, slope);
    vec4 t = bump(p.xy * scale.xy, rest_x.xy * scale.xy, rest_y.xy * scale.xy, layer);
    slope = vec3(t.xy, 0);
    return t;
}

// Noise must not get finer than the pixels, or it sparkles when the camera moves.
float calm(float value, float per_metre) {
    float step_size = max(length(rest_x), length(rest_y)) * per_metre;
    return mix(value, .5, smoothstep(.3, .9, step_size));
}

// Loose grains: (height, number of the grain, how much of a grain is here)
vec3 grains(vec3 p) {
    ivec3 i = ivec3(floor(p));
    vec3 best = vec3(9, 0, 0);
    for (int x = -1; x < 2; x++) for (int y = -1; y < 2; y++) for (int z = -1; z < 2; z++) {
        ivec3 c = i + ivec3(x, y, z);
        vec3 k = random(c), way = vec3(c) + .15 + .7 * k - p;
        float size = .28 + .42 * k.x * k.y, d;
        vec3 q = abs(way * (.8 + .5 * k.yzx) + .22 * way.yzx * (k.zxy - .5));
        d = mix(length(q), max(max(q.x + .35 * q.y, q.y + .35 * q.z), q.z + .35 * q.x), .7) / size;  // broken, not round
        if (d < best.x) best = vec3(d, k.z, 0);
    }
    best.z = smoothstep(1.05, .75, best.x);
    best.x = sqrt(max(1 - best.x * best.x, 0));
    return best;
}

vec3 linear(vec3 c) { return pow(c, vec3(2.2)); }

Surface surface() {
    Surface s;
    vec3 dx = dFdx(place), dy = dFdy(place), rx = dFdx(rest), ry = dFdy(rest), ex = dFdx(extra), ey = dFdy(extra);
    vec2 ux = dFdx(uv), uy = dFdy(uv);
    rest_x = rx, rest_y = ry;
    vec3 face = normalize(cross(dx, dy) + 1e-20), v = normalize(eye.xyz - place);
    if (dot(face, v) < 0) face = -face;
    vec3 n = dot(up, up) > .0001 ? normalize(up) : face;
    if (kind == LEAF) {
        if (dot(n, face) < 0) n = -n;
        n = normalize(mix(face, n, .6));
    } else if (dot(n, face) < -.2) n = -n;
    vec3 lies = normalize(cross(rx, ry) + 1e-20);  // the normal of the resting animal
    float blurred = kind == GROUND ? 1 + 24 * smoothstep(.85, .45, n.z) : 1;  // steep banks stretch the picture that was made from above
    vec4 t = has_picture > 0 ? textureGrad(picture, uv, ux * blurred, uy * blurred) : vec4(1);
    s.color = linear(t.rgb) * color.rgb * tint.rgb;
    float soaks = 1, across = 0, along = 0;  // how much darker it gets when it is wet
    s.rough = look.x, s.shine = look.y, s.scatter = look.z, s.through = look.w;
    s.hollow = 1, s.glow = glow, s.film = film;
    vec3 slope = vec3(0), more;
    float wet = bounce.w, far = length(eye.xyz - place), low = place.z - water.x, pixel = max(length(rx), length(ry));

    if (kind == GROUND || kind == SOIL) {
        s.color = mix(vec3(bright(s.color)), s.color, .82) * vec3(1.06, 1.0, .95);
        if (kind == SOIL) {
            float a = clouds(rest * 9, 4), b = clouds(rest * 41 + 5, 4);
            s.color = mix(vec3(.070, .050, .030), vec3(.185, .140, .088), smoothstep(.25, .75, .6 * a + .4 * b));
        }
        float wander = noise(rest * 7) * .45 + calm(noise(rest * 31 + 7), 31) * .3 + calm(noise(rest * 140), 140) * .25;
        // Bare earth on steep banks, in layers.
        float steep = kind == GROUND ? smoothstep(.86, .62, n.z) * NOISE : 0;
        vec3 earth = mix(vec3(.050, .033, .020), vec3(.150, .102, .060), clamp(.55 * wander + .75 * calm(noise(vec3(rest.xy * 6, rest.z * 90)), 90) - .15, 0, 1));
        s.color = mix(s.color, earth, .85 * steep);
        float green = smoothstep(.0, .035, s.color.g - s.color.r * 1.03), pale = smoothstep(.10, .26, bright(s.color)) * (1 - green);
        // Three sizes of bumps, so that there is something to see from every distance.
        const vec3 SIZE = vec3(.62, .145, .031);
        float height = 0, rough = 0;
        for (int k = 0; k < 3; k++) {
            float fade = k == 2 ? smoothstep(3., .5, far) : k == 1 ? smoothstep(14., 3., far) : 1;
            vec3 one = vec3(1 / SIZE[k]), s1, s2, s3;
            vec4 mud = laid(0, rest + k * .013, one, n, s1), sand = laid(1, rest + k * .017, one * 1.3, n, s2), soft_moss = laid(2, rest + k * .011, one * 1.15, n, s3);
            float a = clamp(green * 1.15 + (soft_moss.b - mud.b) * .7 * green + (wander - .5) * .5 * green, 0, 1), b = clamp(pale + (sand.b - .5) * pale, 0, 1);
            vec4 mixed = mix(mix(mud, sand, b), soft_moss, a);
            slope += mix(mix(s1, s2, b), s3, a) * fade * (k == 0 ? .30 : k == 1 ? .22 : .17);
            mixed.b = mix(mixed.b, .5 + (mixed.b - .5) * .45, b * (1 - a));  // pale grains do not need dark gaps
            height += (mixed.b - .5) * fade * (k == 0 ? .7 : 1.), rough += (mixed.a - .5) * fade;
        }
        s.color *= mix(1, clamp(1 + 1.05 * height, .30, 1.8), NOISE);
        s.color *= mix(vec3(1), mix(vec3(.80, .84, .86), vec3(1.18, 1.12, 1.0), wander) * mix(vec3(1), vec3(1.10, .98, .72), green * smoothstep(.52, .75, clouds(place * 3.1, 3))), NOISE);
        s.hollow = clamp(1 + .75 * height, .35, 1);
        s.rough = clamp(s.rough + ROUGHNESS * .55 * rough, .25, 1);
        // Close up the ground consists of grains, crumbs and bits of dead plants.
        for (int k = 0; k < 2; k++) {
            float per_m = k == 0 ? 310 : 1050, here = smoothstep(.55, .16, pixel * per_m) * (1 - .75 * green) * NOISE;
            if (here < .01) continue;
            vec3 g = grains(rest * per_m + .9 * vec3(noise(rest * per_m * .7), noise(rest * per_m * .7 + 31), noise(rest * per_m * .7 + 57)));
            here *= g.z * step(k == 0 ? .62 : .35, g.y);
            vec3 stuff = g.y > .965 ? vec3(.018, .012, .008) : s.color * (.62 + .85 * fract(g.y * 17.3)) * mix(vec3(1.12, 1, .84), vec3(.92, 1, 1.08), fract(g.y * 7.7));
            s.color = mix(s.color * (1 - .30 * here), stuff, .75 * here);
            s.hollow *= mix(1, .55 + .45 * g.x, here);
            s.rough = mix(s.rough, .45 + .5 * fract(g.y * 29.1), .6 * here * ROUGHNESS);
            s.hollow = clamp(s.hollow, .3, 1);
            along += .0009 * here * g.x * (k == 0 ? 1 : .32);  // height in m, used below
        }
        s.through = .25 * green;
        wet = max(wet, smoothstep(.006 + .014 * wander, .001, low) * (1 - .5 * green));
    } else if (kind == ROCK || kind == WOOD) {
        vec4 a = three_sides(pattern.x, rest, vec3(1, 1, 1 / pattern.w) / pattern.y, n, slope), b = three_sides(finer.x, rest, vec3(1 / finer.y), n, more);
        slope = slope / vec3(1, 1, pattern.w) * pattern.z + more * finer.z * smoothstep(4., .6, far);
        float big = clouds(rest * (kind == ROCK ? 13 : 8), 4), small = calm(clouds(rest * 90, 3), 120), up_there = smoothstep(-.35, .55, n.z);
        if (kind == ROCK) {
            vec3 stone = mix(vec3(.080, .076, .070), vec3(.215, .200, .178), smoothstep(.3, .7, big));
            stone = mix(stone, vec3(.18, .130, .085), .55 * smoothstep(.55, .75, clouds(rest * 6 + 9, 3)));   // rust
            stone = mix(stone, vec3(.25, .27, .19), .6 * smoothstep(.56, .70, clouds(rest * 34 + 3, 4)) * smoothstep(.02, .06, low));  // lichen
            s.color = mix(s.color, stone * mix(vec3(1), tint.rgb, .5), NOISE);
        }
        s.color *= mix(1, clamp(.35 + .95 * a.b, .2, 1.3) * (.62 + .76 * small), NOISE);
        s.hollow = clamp(.35 + 1.3 * a.b, .3, 1);
        s.rough = clamp(s.rough + ROUGHNESS * .6 * (a.a - .5) + ROUGHNESS * .3 * (small - .5), .25, 1);
        // Moss grows from the hollows outwards, thicker where the surface looks up.
        vec4 m = three_sides(2, rest, vec3(1 / .07), n, more);
        float grown = extra.x * mix(.25, 1.05, up_there) + NOISE * ((big - .5) * 1.0 + (small - .5) * .8 - (a.b - .5) * .7 + (m.b - .5) * .5);
        grown = smoothstep(.30, .85, grown) * smoothstep(0., .25, extra.x) * smoothstep(-.10, .02, low) * (kind == WOOD ? .70 : .92);
        float leafy = smoothstep(.0, .03, s.color.g - s.color.r);
        s.color = mix(s.color, bright(s.color) * vec3(1.05, .80, .55), kind == WOOD ? leafy : 0);  // the wood under the moss is brown
        vec3 cushion = mix(vec3(.018, .026, .008), vec3(.095, .112, .032), clamp(m.b * .9 + 1.6 * (small - .5) + 1.4 * (big - .5), 0, 1));
        cushion = mix(cushion, vec3(.105, .078, .034), .6 * smoothstep(.55, .75, clouds(rest * 19 + 5, 3)));  // dry patches
        s.color = mix(s.color, cushion, grown);
        slope = mix(slope, more * .30, grown);
        s.rough = mix(s.rough, .95, grown), s.hollow = mix(s.hollow, .4 + .6 * m.b, grown), s.through = mix(s.through, .08, grown);
        wet = max(wet * .8, smoothstep(.022, .003, low));
    } else if (kind == LEAF) {
        // Veins run along the blade, and the blade is bent like a shallow gutter with a rib in the middle.
        float half_width = max(extra.z, 1e-4), x = extra.y / half_width;
        vec2 q = vec2(extra.y / pattern.y, extra.x / (pattern.y * pattern.w)), qx = vec2(ex.y / pattern.y, ex.x / (pattern.y * pattern.w)), qy = vec2(ey.y / pattern.y, ey.x / (pattern.y * pattern.w));
        vec4 a = bump(q, qx, qy, pattern.x);
        float lost = smoothstep(.5, 2., max(length(ex.xy), length(ey.xy)) / half_width);  // too thin to be seen
        across = a.x * pattern.z + (1 - lost) * (.55 * x - .5 * sign(x) * smoothstep(.16, .0, abs(x)));
        along = a.y * pattern.z / pattern.w;
        s.color = mix(vec3(bright(s.color)), s.color, .74) * vec3(1.16, .98, .88);
        s.color *= 1 - .45 * smoothstep(.012, -.004, low) * (1 - smoothstep(.012, .030, half_width));  // weeds in the water are dark and covered with silt
        float spot = clouds(rest * 24, 3), fine = calm(noise(vec3(extra.y * 700, extra.x * 22, tint.g * 90)), 700), rib = (1 - lost) * smoothstep(.13, .03, abs(x)) * step(.004, half_width);
        // Tips and old spots turn yellow and brown.
        s.color *= mix(vec3(1), mix((.66 + .68 * fine) * (.75 + .5 * a.b), .85 + .3 * spot, smoothstep(.012, .030, half_width)) * mix(vec3(1), vec3(1.35, .95, .55), smoothstep(.52, .72, spot)), NOISE);
        s.color = mix(s.color, s.color * 1.5 + .012, .6 * rib * NOISE);
        float peat = smoothstep(.020, .035, half_width) * smoothstep(-.01, .02, s.color.r - s.color.g);  // the old roots a tussock stands on
        if (peat > 0) {
            float root = calm(noise(vec3(rest.xy * 260, rest.z * 22)), 260), lump = clouds(rest * 45, 3);
            s.color = mix(s.color, mix(vec3(.014, .010, .006), vec3(.115, .078, .042), smoothstep(.25, .85, .6 * root + .5 * lump)), peat);
            across = mix(across, 0, peat), along = mix(along, 0, peat);
            s.rough = mix(s.rough, .9, peat), s.through *= 1 - peat;
        }
        s.rough = clamp(s.rough + ROUGHNESS * (.45 * (spot - .5) + .35 * (a.a - .5)), .22, 1);
        s.hollow = mix(1, smoothstep(-.10, 1.1, low), clamp(tint.a, 0, 1));  // deep between the stalks it is dark
        wet *= .5;
    } else if (kind == FLOATS) {
        s.color *= .7 + .6 * calm(noise(rest * 300), 300);
    } else {
        // Animals. The bumps stick to the resting body, so they move with the skin.
        vec4 a = kind == FEATHERS ? two_sides(pattern.x, rest, vec3(1 / pattern.y), lies, slope) : three_sides(pattern.x, rest, vec3(1 / pattern.y), lies, slope);
        vec4 b = three_sides(finer.x, rest, vec3(1 / finer.y), lies, more);
        slope = slope * pattern.z + more * finer.z;
        s.color *= mix(1, clamp(1 + finer.w * (2.2 * (a.b - .5) + .8 * (b.b - .5)), .3, 1.8), NOISE);
        s.color *= mix(1, .82 + .36 * clouds(rest * .55 / pattern.y, 3), NOISE * step(.001, finer.w));
        s.color = mix(vec3(bright(s.color)), s.color, .88);
        s.rough = clamp(s.rough + ROUGHNESS * .7 * (.6 * a.a + .4 * b.a - .5), .10, 1);
        s.hollow = mix(1, clamp(.45 + 1.1 * a.b, .4, 1), clamp(pattern.z * 3, 0, 1));
        wet *= .6, soaks = 0;
    }

    // Water fills the pores and lies on top as a film. Under water there is no film: nothing glistens there.
    if (low < 0) wet = 1;
    s.color *= mix(1, .56, wet * soaks);
    s.film = low < 0 ? 0 : max(s.film, .55 * wet * (1 - s.through));
    s.color = min(s.color, vec3(.85));

    // Bend the normal by the slope of the bumps, measured along the screen (Mikkelsen 2010).
    vec3 r1 = cross(dy, n), r2 = cross(n, dx);
    float size = dot(dx, r1), hx = dot(slope, rx), hy = dot(slope, ry);
    if (kind == LEAF) hx = across * ex.y + along * ex.x, hy = across * ey.y + along * ey.x;
    if (kind == GROUND || kind == SOIL) hx += dFdx(along), hy += dFdy(along);
    if (kind == SCALES && has_picture > 0) {  // on the snake the dark seams between the scales lie lower
        vec2 px = 1.5 / vec2(textureSize(picture, 0));
        float here = bright(t.rgb), beside = bright(texture(picture, uv + vec2(px.x, 0)).rgb) - here, above = bright(texture(picture, uv + vec2(0, px.y)).rgb) - here;
        hx += .00035 * (beside * ux.x / px.x + above * ux.y / px.y), hy += .00035 * (beside * uy.x / px.x + above * uy.y / px.y);
    }
    vec3 bent = abs(size) * n - NORMALS * sign(size) * (hx * r1 + hy * r2);
    s.normal = dot(bent, bent) > 0 ? normalize(bent) : n;
    s.smooth_normal = normalize(mix(n, s.normal, .25));
    if (kind == SOIL || kind == GROUND) s.smooth_normal = normalize(mix(n, s.normal, .35));
    float away = dot(s.normal, v);
    if (away < .02) s.normal = normalize(s.normal + v * (.02 - away));
    // Bumps that are smaller than a pixel make a surface look rougher (Tokuyoshi and Kaplanyan 2019).
    vec3 wx = dFdx(s.normal), wy = dFdy(s.normal);
    s.rough = sqrt(sqrt(min(pow(s.rough, 4) + min(.5 * (dot(wx, wx) + dot(wy, wy)), .18), 1)));
    return s;
}

//// solid_fragment
layout(location = 0) out vec4 out_color;   // colour (square root), roughness
layout(location = 1) out vec4 out_normal;  // normal, glow
layout(location = 2) out vec4 out_more;    // scatter, through, shine, hollow
layout(location = 3) out vec4 out_film;    // normal without bumps, film of water or slime
void main() {
    Surface s = surface();
    out_color = vec4(sqrt(clamp(s.color, 0, 1)), s.rough);
    out_normal = vec4(s.normal, s.glow);
    out_more = vec4(s.scatter * .5, s.through, s.shine * 4, s.hollow);
    out_film = vec4(s.smooth_normal, s.film);
}

//// glass_fragment
// Wings, fins, and the skin as a ghost around the inner parts.
layout(location = 0) out vec4 result;
void main() {
    Surface s = surface();
    vec3 v = normalize(eye.xyz - place), soft, hard;
    float nv = abs(dot(s.normal, v)), turn = grain(gl_FragCoord.xy), edge = pow(1 - nv, 3);
    shine(s, place, v, shadow(place, s.normal, turn), .0004, 1, soft, hard);
    float a = color.a;
    if (a < .1) {  // a ghost: nearly nothing from the front, a thin line at its edge
        result = vec4(mix(vec3(.55, .70, .78), s.color, .3) * bright(around(s.normal)) * 1.3, a + .42 * edge * RIM + .10 * (1 - RIM) * edge);
        return;
    }
    if (a < .4 && s.through < .5) hard += (.5 + .5 * cos(6.28 * (vec3(0, .33, .67) + 1.6 * nv + 2 * noise(rest * 260)))) * edge * bright(hard + .1) * .5;  // thin wings shimmer
    float solid = clamp(a + (1 - a) * edge * .6, 0, 1);
    result = vec4(soft + hard / solid, solid);
}

//// bumps_fragment
// Heights (x) and roughness (y) of the bump maps, from noise that repeats without a seam.
in vec2 uv;
uniform int layer;
out vec4 result;
float smooth_at(vec2 p, int period, int seed) {  // gradient noise, about -.7 to .7
    vec2 f = fract(p), w = f * f * f * (f * (f * 6 - 15) + 10);
    ivec2 i = ivec2(floor(p));
    float corner[4];
    for (int k = 0; k < 4; k++) {
        ivec2 o = ivec2(k & 1, k >> 1), c = ((i + o) % period + period) % period;
        float a = 2 * PI * random(ivec3(c, seed)).x;
        corner[k] = dot(vec2(cos(a), sin(a)), f - vec2(o));
    }
    return mix(mix(corner[0], corner[1], w.x), mix(corner[2], corner[3], w.x), w.y);
}
float rolling(vec2 p, int period, int octaves, int seed) {
    float sum = 0, size = 1;
    for (int n = 0; n < octaves; n++, size *= .5) sum += size * smooth_at(p * period * (1 << n), period * (1 << n), seed + n);
    return sum;
}
vec3 cells(vec2 p, ivec2 period, int seed) {  // distance to the nearest and second nearest grain, and its number
    p *= period;
    ivec2 i = ivec2(floor(p));
    vec3 best = vec3(9, 9, 0);
    for (int x = -1; x < 2; x++) for (int y = -1; y < 2; y++) {
        ivec2 c = i + ivec2(x, y), m = (c % period + period) % period;
        vec3 r = random(ivec3(m, seed));
        float d = length(vec2(c) + .1 + .8 * r.xy - p);
        if (d < best.x) best = vec3(d, best.x, r.z); else if (d < best.y) best.y = d;
    }
    return best;
}
void main() {
    float h = 0, r = .5;
    vec2 p = uv + .012 * vec2(rolling(uv, 8, 3, 90), rolling(uv, 8, 3, 95));
    if (layer == 0) {  // mud: soft lumps, crumbs, small holes
        p += .016 * vec2(rolling(uv, 30, 3, 9), rolling(uv, 30, 3, 10));  // no crumb is round
        vec3 crumb = cells(p, ivec2(44), 1), fine = cells(p, ivec2(120), 2);
        h = .8 * rolling(uv, 5, 7, 3) + .30 * step(.72, crumb.z) * smoothstep(.5, .15, crumb.x) + .16 * step(.5, fine.z) * smoothstep(.5, .1, fine.x) + .30 * rolling(uv, 40, 3, 8) + .16 * smoothstep(.06, .0, abs(smooth_at(uv * 21 + 2 * p, 21, 12))) * smoothstep(-.1, .3, rolling(uv, 7, 2, 13));
        r = .5 + .5 * rolling(uv, 9, 4, 11);
    } else if (layer == 1) {  // sand and gravel
        vec3 a = cells(p, ivec2(24), 21), b = cells(uv, ivec2(70), 22), c = cells(uv, ivec2(190), 23);
        h = max(max(.95 * step(.62, a.z) * sqrt(max(.25 - a.x * a.x, 0)) * 2, .42 * sqrt(max(.3 - b.x * b.x, 0)) * (.6 + b.z)), .16 * smoothstep(.6, .1, c.x)) + .25 * rolling(uv, 4, 3, 24);
        r = .35 + .4 * b.z;
    } else if (layer == 2) {  // moss: cushions of fine shoots
        vec2 q = uv + .03 * vec2(rolling(uv, 6, 4, 35), rolling(uv, 6, 4, 36));
        vec3 a = cells(q, ivec2(8), 31), b = cells(q, ivec2(31), 32), c = cells(p, ivec2(83), 33), d = cells(p, ivec2(170), 37);
        h = .6 * smoothstep(.9, .0, a.x) * (.4 + a.z) + .42 * smoothstep(.75, .0, b.x) * b.z + .28 * smoothstep(.6, .0, c.x) * c.z + .20 * smoothstep(.6, .0, d.x) * d.z + .5 * rolling(uv, 5, 6, 34);
        r = .5 + .5 * rolling(uv, 20, 3, 38);
    } else if (layer == 3) {  // rock: broken, with crystals and pits
        vec3 pit = cells(p, ivec2(23), 45), a = cells(p, ivec2(60), 41), crack = cells(uv + .05 * vec2(rolling(uv, 4, 5, 46), rolling(uv, 4, 5, 47)), ivec2(4), 42);
        h = 1.1 * abs(rolling(uv, 3, 7, 43)) + .5 * rolling(uv, 14, 5, 44) + .10 * a.z - .5 * smoothstep(.05, .0, crack.y - crack.x) - .3 * step(.72, pit.z) * smoothstep(.10 + .22 * fract(pit.z * 13), .03, pit.x);
        r = .35 + .5 * a.z;
    } else if (layer == 4) {  // bark: ridges upwards with cracks across
        vec2 q = uv + vec2(.03 * rolling(uv, 6, 4, 51), 0);
        float ridge = 0, size = 1;
        for (int n = 0; n < 4; n++, size *= .55) ridge += size * (1 - 2.2 * abs(smooth_at(q * vec2(16, 4) * (1 << n), 16 * (1 << n), 52 + n)));
        vec3 plate = cells(q, ivec2(14, 7), 57);
        h = .6 * ridge - .8 * smoothstep(.13, .0, plate.y - plate.x) + .25 * rolling(uv, 24, 4, 58);
        r = .75 + .2 * rolling(uv, 9, 3, 59);
    } else if (layer == 5) {  // leaf: veins along it
        float vein = abs(fract(uv.x * 24 + .3 * rolling(uv, 3, 2, 61)) - .5);
        h = .8 * smoothstep(.0, .35, vein) + .15 * smoothstep(.6, .1, cells(uv, ivec2(96, 48), 62).x) + .35 * rolling(uv, 6, 4, 63);
        r = .45 + .5 * rolling(uv, 12, 4, 64);
    } else if (layer == 6) {  // skin of the newt: grains of many sizes
        vec3 a = cells(p, ivec2(17), 71), b = cells(uv, ivec2(43), 72), c = cells(uv, ivec2(105), 73);
        h = .9 * step(.45, a.z) * smoothstep(.55, .08, a.x) + .55 * smoothstep(.62, .1, b.x) * (.4 + b.z) + .22 * smoothstep(.6, .1, c.x) + .3 * rolling(uv, 5, 3, 74);
        r = .45 + .35 * b.z - .25 * smoothstep(.4, .1, b.x);
    } else if (layer == 7) {  // smooth wet skin: shallow folds, pores
        h = .7 * rolling(uv, 7, 5, 81) + .35 * smoothstep(.7, .2, cells(p, ivec2(34), 82).x) - .5 * smoothstep(.2, .04, cells(uv, ivec2(58), 83).x);
        r = .4 + .6 * rolling(uv, 10, 4, 84);
    } else if (layer == 8) {  // feathers: fine rays to both sides of a shaft, with gaps
        h = 0, r = .6;
        for (int k = 0; k < 2; k++) {  // rows that overlap like tiles on a roof, the tips point to the tail (-x)
            vec2 q = uv * vec2(6, 9) + vec2(.5 * k, 0) + .10 * vec2(rolling(uv, 9, 2, 86 + k), rolling(uv, 9, 2, 88 + k));
            q.y += .5 * mod(floor(q.x) + k, 2);
            vec2 f = fract(q) - vec2(0, .5);
            float inside = smoothstep(1.02, .90, length(vec2((1 - f.x), f.y * 1.9)));
            float vane = (1 - f.x) * .55 + .10 * sin(2 * PI * (uv.y * 260 + abs(f.y) * 9 - uv.x * 60)) - .25 * smoothstep(.05, .0, abs(f.y));
            h = max(h, inside * vane);
        }
        h += .25 * rolling(uv, 24, 3, 85);
    } else if (layer == 9) {  // shell and armour: growth lines and small pits
        vec3 pit = cells(p, ivec2(40), 103);
        h = .8 * rolling(uv, 9, 6, 102) + .35 * abs(rolling(uv, 17, 3, 105)) - .5 * step(.4, pit.z) * smoothstep(.24, .05, pit.x);
        r = .4 + .5 * rolling(uv, 7, 5, 104);
    } else {  // muscle and gut: bundles of wet fibres
        h = .6 * (1 - 2 * abs(smooth_at(uv * vec2(6, 40), 40, 111))) + .5 * (1 - 2 * abs(smooth_at(uv * vec2(12, 96), 96, 112))) + .3 * rolling(uv, 6, 4, 113);
        r = .35 + .4 * rolling(uv, 8, 4, 114);
    }
    result = vec4(h, r, 0, 1);
}

//// waves_fragment
// Slope (xy), height (z) and squared slope of the water. The waves fit into the tile, so that it repeats without a seam.
in vec2 uv;
out vec4 result;
void main() {
    vec2 slope = vec2(0);
    float height = 0;
    for (int n = 0; n < 52; n++) {
        vec3 r = random(ivec3(n, 5, 1));
        float a = (r.x - .5) * 4.6, wide = mix(2., 64., pow(n / 51., 1.7));  // the wind comes from the west
        vec2 k = round(wide * vec2(cos(a), sin(a)));
        if (k == vec2(0)) k = vec2(1, 0);
        float w = 2 * PI * length(k), fast = .55 * sqrt(9.81 * w + 7.3e-5 * w * w * w);  // gravity and surface tension
        fast /= sqrt(1 + fast * fast / 144);  // the smallest ripples swing too fast for 30 pictures per second and would only flicker
        float steep = (.0085 + .014 * water.z) * mix(1.15, .85, n / 51.), t = dot(k, uv) * 2 * PI - fast * eye.w + 6.28 * r.y;
        slope += steep * k / length(k) * cos(t);
        height += steep / w * sin(t);
    }
    result = vec4(slope, height, dot(slope, slope));
}

//// caustic_vertex
// Every small patch of the surface sends its light to the bottom. Where patches land on top of each other it gets bright.
uniform sampler2D waves;
uniform float depth;
uniform int cells;
out vec2 from, onto;
void main() {
    int cell = gl_VertexID / 6, corner = int[6](0, 1, 2, 2, 1, 3)[gl_VertexID % 6];
    from = (vec2(cell % cells, cell / cells) + vec2(corner & 1, corner >> 1)) / cells * 1.3 - .15;
    vec3 n = normalize(vec3(-textureLod(waves, from, 0).xy, 1)), ray = refract(-sun.xyz, n, 1 / 1.333), flat_ray = refract(-sun.xyz, vec3(0, 0, 1), 1 / 1.333);
    onto = from + depth * (ray.xy / -ray.z - flat_ray.xy / -flat_ray.z);
    gl_Position = vec4(onto * 2 - 1, 0, 1);
}

//// caustic_fragment
in vec2 from, onto;
out vec4 result;
void main() {
    vec2 a = dFdx(from), b = dFdy(from), c = dFdx(onto), d = dFdy(onto);
    float light = min(abs(a.x * b.y - a.y * b.x) / max(abs(c.x * d.y - c.y * d.x), 1e-12), 9);
    result = vec4(vec3(light), 1);
}

//// occlusion_fragment
// How much of the sky a place cannot see because something stands close to it (McGuire 2012), at a small and a large scale.
in vec2 uv;
uniform sampler2D depth, normals;
out vec4 result;
void main() {
    float d = texture(depth, uv).r;
    result = vec4(1, 1e4, 0, 1);
    if (d == 1 || OCCLUSION < .5) return;
    vec3 p = place_of(uv, d), n = normalize(texture(normals, uv).xyz);
    float far = length(p - eye.xyz), turn = grain(gl_FragCoord.xy) * 2 * PI, sum = 0;
    vec2 shape = vec2(textureSize(depth, 0).y / float(textureSize(depth, 0).x), 1);
    for (int ring = 0; ring < 2; ring++) {
        float size = min(ring == 0 ? .018 : .14, .22 * far), part = 0;
        for (int i = 0; i < 16; i++) {
            vec2 at = uv + spiral(i, 16, turn + ring) * size / far * 1.2 * shape;
            float there = textureLod(depth, at, 0).r;
            vec3 way = place_of(at, there) - p;
            float square = dot(way, way), reaches = max(1 - square / (size * size), 0);
            part += reaches * max(dot(way, n) - .012 * size, 0) / (square + .02 * size * size) * size;
        }
        sum += part / 16 * (ring == 0 ? .9 : 1.1);
    }
    result = vec4(clamp(exp(-1.7 * sum), 0, 1), far, 0, 1);
}

//// occlusion_blur_fragment
in vec2 uv;
uniform sampler2D source;
uniform vec2 along;
out vec4 result;
void main() {
    vec4 middle = texture(source, uv);
    float sum = 0, weight = 0;
    for (int i = -4; i <= 4; i++) {
        vec4 t = textureLod(source, uv + i * along / vec2(textureSize(source, 0)), 0);
        float w = exp(-i * i / 8. - abs(t.y - middle.y) / (.012 * middle.y + 1e-4));
        sum += w * t.x, weight += w;
    }
    result = vec4(sum / weight, middle.y, 0, 1);
}

//// lit_fragment
in vec2 uv;
uniform sampler2D colors, normals, more, films, depth, occlusion;
layout(location = 0) out vec4 out_soft;  // light from under the skin; how far it travels in there
layout(location = 1) out vec4 out_hard;
void main() {
    float d = texture(depth, uv).r;
    vec3 p = place_of(uv, d), v = normalize(eye.xyz - p);
    if (d == 1) {
        out_soft = vec4(0), out_hard = vec4(sky(-v, 1), 1);
        float disc = smoothstep(.99985, .99996, dot(-v, sun.xyz));
        out_hard.rgb += disc * sunlight.rgb * 60 * (1 - zenith.a) * step(0, -v.z) * (1 - air.w);  // the water makes its own picture of the sun
        return;
    }
    vec4 c = texture(colors, uv), n = texture(normals, uv), m = texture(more, uv), f = texture(films, uv);
    Surface s = Surface(c.rgb * c.rgb, normalize(n.xyz), c.a, m.z / 4, m.x * 2, m.y, m.w, n.w, normalize(f.xyz), f.w);
    // Reeds stand so close that they hide the sky from everything below them.
    float turn = grain(gl_FragCoord.xy), open = texture(occlusion, uv).x;
    open *= mix(1, .55, map_at(p.xy).w * smoothstep(1.2, .0, p.z - water.x) * OCCLUSION);
    float lit = shadow(s.through > .4 ? p + sun.xyz * .006 : p, s.normal, turn);
    vec3 soft, hard;
    shine(s, p, v, lit, s.scatter > 0 ? thickness(p, s.normal, turn) : 1, open, soft, hard);
    out_soft = vec4(soft / (s.scatter * SCATTER > 0 ? sqrt(s.color + .003) : vec3(1)), s.scatter * SCATTER);  // the blur must not touch the pattern of the skin
    out_hard = vec4(hard, 1);
}

//// scatter_fragment
// Light that enters the skin comes out again next to it: a blur that is wider for red (after Jimenez 2015).
in vec2 uv;
uniform sampler2D source, depth;
uniform vec2 along;
out vec4 result;
void main() {
    vec4 middle = texture(source, uv);
    result = middle;
    if (middle.a <= 0) return;
    vec2 size = vec2(textureSize(source, 0));
    float far = length(place_of(uv, texture(depth, uv).r) - eye.xyz), radius = middle.a * .0011 / (far * land.w);  // pixels
    if (radius < .6) return;
    radius = min(radius, 60);
    vec3 sum = vec3(0), weight = vec3(0);
    for (int i = -7; i <= 7; i++) {
        float x = i / 7., off = x * abs(x) * radius * 1.5;
        vec2 at = uv + off * along / size;
        vec4 t = textureLod(source, at, 0);
        float there = length(place_of(at, textureLod(depth, at, 0).r) - eye.xyz);
        vec3 w = exp(-pow(off / (radius * vec3(.80, .42, .26)), vec3(2))) * (abs(x) + .08) * step(1e-4, t.a) * exp(-abs(there - far) / (.0011 * middle.a));
        sum += w * t.rgb, weight += w;
    }
    result.rgb = mix(middle.rgb, sum / max(weight, 1e-5), step(1e-5, weight));
}

//// join_fragment
in vec2 uv;
uniform sampler2D soft, hard, depth, colors;
out vec4 result;
void main() {
    vec4 inner = texture(soft, uv);
    vec3 c = texture(colors, uv).rgb;
    result = vec4(inner.rgb * (inner.a > 0 ? sqrt(c * c + .003) : vec3(1)) + texture(hard, uv).rgb, 1);
    gl_FragDepth = texture(depth, uv).r;
}

//// copy_fragment
in vec2 uv;
uniform sampler2D source;
out vec4 result;
void main() { result = texture(source, uv); }

//// water_fragment
in vec3 place, rest, up;
in vec2 uv;
in vec4 tint;
in vec3 extra;
uniform sampler2D behind, depth, mirrored, waves;
uniform float mirrors;  // how much of the mirror picture the filter on the camera lets pass
layout(location = 0) out vec4 result;

// Waves that run with the current: two copies that take turns, so that nothing gets stretched (Vlachos 2010).
vec2 place_x, place_y;
vec4 wave(vec2 p, float size) {  // four looks make a smooth curve (B-spline). With one, the glitter of the sun shows the pixels of the map
    vec2 pixels = vec2(textureSize(waves, 0)), at = p / size * pixels - .5, f = fract(at), i = at - f;
    vec2 a = (1 - f) * (1 - f) * (1 - f) / 6, b = (4 - 6 * f * f + 3 * f * f * f) / 6, d = f * f * f / 6, c = 1 - a - b - d;
    vec2 low = (i - .5 + b / (a + b)) / pixels, high = (i + 1.5 + d / (c + d)) / pixels, x = place_x / size, y = place_y / size, w = a + b;
    return mix(mix(textureGrad(waves, high, x, y), textureGrad(waves, vec2(low.x, high.y), x, y), w.x),
               mix(textureGrad(waves, vec2(high.x, low.y), x, y), textureGrad(waves, low, x, y), w.x), w.y);
}
vec4 running(vec2 p, vec2 flow, float size) {
    float t = eye.w * .8, a = fract(t), b = fract(t + .5);
    vec4 one = wave(p - flow * a * 1.2 + .17 * floor(t), size), two = wave(p - flow * b * 1.2 + .5 + .31 * floor(t + .5), size);
    return mix(one, two, abs(2 * a - 1));
}
vec2 rings(vec2 p) {  // drops of rain
    vec2 slope = vec2(0);
    for (int k = 0; k < 3; k++) {
        vec2 q = p * (9 + 4 * k) + 3.7 * k;
        ivec2 cell = ivec2(floor(q));
        float t = eye.w * 1.3 + 6 * random(ivec3(cell, k)).z, age = fract(t);
        vec3 r = random(ivec3(cell, k + 7 * int(t)));
        if (r.z > water.w) continue;
        vec2 way = fract(q) - .25 - .5 * r.xy;
        float d = length(way);
        slope += way / (d + .001) * sin(60 * (d - .32 * age)) * exp(-200 * pow(d - .32 * age, 2)) * (1 - age) * .5;
    }
    return slope;
}
void main() {
    vec2 size = vec2(textureSize(behind, 0)), at = gl_FragCoord.xy / size;
    vec4 map = map_at(place.xy);
    float speed = length(map.xy), cloudy = map.z, far = length(eye.xyz - place), turn = grain(gl_FragCoord.xy);
    place_x = dFdx(place.xy), place_y = dFdy(place.xy);
    vec4 calm_waves = wave(place.xy, WAVE_TILE), wide_waves = wave(place.yx, 3.7).yxzw;
    vec2 slope = calm_waves.xy + .5 * wide_waves.xy;
    float squared = calm_waves.w - dot(calm_waves.xy, calm_waves.xy) + .25 * (wide_waves.w - dot(wide_waves.xy, wide_waves.xy));
    float still = mix(1, .35, smoothstep(.3, .9, map.w));  // no wind between the reeds
    slope *= still, squared *= still * still;
    if (speed > .003) {
        vec4 r = running(place.xy, map.xy * 3, .55);
        float strong = min(speed * 8, .8);
        slope += strong * r.xy, squared += strong * strong * (r.w - dot(r.xy, r.xy));
    }
    if (water.w > .05) slope += rings(place.xy) * smoothstep(6., 1., far);
    vec3 n = normalize(vec3(-slope, 1)), v = normalize(eye.xyz - place);
    if (eye.z < water.x) {  // seen from below: a window to the sky, and a mirror around it
        vec3 out_there = refract(-v, -n, 1.333);
        float window = dot(out_there, out_there) > 0 ? 1 - pow(1 - max(dot(-v, n), 0), 4) : 0;
        result = vec4(mix(murk_color(cloudy) * (sunlight.rgb + around(vec3(0, 0, 1))), sky(normalize(out_there + vec3(0, 0, 1e-4)), 1), window), 1);
        return;
    }
    if (dot(n, v) < .03) n = normalize(n + v * (.03 - dot(n, v)));
    // Below: what lies under the surface, shifted where the light bends, and swallowed on its way.
    float under = length(place_of(at, texture(depth, at).r) - place);
    vec2 ahead = -normalize(v.xy + 1e-6), side = vec2(ahead.y, -ahead.x), leans = vec2(dot(n.xy, side), dot(n.xy, ahead));  // as seen in the picture
    vec2 shift = -leans * vec2(1, max(v.z, .05)) * .25 * min(under, .4) / ((far + under) * land.w) / size;
    vec2 bent = at + shift;
    float d = texture(depth, bent).r;
    vec3 floor_at = place_of(bent, d);
    if (floor_at.z > place.z || any(lessThan(bent, vec2(0))) || any(greaterThan(bent, vec2(1)))) bent = at, d = texture(depth, at).r, floor_at = place_of(at, d);
    float path = min(length(floor_at - place), 4), deep = max(place.z - floor_at.z, 0);
    path = min(path, deep * 1.5 + .002);  // light is refracted downwards, so its way is shorter than it looks
    vec3 left = exp(-murk(cloudy) * path);
    float lit = shadow(place, vec3(0, 0, 1), turn);
    vec3 light = sunlight.rgb * mix(.35, 1, lit) * .55 + around(vec3(0, 0, 1)) * .8;
    vec3 below = textureLod(behind, bent, 0).rgb * left + murk_color(cloudy) * light * (1 - left);
    // Above: the mirror picture of everything that stands over the water.
    float nv = max(dot(n, v), 0), fresnel = .02 + .98 * pow(1 - nv, 5);
    vec2 mirror_at = at + leans * vec2(.25 * size.y / size.x, .45);
    vec3 r = reflect(-v, n), above = MIRROR > .5 ? textureLod(mirrored, clamp(mirror_at, .001, .999), 0).rgb : sky(vec3(r.xy, abs(r.z)), 1);
    vec3 h = normalize(sun.xyz + v);
    float rough = sqrt(sqrt(max(.0000025 + 2 * squared * .5 * 2 * .5, 0) + 1e-6));  // waves too small for this picture make the surface rough
    vec3 glint = sunlight.rgb * lit * min(highlight(max(dot(n, h), 0), max(dot(n, sun.xyz), .01), nv, clamp(rough, .075, .6)), 1200) * (.02 + .98 * pow(1 - max(dot(v, h), 0), 5)) * max(dot(n, sun.xyz), 0);
    vec3 c = mix(below, above, fresnel * mirrors) + glint * mirrors;
    // Foam where the water runs fast.
    if (speed > .02) {
        float t = eye.w * .5, a = fract(t), b = fract(t + .5), one = 0, two = 0;
        for (int i = -3; i <= 3; i++) {  // spots that are smeared out along the current
            vec2 p = place.xy + normalize(map.xy) * i * .006;
            one += noise(vec3((p - map.xy * a * 2) * 150, floor(t))) / 7, two += noise(vec3((p - map.xy * b * 2) * 150, 40 + floor(t + .5))) / 7;
        }
        float streak = mix(one, two, abs(2 * a - 1)) + .42 * (clouds(vec3(place.xy * 7 - map.xy * eye.w, 0), 3) - .5), bubbles = noise(vec3((place.xy - map.xy * a) * 600, 1));
        float foam = smoothstep(.60, .80, streak + .10 * smoothstep(.10, .28, speed)) * smoothstep(.06, .20, speed) * (.4 + .9 * bubbles);
        c = mix(c, vec3(.40, .41, .38) * light, foam * .30);
    }
    // Where it is as thin as a film there is only wet ground.
    c = mix(textureLod(behind, at, 0).rgb, c, smoothstep(0., .0025, deep));
    result = vec4(c, 1);
}

//// fog_fragment
// The way of the light through the air, or through the water if the camera is in it, in steps. Shadows become visible as shafts.
in vec2 uv;
uniform sampler2D depth;
layout(location = 0) out vec4 out_light;
layout(location = 1) out vec4 out_left;
void main() {
    float d = texture(depth, uv).r, turn = grain(gl_FragCoord.xy);
    vec3 end = place_of(uv, d), way = end - eye.xyz;
    float far = min(length(way), 70), near = max(dot(normalize(way), sun.xyz), 0);
    way = normalize(way);
    vec3 light = vec3(0), left = vec3(1);
    bool diving = eye.z < water.x;
    if (diving) {
        if (way.z > 0) far = min(far, (water.x - eye.z) / way.z);
        far = min(far, 3);
        float cloudy = map_at(eye.xy).z;
        vec3 lost = murk(cloudy), color = murk_color(cloudy) * .45;  // a camera in the water is only centimetres away from what it looks at
        const int STEPS = 20;
        for (int i = 0; i < STEPS; i++) {
            vec3 p = eye.xyz + way * far * (i + turn) / STEPS, direct, dim;
            sink(p, direct, dim);
            vec3 pass = exp(-lost * far / STEPS);
            light += left * (1 - pass) * color * (sunlight.rgb * direct * shadow_in_air(p) * 1.2 + around(vec3(0, 0, 1)) * dim);
            left *= pass;
        }
        left = mix(vec3(1), left, FOG), light *= FOG;
    } else if (FOG > .5) {
        float g = .62, phase = .25 * mix(1, (1 - g * g) / pow(1 + g * g - 2 * g * near, 1.5), .6);
        const int STEPS = 30;
        float before = 0, seen = 1;
        for (int i = 0; i < STEPS; i++) {
            float t = far * pow((i + turn) / STEPS, 1.7), next = far * pow((i + 1.) / STEPS, 1.7), wide = next - before;
            vec3 p = eye.xyz + way * t;
            float high = max(p.z - water.x, 0), wisps = clouds(vec3(p.xy * .9 - eye.w * vec2(.05 + .25 * water.z, .02), p.z * 2.2 + eye.w * .02), 2);
            float thick = air.y + air.x * exp(-high / air.z) * smoothstep(.22, .75, wisps) * 1.6;
            float pass = exp(-thick * wide);
            light += seen * (1 - pass) * (sunlight.rgb * phase * shadow_in_air(p) + around(vec3(0, 0, .3)) * .95);
            seen *= pass, before = next;
        }
        left = vec3(seen);
    }
    out_light = vec4(light, length(end - eye.xyz)), out_left = vec4(left, 1);
}

//// air_fragment
in vec2 uv;
uniform sampler2D source, depth, fog_light, fog_left;
out vec4 result;
void main() {
    // The fog has fewer pixels than the picture: use those that are as far away as this one.
    float far = length(place_of(uv, texture(depth, uv).r) - eye.xyz), weight = 1e-4;
    vec2 px = 1 / vec2(textureSize(fog_light, 0));
    vec3 light = 1e-4 * texture(fog_light, uv).rgb, left = 1e-4 * texture(fog_left, uv).rgb;
    for (int x = -2; x <= 2; x++) for (int y = -2; y <= 2; y++) {
        vec2 at = uv + vec2(x, y) * px;
        vec4 t = textureLod(fog_light, at, 0);
        float w = exp(-abs(t.a - far) / (.06 * far + .001) - .22 * (x * x + y * y));
        light += w * t.rgb, left += w * textureLod(fog_left, at, 0).rgb, weight += w;
    }
    result = vec4(texture(source, uv).rgb * left / weight + light / weight, 1);
}

//// rain_fragment
in vec3 place, rest, up;
in vec2 uv;
in vec4 tint;
in vec3 extra;
uniform sampler2D depth;
out vec4 result;
void main() {
    if (texelFetch(depth, ivec2(gl_FragCoord.xy), 0).r < gl_FragCoord.z) discard;  // behind something
    result = vec4(tint.rgb * (around(vec3(0, 0, 1)) * 1.1 + .1 * sunlight.rgb), tint.a);
}

//// shrink_fragment
// From the fine picture to the final size. Bright pixels count less, so that single ones do not sparkle.
in vec2 uv;
uniform sampler2D source;
uniform int fine;
layout(location = 0) out vec4 result;
layout(location = 1) out vec4 plain;  // for the bloom single bright pixels count fully
void main() {
    vec3 sum = vec3(0), all_light = vec3(0);
    float weight = 0, share = 0;
    ivec2 corner = ivec2(gl_FragCoord.xy) * fine;
    for (int x = -1; x <= fine; x++) for (int y = -1; y <= fine; y++) {
        vec2 off = (vec2(x, y) + .5) / fine - .5;
        vec3 c = max(texelFetch(source, clamp(corner + ivec2(x, y), ivec2(0), textureSize(source, 0) - 1), 0).rgb, 0);
        float g = exp(-dot(off, off) * 4.5), w = g / (1 + bright(c));
        sum += w * c, weight += w, all_light += g * min(c, 400), share += g;
    }
    result = vec4(sum / weight, log(bright(sum / weight) + .002));
    plain = vec4(all_light / share, 1);
}

//// bloom_down_fragment
in vec2 uv;
uniform sampler2D source;
out vec4 result;
void main() {
    vec2 px = 1 / vec2(textureSize(source, 0));
    vec3 c = texture(source, uv).rgb * .25;
    for (int k = 0; k < 4; k++) c += .125 * texture(source, uv + px * vec2(k & 1, k >> 1) * 2 - px).rgb + .0625 * texture(source, uv + 2 * px * vec2[4](vec2(1, 0), vec2(-1, 0), vec2(0, 1), vec2(0, -1))[k]).rgb;
    result = vec4(c, 1);
}

//// bloom_up_fragment
in vec2 uv;
uniform sampler2D source;
out vec4 result;
void main() {
    vec2 px = 1 / vec2(textureSize(source, 0));
    vec3 c = vec3(0);
    for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) c += texture(source, uv + px * vec2(x, y)).rgb * (2 - abs(x)) * (2 - abs(y)) / 16;
    result = vec4(c, 1);
}

//// meter_fragment
// Like a camera, measure the light mostly in the middle, and get used to a change within about a second.
in vec2 uv;
uniform sampler2D source, before;
uniform float learns;
out vec4 result;
void main() {
    float whole = textureLod(source, vec2(.5), 20).a, middle = 0;
    for (int k = 0; k < 5; k++) middle += textureLod(source, .5 + .10 * vec2[5](vec2(0), vec2(1, 1), vec2(-1, 1), vec2(1, -1), vec2(-1, -1))[k], 6).a / 5;
    float now = mix(whole, middle, .6);
    result = vec4(learns < 1 ? mix(texelFetch(before, ivec2(0), 0).r, now, learns) : now);
}

//// final_fragment
in vec2 uv;
uniform sampler2D source, bloom, meter;
uniform float key;  // how bright the middle of the picture should be
uniform float adapts;  // 1: everything gets this bright, 0: dark places stay as dark as they are
out vec4 result;
vec3 aces(vec3 c) {  // the film curve of the Academy, fitted by Stephen Hill
    c = c * mat3(.59719, .35458, .04823, .07600, .90834, .01566, .02840, .13383, .83777);
    c = (c * (c + .0245786) - .000090537) / (c * (.983729 * c + .4329510) + .238081);
    return c * mat3(1.60475, -.53108, -.07367, -.10208, 1.10813, -.00605, -.00327, -.07276, 1.07602);
}
void main() {
    vec3 c = texture(source, uv).rgb;
    c = mix(c, texture(bloom, uv).rgb / 7, .075 * BLOOM);
    c *= key * pow(.16 / exp(texelFetch(meter, ivec2(0), 0).r), adapts);
    c = mix(c, bright(c) * vec3(.72, .92, 1.30), .62 * smoothstep(.35, .0, sunlight.a));  // in the dark eyes see hardly any colour, but blue better
    c = clamp(FILMIC > .5 ? aces(c * 1.25) : c, 0, 1);
    c = mix(12.92 * c, 1.055 * pow(c, vec3(1 / 2.4)) - .055, step(.0031308, c));
    result = vec4(c + (grain(gl_FragCoord.xy) - .5) / 255, 1);
}

//// words_fragment
in vec2 uv;
uniform sampler2D source;
out vec4 result;
void main() { result = texture(source, vec2(uv.x, 1 - uv.y)); }
