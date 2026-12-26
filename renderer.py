"""Draws the pictures: light, shadows, water, fog and what surfaces are like. The shaders are in shaders.glsl.

MuJoCo's own renderer knows neither bump maps nor light that shines through skin. So this one takes places and shapes
from the MuJoCo model and does the rest itself, on the graphics card:

1. waves and the bright lines they throw on the bottom, 2. three shadow maps, 3. the mirror picture of everything
above the water, 4. colour, normal and roughness of every pixel, 5. how much sky each one sees, 6. light, 7. light
that spreads under the skin, 8. water, 9. fog, 10. bloom and the colours of film.
"""
import re
from functools import cache
from pathlib import Path

import moderngl
import mujoco
import numpy as np

from body import WATER_LEVEL

# The effects can be switched off one by one, to see what each of them does.
EFFECTS = ("noise", "normals", "roughness", "occlusion", "soft shadows", "scattering", "reflection", "caustics", "rim light", "fog", "bloom", "film curve")
BUMPS = ("mud", "sand", "moss", "rock", "bark", "leaf", "grains", "moist", "feathers", "armour", "fibres")  # as in the shader
BUMP_PIXELS, SHADOW_PIXELS, WAVE_PIXELS, CAUSTIC_PIXELS = 1024, 3072, 1024, 1024
CAUSTIC_DEPTH = .05, .14, .34  # m, as in the shader
PLAIN, GROUND, SOIL, ROCK, WOOD, LEAF, SCALES, FEATHERS, EYE, FLOATS = range(10)  # as in the shader


def looks(kind, rough, shine, scatter, through, first, second, light=1.0, film=0.0):
    """first and second: (bump map, size of its tile in m, strength, stretch or influence on the colour).

    light makes the colour lighter, film is how much slime lies on top."""
    return {"kind": kind, "look": (rough, shine, scatter, through), "pattern": (BUMPS.index(first[0]), *first[1:]),
            "finer": (BUMPS.index(second[0]), *second[1:]), "light": light, "film": film}


# What things are made of. scatter is how far light gets under the surface (mm), through how much of it a leaf lets pass.
LOOKS = {
    "ground": looks(GROUND, .88, .03, 0, 0, ("mud", .6, .2, 1), ("mud", .1, .2, 1)),
    "soil": looks(SOIL, .86, .03, 0, 0, ("mud", .6, .2, 1), ("mud", .1, .2, 1)),
    "rock": looks(ROCK, .78, .035, 0, 0, ("rock", .30, .34, 1), ("rock", .055, .20, 1)),
    "pebble": looks(WOOD, .60, .04, 0, 0, ("rock", .12, .16, 1), ("rock", .02, .10, 1)),
    "wood": looks(WOOD, .88, .03, 0, 0, ("bark", .26, .42, 2.2), ("rock", .05, .16, 1)),
    "log": looks(WOOD, .86, .03, 0, 0, ("bark", .22, .35, 1), ("rock", .05, .16, 1), .6),
    "leaf": looks(LEAF, .52, .04, 0, .75, ("leaf", .045, .16, 5), ("leaf", .01, .1, 1)),
    "crown": looks(LEAF, .48, .04, 0, .85, ("leaf", .05, .16, 1), ("leaf", .01, .1, 1)),
    "floats": looks(FLOATS, .7, .04, 0, .15, ("leaf", .02, .1, 1), ("leaf", .01, .1, 1), .28),
    "newt": looks(PLAIN, .48, .030, .55, 0, ("grains", .011, .22, 1), ("moist", .005, .10, .30), film=.75),
    "frog": looks(PLAIN, .46, .030, .7, 0, ("moist", .016, .20, 1), ("grains", .012, .10, .40), 1.25, .75),
    "tadpole": looks(PLAIN, .34, .035, .24, 0, ("moist", .009, .16, 1), ("moist", .003, .08, .35), 1.5),
    "snake": looks(SCALES, .42, .04, .2, 0, ("moist", .012, .05, 1), ("moist", .006, .08, .25), 1.35, .1),
    "heron": looks(FEATHERS, .80, .03, .12, 0, ("feathers", .13, .16, 1), ("moist", .03, .06, .16), 1.45),
    "snail": looks(PLAIN, .36, .045, .2, 0, ("armour", .008, .20, 1), ("moist", .004, .12, .45), 1.5, .5),
    "armour": looks(PLAIN, .34, .045, .08, 0, ("armour", .010, .14, 1), ("moist", .0035, .12, .40)),
    "midge": looks(PLAIN, .30, .04, .06, 0, ("moist", .003, .14, 1), ("grains", .0014, .12, .40), 1.6),
    "eye": looks(EYE, .08, .05, 0, 0, ("moist", .01, 0, 1), ("moist", .01, 0, 0)),
    "glass": looks(PLAIN, .22, .05, .1, 0, ("leaf", .004, .10, 1), ("moist", .002, .05, .2), .55),
    "fin": looks(PLAIN, .30, .035, .1, .7, ("moist", .006, .14, 1), ("moist", .002, .05, .2), .16),
    "tissue": looks(PLAIN, .40, .040, .45, 0, ("fibres", .006, .16, 1), ("moist", .003, .12, .35), film=.4),
    "bone": looks(PLAIN, .62, .04, .3, 0, ("moist", .005, .16, 1), ("rock", .003, .10, .30), .62),
}
ANIMAL = {"damselfly": "armour", "dragonfly": "armour", "tadpole": "tadpole", "frog": "frog", "snake": "snake", "heron": "heron", "snail": "snail", "midge": "midge"}
TALL = {"reed": 1, "far_reed": 1, "bulrush": .8, "reedmace": .8}  # so much darker it is between the stalks


def look_of_mesh(name):
    kind = name.rstrip("0123456789_")
    if name.startswith("tile") or name == "far":
        return "ground"
    return {"stone": "rock", "log": "log", "sticks": "log", "pebbles": "pebble", "cobbles": "pebble"}.get(kind, "wood" if "wood" in name else "crown" if "crown" in name else "leaf")


def look_of_skin(name, material):
    who, _, layer = name.partition("_")
    who = who.rstrip("0123456789")
    if layer == "glass":
        return "fin" if who == "tadpole" else "glass"
    if name in ("eyes",) or layer == "eyes":
        return "eye"
    if name == "skin" or layer == "skin":
        return "newt"
    return ANIMAL.get(who) or ("bone" if material == "bone" else "tissue")


@cache
def shaders():
    """{name: text} of the parts of shaders.glsl"""
    parts = re.split(r"^//// (\w+)\n", Path(__file__).with_name("shaders.glsl").read_text(), flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


def linear(color):
    return np.asarray(color, float) ** 2.2


def fine_day():
    return {"cloud": .15, "fog": 0.0, "rain": 0.0, "wind": .15, "flood": 0.0, "flash": 0.0}


def daylight_colors(light, weather, way):
    """Colours of sun and sky. light is 1 by day and 0 at night, way points to the sun or the moon. All values are chosen."""
    dusk, dull, flash = 4 * light * (1 - light), max(weather["cloud"], .8 * weather["fog"]), weather["flash"]
    sun = np.array([4.9, 4.3, 3.45]) * light * (1 - np.array([.05, .28, .50]) * dusk) + np.array([.17, .22, .32]) * (1 - light)
    horizon = np.array([.50, .64, .84]) * light + np.array([.70, .36, .17]) * dusk * (1 - .7 * dull) + np.array([.035, .050, .085]) * (1 - light)
    zenith = np.array([.12, .26, .62]) * light + np.array([.06, .02, .06]) * dusk + np.array([.014, .024, .050]) * (1 - light)
    grey = np.array([.60, .64, .68]) * (light + .03 * (1 - light)) * (1 - .45 * weather["rain"])
    horizon, zenith = (c + (grey * k - c) * dull for c, k in ((horizon, 1.0), (zenith, .85)))
    sun = sun * (1 - .90 * dull)
    sky = .5 * (horizon + zenith)
    return {"way": way / np.linalg.norm(way), "sun": sun, "horizon": horizon, "zenith": zenith, "light": light, "dull": dull, "flash": .9 * flash,
            "bounce": (sun * .55 + sky) * [.115, .112, .062], "soft": .012 + .10 * dull, "key": .50 + .55 * light}


def look_at(camera):
    """(eye, ahead, side, up)"""
    e, a = np.radians([camera.elevation, camera.azimuth])
    ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    side = np.array([np.sin(a), -np.cos(a), 0])
    return camera.lookat - camera.distance * ahead, ahead, side, np.cross(side, ahead)


def placed(eye, ahead, side, up):
    out = np.eye(4)
    out[:3, :3] = side, up, -ahead
    out[:3, 3] = -out[:3, :3] @ eye
    return out


def within(matrix, middle, radius, near=True):
    """Which balls reach into the box or pyramid that a matrix projects onto the screen."""
    planes = np.concatenate([matrix[3] + matrix[:3], matrix[3] - matrix[:3]])
    planes = np.delete(planes, [5] if near else [2, 5], axis=0)  # nothing is too far away. For shadows nothing is too near either
    size = np.linalg.norm(planes[:, :3], axis=1)
    return (middle @ planes[:, :3].T + planes[:, 3] > -radius[:, None] * size).all(1)


class Renderer:
    """Pictures of one MuJoCo model. fine: so many pixels in a row are calculated for every pixel of the picture."""

    def __init__(self, model, size, fine=2, context=None, maps=None):
        self.model, self.size, self.fine, self.off = model, tuple(size), fine, set()
        self.gl = gl = context or window_less()
        gl.gc_mode = "auto"
        self.programs, self.vaos = {}, {}
        self.empty = {}
        self.frame, self.mirror_frame = gl.buffer(reserve=144 * 4), gl.buffer(reserve=144 * 4)
        self.load_pictures(maps)
        self.load_meshes()
        self.load_skins()
        self.fixed_targets()
        self.targets()
        self.meters, self.last = [gl.framebuffer([gl.texture((1, 1), 4, dtype="f4")]) for _ in range(2)], None

    # ------------------------------------------------------------ things that stay

    def program(self, *parts):
        if parts not in self.programs:
            text = shaders()
            vertex, *fragment = parts
            self.programs[parts] = self.gl.program(vertex_shader=text["base"] + text[vertex], fragment_shader=text["base"] + "".join(text[p] for p in fragment))
            if "Frame" in self.programs[parts]:
                self.programs[parts]["Frame"].binding = 0
        return self.programs[parts]

    def set(self, program, **values):
        for name, value in values.items():
            if name in program:  # the compiler removes what a shader does not use
                program[name].value = value

    def picture_of(self, n):
        m = self.model
        start, w, h, k = m.tex_adr[n], int(m.tex_width[n]), int(m.tex_height[n]), int(m.tex_nchannel[n])
        texture = self.gl.texture((w, h), k, m.tex_data[start:start + w * h * k].tobytes(), alignment=1)
        texture.build_mipmaps()
        texture.anisotropy, texture.filter = 8, (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return texture

    def load_pictures(self, maps):
        m, gl = self.model, self.gl
        used = {int(m.mat_texid[k, mujoco.mjtTextureRole.mjTEXROLE_RGB]) for k in range(m.nmat)} - {-1}
        self.pictures = {n: self.picture_of(n) for n in used if m.tex_type[n] == mujoco.mjtTexture.mjTEXTURE_2D}
        self.maps = None
        if maps is not None:  # (half size, current x, current y, silt, reeds)
            half, *layers = maps
            data = np.stack(layers, -1).astype("f4")
            self.maps, self.maps_half = gl.texture(data.shape[1::-1], 4, data.tobytes(), dtype="f4"), half
            self.maps.repeat_x = self.maps.repeat_y = False
        # The bump maps: heights from noise, then their slope.
        n = BUMP_PIXELS
        self.bumps = gl.texture_array((n, n, len(BUMPS)), 4)
        heights = gl.texture((n, n), 4, dtype="f4")
        target, program = gl.framebuffer([heights]), self.program("screen_vertex", "bumps_fragment")
        for layer in range(len(BUMPS)):
            self.set(program, layer=layer)
            self.fill(target, program)
            h, rough = np.frombuffer(heights.read(), "f4").reshape(n, n, 4)[..., :2].transpose(2, 0, 1)
            slope = [np.roll(h, -1, axis) - np.roll(h, 1, axis) for axis in (1, 0)]
            # Measure how steep it is without the finest grains, or they alone would decide and the larger bumps would vanish.
            coarse = [s.reshape(n // 8, 8, n // 8, 8).mean((1, 3)) for s in slope]
            spread = np.sqrt(np.mean(np.square(coarse)) + .06 * np.mean(np.square(slope)))
            slope = [np.clip(s / spread / 8, -1, 1) * .5 + .5 for s in slope]  # 8 is SLOPE in the shader
            low, high = np.quantile(h, (.01, .99))
            pixels = np.stack([*slope, np.clip((h - low) / (high - low), 0, 1), np.clip(rough, 0, 1)], -1)
            self.bumps.write(np.uint8(pixels * 255 + .5).tobytes(), viewport=(0, 0, layer, n, n, 1))
        self.bumps.build_mipmaps()
        self.bumps.anisotropy, self.bumps.filter = 8, (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)

    def load_meshes(self):
        """All shapes in one buffer, and all places where one of them stands."""
        m, data = self.model, mujoco.MjData(self.model)
        mujoco.mj_kinematics(m, data)
        names = [m.mesh(n).name for n in range(m.nmesh)]
        points, faces, self.shapes, start = [], [], [], 0
        for n, name in enumerate(names):
            v, f = self.mesh(n, name)
            points.append(v)
            faces.append(f + start)
            self.shapes.append({"look": look_of_mesh(name), "count": f.size, "name": name})
            start += len(v)
        for name, (v, f) in {"box": box(), "ball": ball()}.items():
            points.append(np.concatenate([v, unit(v) if name == "ball" else np.repeat(BOX_UP, 4, 0), np.zeros((len(v), 5))], 1))
            faces.append(f + start)
            self.shapes.append({"look": {"box": "soil", "ball": "floats"}[name], "count": f.size, "name": name})
            start += len(v)
        self.points, self.corners = self.gl.buffer(np.concatenate(points).astype("f4").tobytes()), self.gl.buffer(np.concatenate(faces).astype("u4").tobytes())
        first = 0
        for shape in self.shapes:
            shape["first"], first = first, first + shape["count"]
            shape["picture"] = self.plant_picture(shape["name"])
        self.by_name = {shape["name"]: n for n, shape in enumerate(self.shapes)}
        # Only things that never move are drawn here. Bones and lungs are in groups that nobody sees.
        kinds = np.where(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH, m.geom_dataid, np.where(m.geom_type == mujoco.mjtGeom.mjGEOM_BOX, self.by_name["box"], -1))
        self.water_geom = next((n for n in range(m.ngeom) if m.geom(n).name == "water"), None)
        still = (kinds >= 0) & (m.geom_bodyid == 0) & (np.arange(m.ngeom) != (-1 if self.water_geom is None else self.water_geom))
        ids = np.flatnonzero(still)
        ids = ids[np.argsort(kinds[ids], kind="stable")]
        self.geoms, self.shape_of = ids, kinds[ids]
        scale = np.where((m.geom_type[ids] == mujoco.mjtGeom.mjGEOM_BOX)[:, None], m.geom_size[ids], 1)
        turn = data.geom_xmat[ids].reshape(-1, 3, 3) * scale[:, None, :]
        rng, tint = np.random.default_rng(0), np.ones((len(ids), 4))
        look = np.array([self.shapes[k]["look"] for k in self.shape_of])
        vary = np.isin(look, ("leaf", "crown", "rock", "pebble"))[:, None]
        tint[:, :3] = np.where(vary, 1 + rng.normal(0, .10, (len(ids), 1)) + rng.normal(0, .045, (len(ids), 3)), 1)
        tint[:, 3] = [TALL.get(self.shapes[k]["name"].rstrip("0123456789"), .25) if self.shapes[k]["look"] == "leaf" else 0 for k in self.shape_of]
        self.pieces = np.concatenate([np.concatenate([turn, data.geom_xpos[ids][:, :, None]], 2).reshape(-1, 12), tint], 1).astype("f4")
        self.middle, self.radius = data.geom_xpos[ids], m.geom_rbound[ids]
        self.everywhere = np.array([self.shapes[k]["name"] == "far" for k in self.shape_of])
        # The water: the river with its waves and the plain around it, or one flat sheet.
        self.water_pieces = []
        for name in ("far_water", "surface"):
            if name in names:
                turn, mesh = np.zeros(9), names.index(name)
                mujoco.mju_quat2Mat(turn, m.mesh_quat[mesh])  # MuJoCo stores meshes along their main axes
                self.water_pieces.append((mesh, np.concatenate([np.concatenate([turn.reshape(3, 3), (m.mesh_pos[mesh] + [0, 0, WATER_LEVEL])[:, None]], 1).ravel(), np.ones(4)])))
        if self.water_geom is not None:
            g = self.water_geom
            self.water_pieces.append((self.by_name["box"], np.concatenate([np.concatenate([np.diag(m.geom_size[g]), data.geom_xpos[g][:, None]], 1).ravel(), np.ones(4)])))
        self.table = self.gl.texture((4096, 128), 4, dtype="f4")  # 131 072 pieces per picture
        self.table.filter = moderngl.NEAREST, moderngl.NEAREST

    def mesh(self, n, name):
        """(place, normal, picture, three more numbers) of every corner, and the triangles. The three: see "extra" in the shader."""
        m = self.model
        faces = slice(m.mesh_faceadr[n], m.mesh_faceadr[n] + m.mesh_facenum[n])
        v = m.mesh_vert[m.mesh_vertadr[n]:][:m.mesh_vertnum[n]]
        up = m.mesh_normal[m.mesh_normaladr[n]:][:m.mesh_normalnum[n]]
        uv = m.mesh_texcoord[m.mesh_texcoordadr[n]:][:m.mesh_texcoordnum[n]] if m.mesh_texcoordadr[n] >= 0 else np.zeros((1, 2))
        f, fn = m.mesh_face[faces], m.mesh_facenormal[faces]
        ft = m.mesh_facetexcoord[faces] if m.mesh_texcoordadr[n] >= 0 else np.zeros_like(f)
        used, corner = np.unique(np.stack([f, fn, ft], -1).reshape(-1, 3), axis=0, return_inverse=True)
        v, up, uv, f = v[used[:, 0]], up[used[:, 1]], uv[used[:, 2]], corner.reshape(-1, 3)
        extra = np.zeros((len(v), 3))
        if look_of_mesh(name) in ("rock", "wood", "log", "pebble") and m.mesh_texcoordadr[n] >= 0:
            v, up, uv, moss, f = mossy(v, uv, f)
            extra = np.column_stack([moss, 0 * moss, 0 * moss])
        elif look_of_mesh(name) in ("leaf", "crown"):
            extra = blades(v, uv[:, 0], parts_of(m.mesh_face[faces], m.mesh_vertnum[n])[used[:, 0]])
        return np.concatenate([v, up, uv, extra], 1), f

    def load_skins(self):
        """The skins in their resting pose, and which bones pull at every point. The shader does the bending."""
        m, gl = self.model, self.gl
        self.skins = []
        uv, faces = np.zeros((m.nskinvert, 2), "f4"), np.zeros((m.nskinface, 3), "u4")
        bones, weights, used = np.zeros((m.nskinvert, 4), "u2"), np.zeros((m.nskinvert, 4), "f4"), np.zeros(m.nskinvert, int)
        for n in range(m.nskin):
            name, start, count = m.skin(n).name, int(m.skin_vertadr[n]), int(m.skin_vertnum[n])
            if m.skin_texcoordadr[n] >= 0:
                uv[start:start + count] = m.skin_texcoord[m.skin_texcoordadr[n]:][:count]
            part = slice(m.skin_faceadr[n], m.skin_faceadr[n] + m.skin_facenum[n])
            faces[part] = m.skin_face[part] + start
            for bone in range(m.skin_boneadr[n], m.skin_boneadr[n] + m.skin_bonenum[n]):
                pulls = slice(m.skin_bonevertadr[bone], m.skin_bonevertadr[bone] + m.skin_bonevertnum[bone])
                points, pull = m.skin_bonevertid[pulls] + start, m.skin_bonevertweight[pulls]
                assert (used[points] < 4).all(), "more than four bones pull at one point"
                bones[points, used[points]], weights[points, used[points]] = bone, pull
                used[points] += 1
            material, rest = int(m.skin_matid[n]), m.skin_vert[start:start + count]
            self.skins.append({"name": name, "look": look_of_skin(name, m.material(material).name if material >= 0 else ""), "radius": float(np.linalg.norm(np.ptp(rest, 0)) / 2),
                               "first": int(m.skin_faceadr[n]) * 3, "count": int(m.skin_facenum[n]) * 3, "inflate": float(m.skin_inflate[n]),
                               "picture": int(m.mat_texid[material, mujoco.mjtTextureRole.mjTEXROLE_RGB]) if material >= 0 else -1})
        v = m.skin_vert
        across = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
        up = unit(np.stack([sum(np.bincount(faces[:, c], across[:, k], m.nskinvert) for c in range(3)) for k in range(3)], 1))
        self.skin_parts = [(gl.buffer(a.tobytes() or bytes(16)), kind, name) for a, kind, name in (
            (v.astype("f4"), "3f", "in_rest"), (up.astype("f4"), "3f", "in_up"), (uv, "2f", "in_uv"), (bones, "4u2", "in_bones"), (weights, "4f", "in_weights"))]
        self.skin_corners = gl.buffer(faces.tobytes() or bytes(12))
        self.bones = gl.texture((1024, -(-max(m.nskinbone, 1) * 3 // 1024)), 4, dtype="f4")
        self.bones.filter = moderngl.NEAREST, moderngl.NEAREST
        turn = np.zeros((m.nskinbone, 9))
        for out, quat in zip(turn, m.skin_bonebindquat):
            mujoco.mju_quat2Mat(out, quat.astype(float))
        self.unbind = turn.reshape(-1, 3, 3).transpose(0, 2, 1)

    def bend(self, data):
        """(turn, shift) of every bone, from the resting pose to where its body is now."""
        body = self.model.skin_bonebodyid
        turn = data.xmat[body].reshape(-1, 3, 3) @ self.unbind
        return turn, data.xpos[body] - (turn @ self.model.skin_bonebindpos[:, :, None])[:, :, 0]

    def fixed_targets(self):
        """Pictures whose size has nothing to do with the size of the window."""
        gl = self.gl
        depth = gl.depth_texture((3 * SHADOW_PIXELS, SHADOW_PIXELS))
        depth.compare_func, depth.repeat_x, depth.repeat_y, depth.filter = "", False, False, (moderngl.NEAREST,) * 2
        self.shadow = gl.framebuffer(depth_attachment=depth)
        self.smooth_depth = gl.sampler(filter=(moderngl.NEAREST,) * 2, repeat_x=False, repeat_y=False, compare_func="")
        self.compare = gl.sampler(filter=(moderngl.LINEAR,) * 2, repeat_x=False, repeat_y=False, compare_func="<=")
        self.waves = gl.framebuffer([gl.texture((WAVE_PIXELS,) * 2, 4, dtype="f2")])
        self.caustics = [gl.framebuffer([gl.texture((CAUSTIC_PIXELS,) * 2, 4, dtype="f2")]) for _ in CAUSTIC_DEPTH]

    def targets(self):
        """The pictures that the steps hand on to each other, for one size of the window."""
        gl, (w, h), k = self.gl, self.size, self.fine
        W, H = w * k, h * k

        def picture(size, parts=4, kind="f2", smooth=True):
            out = gl.texture(size, parts, dtype=kind)
            out.repeat_x = out.repeat_y = False
            out.filter = (moderngl.LINEAR,) * 2 if smooth else (moderngl.NEAREST,) * 2
            return out

        def depth(size):
            out = gl.depth_texture(size)
            out.compare_func, out.repeat_x, out.repeat_y = "", False, False
            out.filter = moderngl.NEAREST, moderngl.NEAREST
            return out

        def solid(size):
            colors = [picture(size, 4, kind, False) for kind in ("f1", "f2", "f1", "f2")]
            return gl.framebuffer(colors, depth(size))

        self.main, self.mirrored = solid((W, H)), solid((max(W // 2, 1), max(H // 2, 1)))
        self.lit = gl.framebuffer([picture((W, H), 4, "f2", False), picture((W, H))])
        self.lit_mirror = gl.framebuffer([picture(self.mirrored.size), picture(self.mirrored.size)])
        self.mirror = gl.framebuffer([picture(self.mirrored.size)], depth(self.mirrored.size))
        self.spread = gl.framebuffer([picture((W, H), 4, "f2", False)])
        self.a, self.b = (gl.framebuffer([picture((W, H))], depth((W, H))) for _ in range(2))
        half = max(W // 2, 1), max(H // 2, 1)
        self.occlusion, self.occlusion2 = (gl.framebuffer([picture(half, 2)]) for _ in range(2))
        third = max(W // (2 * k), 1), max(H // (2 * k), 1)
        self.fog = gl.framebuffer([picture(third), picture(third)])
        self.small = gl.framebuffer([picture((w, h)), picture((w, h))])
        self.bloom = [gl.framebuffer([picture((max(w >> n, 1), max(h >> n, 1)))]) for n in range(1, 8)]
        self.result = gl.framebuffer([picture((w, h), 4, "f1")])

    # ------------------------------------------------------------ one picture

    def fill(self, target, program, viewport=None):
        """Run a shader for every pixel of a picture."""
        target.use()
        target.viewport = viewport or (0, 0, *target.size)
        self.gl.enable_only(moderngl.NOTHING)
        self.whole(program).render(moderngl.TRIANGLES, vertices=3)

    def whole(self, program):
        """For shaders that make their own corners."""
        if program not in self.empty:
            self.empty[program] = self.gl.vertex_array(program, [])
        return self.empty[program]

    def step(self, target, name, light=False, frame=None, **inputs):
        """A step that turns finished pictures into a new one."""
        program = self.program("screen_vertex", *(["light"] if light else []), f"{name}_fragment")
        self.bind(program, light, inputs)
        (frame or self.frame).bind_to_uniform_block(0)
        self.fill(target, program)

    def bind(self, program, light, inputs):
        unit = 6
        for name, value in inputs.items():
            if isinstance(value, moderngl.Texture):
                value.use(unit)
                self.gl.clear_samplers(unit, unit + 1)
                value, unit = unit, unit + 1
            self.set(program, **{name: value})
        if light:
            self.shadow.depth_attachment.use(0), self.smooth_depth.use(0)
            self.shadow.depth_attachment.use(1), self.compare.use(1)
            for n, caustic in enumerate(self.caustics):
                caustic.color_attachments[0].use(2 + n)
            (self.maps or self.waves.color_attachments[0]).use(5)
            self.set(program, shadow_depth=0, shadow_test=1, caustic_near=2, caustic_middle=3, caustic_deep=4, maps=5)

    def collect(self, matrices, there, extra):
        """Write down which pieces each step has to draw: {step: [(shape, first, number)]}."""
        lists, rows, start = [], [], 0
        for matrix, main in matrices:
            chosen = there & (within(matrix, self.middle, self.radius, main) | self.everywhere & main)
            index = np.flatnonzero(chosen)
            shapes, firsts, numbers = np.unique(self.shape_of[index], return_index=True, return_counts=True)
            lists.append([(int(s), start + int(f), int(n)) for s, f, n in zip(shapes, firsts, numbers)])
            rows.append(self.pieces[index])
            start += len(index)
        named = {}
        for name, shape, table in extra:
            named[name] = shape, start, len(table)
            rows.append(np.asarray(table, "f4").reshape(-1, 16))
            start += len(table)
        table = np.concatenate(rows).astype("f4")
        assert len(table) <= 4096 * 128 // 4, "too many pieces for one picture"
        lines = -(-len(table) * 4 // 4096)
        filled = np.zeros((lines * 1024, 16), "f4")
        filled[:len(table)] = table
        self.table.write(filled.tobytes(), viewport=(0, 0, 4096, lines))
        return lists, named

    def shape_vao(self, program):
        if ("shape", program) not in self.vaos:
            names = [("in_place", "3f"), ("in_up", "3f"), ("in_uv", "2f"), ("in_extra", "3f")]
            layout = " ".join(f if n in program else f"{4 * int(f[0])}x" for n, f in names)
            self.vaos["shape", program] = self.gl.vertex_array(program, [(self.points, layout, *[n for n, _ in names if n in program])], self.corners, index_element_size=4)
        return self.vaos["shape", program]

    def skin_vao(self, program):
        if ("skin", program) not in self.vaos:
            self.vaos["skin", program] = self.gl.vertex_array(program, [p for p in self.skin_parts if p[2] in program], self.skin_corners, index_element_size=4)
        return self.vaos["skin", program]

    def dress(self, program, look, picture, color=(1, 1, 1, 1), glow=0.0):
        values = LOOKS[look]
        self.set(program, kind=values["kind"], look=values["look"], pattern=values["pattern"], finer=values["finer"], color=(*np.multiply(color[:3], values["light"]), color[3]), glow=glow, film=values["film"], has_picture=int(picture in self.pictures))
        if picture in self.pictures:
            self.pictures[picture].use(6)

    def draw(self, pieces, skins, view, fragment, light=False):
        """Pieces of the land and skins of the animals, with the shader that is asked for."""
        plain = fragment == ("shadow_fragment",)
        for vertex, things in (("thing_vertex", pieces), ("skin_vertex", skins)):
            if not things:
                continue
            program = self.program(vertex, *fragment)
            self.bind(program, light, {})
            self.set(program, view=tuple(view.T.ravel()), pieces=15, bumps=14, picture=6, bones=13)
            self.table.use(15), self.bumps.use(14), self.bones.use(13)
            self.gl.clear_samplers(6, 7)
            last = None
            if vertex == "thing_vertex":
                vao = self.shape_vao(program)
                for shape, first, number in things:
                    s = self.shapes[shape]
                    if not plain and last != (last := (s["look"], s["picture"])):
                        self.dress(program, *last)
                    self.set(program, first=first)
                    vao.render(moderngl.TRIANGLES, vertices=s["count"], first=s["first"], instances=number)
            else:
                vao = self.skin_vao(program)
                for n in things:
                    s = self.skins[n]
                    self.set(program, inflate=s["inflate"])
                    if not plain:
                        self.dress(program, s["look"], s["picture"], self.skin_color(n), self.skin_glow(n))
                    vao.render(moderngl.TRIANGLES, vertices=s["count"], first=s["first"])

    def plant_picture(self, name):
        material = {"box": "", "ball": "", "far": "far"}.get(name, "ground" if name.startswith("tile") else "plants")
        n = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, material) if material else -1
        return int(self.model.mat_texid[n, mujoco.mjtTextureRole.mjTEXROLE_RGB]) if n >= 0 else -1

    def skin_color(self, n):
        opaque = .5 if self.skins[n]["look"] == "fin" else 1
        return *linear(self.model.skin_rgba[n, :3]), opaque * float(self.model.skin_rgba[n, 3])

    def skin_glow(self, n):
        """Nerves that fire light up."""
        r, _, b, _ = self.model.skin_rgba[n]
        return 7 * float(np.clip((.6 - b) / .55, 0, 1)) ** 1.5 if self.skins[n]["name"].startswith(("segment", "nerves")) else 0.0

    def picture(self, data, camera, options, sky=None, weather=None, clock=0.0, there=None, floats=None, rain=None):
        """The scene as an array (height, width, 3). there: which geoms may be drawn. floats, rain: tables of small things as in self.pieces."""
        return np.frombuffer(self.paint(data, camera, options, sky, weather, clock, there, floats, rain).read(components=3), np.uint8).reshape(*self.size[::-1], 3)[::-1]

    def paint(self, data, camera, options, sky=None, weather=None, clock=0.0, there=None, floats=None, rain=None):
        gl, m = self.gl, self.model
        weather = weather or fine_day()
        sky = sky or daylight_colors(1.0, weather, np.array([-.62, -.50, .75]))
        nothing = np.zeros((0, 16), "f4")
        floats, rain = (nothing if t is None else t for t in (floats, rain))
        w, h = self.size
        eye, ahead, side, up = look_at(camera)
        diving = eye[2] < WATER_LEVEL and bool(self.water_pieces)
        # To look closely at an animal in the water, do as nature films do: a filter in front of the lens takes most of the
        # mirror picture away, and the picture is exposed longer.
        close = float(np.clip((WATER_LEVEL - camera.lookat[2]) / .02, 0, 1) * np.clip(2 - camera.distance, 0, 1)) if self.water_pieces else 0.0

        # Cameras: the eye, its mirror picture under the water, and the sun for three areas of different size.
        slope, near, far = np.tan(np.radians(m.vis.global_.fovy) / 2), max(.03 * camera.distance, .002), 130.0
        lens = np.zeros((4, 4))
        lens[0, 0], lens[1, 1], lens[2, 2], lens[2, 3], lens[3, 2] = h / w / slope, 1 / slope, -(far + near) / (far - near), -2 * far * near / (far - near), -1
        view, flip = lens @ placed(eye, ahead, side, up), np.diag([1.0, 1, -1, 1])
        flip[2, 3] = 2 * WATER_LEVEL
        reach = np.clip(np.array([.75, 2.6, 9]) * camera.distance, (.03, .25, 3), (3.5, 9, 26))
        reach = np.exp2(np.ceil(np.log2(reach) * 2 - .01) / 2)  # in steps, so that the pixels of the shadow keep their size while the camera moves
        deep, across = 24.0, unit(np.cross(sky["way"], [0, 1, 0]))
        suns = []
        for r in reach:
            turn = placed(np.zeros(3), -sky["way"], across, np.cross(-across, -sky["way"]) * -1)[:3, :3]
            middle = turn @ (camera.lookat + ahead * (r - reach[0]) * .55)
            pixel = 2 * r / SHADOW_PIXELS
            middle[:2] = np.round(middle[:2] / pixel) * pixel  # so that edges do not flicker when the camera moves
            matrix = np.eye(4)
            matrix[:3, :3] = turn / np.array([[r], [r], [-deep / 2]])
            matrix[:3, 3] = -middle / [r, r, -deep / 2]
            suns.append(matrix)

        def frame(matrix, eye, above):
            on = [float(name not in self.off) for name in EFFECTS]
            half = (*self.maps_half, 1) if self.maps else (1, 1, 0)
            values = [matrix.T.ravel(), np.linalg.inv(matrix).T.ravel(), *[s.T.ravel() for s in suns], [*eye, clock], [*sky["way"], sky["soft"]], [*sky["sun"], sky["light"]],
                      [*sky["zenith"], sky["dull"]], [*sky["horizon"], sky["flash"]], [*sky["bounce"], min(1.5 * weather["rain"], 1)],
                      [WATER_LEVEL if self.water_pieces else -99, 1 + .8 * weather["flood"], weather["wind"], weather["rain"]],
                      [.17 * weather["fog"] + .012 * 4 * sky["light"] * (1 - sky["light"]), .0003 + .0015 * weather["cloud"] + .006 * weather["rain"], .7, above], [*reach, deep], [*half, 2 * slope / (h * self.fine)], on]
            return np.concatenate(values).astype("f4").tobytes()

        self.frame.write(frame(view, eye, 0))
        self.mirror_frame.write(frame(view @ flip, flip[:3, :3] @ eye + flip[:3, 3], 1))
        self.frame.bind_to_uniform_block(0)

        there = options.geomgroup[np.minimum(m.geom_group, 5)].astype(bool) if there is None else there
        there = there[self.geoms] & (m.geom_rgba[self.geoms, 3] > 0)
        ball, water = self.by_name["ball"], [(f"water{n}", shape, piece[None]) for n, (shape, piece) in enumerate(self.water_pieces)]
        lists, named = self.collect([(view, True), (view @ flip, True), *[(s, False) for s in suns]], there, [("floats", ball, floats), ("rain", self.by_name["box"], rain), *water])
        floating = [named["floats"]] if len(floats) else []

        # Skins. Only those that a camera can see are drawn, and none that is smaller than a pixel.
        turn, shift = self.bend(data)
        table = np.zeros((self.bones.height * 1024, 4), "f4")
        table[:3 * len(turn)] = np.concatenate([turn, shift[:, :, None]], 2).reshape(-1, 4)
        self.bones.write(table.tobytes())
        skins = np.array([n for n in range(m.nskin) if m.skin_group[n] < 6 and options.skingroup[m.skin_group[n]] and m.skin_rgba[n, 3] > 0], int)
        middle, radius = np.zeros((len(skins), 3)), np.zeros(len(skins))
        for k, n in enumerate(skins):
            places = data.xpos[m.skin_bonebodyid[m.skin_boneadr[n]:m.skin_boneadr[n] + m.skin_bonenum[n]]]
            middle[k] = (places.min(0) + places.max(0)) / 2
            radius[k] = np.linalg.norm(np.ptp(places, axis=0)) / 2 + self.skins[n]["radius"]
        large = radius * h * self.fine / slope > np.linalg.norm(middle - eye, axis=1)
        clear = m.skin_rgba[skins, 3] < .99

        def seen(matrix, chosen, near=True):
            return skins[chosen & large & within(matrix, middle, radius, near)].tolist()

        below = middle[:, 2] < WATER_LEVEL
        deep_glass, glass = (seen(view, clear & k) for k in ((below, ~below) if not diving else (clear & False, clear)))

        # Waves and what they do to the light.
        if self.water_pieces:
            self.step(self.waves, "waves")
            height = self.waves.color_attachments[0]
            height.build_mipmaps()
            height.filter, height.anisotropy = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR), 8
            program, cells = self.program("caustic_vertex", "caustic_fragment"), 300
            for target, depth in zip(self.caustics, CAUSTIC_DEPTH):
                self.waves.color_attachments[0].use(6)
                self.set(program, waves=6, depth=depth, cells=cells)
                target.use()
                target.clear()
                gl.enable_only(moderngl.BLEND)
                gl.blend_func = moderngl.ONE, moderngl.ONE
                self.whole(program).render(moderngl.TRIANGLES, vertices=6 * cells * cells)
                target.color_attachments[0].build_mipmaps()
                target.color_attachments[0].filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR

        # Shadows
        self.shadow.use()
        self.shadow.clear(depth=1.0)
        gl.enable_only(moderngl.DEPTH_TEST)
        for n, matrix in enumerate(suns):
            self.shadow.viewport = n * SHADOW_PIXELS, 0, SHADOW_PIXELS, SHADOW_PIXELS
            self.draw(lists[2 + n], seen(matrix, m.skin_rgba[skins, 3] > .5, False), matrix, ("shadow_fragment",))

        # The mirror picture
        if self.water_pieces and not diving and "reflection" not in self.off:
            self.solid(self.mirrored, lists[1], seen(view @ flip, ~clear), view @ flip, self.mirror_frame)
            self.white(self.occlusion)
            self.light(self.mirrored, self.lit_mirror, self.mirror_frame)
            self.step(self.mirror, "join", soft=self.lit_mirror.color_attachments[0], hard=self.lit_mirror.color_attachments[1], colors=self.mirrored.color_attachments[0], depth=self.mirrored.depth_attachment)

        # The picture itself
        self.solid(self.main, lists[0] + floating, seen(view, ~clear), view, self.frame)
        colors, normals, *_ = self.main.color_attachments
        self.step(self.occlusion, "occlusion", depth=self.main.depth_attachment, normals=normals)
        self.step(self.occlusion2, "occlusion_blur", source=self.occlusion.color_attachments[0], along=(1.0, 0.0))
        self.step(self.occlusion, "occlusion_blur", source=self.occlusion2.color_attachments[0], along=(0.0, 1.0))
        self.light(self.main, self.lit, self.frame)
        soft, hard = self.lit.color_attachments
        if "scattering" not in self.off:
            self.step(self.spread, "scatter", source=soft, depth=self.main.depth_attachment, along=(1.0, 0.0))
            soft_only = gl.framebuffer([soft])
            self.step(soft_only, "scatter", source=self.spread.color_attachments[0], depth=self.main.depth_attachment, along=(0.0, 1.0))
        gl.enable(moderngl.DEPTH_TEST)
        self.join(self.a, soft, hard, colors)
        self.see_through(deep_glass, view)
        if self.water_pieces:
            self.step(self.b, "copy", source=self.a.color_attachments[0])
            program = self.program("thing_vertex", "light", "water_fragment")
            self.bind(program, True, {"behind": self.b.color_attachments[0], "depth": self.main.depth_attachment, "mirrored": self.mirror.color_attachments[0], "waves": self.waves.color_attachments[0]})
            self.set(program, view=tuple(view.T.ravel()), pieces=15, mirrors=float(1 - .75 * close))
            self.table.use(15)
            self.a.use()
            gl.enable_only(moderngl.DEPTH_TEST)
            for name, *_ in water:
                shape, first, _ = named[name]
                self.set(program, first=first)
                self.shape_vao(program).render(moderngl.TRIANGLES, vertices=self.shapes[shape]["count"], first=self.shapes[shape]["first"], instances=1)
        self.see_through(glass, view)
        self.step(self.fog, "fog", light=True, depth=self.a.depth_attachment)
        self.step(self.b, "air", source=self.a.color_attachments[0], depth=self.a.depth_attachment, fog_light=self.fog.color_attachments[0], fog_left=self.fog.color_attachments[1])
        if len(rain) and not diving:
            program = self.program("thing_vertex", "light", "rain_fragment")
            self.bind(program, True, {"depth": self.a.depth_attachment})
            self.set(program, view=tuple(view.T.ravel()), pieces=15, first=named["rain"][1])
            self.table.use(15)
            self.b.use()
            gl.enable_only(moderngl.BLEND)
            gl.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            box = self.shapes[named["rain"][0]]
            self.shape_vao(program).render(moderngl.TRIANGLES, vertices=box["count"], first=box["first"], instances=len(rain))

        # Final size, bloom, film
        self.step(self.small, "shrink", source=self.b.color_attachments[0], fine=self.fine)
        small, source = self.small.color_attachments
        small.build_mipmaps()
        small.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
        for target in self.bloom:
            self.step(target, "bloom_down", source=source)
            source = target.color_attachments[0]
        for lower, target in zip(self.bloom[:0:-1], self.bloom[-2::-1]):
            program = self.program("screen_vertex", "bloom_up_fragment")
            self.bind(program, False, {"source": lower.color_attachments[0]})
            target.use()
            gl.enable_only(moderngl.BLEND)
            gl.blend_func = moderngl.ONE, moderngl.ONE
            self.whole(program).render(moderngl.TRIANGLES, vertices=3)
        # The camera needs a moment to get used to a new brightness, but not after a cut. A flash is over before it can react.
        passed, jump = (clock - self.last[0], np.linalg.norm(eye - self.last[1])) if self.last else (0, 0)
        learns = 1.0 if not 0 < passed < .5 or jump > .5 * camera.distance else (1 - np.exp(-passed / .8)) * float(weather["flash"] < .05)
        self.last = clock, eye
        self.step(self.meters[0], "meter", source=small, before=self.meters[1].color_attachments[0], learns=float(learns))
        self.step(self.result, "final", source=small, bloom=self.bloom[0].color_attachments[0], meter=self.meters[0].color_attachments[0], key=float(sky["key"]), adapts=.72 + .18 * close)
        self.meters.reverse()
        return self.result

    def overlay(self, screen, texture, name):
        """Lay a finished picture over the window."""
        program, view = self.program("screen_vertex", f"{name}_fragment"), screen.viewport
        self.bind(program, False, {"source": texture})
        screen.use()
        screen.viewport = view
        self.gl.enable_only(moderngl.BLEND)
        self.gl.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.whole(program).render(moderngl.TRIANGLES, vertices=3)

    def white(self, target):
        target.clear(1, 1, 0, 1)

    def solid(self, target, pieces, skins, view, frame):
        frame.bind_to_uniform_block(0)
        target.use()
        target.clear(0, 0, 0, 0, depth=1.0)
        self.gl.enable_only(moderngl.DEPTH_TEST)
        self.gl.enable_direct(0x3000)  # GL_CLIP_DISTANCE0: in the mirror there is only what stands above the water
        self.draw(pieces, skins, view, ("light", "surface", "solid_fragment"))
        self.gl.disable_direct(0x3000)

    def light(self, solid, target, frame):
        colors, normals, more, films = solid.color_attachments
        self.step(target, "lit", light=True, frame=frame, colors=colors, normals=normals, more=more, films=films, depth=solid.depth_attachment, occlusion=self.occlusion.color_attachments[0])

    def join(self, target, soft, hard, colors):
        program = self.program("screen_vertex", "join_fragment")
        self.bind(program, False, {"soft": soft, "hard": hard, "colors": colors, "depth": self.main.depth_attachment})
        self.frame.bind_to_uniform_block(0)
        target.use()
        target.clear(depth=1.0)
        self.gl.enable_only(moderngl.DEPTH_TEST)
        self.gl.depth_func = "1"
        self.whole(program).render(moderngl.TRIANGLES, vertices=3)
        self.gl.depth_func = "<"

    def see_through(self, skins, view):
        if not skins:
            return
        self.a.use()
        self.a.depth_mask = False
        self.gl.enable_only(moderngl.DEPTH_TEST | moderngl.BLEND)
        self.gl.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.draw([], skins, view, ("light", "surface", "glass_fragment"), light=True)
        self.a.depth_mask = True


def window_less():
    try:
        return moderngl.create_standalone_context(require=410)
    except Exception:  # a server without a screen
        return moderngl.create_standalone_context(require=410, backend="egl")


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


BOX_UP = np.concatenate([np.eye(3), -np.eye(3)])


def box():
    """Corners and triangles of a cube from -1 to 1, every side with its own corners."""
    v = []
    for up in BOX_UP:
        a = np.roll(np.abs(up), 1)
        b = np.cross(up, a)
        v += [up - a - b, up + a - b, up + a + b, up - a + b]
    first = 4 * np.arange(6)[:, None, None]
    return np.array(v), (first + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)


def ball(rings=8, sides=14):
    a, b = np.meshgrid(np.linspace(0, np.pi, rings + 1), np.linspace(0, 2 * np.pi, sides + 1), indexing="ij")
    v = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1).reshape(-1, 3)
    k = (np.arange(rings)[:, None] * (sides + 1) + np.arange(sides)).ravel()
    return v, np.concatenate([np.stack([k, k + sides + 1, k + 1], 1), np.stack([k + 1, k + sides + 1, k + sides + 2], 1)])


def parts_of(faces, points):
    """Which points hang together: the lowest number of a point in the same part, for every point."""
    part = np.arange(points)
    while True:
        low = part[faces].min(1)
        new = part.copy()
        for k in range(3):
            np.minimum.at(new, faces[:, k], low)
        new = new[new]
        if (new == part).all():
            return part
        part = new


def widest(place, group, number):
    """Middle of every group of points and the direction in which it reaches farthest."""
    count = np.maximum(np.bincount(group, minlength=number), 1)
    middle = np.stack([np.bincount(group, place[:, k], number) for k in range(3)], 1) / count[:, None]
    off = place - middle[group]
    spread = np.stack([np.bincount(group, off[:, a] * off[:, b], number) for a in range(3) for b in range(3)], 1).reshape(-1, 3, 3)
    return middle, np.linalg.eigh(spread)[1][:, :, 2]


def blades(v, shade, part):
    """For every point of a leaf its place along the blade, across it, and half the width there (m).

    A blade gets lighter towards its tip, so points of equal shade form a ring around it. Leaves with only one shade count as flat."""
    _, part = np.unique(part, return_inverse=True)
    parts = part.max() + 1
    middle, along = widest(v, part, parts)
    length = ((v - middle[part]) * along[part]).sum(1)
    _, side = widest(v - length[:, None] * along[part], part, parts)
    across = ((v - middle[part]) * side[part]).sum(1)
    half = np.zeros(parts)
    np.maximum.at(half, part, np.abs(across))
    half = half[part]
    (ring_part, _), ring = np.unique(np.stack([part, np.round(shade * 1e4)]), axis=1, return_inverse=True)
    ring, ring_part = ring.ravel(), ring_part.astype(int)
    rings = np.bincount(ring_part, minlength=parts)
    middle, side = widest(v, ring, len(ring_part))
    same = np.r_[False, ring_part[1:] == ring_part[:-1]]
    side *= np.cumprod(np.where(same & ((side * np.roll(side, 1, 0)).sum(1) < 0), -1, 1))[:, None]  # do not jump from one edge to the other
    steps = np.where(same, np.linalg.norm(middle - np.roll(middle, 1, 0), axis=1), 0)
    ways = np.cumsum(steps)
    ways -= ways[np.searchsorted(ring_part, ring_part)]
    ring_across, low, high = ((v - middle[ring]) * side[ring]).sum(1), np.full(len(ring_part), np.inf), np.full(len(ring_part), -np.inf)
    np.minimum.at(low, ring, ring_across)
    np.maximum.at(high, ring, ring_across)
    ring_across, ring_half = ring_across - (low + high)[ring] / 2, (high - low) / 2
    blade = (rings[part] >= 3) & (np.bincount(part)[part] >= 3 * rings[part])
    return np.where(blade[:, None], np.stack([ways[ring], ring_across, ring_half[ring]], 1), np.stack([length, across, half], 1))


def mossy(v, uv, f):
    """Bare stone and moss are separate surfaces in the mesh. Join them again: one smooth normal, and moss as a number from 0 to 1."""
    from swamp import ROWS
    row = np.floor(uv[:, 1] * len(ROWS)).astype(int)  # MuJoCo has turned the picture upside down
    green, names = row == ROWS["moss"][0], {n: name for name, (n, _) in ROWS.items()}
    _, first, same = np.unique(np.round(v, 6), axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    corners = same[f]
    across = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    up, moss, faces = np.zeros((len(first), 3)), np.zeros(len(first)), np.zeros(len(first))
    for k in range(3):
        np.add.at(up, corners[:, k], across)
        np.add.at(moss, corners[:, k], green[f[:, 0]])
        np.add.at(faces, corners[:, k], 1)
    # Under the moss is the same stuff as next to it.
    bare = [n for n in np.unique(row[f[:, 0]]) if names[n] != "moss"]
    uv = uv[first].copy()
    if bare:
        hidden = green[first]
        uv[hidden, 1] = (bare[0] + .5) / len(ROWS)
    return v[first], unit(up), uv, moss / np.maximum(faces, 1), corners
