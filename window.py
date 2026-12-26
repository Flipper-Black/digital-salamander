"""A window to watch the simulation while it runs. Drag with the mouse to turn, scroll to come closer."""
import gc

import glfw
import moderngl
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from renderer import Renderer


class Window:
    def __init__(self, model, title, pressed=None, maps=None, size=(1280, 720)):
        """pressed is called with the code of every key that goes down."""
        if not glfw.init():
            raise RuntimeError("this computer cannot open a window")
        for hint, value in ((glfw.CONTEXT_VERSION_MAJOR, 4), (glfw.CONTEXT_VERSION_MINOR, 1), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.OPENGL_FORWARD_COMPAT, True)):
            glfw.window_hint(hint, value)
        self.handle = glfw.create_window(*size, title, None, None)
        if not self.handle:
            raise RuntimeError("this computer cannot open a window with OpenGL 4.1")
        glfw.make_context_current(self.handle)
        glfw.swap_interval(1)
        self.camera, self.options = mujoco.MjvCamera(), mujoco.MjvOption()
        self.camera.elevation, self.camera.azimuth = -32, 115
        self.words, self.mouse = None, None
        gl = moderngl.create_context(require=410)
        self.renderer = Renderer(model, self.pixels(), 1, gl, maps)
        self.label = gl.texture(self.renderer.size, 4)
        glfw.set_key_callback(self.handle, lambda _, key, code, action, mods: pressed(key) if pressed and action == glfw.PRESS else None)
        glfw.set_scroll_callback(self.handle, self.scroll)
        glfw.set_cursor_pos_callback(self.handle, self.move)

    def pixels(self):
        """Not more than two million, so that it stays fluent on large screens."""
        w, h = (max(n, 64) for n in glfw.get_framebuffer_size(self.handle))
        less = min(1, (2e6 / (w * h)) ** .5)
        return round(w * less), round(h * less)

    def scroll(self, _, x, y):
        self.camera.distance = np.clip(self.camera.distance * .95**y, .03, 30)

    def move(self, _, x, y):
        if glfw.get_mouse_button(self.handle, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS and self.mouse:
            self.camera.azimuth -= .3 * (x - self.mouse[0])
            self.camera.elevation = np.clip(self.camera.elevation - .3 * (y - self.mouse[1]), -89, 20)
        self.mouse = x, y

    def is_open(self):
        return not glfw.window_should_close(self.handle)

    def show(self, data, words="", **scene):
        gl, size = self.renderer.gl, self.pixels()
        if size != self.renderer.size:
            self.renderer.size, self.words = size, None
            self.renderer.targets()
            self.label = gl.texture(size, 4)
        picture = self.renderer.paint(data, self.camera, self.options, **scene)
        if words != self.words:
            sheet, self.words = Image.new("RGBA", size), words
            ImageDraw.Draw(sheet).text((size[1] // 40, size[1] // 45), words, font=ImageFont.load_default(size[1] // 32), fill="white", stroke_width=2, stroke_fill=(0, 0, 0))
            self.label.write(sheet.tobytes())
        screen = gl.detect_framebuffer(0)
        screen.viewport = 0, 0, *glfw.get_framebuffer_size(self.handle)
        for texture, name in ((picture.color_attachments[0], "copy"), (self.label, "words")):
            self.renderer.overlay(screen, texture, name)
        glfw.swap_buffers(self.handle)
        glfw.poll_events()

    def close(self):
        self.renderer = self.label = None  # give everything on the graphics card back while the window still exists
        gc.collect()
        glfw.destroy_window(self.handle)
        glfw.terminate()
