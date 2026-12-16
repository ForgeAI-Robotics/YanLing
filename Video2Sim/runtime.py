"""Host compatibility kept separate from model and workflow logic."""

import ctypes
import ctypes.util
import os


def prepare_graphics():
    if os.getenv("MUJOCO_GL", "egl") != "egl":
        return
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if ctypes.util.find_library("EGL") is None:
        original = ctypes.util.find_library
        ctypes.util.find_library = lambda name: "libEGL.so.1" if name == "EGL" else original(name)
    from OpenGL import EGL

    if not hasattr(EGL, "EGLDeviceEXT"):
        EGL.EGLDeviceEXT = ctypes.c_void_p
