"""Create a software EGL context for CPU simulation with the original LIBERO assets."""
from pathlib import Path
import os,sys,ctypes as c
assert os.environ['SCENE2EXPERT_GPU']=='-1' and os.environ['CUDA_VISIBLE_DEVICES']==''
R=Path(__file__).resolve().parent
os.environ.update(MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',__EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',LIBGL_ALWAYS_SOFTWARE='true',GALLIUM_DRIVER='llvmpipe',LP_NUM_THREADS='1',EGL_PLATFORM='surfaceless',PYNPUT_BACKEND='dummy')
os.environ.pop('MUJOCO_EGL_DEVICE_ID',None)
import robosuite
from robosuite.renderers.context import egl_context as ec
from OpenGL import EGL,GL
def context(device_id=-1):
    ext=EGL.eglGetProcAddress(b'eglGetPlatformDisplayEXT')
    get=c.CFUNCTYPE(c.c_void_p,c.c_int,c.c_void_p,c.c_void_p)(ext)
    display=c.cast(get(0x31DD,None,None),EGL.EGLDisplay)
    assert display and EGL.eglInitialize(display,None,None)
    return display
ec.create_initialized_egl_device_display=context
if __name__=='__main__':
    import importlib,importlib.metadata as m
    for p in 'robosuite mujoco numba numpy scipy cv2 gym h5py robomimic bddl imageio yaml torch'.split():
        try:
            d=importlib.import_module(p)
            print(p,getattr(d,'__version__',''),d.__file__)
        except Exception as e:print(p,type(e).__name__,str(e))
