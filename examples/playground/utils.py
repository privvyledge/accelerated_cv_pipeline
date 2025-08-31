def torch_installed():
    try:
        import torch
        return True
    except ImportError:
        return False

def kornia_installed():
    try:
        import kornia
        return True
    except ImportError:
        return False

def open3d_available():
    try:
        import open3d
        return True
    except ImportError:
        return False

TORCH_AVAILABLE = torch_installed()
KORNIA_AVAILABLE = kornia_installed()
OPEN3D_AVAILABLE = open3d_available()