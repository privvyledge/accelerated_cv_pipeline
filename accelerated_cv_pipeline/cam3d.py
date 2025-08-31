"""
Methods:
    * parse_intrinsics
    * parse_extrinsics
    * validate device type
    * validate dtype
    * convert to data type, e.g to torch/open3d tensor
    * get image_metadata
    * preprocessing (e.g. resize, normalize, convert dtype, etc.)
    * store image metadata, e.g image height, image width, image channels, batch size, device, dtype
    * depth_to_pointcloud (non-batched and batched)
    * pointcloud_to_depth (non-batched and batched)
    * align depth and color
        * Kornia: https://github.com/kornia/kornia/blob/main/kornia/geometry/depth.py#L266
    * merge pointclouds, depth or rgbd
    * stereo to disparity
    * disparity to depth
    * don't apply identity transform to pointcloud as that wastes time
"""

class Camera3D:
    def __init__(self):
        pass