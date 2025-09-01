"""
Todo:
    * don't apply identity transform to pointcloud as that wastes time
"""
import torch
import kornia
from kornia.geometry.conversions import convert_points_from_homogeneous, convert_points_to_homogeneous
from kornia.utils.helpers import _torch_inverse_cast

from utils import torch_installed, open3d_available, TORCH_AVAILABLE, KORNIA_AVAILABLE

def _validate_device_type(device=None):
    if device is None:
        device = kornia.utils.get_cuda_or_mps_device_if_available()
    else:
        if isinstance(device, str):
            index = 0
            device_index = device.split(':')
            device = device_index[0]
            if len(device_index) > 1:
                index = int(device_index[1])
            device = torch.device(device, index)
    return device

def convert_to_torch_tensor(data, device=None):
    if device is None:
        if hasattr(data, 'device'):
            device = data.device
        else:
            device = _validate_device_type(device)
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).to(device=device)
    elif isinstance(data, torch.Tensor):
        data = data.to(device=device)
    elif open3d_available():
        if isinstance(data, o3c.Tensor):
            data = torch.utils.dlpack.from_dlpack(data.to_dlpack()).to(device=device)
        elif isinstance(data, o3d.t.geometry.Image):
            data = data.as_tensor().to(device=device)
        elif isinstance(data, o3d.t.geometry.RGBDImage):
            # Stack color and depth
            color = data.color.as_tensor().to(device=device)
            depth = data.depth.as_tensor().to(device=device)
            data = torch.stack([color, depth], dim=0)
        elif isinstance(data, o3d.t.geometry.PointCloud):
            data = torch.utils.dlpack.from_dlpack(data.point.positions).to(device=device)
    else:
        data = torch.tensor(data, device=device)
    return data

def get_image_metadata(image: torch.Tensor):
    batch_size = 1
    start_index = 0
    if len(image.shape) < 3:
        batch_size = 1
        start_index = 1
    height = image.shape[start_index]
    width = image.shape[start_index + 1]
    channels = image.shape[start_index + 2]

    return height, width, channels, batch_size

def depth_to_pointcloud(depth_image,
                        intrinsic_matrix,
                        extrinsic_matrix=None,
                        depth_scale: float = 1000.0,
                        depth_max: float = 3.0,
                        with_normals: bool = False,
                        color_image=None,
                        eps: float = 1e-6,  # -torch.inf
                        keep_shape: bool = True,
                        fill_value: float = 0.0):
    """
    Convert depth image(s) to point cloud(s).

    Args:
        depth_image: (H,W) or (1,H,W) or (B,1,H,W) or (B,H,W) torch.Tensor (any numeric dtype).
        intrinsic_matrix: (3,3) or (B,3,3) torch.Tensor
        extrinsic_matrix: optional (4,4) or (B,4,4) torch.Tensor (identity if None)
        depth_scale: scale factor by which depth_image is divided (e.g., 1000 for mm->m)
        depth_max: maximum depth (in same units after dividing by depth_scale)
        color_image: optional (H,W,3) or (1,H,W,3) or (B,H,W,3) or (B,3,H,W) tensor
        keep_shape: if True return shape-preserving (B,H,W,3 or B,H,W,6 if color appended)
                    if False return (B,N,3) or (B,N,6) packed point list (N = valid points per batch)
    Returns:
        If keep_shape:
            pointcloud: (B,H,W,3) float32 (invalid points filled with fill_value)
            optionally color concatenated: (B,H,W,6) if color provided
        Else:
            pointcloud: (B, M, 3) float32 where M variable (or (B, M, 6) with color)
    """
    # supports batched input
    shape = get_image_metadata(depth_image)
    height, width = shape[:2]
    device = depth_image.device
    dtype = torch.float32  # depth_image.dtype. use float32 for numeric ops (stable for CPU & CUDA)

    # Convert to tensor if needed
    if not isinstance(depth_image, torch.Tensor):
        depth_image = convert_to_torch_tensor(depth_image)

    # convert depth to float32 on correct device
    depth_image = depth_image.to(device=device, dtype=dtype)

    # Accept shapes: (H,W), (1,H,W), (B,H,W), (B,1,H,W)
    # normalize to (B, 1, H, W)
    if depth_image.dim() == 2:  # (H,W)
        depth_image = depth_image.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    elif depth_image.dim() == 3:
        # if (1,H,W) or (B,H,W)
        if depth_image.shape[0] == 1 and depth_image.shape[1] != depth_image.shape[2]:
            # assume (H,W) for (1,H,W) or (B,H,W)
            depth_image = depth_image.unsqueeze(1)  # (B,1,H,W)
        elif depth_image.shape[-1] == 1 and depth_image.shape[0] != depth_image.shape[1]:
            # assume (H, W, C)
            depth_image = depth_image.view(-1, 1, height, width)  # (B,C,H,W)
        else:
            # safer to handle (B,H,W) -> (B,1,H,W)
            if depth_image.shape[0] != 1 and depth_image.shape[1] != 1:
                # assume (B,H,W)
                depth_image = depth_image.unsqueeze(1)
            else:
                depth_image = depth_image.unsqueeze(1)
    elif depth_image.dim() == 4:
        # assume (B,1,H,W) already correct
        if depth_image.shape[1] != 1:
            # if it's (B,H,W,C) - not expected for depth -> raise
            pass
    else:
        raise ValueError("Unsupported depth_image shape: " + str(depth_image.shape))

    batch_size, _, height, width = depth_image.shape

    assert depth_scale > 0, "Depth scale must be positive."

    intrinsic_matrix = intrinsic_matrix.to(device=device, dtype=dtype)
    # intrinsic_matrix = intrinsic_matrix.view(-1, 3, 3)
    if intrinsic_matrix.dim() == 2:
        intrinsic_matrix = intrinsic_matrix.unsqueeze(0)  # (1,3,3)
    if intrinsic_matrix.shape[0] == 1 and batch_size > 1:
        intrinsic_matrix = intrinsic_matrix.expand(batch_size, -1, -1)  # (B,3,3)
    # final: (B,3,3)

    if extrinsic_matrix is None:
        extrinsic_matrix = torch.eye(4, dtype=dtype, device=device).unsqueeze(0).expand(batch_size, -1, -1)
    else:
        if not torch.is_tensor(extrinsic_matrix):
            extrinsic_matrix = torch.tensor(extrinsic_matrix)
        extrinsic_matrix = extrinsic_matrix.to(device=device, dtype=dtype)
        if extrinsic_matrix.dim() == 2:
            extrinsic_matrix = extrinsic_matrix.unsqueeze(0)
        if extrinsic_matrix.shape[0] == 1 and batch_size > 1:
            extrinsic_matrix = extrinsic_matrix.expand(batch_size, -1, -1)

    has_color = color_image is not None
    if has_color:
        if not isinstance(color_image, torch.Tensor):
            color_image = convert_to_torch_tensor(color_image)
        # Accept common color shapes: (H,W,3), (1,H,W,3), (B,H,W,3), (B,3,H,W)
        color_image = color_image.to(device=device)
        # move channels to last if necessary
        if color_image.dim() == 4 and color_image.shape[1] == 3 and color_image.shape[-1] != 3:
            # (B,3,H,W) -> (B,H,W,3)
            color_image = color_image.permute(0, 2, 3, 1).contiguous()
        elif color_image.dim() == 3 and color_image.shape[0] == 3 and color_image.shape[-1] != 3:
            # (3,H,W) -> (H,W,3)
            color_image = color_image.permute(1, 2, 0).contiguous()

        if color_image.dim() == 3:
            color_image = color_image.unsqueeze(0)  # (1,H,W,3)

        # ensure per-batch
        if color_image.shape[0] == 1 and batch_size > 1:
            color_image = color_image.expand(batch_size, -1, -1, -1)

        # convert color to float32 and normalize safely
        color_image = color_image.to(dtype=dtype, device=device)
        max_val = float(color_image.max().item()) if color_image.numel() > 0 else 1.0
        if max_val > 1.0:
            # safe normalization avoiding in-place on integer tensors
            color_image = color_image / max_val

    # todo: create validation/preprocessing function to scale, clip, and convert to float
    depth_image = depth_image / float(depth_scale)

    # Clip depth values to max depth
    if depth_max is not None:
        depth_image = torch.clamp(depth_image, max=float(depth_max))

    # # Method 1
    # # kornia expects (B,1,H,W) depth and (B,3,3) intrinsics:
    # # returns (B,3,H,W)
    # pointcloud = kornia.geometry.depth.depth_to_3d(depth_image, intrinsic_matrix, normalize_points=False)
    # # reshape to (B,H,W,3)
    # pointcloud = pointcloud.permute(0, 2, 3, 1).contiguous()  # (B,H,W,3)

    # Method 2. todo: remove try/catch and replace with version check, i.e find what version of kornia introduced the change then check that
    try:
        # older versions of kornia expect intrinsic_matrix to be (3,3)
        pointcloud = kornia.geometry.depth.depth_to_3d_v2(depth_image, intrinsic_matrix.squeeze(0), normalize_points=False).squeeze(0)  # depth_image[:, :, 0], intrinsic_matrix.view(-1, 3, 3)
    except TypeError:
        # while newer versions of kornia expect intrinsic_matrix to be (B,3,3)
        pointcloud = kornia.geometry.depth.depth_to_3d_v2(depth_image, intrinsic_matrix, normalize_points=False).squeeze(0)  # depth_image[:, :, 0], intrinsic_matrix.view(-1, 3, 3)

    # # Method 3 (todo: remove)
    # intrinsic_matrix_ = torch.eye(4, device=device).unsqueeze(0)
    # intrinsic_matrix_[:, :3, :3] = intrinsic_matrix
    # camera = kornia.geometry.camera.PinholeCamera(
    #         intrinsic_matrix_,
    #         extrinsic_matrix.view(-1, 4, 4),
    #         torch.tensor([height], device=device),
    #         torch.tensor([width], device=device),
    # )
    # points_world = camera.unproject(color_image.reshape(batch_size, -1, 3), depth_image)

    # # get depth from normals
    # normals = kornia.geometry.depth.depth_to_normals(depth_image, intrinsic_matrix, normalize_points=False)  # [:, (2, 1, 0)]
    # normals_image = kornia.tensor_to_image(normals)

    # todo: move this to a separate function
    # Create a mask for valid pointcloud values
    z = pointcloud[..., 2]  # (B,H,W)

    # Create a mask for valid depth values and filter out points behind the camera
    valid_mask = (z > eps) & (z <= depth_max) & ~torch.isinf(z) & ~torch.isnan(z)  # [B,H,W]. (indices > -torch.inf) & (indices < depth_max)

    if keep_shape:
        # Set invalid to fill_value
        valid_mask = valid_mask.unsqueeze(3).expand(-1, -1, -1, 3)  # [B,H,W,3]
        pointcloud = torch.where(valid_mask, pointcloud, torch.tensor(fill_value, device=device, dtype=pointcloud.dtype))

    else:
        pointcloud = pointcloud[valid_mask]  # .reshape(batch_size, -1, 3)  # pointcloud.view(-1, 3, height, width)

    # todo: remove
    if extrinsic_matrix is not None:
        extrinsic_matrix = extrinsic_matrix.view(-1, 4, 4)

        pointcloud = pointcloud.reshape(batch_size, -1, 3)  # pointcloud.view(1, 3, -1).reshape(1, -1, 3)
        # Apply the extrinsic matrix to transform the points
        pointcloud = kornia.geometry.linalg.transform_points(extrinsic_matrix, pointcloud)

        if color_image is not None:
            pointcloud = torch.cat((
                pointcloud,
                color_image.reshape(batch_size, -1, 3)),
                    dim=2,
            )

    return pointcloud

def pointcloud_to_depth_image(pointcloud, intrinsic_matrix, extrinsic_matrix=None, depth_scale=1000., depth_max=3.0,
                              image_width=None, image_height=None, keep_color=True, method="fast"):
    """
        Projects a (batched) 3D pointcloud to a 2D depth image.
        Note: we can use float('inf') as the fill value for invalid depth values instead of (depth_max * depth_scale)

        Args:
            pointcloud: (B, N, D) or (N, D) torch.Tensor of 3D points where D >= 3 and optional RGB in [:,3:6].
            intrinsic_matrix: (3, 3) torch.Tensor.
            extrinsic_matrix: (4, 4) torch.Tensor or None.
            depth_scale: float, scale factor for depth values.
            depth_max: float, maximum depth value.
            image_width: int, width of the output image.
            image_height: int, height of the output image.

        Returns:
            dict image: {"depth": (B, H, W) float tensor, "color": (B, H, W, 3) uint8 tensor (if has_color)}
        """
    # supports batched input
    device = pointcloud.device
    dtype = pointcloud.dtype

    # ensure batched shape (B, N, D)
    if pointcloud.dim() == 2:
        pointcloud = pointcloud.unsqueeze(0)
        batched_input = False
    else:
        batched_input = True

    batch_size = pointcloud.shape[0]
    N = pointcloud.shape[1]

    assert depth_scale > 0, "Depth scale must be positive."

    has_color = pointcloud.shape[-1] > 3

    if image_width is None or image_height is None:
        # fallback: assume principal point cx, cy stored in intrinsic
        cx = intrinsic_matrix[..., 0, 2] if intrinsic_matrix.dim() == 3 else intrinsic_matrix[0, 2]
        cy = intrinsic_matrix[..., 1, 2] if intrinsic_matrix.dim() == 3 else intrinsic_matrix[1, 2]
        # if batched intrinsic, pick first; otherwise scalar
        image_width = int(cx.item() * 2) if torch.is_tensor(cx) else int(cx * 2)
        image_height = int(cy.item() * 2) if torch.is_tensor(cy) else int(cy * 2)

    if extrinsic_matrix is None:
        extrinsic_matrix = torch.eye(4, device=device, dtype=dtype)

    # make sure extrinsic is batched (B,4,4)
    extrinsic_matrix = extrinsic_matrix.view(-1, 4, 4)
    if extrinsic_matrix.shape[0] == 1 and batch_size > 1:
        extrinsic_matrix = extrinsic_matrix.expand(batch_size, -1, -1)

    # # create B, 4, 4 intrinsic matrix from B, 3, 3
    # intrinsic_matrix_ = torch.eye(4, device=device).unsqueeze(0)
    # intrinsic_matrix_[:, :3, :3] = intrinsic_matrix
    # P = intrinsic_matrix_ @ extrinsic_matrix
    # P_inv = _torch_inverse_cast(P)  # torch.linalg.inv(P)
    # points_homogeneous = convert_points_to_homogeneous(pointcloud[:, :, :3])  # same as using PinholeCamera.project(pointcloud[:, :, :3])

    # Method 1: New
    points_cam = kornia.geometry.linalg.transform_points(extrinsic_matrix, pointcloud[:, :, :3])  # todo: if extrinsic_matrix is not None
    points_2d = kornia.geometry.project_points(points_cam, intrinsic_matrix.view(-1, 3, 3))
    depths = points_cam[..., 2]  # (B,N)

    u = points_2d[..., 0]  # x (cols)
    v = points_2d[..., 1]  # y (rows)

    # if normalized:
    #     u = (points_2d[..., 0] + 1) * image_width / 2
    #     v = (points_2d[..., 1] + 1) * image_height / 2

    # Round coordinates to the nearest pixel
    pixel_coords = torch.stack([v, u], dim=-1).round().long()

    # Create blank Depth image tensors for the batch
    depth_image = torch.zeros((batch_size, 1, image_height, image_width), device=device)
    # Reshape for scattering (flatten batch and points)
    pixel_coords_flat = pixel_coords.view(batch_size * N, 2)
    depths_flat = depths.view(batch_size * N)

    # Filter out-of-bounds pixels
    valid_mask = (pixel_coords_flat[:, 0] >= 0) & (pixel_coords_flat[:, 0] < image_height) & \
                 (pixel_coords_flat[:, 1] >= 0) & (pixel_coords_flat[:, 1] < image_width) & \
                 (depths_flat > 0)  # Filter points behind the camera

    valid_pixels = pixel_coords_flat[valid_mask]
    valid_depths = depths_flat[valid_mask]

    if method.lower() == "fast":
        # # Get batch indices for valid points
        # batch_indices = torch.arange(batch_size, device=device).view(batch_size, 1).expand(batch_size, N)
        valid = (depths > 0) & (depths < depth_max)
        # round or floor to nearest pixel centers (choose round for center)
        u_pix = u.round().long()
        v_pix = v.round().long()

        # within image bounds
        in_bounds = (u_pix >= 0) & (u_pix < image_width) & (v_pix >= 0) & (v_pix < image_height)
        keep = valid & in_bounds  # (B,N)

        # prepare flattened indices for scatter operations
        linear_idx = v_pix * image_width + u_pix  # (B,N)
        HW = image_height * image_width
        batch_offsets = (torch.arange(batch_size, device=device) * HW).unsqueeze(1)  # (B,1)
        idx_global = linear_idx + batch_offsets  # (B,N)
        # flatten arrays
        idx_global_flat = idx_global.view(-1)  # (B*N,)
        depth_flat = depths.view(-1)  # (B*N,)
        keep_flat = keep.view(-1)  # (B*N,)

        # filter only kept points
        # depths = depths[keep]
        idx_valid = idx_global_flat[keep_flat]  # (M,)
        depth_valid = depth_flat[keep_flat]  # unscaled depths (M,)

        # Prepare out_depth in scaled units (so we compare colors to scaled depth)
        out_depth = torch.full((batch_size * HW,), depth_max * depth_scale, device=device, dtype=depth_valid.dtype)
        # scatter-reduce amin (keep minimum depth per pixel)
        out_depth.scatter_reduce_(0, idx_valid, depth_valid * depth_scale, reduce='amin', include_self=True)

        # reshape outputs to (B, H, W)
        depth_map = out_depth.view(batch_size, image_height, image_width)
        # Set pixels with no points (still at max) to 0 and clip to depth_max
        depth_map = torch.clamp(depth_map, max=depth_max * depth_scale)
        # convert inf -> 0 (no depth)
        depth_map[depth_map == depth_max * depth_scale] = 0.0  # mark empty as 0
        image = {"depth": depth_map}  # float, scaled units

        if has_color and keep_color:
            # get colors (B,N,3) and flatten
            colors = pointcloud[:, :, 3:]  # [:, valid.view(-1), 3:]
            color_flat = colors.reshape(-1, 3)  # (B*N, 3)
            color_valid = color_flat[keep_flat]  # (M,3)

            # scaled depths corresponding to points
            depth_valid_scaled = depth_valid * depth_scale  # (M,)

            # Now assign colors of the points that match the min depth at each pixel
            # Get the min (scaled) depth seen at each point's pixel.
            # out_depth contains scaled depths (because you scatter depth_valid * depth_scale)
            min_depth_at_point_pixel = out_depth[idx_valid]  # (M,), scaled units
            # Points that actually are the nearest (depth equals min depth). Set tolerances relative to scale
            nearest_mask = torch.isclose(depth_valid_scaled, min_depth_at_point_pixel,
                                         rtol=1e-4, atol=1e-3)  # (M,)

            # Prepare RGB output and fill with zeros (or background color)
            out_rgb = torch.zeros((batch_size * HW, 3), device=device, dtype=color_valid.dtype)

            # For the points that are nearest, assign their color to that pixel
            if nearest_mask.any():
                idx_for_color = idx_valid[nearest_mask]  # indices where to put color
                colors_to_put = color_valid[nearest_mask]  # corresponding colors
                out_rgb[idx_for_color] = colors_to_put  # vectorized assignment

            rgb_map = out_rgb.view(batch_size, image_height, image_width, 3)
            # scale to [0, 255], convert to uint8 and clip to [0, 255]
            max_val = float(rgb_map.max().item()) if rgb_map.numel() > 0 else 0.0
            if torch.is_floating_point(rgb_map) and (max_val <= 1.0 + 1e-6):
                rgb_map *= 255
            rgb_map = rgb_map.clamp(0, 255).to(torch.uint8)
            image["color"] = rgb_map  # .permute(0, 2, 3, 1).contiguous()    # (B, H, W, 3)

    elif method.lower() == "slow":
        # Get batch indices for valid points
        batch_indices = torch.arange(batch_size, device=device).unsqueeze(1).repeat(1, N).view(-1)[valid_mask]
        if has_color and keep_color:
            # Create blank RGBimage tensors for the batch
            rgb_image = torch.zeros((batch_size, 3, image_height, image_width), device=device)
            colors_flat = pointcloud[:, :, 3:].view(batch_size * N, 3)
            valid_colors = colors_flat[valid_mask]

        for i in range(batch_size):
            # todo: see my torch scatter implementation to speed up
            # Filter points for the current batch
            batch_mask = (batch_indices == i)
            current_pixels = valid_pixels[batch_mask]
            current_depths = valid_depths[batch_mask]

            # Create temporary images for this batch item
            depth_temp = torch.full(
                    (image_height, image_width),
                    depth_max * depth_scale,  # float('inf'),
                    device=device)

            # Sort points by depth to handle occlusion (farthest to nearest)
            sorted_depths, sort_idx = current_depths.sort(descending=True)
            sorted_pixels = current_pixels[sort_idx]
            if has_color and keep_color:
                current_colors = valid_colors[batch_mask]
                rgb_temp = torch.zeros(image_height, image_width, 3, device=device)
                sorted_colors = current_colors[sort_idx]

            # Use a loop or scatter to fill the image
            for j in range(sorted_pixels.shape[0]):
                v, u = sorted_pixels[j]
                d = sorted_depths[j] * depth_scale
                # Only update if the new depth is smaller (closer)
                if d < depth_temp[v, u] or depth_temp[v, u] == depth_max * depth_scale:
                    if has_color and keep_color:
                        rgb_temp[v, u] = sorted_colors[j]
                    depth_temp[v, u] = d

            # Put results back into the batch tensor
            if has_color and keep_color:
                rgb_image[i] = rgb_temp.permute(2, 0, 1)
            depth_image[i, 0] = depth_temp

        # The depth_image will contain `inf` where no points projected,
        # so replace with 0 or a max value if needed.
        # depth_image = depth_image.clamp(min=0, max=depth_max)
        depth_image[depth_image == depth_max * depth_scale] = 0

        image = {"depth": depth_image.permute(0, 2, 3, 1)}
        if has_color and keep_color:
            # scale to [0, 255], convert to uint8 and clip to [0, 255]
            if rgb_image.dtype == torch.float32 or rgb_image.max() <= 1.0:
                rgb_image *= 255
            rgb_image = rgb_image.clamp(0, 255).to(torch.uint8)

            image["color"] = rgb_image.permute(0, 2, 3, 1)
    return image


if __name__ == '__main__':
    import time
    import numpy as np
    import matplotlib.pyplot as plt

    device = kornia.utils.get_cuda_or_mps_device_if_available()

    # we use Open3d to load the TUM dataset
    if open3d_available():
        import open3d as o3d
        import open3d.core as o3c

        o3d_device = o3c.Device("CPU:0")

        tum_data = o3d.data.SampleTUMRGBDImage()
        depth = o3d.t.io.read_image(tum_data.depth_path).to(o3d_device)
        color = o3d.t.io.read_image(tum_data.color_path).to(o3d_device)
        depth_tensor = depth.as_tensor()
        color_tensor = color.as_tensor()
    else:
        raise ValueError("Open3d is not available. Please install Open3d to load TUM dataset.")

    if isinstance(depth_tensor, o3c.Tensor):
        depth_tensor = torch.utils.dlpack.from_dlpack(depth_tensor.to_dlpack())
        depth_tensor = depth_tensor.to(device=device)
    if isinstance(color_tensor, o3c.Tensor):
        color_tensor = torch.utils.dlpack.from_dlpack(color_tensor.to_dlpack())
        color_tensor = color_tensor.to(device=device)

    height_depth, width_depth = get_image_metadata(depth_tensor)[:2]
    height_color, width_color = get_image_metadata(color_tensor)[:2]

    if height_depth != height_color or width_depth != width_color:
        raise ValueError("Depth and color images must have the same height and width")

    intrinsic = torch.tensor([[535.4, 0, 320.1], [0, 539.2, 247.6],
                              [0, 0, 1]], device=device)
    extrinsic = torch.eye(4, device=device)
    depth_scale = 5000.0
    depth_max = 10.0
    fps = 90

    # since the GPU needs warmstarting, we run multiple times since the initial run will be slower.
    count = 0
    avg_time = 0
    main_start_time = time.time()
    while count < fps:
        start_time = time.time()
        pcd = depth_to_pointcloud(depth_tensor, intrinsic, extrinsic, depth_scale, depth_max, with_normals=False,
                                  color_image=color_tensor)
        end_time = time.time()
        duration = end_time - start_time
        avg_time += duration
        print(f"Time taken to convert depth to point cloud: {duration}")
        # pcd2 = depth_to_pointcloud(depth_tensor, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
        #                            with_normals=False, color_image=None)

        # Visualize using Open3d
        if open3d_available():
            o3d_pcd_from_depth = o3d.t.geometry.PointCloud(o3d_device)
            o3d_pcd_from_depth.point.positions = o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(pcd[0, :, :3].cpu()))
            if pcd.shape[-1] > 3:
                o3d_pcd_from_depth.point.colors = o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(pcd[0, :, 3:].cpu()))

        count += 1

    total_time = time.time() - main_start_time
    print(f"### Total time taken to project depth image to PointCloud: {total_time}. Average time: {avg_time / fps}. Actual FPS: {fps / total_time} \n ###")

    try:
        o3d.visualization.draw([o3d_pcd_from_depth])
        # Jetson build of Open3D does not have this function due to a bug
    except AttributeError:
        pass

    image_height, image_width = get_image_metadata(depth_tensor)[:2]  # 640, 480
    count = 0
    avg_time = 0
    main_start_time = time.time()
    while count < fps:
        start_time = time.time()
        rgbd_reproj = pointcloud_to_depth_image(pcd, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
                                                image_width=image_width, image_height=image_height, keep_color=True)
        end_time = time.time()
        duration = end_time - start_time
        avg_time += duration
        print(f"Time taken to project point cloud to depth image: {duration}")

        # # test the slow method
        # start_time = time.time()
        # rgbd_reproj2 = pointcloud_to_depth_image(pcd, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
        #                                         image_width=image_width, image_height=image_height, keep_color=True, method="slow")
        # end_time = time.time()
        # print(f"Time taken to project point cloud to depth image: {end_time - start_time}")
        # depth_reproj = pointcloud_to_depth_image(pcd, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
        #                                          image_width=image_width, image_height=image_height, keep_color=False)
        count += 1

    total_time = time.time() - main_start_time
    print(f"### Total time taken: {total_time} to unproject PointCloud to depth image. Average time: {avg_time / fps}. Actual FPS: {fps / total_time} \n ###")

    # test batched inputs
    batch_size = 10
    pcd_batch = torch.cat([pcd] * batch_size, dim=0)
    rgbd_reproj_batch = pointcloud_to_depth_image(pcd_batch, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
                                                  image_width=image_width, image_height=image_height, keep_color=True)

    # Draw the Depth and Color images
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(rgbd_reproj["color"][0].cpu().numpy())  # rgbd_reproj.color.as_tensor().cpu().numpy()
    axs[1].imshow(rgbd_reproj["depth"][0].cpu().numpy())  # rgbd_reproj.depth.as_tensor().cpu().numpy()
    plt.show()

    # fig, axs = plt.subplots(1, 2)
    # axs[0].imshow(depth_reproj["depth"][0].cpu())
    # axs[1].imshow(depth_reproj["depth"][0].cpu())  # depth_reproj.as_tensor().cpu().numpy()
    # plt.show()
    print("Done")

