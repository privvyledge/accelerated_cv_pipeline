"""
Todo:
    * don't apply identity transform to pointcloud as that wastes time
    * Bug: cpu version introduces artifacts
    * Improvement: cuda version is slower than cpu version [solved by warmstarting, i.e slower on the first run due to CUDA kernel initialization and allocation.]
"""
import torch
from torchvision import transforms
from torchvision.transforms import v2 as transforms_v2
import torchvision.transforms.v2.functional as TF
import torch.nn.functional as F
import torch.utils.dlpack

from utils import torch_installed, open3d_available, TORCH_AVAILABLE, OPEN3D_AVAILABLE

def _validate_device_type(device=None):
    if device is None:
        try:
            device = torch.accelerator.current_accelerator()
        except AttributeError:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

def depth_to_pointcloud(depth_image, intrinsic_matrix,
                        extrinsic_matrix=None,
                        depth_scale=1000., depth_max=3.0, with_normals=False,
                        color_image=None):
    shape = get_image_metadata(depth_image)
    height, width = shape[:2]
    device = depth_image.device
    dtype = depth_image.dtype
    if len(depth_image.shape) > 3:
        raise ValueError("Depth image must be a 2D array. For batched depth images, please use pointcloud_to_depth_batched.")

    assert depth_scale > 0, "Depth scale must be positive."

    if extrinsic_matrix is None:
        extrinsic_matrix = torch.eye(4, device=device)

    if not isinstance(depth_image, torch.Tensor):
        depth_image = convert_to_torch_tensor(depth_image)
    if color_image is not None and not isinstance(color_image, torch.Tensor):
        color_image = convert_to_torch_tensor(color_image)

    # todo: create validation/preprocessing function to scale, clip, and convert to float
    depth_image = depth_image / depth_scale

    # Clip depth values to max depth
    if depth_max is not None:
        depth_image = torch.clamp(depth_image, max=depth_max)

    # todo: create validation/preprocessing function to resize, normalize, and convert to float
    if color_image is not None and (color_image.max() > 1.0 or color_image.dtype == torch.uint8):
        # normalize
        color_image = color_image.to(torch.float32)
        color_image /= color_image.max()  # 255.0

    # Create a mesh grid of pixel coordinates
    i, j = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device), indexing='ij')
    i = i.reshape(-1)
    j = j.reshape(-1)

    # Deproject the pixel coordinates to 3D coordinates.
    z = depth_image.reshape(-1)  # depth_image.reshape(batch_size, -1)
    x = (j - intrinsic_matrix[0, 2]) * z / intrinsic_matrix[0, 0]
    y = (i - intrinsic_matrix[1, 2]) * z / intrinsic_matrix[1, 1]

    # Combine the coordinates into a point cloud
    points = torch.stack((x, y, z), dim=1)

    points_homogeneous = torch.cat((points, torch.ones((points.shape[0], 1), device=device)), dim=1)
    pointcloud_from_depth = torch.matmul(points_homogeneous, extrinsic_matrix.T)[:, :3]

    if color_image is not None:
        pointcloud_from_depth = torch.cat((
            pointcloud_from_depth,
            color_image.reshape(-1, 3)
        ), dim=1)

    return pointcloud_from_depth

def depth_to_pointcloud_batched(depth_images, intrinsic_matrix,
                        extrinsic_matrix=None,
                        depth_scale=1000., depth_max=3.0, with_normals=False,
                        color_images=None):
    # depth_image_size = depth_tensor.shape
    # if len(depth_image_size) < 3:
    #     depth_image = depth_tensor.unsqueeze(0)
    #     depth_image_size = depth_image.shape
    # batch_size, height, width = depth_image.shape[:3]

    # points = torch.stack((x, y, z), dim=2)
    # points_homogeneous = torch.cat((points, torch.ones((batch_size, points.shape[1], 1), device=device, dtype=dtype)),
    #                                dim=2)
    # pointcloud_from_depth = torch.matmul(points_homogeneous, extrinsic_matrix.T)[:, :, :3]
    pass

def pointcloud_to_depth_image(pointcloud, intrinsic_matrix, extrinsic_matrix=None, depth_scale=1000., depth_max=3.0,
                              image_width=None, image_height=None, keep_color=True):
    """
        Projects a 3D pointcloud to a 2D depth image.

        Args:
            pointcloud: (N, M) torch.Tensor of 3D points where M >= 3 with the first 3 columns being the x, y, z coordinates.
            intrinsic_matrix: (3, 3) torch.Tensor.
            extrinsic_matrix: (4, 4) torch.Tensor or None.
            depth_scale: float, scale factor for depth values.
            depth_max: float, maximum depth value.
            image_width: int, width of the output image.
            image_height: int, height of the output image.

        Returns:
            depth_image: (H, W) torch.Tensor.
        """
    device = pointcloud.device
    has_color = True if pointcloud.shape[-1] > 3 else False

    if image_width is None or image_height is None:
        image_width = int(intrinsic_matrix[0, 2] * 2)
        image_height = int(intrinsic_matrix[1, 2] * 2)

    if extrinsic_matrix is not None:
        # Transform points to camera coordinates
        ones = torch.ones((pointcloud.shape[0], 1), device=device)
        points_h = torch.cat([pointcloud[:, :3], ones], dim=1)  # (N, 4)
        points_cam = (extrinsic_matrix @ points_h.T).T[:, :3]
    else:
        points_cam = pointcloud

    # Filter out points behind the camera
    mask = points_cam[:, 2] > 0
    points_cam = points_cam[mask]

    # Project to 2D
    fx, fy = intrinsic_matrix[0, 0], intrinsic_matrix[1, 1]
    cx, cy = intrinsic_matrix[0, 2], intrinsic_matrix[1, 2]
    x = points_cam[:, 0]
    y = points_cam[:, 1]
    z = points_cam[:, 2]

    u = (fx * x / z + cx).round().long()
    v = (fy * y / z + cy).round().long()

    # Create depth image
    depth_image = torch.zeros((image_height, image_width), device=device)
    valid = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)
    u = u[valid]
    v = v[valid]
    z = z[valid]

    # If multiple points project to the same pixel, keep the closest (smallest z)
    '''
    # Slower but equivalent implementations:
    # Method 1
    depth_image[v, u] = depth_max * depth_scale  # initialize with max
    for idx in range(u.shape[0]):
        d = z[idx] * depth_scale
        if d < depth_image[v[idx], u[idx]] or depth_image[v[idx], u[idx]] == depth_max * depth_scale:
            depth_image[v[idx], u[idx]] = d
            
    # Method 2
    # For each pixel, keep the minimum depth and corresponding color
    min_depth, min_idx = torch.zeros_like(depth_flat), torch.zeros_like(depth_flat, dtype=torch.long)
    min_depth.fill_(depth_max * depth_scale)
    # or min_depth = torch.full_like(depth_flat, depth_max * depth_scale)
    min_idx.fill_(-1)  # min_idx = torch.full_like(depth_flat, -1, dtype=torch.long)
    
    for i in range(indices.shape[0]):
        if d[i] < min_depth[indices[i]]:
            min_depth[indices[i]] = d[i]
            min_idx[indices[i]] = i
    mask = min_idx >= 0
    color_flat[mask] = pointcloud[valid][min_idx[mask], 3:]
    
    depth_image = depth_flat.view(image_height, image_width)
    color_image = color_flat.view(image_height, image_width, 3)
    depth_image[depth_image == depth_max * depth_scale] = 0
    
    image = {"depth": depth_image, "color": color_image}
    '''
    d = z * depth_scale
    indices = v * depth_image.shape[1] + u  # flatten 2D indices

    # Initialize depth_image with max depth
    depth_image.fill_(depth_max * depth_scale)

    # Flatten depth_image for scatter
    depth_flat = depth_image.view(-1)

    # Use scatter_reduce to keep the minimum depth per pixel
    depth_flat.scatter_reduce_(
            0, indices, d, reduce='amin', include_self=True
    )

    # Set pixels with no points (still at max) to 0 and clip to depth_max
    depth_image = torch.clamp(depth_image, max=depth_max * depth_scale)
    depth_image[depth_image == depth_max * depth_scale] = 0

    image = {"depth": depth_image}

    if has_color and keep_color:
        colors = pointcloud[mask, 3:]
        colors = colors[valid]
        color_image = torch.zeros((image_height, image_width, 3), device=device)
        color_flat = color_image.view(-1, 3)

        # Scatter reduce to assign colors for the closest depth. todo: check my kornia implemetation to avoid doing this twice by caching results
        min_depth_indices = torch.full_like(depth_flat, -1, dtype=torch.long)
        min_depth_indices.scatter_reduce_(0, indices, torch.arange(len(indices), device=device), reduce='amin',
                                          include_self=False)
        valid_color_mask = min_depth_indices >= 0
        color_flat[valid_color_mask] = colors[min_depth_indices[valid_color_mask]]
        color_image = color_flat.view(image_height, image_width, 3)

        # scale to [0, 255], convert to uint8 and clip to [0, 255]
        max_val = float(color_image.max().item()) if color_image.numel() > 0 else 0.0
        if torch.is_floating_point(color_image) and (max_val <= 1.0 + 1e-6):
            color_image *= 255
        color_image = color_image.clamp(0, 255).to(torch.uint8)

        image["color"] = color_image

    return image


if __name__ == '__main__':
    import time
    import numpy as np
    import matplotlib.pyplot as plt

    try:
        device = torch.accelerator.current_accelerator()
    except AttributeError:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
        #                           with_normals=False, color_image=None)

        # Visualize using Open3d
        if open3d_available():
            o3d_pcd_from_depth = o3d.t.geometry.PointCloud(o3d_device)
            o3d_pcd_from_depth.point.positions = o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(pcd[:, :3].cpu()))
            if pcd.shape[-1] > 3:
                o3d_pcd_from_depth.point.colors = o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(pcd[:, 3:].cpu()))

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
        # depth_reproj = pointcloud_to_depth_image(pcd, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
        #                                          image_width=image_width, image_height=image_height, keep_color=False)
        count += 1

    total_time = time.time() - main_start_time
    print(f"### Total time taken: {total_time} to unproject PointCloud to depth image. Average time: {avg_time / fps}. Actual FPS: {fps / total_time} \n ###")

    # Draw the Depth and Color images
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(rgbd_reproj["color"].cpu().numpy())  # rgbd_reproj.color.as_tensor().cpu().numpy()
    axs[1].imshow(rgbd_reproj["depth"].cpu().numpy())  # rgbd_reproj.depth.as_tensor().cpu().numpy()
    plt.show()

    # fig, axs = plt.subplots(1, 2)
    # axs[0].imshow(depth_reproj["depth"].cpu())
    # axs[1].imshow(depth_reproj["depth"].cpu())  # depth_reproj.as_tensor().cpu().numpy()
    # plt.show()
    print("Done")

