"""
Todo:
    * don't apply identity transform to pointcloud as that wastes time
"""
# Note: does not support batched inputs
import open3d as o3d
import open3d.core as o3c
from utils import torch_installed, open3d_available, TORCH_AVAILABLE, OPEN3D_AVAILABLE

if torch_installed():
    import torch
    import torch.utils.dlpack

def _validate_device_type(device=None):
    if device is None:
        device = o3d.core.Device('CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0')
    else:
        if torch_installed() and isinstance(device, torch.device):
            device_type = str(device).upper()
            if device.index is None:
                device_type += f"{str(device).upper()}:0"
            device = o3d.core.Device(device_type)  # o3d.core.Device(f"{device.type}:{device.index}")
        elif isinstance(device, str):
            index = 0
            device_index = device.split(':')
            device = device_index[0]
            if len(device_index) > 1:
                index = int(device_index[1])
            device = o3d.core.Device(f"{device}:{index}")

    return device

def convert_to_open3d_tensor(data, device=None):
    if device is None:
        if hasattr(data, 'device'):
            device = data.device
        else:
            device = _validate_device_type(device)
    if isinstance(data, np.ndarray):
        # could also initialize as an Open3D tensor directly
        return o3c.Tensor.from_numpy(data).to(device=device)

    elif torch_installed() and isinstance(data, torch.Tensor):
        return o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(data)).to(device=device)

    elif isinstance(data, o3c.Tensor):
        return data.to(device=device)

    elif isinstance(data, o3d.t.geometry.Image):
        return data.as_tensor().to(device=device)

    else:
        return o3c.Tensor(data, device=device)

def get_image_metadata(image: o3d.t.geometry.Image | o3c.Tensor):
    batch_size = 1
    if isinstance(image, o3d.t.geometry.Image):
        height = image.rows
        width = image.columns
        channels = image.channels
    else:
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
    assert depth_scale > 0, "Depth scale must be positive."

    if extrinsic_matrix is None:
        extrinsic_matrix = o3c.Tensor.eye(4, device=depth_image.device)

    if not isinstance(depth_image, o3d.t.geometry.Image):
        depth_image = o3d.t.geometry.Image(convert_to_open3d_tensor(depth_image))

    if color_image is not None and not isinstance(color_image, o3d.t.geometry.Image):
        color_image = o3d.t.geometry.Image(convert_to_open3d_tensor(color_image))

    if color_image is not None:
        rgbd = o3d.t.geometry.RGBDImage(color_image, depth_image, aligned=True)
        # print(rgbd.are_aligned())

        pointcloud = o3d.t.geometry.PointCloud.create_from_rgbd_image(
                rgbd,
                intrinsics=intrinsic_matrix,
                extrinsics=extrinsic_matrix,
                depth_scale=depth_scale,
                depth_max=depth_max,
                with_normals=with_normals
        )

    else:
        pointcloud = o3d.t.geometry.PointCloud.create_from_depth_image(
                depth,
                intrinsics=intrinsic_matrix,
                extrinsics=extrinsic_matrix,
                depth_scale=depth_scale,
                depth_max=depth_max,
                with_normals=with_normals
        )

    return pointcloud

def depth_to_pointcloud_batched(depth_images, intrinsic_matrix,
                        extrinsic_matrix=None,
                        depth_scale=1000., depth_max=3.0, with_normals=False,
                        color_image=None):
    pass

def pointcloud_to_depth_image_batched():
    # pointclouds to depth images
    pass

def pointcloud_to_depth_image(pointcloud, intrinsic_matrix, extrinsic_matrix, depth_scale=1000., depth_max=3.0,
                              image_width=None, image_height=None, keep_color=True):
    # get image width and height from intrinsic matrix
    if image_width is None or image_height is None:
        image_width = int(intrinsic[0, 2] * 2)
        image_height = int(intrinsic[1, 2] * 2)

    if extrinsic_matrix is None:
        extrinsic_matrix = o3c.Tensor.eye(4, device=pointcloud.device)

    # check if the PointCloud has color
    if hasattr(pointcloud.point, "colors") and keep_color:
        depth_image = pointcloud.project_to_rgbd_image(width=image_width,
                                                height=image_height,
                                                intrinsics=intrinsic_matrix,
                                                extrinsics=extrinsic_matrix,
                                                depth_scale=depth_scale,
                                                depth_max=depth_max)
    else:
        depth_image = pointcloud.project_to_depth_image(width=image_width,
                                                  height=image_height,
                                                  intrinsics=intrinsic_matrix,
                                                  extrinsics=extrinsic_matrix,
                                                  depth_scale=depth_scale,
                                                  depth_max=depth_max)
    return depth_image


if __name__ == '__main__':
    import time
    import numpy as np
    import matplotlib.pyplot as plt

    device = o3d.core.Device('CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0')
    print(f"Device: {device}")

    '''
    Dataset links:
        * https://www.open3d.org/docs/latest/tutorial/data/index.html
        * https://www.open3d.org/docs/release/tutorial/geometry/rgbd_image.html
    '''
    tum_data = o3d.data.SampleTUMRGBDImage()
    depth = o3d.t.io.read_image(tum_data.depth_path).to(device)
    color = o3d.t.io.read_image(tum_data.color_path).to(device)

    intrinsic = o3d.core.Tensor([[535.4, 0, 320.1], [0, 539.2, 247.6],
                                 [0, 0, 1]], device=device)
    extrinsic = o3c.Tensor.eye(4, device=device)

    depth_scale = 5000.0
    depth_max = 10.0
    fps = 90

    # since the GPU needs warmstarting, we run multiple times since the initial run will be slower.
    count = 0
    avg_time = 0
    main_start_time = time.time()
    while count < fps:
        start_time = time.time()
        pcd = depth_to_pointcloud(depth, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
                                  with_normals=False, color_image=color)
        end_time = time.time()
        duration = end_time - start_time
        avg_time += duration
        print(f"Time taken to convert depth to point cloud: {duration}")
        # pcd2 = depth_to_pointcloud(depth, intrinsic, extrinsic, depth_scale=depth_scale, depth_max=depth_max,
        #                           with_normals=False, color_image=None)

        try:
            o3d.visualization.draw([pcd])
            # Jetson build of Open3D does not have this function due to a bug
        except AttributeError:
            pass

        count += 1

    total_time = time.time() - main_start_time
    print(f"### Total time taken to project depth image to PointCloud: {total_time}. Average time: {avg_time / fps}. Actual FPS: {fps / total_time} \n ###")

    depth_tensor = convert_to_open3d_tensor(depth)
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
        # pcd_from_depth = torch.utils.dlpack.from_dlpack(pcd.point.positions.to_dlpack())
        count += 1

    total_time = time.time() - main_start_time
    print(f"### Total time taken to project point cloud to depth image: {total_time}. Average time: {avg_time / fps}. Actual FPS: {fps / total_time} \n ###")

    # Draw the Depth and Color images
    fig, axs = plt.subplots(1, 2)
    axs[0].imshow(rgbd_reproj.color.cpu())  # rgbd_reproj.color.as_tensor().cpu().numpy()
    axs[1].imshow(rgbd_reproj.depth.cpu())  # rgbd_reproj.depth.as_tensor().cpu().numpy()
    plt.show()

    # fig, axs = plt.subplots(1, 2)
    # axs[0].imshow(depth_reproj.cpu())
    # axs[1].imshow(depth_reproj.cpu())  # depth_reproj.as_tensor().cpu().numpy()
    # plt.show()

    print("Done")
