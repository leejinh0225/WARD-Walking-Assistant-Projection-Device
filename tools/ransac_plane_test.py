import pyrealsense2 as rs
import numpy as np
import cv2
from sklearn.linear_model import RANSACRegressor

# Intel RealSense pipeline 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

# 스트리밍 시작
pipeline.start(config)

# RANSAC 설정
max_trials = 1000
residual_threshold = 0.05
sampling_ratio = 0.5  # 10%의 데이터를 샘플링

def random_sample(points, sample_ratio):
    num_points = points.shape[0]
    sample_size = int(num_points * sample_ratio)
    indices = np.random.choice(num_points, sample_size, replace=False)
    return points[indices]

try:
    while True:
        # 프레임 가져오기
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            continue

        # 깊이 프레임을 numpy 배열로 변환
        depth_image = np.asanyarray(depth_frame.get_data())

        # 깊이 데이터를 3D 포인트로 변환
        intrinsics = depth_frame.profile.as_video_stream_profile().intrinsics
        height, width = depth_image.shape
        x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
        x_indices = x_indices.flatten()
        y_indices = y_indices.flatten()
        depth_values = depth_image.flatten()
        valid_indices = (depth_values > 0) & (depth_values < 3000)
        x_indices = x_indices[valid_indices]
        y_indices = y_indices[valid_indices]
        depth_values = depth_values[valid_indices] * 0.001

        # 효율적인 포인트 클라우드 변환
        points_3d = np.column_stack((
            (x_indices - intrinsics.ppx) / intrinsics.fx * depth_values,
            (y_indices - intrinsics.ppy) / intrinsics.fy * depth_values,
            depth_values
        ))

        # 랜덤 샘플링으로 RANSAC 입력 데이터 줄이기
        sampled_points = random_sample(points_3d, sampling_ratio)

        # RANSAC으로 평면 추정
        ransac = RANSACRegressor(max_trials=max_trials, residual_threshold=residual_threshold)
        ransac.fit(sampled_points[:, :2], sampled_points[:, 2])
        inlier_mask = ransac.inlier_mask_
        outlier_mask = np.logical_not(inlier_mask)

        # 평면에 해당하는 픽셀 제거
        filtered_points_3d = sampled_points[outlier_mask]
        filtered_depth_image = np.zeros_like(depth_image)
        for point in filtered_points_3d:
            pixel = rs.rs2_project_point_to_pixel(intrinsics, point)
            x, y = int(pixel[0]), int(pixel[1])
            if 0 <= x < width and 0 <= y < height:
                filtered_depth_image[y, x] = depth_image[y, x]

        # 컬러맵 적용
        #filtered_depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(filtered_depth_image, alpha=0.85, beta=-510), cv2.COLORMAP_JET)
        filtered_depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(filtered_depth_image, alpha=0.0455, beta=-54.6), cv2.COLORMAP_JET)

        # 결과 이미지 출력
        cv2.imshow('Filtered Depth Image', filtered_depth_colormap)

        if cv2.waitKey(1) == 27:  # ESC 키
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
