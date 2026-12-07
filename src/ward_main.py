import pyrealsense2 as rs
import numpy as np
import cv2
from sklearn.linear_model import RANSACRegressor
import pickle
import serial
import threading
import time

# 4.1: 역투영 연산 최적화
# 4.2: 통신 threading 분리
# 4.3: 통신 에러 수정, RANSAC 출력 멈춤 수정
# 4.4: 윤곽선 색상 단일화, 모드 전환 기준 수정
# 4.5: 연주황, CANNY에서 빵꾸 뚫리는 문제 수정
# 4.6: 평면과 먼 거리의 픽셀은 제거
# 4.7: 아랫 윤곽선만 표시하기
# 4.8: 윤곽선 색상 모드 변경 설정
# 4.9: 반반 모드 추가, 부끄러운 마춤뻡 수정
# 4.10: 더욱 섬세해진 무지개모드, 절전모드 추가
# 4.11: 무지개 모드 두 개

def project_points_onto_image(object_points, camera_matrix, dist_coeffs, rvec, tvec):
    try:
        image_points, _ = cv2.projectPoints(np.array(object_points), rvec, tvec, camera_matrix, dist_coeffs)
        return image_points
    except cv2.error as e:
        print(f"투영 에러 발생: {e}")
        return np.array([])

def random_sample(points, sample_ratio):
    num_points = points.shape[0]
    sample_size = int(num_points * sample_ratio)
    indices = np.random.choice(num_points, sample_size, replace=False)
    return points[indices]

def apply_morphological_operations_RANSAC(image):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14))
    filtered_image = cv2.dilate(image, kernel)
    filtered_image = cv2.erode(filtered_image, kernel2)

    return filtered_image

def get_bottom_contours(image):
    contours_image = np.zeros_like(image)
    for col in range(image.shape[1]):
        non_zero_rows = np.nonzero(image[:, col])[0]
        if non_zero_rows.size > 0:
            bottom_pixel_row = non_zero_rows[-1]
            contours_image[bottom_pixel_row, col] = image[bottom_pixel_row, col]

    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8, 8))
    gradient = cv2.dilate(contours_image, kernel3)
    return gradient

def apply_morphological_operations_CANNY(image):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14))
    kernel2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14, 14))
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
    filtered_image = cv2.dilate(image, kernel)
    filtered_image = cv2.erode(filtered_image, kernel2)
    gradient = cv2.dilate(filtered_image, kernel3)
    return gradient

# Intel RealSense pipeline 설정
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 320, 240, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

# 스트리밍 시작
pipeline.start(config)

# 깊이 센서의 깊이 스케일 가져오기
profile = pipeline.get_active_profile()
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()

# 정렬 객체 생성 (색상 프레임과 깊이 프레임 정렬)
align_to = rs.stream.color
align = rs.align(align_to)

# 깊이 프레임의 프로파일 가져오기
depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
intrinsics = depth_profile.get_intrinsics()

# RANSAC 설정
max_trials = 100
residual_threshold = 0.05
sampling_ratio = 0.1

# 캘리브레이션 데이터 불러오기
with open('calibration_data_s5.pkl', 'rb') as f:
    calibration_data = pickle.load(f)

camera_matrix = calibration_data['camera_matrix']
dist_coeffs = calibration_data['dist_coeffs']
rvec = calibration_data['rvec']
tvec = calibration_data['tvec']

cv2.namedWindow('Depth Projection', cv2.WINDOW_NORMAL)
cv2.setWindowProperty('Depth Projection', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# 시리얼 포트 설정 (윈도우에서는 COM 포트, 리눅스에서는 /dev/ttyACM0 등의 형태)
ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)

pitch = 66
stop_thread = False
color_mode = 1
execute_flag = False  # 처음에는 실행되지 않도록 설정

def read_serial():
    global pitch
    while not stop_thread:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            try:
                if "Pitch:" in line:
                    parts = line.split("Pitch:")[1]
                    pitch_part = parts.split(',')[0].strip()
                    pitch = float(pitch_part)
            except (ValueError, IndexError):
                pass
        time.sleep(0.01)

def RANSAC_code(pitch, color_mode):
    frames = pipeline.wait_for_frames()
    aligned_frame = align.process(frames)
    depth_frame = aligned_frame.get_depth_frame()
    if not depth_frame:
        return
    
    start_time = time.time()

    depth_image = np.asanyarray(depth_frame.get_data())
    height, width = depth_image.shape
    x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
    x_indices = x_indices.flatten()
    y_indices = y_indices.flatten()
    depth_values = depth_image.flatten()
    valid_indices = (depth_values > 0) & (depth_values < 16000)
    x_indices = x_indices[valid_indices]
    y_indices = y_indices[valid_indices]
    depth_values = depth_values[valid_indices] * depth_scale

    points_3d = np.column_stack((
        (x_indices - (intrinsics.ppx*2)) / (intrinsics.fx*2) * depth_values,
        (y_indices - (intrinsics.ppy*2)) / (intrinsics.fy*2) * depth_values,
        depth_values
    ))

    try:
        sampled_points = random_sample(points_3d, sampling_ratio)
        ransac = RANSACRegressor(max_trials=max_trials, residual_threshold=residual_threshold)
        ransac.fit(sampled_points[:, :2], sampled_points[:, 2])
        inlier_mask = ransac.inlier_mask_
        outlier_mask = np.logical_not(inlier_mask)

        a, b = ransac.estimator_.coef_
        d = ransac.estimator_.intercept_

        plane_distances = np.abs(a * sampled_points[outlier_mask, 0] + 
                                 b * sampled_points[outlier_mask, 1] - 
                                 sampled_points[outlier_mask, 2] + d) / np.sqrt(a**2 + b**2 + 1)

        distance_threshold = 0.15
        filtered_outlier_mask = plane_distances < distance_threshold
        filtered_points_3d = sampled_points[outlier_mask][filtered_outlier_mask]
    except Exception as e:
        print(f"RANSAC 에러 발생: {e}")
        return

    projected_image_points = project_points_onto_image(filtered_points_3d, camera_matrix, dist_coeffs, rvec, tvec)
    pixel_move = 28

    filtered_depth_image = np.zeros((240, 424), dtype=np.uint16)
    for i, point in enumerate(projected_image_points):
        x, y = int(point[0][0]), int(point[0][1])
        if 0 <= x < 424 and 0 <= y + pixel_move < 240:
            filtered_depth_image[y + pixel_move, x] = int(filtered_points_3d[i, 2] * 1000)

    if color_mode == 0:
        color_background = cv2.applyColorMap(cv2.convertScaleAbs(filtered_depth_image, alpha=0.182, beta=-54.6), cv2.COLORMAP_RAINBOW)
    elif color_mode == 1:
        color_background = np.full((240, 424, 3), (0, 165, 255), dtype=np.uint8)
    elif color_mode == 2:
        color_background = np.full((240, 424, 3), (0, 0, 255), dtype=np.uint8)
    elif color_mode == 3:
        color_background = np.full((240, 424, 3), (0, 255, 0), dtype=np.uint8)
    elif color_mode == 4:
        color_background = np.full((240, 424, 3), (255, 0, 0), dtype=np.uint8)
    elif color_mode == 5:
        color_background = np.zeros((240, 424, 3), dtype=np.uint8)
        color_background[filtered_depth_image > 2000] = [0, 255, 0]
        color_background[filtered_depth_image <= 2000] = [0, 0, 255]

    black_mask = (filtered_depth_image == 0) | (filtered_depth_image >= 4000)
    color_background[black_mask] = [0, 0, 0]

    gradient = apply_morphological_operations_RANSAC(color_background)
    gradient = get_bottom_contours(gradient)
    last_time = time.time() - start_time

    cv2.putText(gradient, f'Pitch: {pitch:.2f}', (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    cv2.putText(gradient, f'RANSAC', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    cv2.putText(gradient, f'Delay(Jetson) {last_time:.2f}', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    if color_mode == 0:
        cv2.putText(gradient, f'Rainbow', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    elif color_mode == 1:
        cv2.putText(gradient, f'YELLOW', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    elif color_mode == 2:
        cv2.putText(gradient, f'RED', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    elif color_mode == 3:
        cv2.putText(gradient, f'GREEN', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    elif color_mode == 4:
        cv2.putText(gradient, f'BLUE', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    elif color_mode == 5:
        cv2.putText(gradient, f'BANBAN', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    gpu_projection = cv2.cuda_GpuMat()
    gpu_projection.upload(gradient)

    resized_projection = cv2.cuda.resize(gpu_projection, (1280, 720))

    result = resized_projection.download()

    cv2.imshow("Depth Projection", result)

def CANNY_code(pitch, color_mode):
    frames = pipeline.wait_for_frames()
    aligned_frames = align.process(frames)
    depth_frame = aligned_frames.get_depth_frame()
    if not depth_frame:
        return
    
    start_time = time.time()

    depth_image = np.asanyarray(depth_frame.get_data())
    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.0455, beta=-54.6), cv2.COLORMAP_BONE)
    depth_real_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.31875, beta=-765), cv2.COLORMAP_RAINBOW)
    if color_mode == 6:
        depth_real_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.0455, beta=-54.6), cv2.COLORMAP_RAINBOW)

    gpu_depth = cv2.cuda_GpuMat()
    gpu_depth.upload(depth_colormap)

    depth_colormap2 = cv2.cuda.bilateralFilter(gpu_depth, -1, 80, 5)
    depth_colormap22 = depth_colormap2.download()

    edges2 = cv2.Canny(depth_colormap22, 4, 6)
    color_edges2 = cv2.bitwise_and(depth_real_colormap, depth_real_colormap, mask=edges2)

    y_indices, x_indices = np.where(edges2)

    num_pixels = len(y_indices)
    sampling_interval = 2

    depth_values = np.asarray([depth_frame.get_distance(x, y) for x, y in zip(x_indices, y_indices)])
    valid_indices = (depth_values > 0) & (depth_values < 30000)
    x_indices = x_indices[valid_indices]
    y_indices = y_indices[valid_indices]
    depth_values = depth_values[valid_indices]

    sampled_indices = np.arange(0, len(depth_values), sampling_interval)
    x_indices = x_indices[sampled_indices]
    y_indices = y_indices[sampled_indices]
    depth_values = depth_values[sampled_indices]

    points_3d = np.column_stack((
        (x_indices - (intrinsics.ppx*2)) / (intrinsics.fx*2) * depth_values,
        (y_indices - (intrinsics.ppy*2)) / (intrinsics.fy*2) * depth_values,
        depth_values
    ))

    if color_mode == 0 or color_mode == 6:
        colors = color_edges2[y_indices, x_indices]
    elif color_mode == 1:
        colors = np.full((points_3d.shape[0], 3), (0, 165, 255), dtype=np.uint8)
    elif color_mode == 2:
        colors = np.full((points_3d.shape[0], 3), (0, 0, 255), dtype=np.uint8)
    elif color_mode == 3:
        colors = np.full((points_3d.shape[0], 3), (0, 255, 0), dtype=np.uint8)
    elif color_mode == 4:
        colors = np.full((points_3d.shape[0], 3), (255, 0, 0), dtype=np.uint8)
    elif color_mode == 5:
        colors = np.zeros((points_3d.shape[0], 3), dtype=np.uint8)
        colors[depth_values > 0.615] = [0, 255, 0]
        colors[depth_values <= 0.615] = [0, 0, 255]

    if points_3d.size:
        pixel_move = 0

        projected_image_points = project_points_onto_image(points_3d, camera_matrix, dist_coeffs, rvec, tvec)
        depth_projection_image = np.zeros((240, 424, 3), dtype=np.uint8)
        for i, point in enumerate(projected_image_points):
            x, y = int(point[0][0]), int(point[0][1])
            if 0 <= x < 424 and 0 <= y + pixel_move < 240:
                depth_projection_image[y + pixel_move, x] = colors[i]

        gradient = apply_morphological_operations_CANNY(depth_projection_image)

        last_time = time.time() - start_time

        cv2.putText(gradient, f'Pitch: {pitch:.2f}', (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.putText(gradient, f'Edge', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.putText(gradient, f'Delay(Jetson) {last_time:.2f}', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        if color_mode == 0:
            cv2.putText(gradient, f'Rainbow 1', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 1:
            cv2.putText(gradient, f'YELLOW', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 2:
            cv2.putText(gradient, f'RED', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 3:
            cv2.putText(gradient, f'GREEN', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 4:
            cv2.putText(gradient, f'BLUE', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 5:
            cv2.putText(gradient, f'BANBAN', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        elif color_mode == 6:
            cv2.putText(gradient, f'Rainbow 2', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        gpu_projection = cv2.cuda_GpuMat()
        gpu_projection.upload(gradient)

        resized_projection = cv2.cuda.resize(gpu_projection, (1280, 720))

        result = resized_projection.download()

        cv2.imshow("Depth Projection", result)

serial_thread = threading.Thread(target=read_serial)
serial_thread.start()

try:
    while True:
        if execute_flag:  # 코드 실행 여부를 확인
            if pitch < 1:
                CANNY_code(pitch, color_mode)
            else:
                RANSAC_code(pitch, color_mode)
        else:  # 대기 화면 출력
            blank_image = np.zeros((720, 1280, 3), np.uint8)
            cv2.putText(blank_image, "Sleeping... zzz", (int(blank_image.shape[1] / 2) - 200, int(blank_image.shape[0] / 2)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("Depth Projection", blank_image)
            time.sleep(0.1)  # CPU 부하를 줄이기 위해 대기 모드에서는 100ms sleep

        key = cv2.waitKey(1)

        if key == ord('w'):  # w 키를 누르면 실행 모드/대기 모드 전환
            execute_flag = not execute_flag

        if execute_flag:  # 실행 중일 때만 색상 모드 변경 가능
            if key == ord('1'):
                color_mode = 0
            elif key == ord('2'):
                color_mode = 1
            elif key == ord('3'):
                color_mode = 2
            elif key == ord('4'):
                color_mode = 3
            elif key == ord('5'):
                color_mode = 4
            elif key == ord('6'):
                color_mode = 5
            elif key == ord('7'):
                color_mode = 6

        if key == 27 or key == ord('q'):  # ESC 또는 'q' 키를 누르면 종료
            break
finally:
    stop_thread = True
    serial_thread.join()
    pipeline.stop()
    cv2.destroyAllWindows()
    ser.close()
