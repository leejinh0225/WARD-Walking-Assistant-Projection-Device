# calibration.py
import pyrealsense2 as rs
import cv2
import numpy as np
import pickle

# [WASD] 측정 위치 이동
# [IJKL] 빠르게 이동
# [Enter] 점 측정
# [Z] 점 기록 삭제
# [Q] 종료

# RealSense 파이프라인 설정
pipeline = rs.pipeline()
config = rs.config()
# [수정] 원래 320×240이었다. 실행 코드(src/ward_main.py)는 320×240 내부 파라미터에 2를 곱해
# 640×480 기준으로 역투영하므로, 캘리브레이션도 같은 좌표 규약으로 측정하도록 640×480으로 맞춘다.
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # 컬러 스트림 추가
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
intrinsics = depth_profile.get_intrinsics()  # 깊이 카메라의 내재값 가져오기

# 2차원 좌표 리스트 (미리 제공된 좌표)
image_points = [(50, 50), (50, 100), (50, 150), (50, 200),
                (100, 50), (100, 100), (100, 150), (100, 200),
                (150, 50), (150, 100), (150, 150), (150, 200),
                (200, 50), (200, 100), (200, 150), (200, 200),
                (250, 50), (250, 100), (250, 150), (250, 200),
                (300, 50), (300, 100), (300, 150), (300, 200),
                (350, 50), (350, 100), (350, 150), (350, 200),
                (400, 50), (400, 100), (400, 150), (400, 200)]

points = []  # 흰 점의 좌표와 깊이 값 리스트
red_point = [320, 240]  # 붉은 점의 초기 좌표 (이미지 중앙)

def draw_image(frame):
    global image
    image = frame.copy()
    for point in points:
        cv2.circle(image, point[:2], 1, (255, 255, 255), -1)  # 흰 점 크기를 1로 변경
    cv2.line(image, (red_point[0] - 5, red_point[1]), (red_point[0] + 5, red_point[1]), (0, 0, 255), 1)
    cv2.line(image, (red_point[0], red_point[1] - 5), (red_point[0], red_point[1] + 5), (0, 0, 255), 1)
    for i, point in enumerate(points):
        cv2.putText(image, f'Point {i+1}: ({point[0]}, {point[1]}, {point[2]:.2f}m)', (5, 15 + i*10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.2, (255, 255, 255), 1, cv2.LINE_AA)
    return image

def calibrate_camera(object_points, image_points):
    object_points = np.array(object_points, dtype=np.float32)
    image_points = np.array(image_points, dtype=np.float32)
    image_size = (424, 240)
    
    camera_matrix = np.array([[300, 0, image_size[0]/2],
                              [0, 300, image_size[1]/2],
                              [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((5,), dtype=np.float64)
    
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        [object_points], [image_points], image_size, camera_matrix, dist_coeffs,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS
    )
    
    return camera_matrix, dist_coeffs, rvecs[0], tvecs[0]

# 전체화면 창 생성
cv2.namedWindow("Projector Output", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Projector Output", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.08), cv2.COLORMAP_JET)
       # cv2.imshow("depth", depth_colormap)

        combined_image = cv2.addWeighted(color_image, 0.6, depth_colormap, 0.4, 0)  # 컬러 프레임과 깊이 맵을 합성

        draw_image(combined_image)
        cv2.imshow("Projector Output", image)

        key = cv2.waitKey(1) & 0xFF
        
        if key == 27:  # ESC 키 코드
            break
        elif key == ord('q'):
            break
        elif key == ord('z'):
            if points:
                points.pop()
            draw_image(combined_image)
        elif key == ord('\r') or key == ord('\n'):  # Enter 키 코드
            depth_value = depth_frame.get_distance(red_point[0], red_point[1])
            depth_point = rs.rs2_deproject_pixel_to_point(intrinsics, [red_point[0], red_point[1]], depth_value)
            points.append((red_point[0], red_point[1], depth_value, depth_point))
            draw_image(combined_image)
        elif key == ord('w'):  # 위쪽 이동
            red_point[1] = max(0, red_point[1] - 1)  # 1 픽셀 단위로 이동
            draw_image(combined_image)
        elif key == ord('s'):  # 아래쪽 이동
            red_point[1] = min(479, red_point[1] + 1)  # 1 픽셀 단위로 이동
            draw_image(combined_image)
        elif key == ord('a'):  # 왼쪽 이동
            red_point[0] = max(0, red_point[0] - 1)  # 1 픽셀 단위로 이동
            draw_image(combined_image)
        elif key == ord('d'):  # 오른쪽 이동
            red_point[0] = min(847, red_point[0] + 1)  # 1 픽셀 단위로 이동
            draw_image(combined_image)
        elif key == ord('i'):  # 위쪽 이동 (10 픽셀 단위)
            red_point[1] = max(0, red_point[1] - 10)
            draw_image(combined_image)
        elif key == ord('k'):  # 아래쪽 이동 (10 픽셀 단위)
            red_point[1] = min(479, red_point[1] + 10)
            draw_image(combined_image)
        elif key == ord('j'):  # 왼쪽 이동 (10 픽셀 단위)
            red_point[0] = max(0, red_point[0] - 10)
            draw_image(combined_image)
        elif key == ord('l'):  # 오른쪽 이동 (10 픽셀 단위)
            red_point[0] = min(847, red_point[0] + 10)
            draw_image(combined_image)
    
    # 기록한 모든 흰 점의 좌표와 깊이 값 출력
    for point in points:
        print(f"Pixel: ({point[0]}, {point[1]}), Depth: {point[2]} meters, Real-world: {point[3]}")

    # 실세계 3차원 좌표와 2차원 좌표 매칭
    object_points = [point[3] for point in points]  # 실세계 3D 좌표
    camera_matrix, dist_coeffs, rvec, tvec = calibrate_camera(object_points, image_points[:len(points)])

    # 결과 저장
    calibration_data = {
        'camera_matrix': camera_matrix,
        'dist_coeffs': dist_coeffs,
        'rvec': rvec,
        'tvec': tvec
    }

    with open('calibration_data_s22222.pkl', 'wb') as f:
        pickle.dump(calibration_data, f)

finally:
    # 파이프라인 정지
    pipeline.stop()
    # 창 닫기
    cv2.destroyAllWindows()
