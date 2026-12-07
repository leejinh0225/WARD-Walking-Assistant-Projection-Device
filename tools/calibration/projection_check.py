# depth_projection.py
import pyrealsense2 as rs
import cv2
import numpy as np
import pickle

# RealSense 파이프라인 설정
pipeline = rs.pipeline()
config = rs.config()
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

# 캘리브레이션 데이터 불러오기
with open('calibration_data_s5.pkl', 'rb') as f:
    calibration_data = pickle.load(f)

camera_matrix = calibration_data['camera_matrix']
dist_coeffs = calibration_data['dist_coeffs']
rvec = calibration_data['rvec']
tvec = calibration_data['tvec']

def project_points_onto_image(object_points, camera_matrix, dist_coeffs, rvec, tvec):
    image_points, _ = cv2.projectPoints(np.array(object_points), rvec, tvec, camera_matrix, dist_coeffs)
    return image_points

# 전체화면 창 생성
cv2.namedWindow("Depth Projection", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Depth Projection", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# 실시간 투영을 위한 반복문 시작
try:
    while True:
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        if not depth_frame:
            continue

        depth_image = np.asanyarray(depth_frame.get_data())
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.069, beta=-20.7), cv2.COLORMAP_JET)

        # depth_frame의 모든 점을 실세계 3D 좌표로 변환하고, 컬러 값을 저장
        step = 1  # 샘플링 간격 (step)
        points_3d = []
        colors = []
        for y in range(0, depth_image.shape[0], step):
            for x in range(0, depth_image.shape[1], step):
                depth_value = depth_frame.get_distance(x, y)
                if depth_value > 0 and depth_value < 3:
                    point_3d = rs.rs2_deproject_pixel_to_point(intrinsics, [x, y], depth_value)
                    points_3d.append(point_3d)
                    colors.append(depth_colormap[y, x])

        # 실세계 3차원 좌표를 2차원 이미지로 투영
        projected_image_points = project_points_onto_image(points_3d, camera_matrix, dist_coeffs, rvec, tvec)

        # 투영된 2D 이미지 위에 BGR 값을 저장
        depth_projection_image = np.zeros((240, 424, 3), dtype=np.uint8)
        for i, point in enumerate(projected_image_points):
            x, y = int(point[0][0]), int(point[0][1])
            if 0 <= x < 424 and 0 <= y < 240:
                depth_projection_image[y, x] = colors[i]

        cv2.imshow("Depth Projection", depth_projection_image)
        
        key = cv2.waitKey(1)
        if key == 27 or key == ord('q'):  # ESC 또는 'q' 키를 누르면 종료
            break

finally:
    # 파이프라인 정지
    pipeline.stop()
    # 창 닫기
    cv2.destroyAllWindows()
