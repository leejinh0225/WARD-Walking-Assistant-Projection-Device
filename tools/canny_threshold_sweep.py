import pyrealsense2 as rs
import cv2
import numpy as np

import os

# No spatial filter verson
# 16 : 9 resoultion

# 파이프라인 설정
pipeline = rs.pipeline()
config = rs.config()

# D435i 카메라 설정
config.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 60)

# 파이프라인 시작
pipeline.start(config)

threshold1 = 0
threshold2 = 0

save_dir = "C:/Users/Jinhyeong/OneDrive - 충북과학고등학교/바탕 화면/Python/45thval/threshold_test"

try:
    while True:
        if threshold2 > 255:
            break
        # 깊이 프레임 받기
        frames = pipeline.wait_for_frames()
        depth_frame = frames.get_depth_frame()
        
        # 구멍 채움 필터 설정 (0~2)
        hole_filling = rs.hole_filling_filter(2)
        filled_frame = hole_filling.process(depth_frame)

        # 깊이 프레임 데이터를 NumPy 배열로 변환
        depth_image = np.asanyarray(filled_frame.get_data())

        # 컬러맵 적용
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.182, beta=-54.6), cv2.COLORMAP_RAINBOW)

        # Canny 윤곽선 검출
        edges = cv2.Canny(depth_colormap, threshold1, threshold2)

        # 윤곽선 표현
        color_edges = cv2.bitwise_and(depth_colormap, depth_colormap, mask=edges)

        filename = f'ttest {threshold1}_{threshold2}.jpg'

        cv2.imwrite(filename, color_edges)

        print(threshold1, threshold2)

        cv2.imshow("edges", color_edges)

        if threshold1 < threshold2:
            threshold1 += 10
        else:
            threshold2 += 10
            threshold1 = 0


        # 키 입력 처리 (q를 누르면 종료)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

except Exception as e:
    print(e)
    pipeline.stop()

# 파이프라인 종료
pipeline.stop()

# 모든 창 닫기
cv2.destroyAllWindows()
