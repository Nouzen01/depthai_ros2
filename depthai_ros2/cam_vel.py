import cv2
import numpy as np
import time

# PID控制器类
class PIDController:
    def __init__(self, kp, ki, kd, max_speed=None, min_speed=None):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_speed = max_speed
        self.min_speed = min_speed
        self.previous_error = 0
        self.integral = 0

    def compute(self, error):
        self.integral += error
        derivative = error - self.previous_error
        self.previous_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        # 限制输出速度
        if self.max_speed is not None and output > self.max_speed:
            output = self.max_speed
        elif self.min_speed is not None and output < self.min_speed:
            output = self.min_speed
        return output

# 初始化摄像头
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

# PID参数（根据实际情况调整）
kp = 0.5
ki = 0.0
kd = 0.1

# 最大速度限制
max_speed = 1.0  # m/s
min_speed = -1.0  # m/s

pid_controller_x = PIDController(kp, ki, kd, max_speed, min_speed)
pid_controller_y = PIDController(kp, ki, kd, max_speed, min_speed)

lower_blue = np.array([110, 50, 50])
upper_blue = np.array([130, 255, 255])

# 主循环
while True:
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头帧")
        break

    # 获取图像尺寸并计算中心点
    image_height, image_width = frame.shape[:2]
    image_center = (image_width // 2, image_height // 2)

    # 转换为HSV颜色空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 创建蓝色掩膜
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # 形态学操作：去除噪声
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    # 查找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 初始化速度偏移量
    control_signal_x = 0
    control_signal_y = 0
    # 遍历轮廓
    for contour in contours:
        # 计算轮廓的面积，过滤掉太小的轮廓
        area = cv2.contourArea(contour)
        if area < 500:
            continue

        # 拐点检测
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True)

        # 如果检测到四个拐点，则认为是矩形
        if len(approx) == 4:
            # 计算轮廓的外接矩形
            x, y, w, h = cv2.boundingRect(approx)

            # 绘制矩形框
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # 计算目标中心点
            target_center = (x + w // 2, y + h // 2)

            # 在图像上绘制目标中心点
            cv2.circle(frame, target_center, 5, (0, 0, 255), -1)

            # 计算误差，左正右负，上正下负，并归一化到[-1, 1]
            error_x = (image_center[0] - target_center[0]) / (image_width / 2)
            error_y = (image_center[1] - target_center[1]) / (image_height / 2)

            # 使用PID控制器计算控制信号
            control_signal_x = pid_controller_x.compute(error_x)
            control_signal_y = pid_controller_y.compute(error_y)

            # 限制控制信号在最大速度范围内
            control_signal_x = -max(min(control_signal_x, max_speed), min_speed)
            control_signal_y = max(min(control_signal_y, max_speed), min_speed)

            print(f"速度偏移量: x = {control_signal_x:.2f} m/s, y = {control_signal_y:.2f} m/s")
            # 只处理第一个符合条件的目标
            break
    # 在图像上绘制中心点
    cv2.circle(frame, image_center, 5, (255, 0, 0), -1)
    cv2.imshow("Frame", frame)
    # 按下ESC键退出
    if cv2.waitKey(1) & 0xFF == 27:
        break
# 释放资源
cap.release()
cv2.destroyAllWindows()