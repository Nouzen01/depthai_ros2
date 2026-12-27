#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import cv2
import numpy as np


class GreenDetectionNode(Node):
    def __init__(self):
        super().__init__('green_detection_node')
        
        # 创建发布者，发布Float64消息到"zhibao"话题
        self.publisher = self.create_publisher(Float64, 'zhibao', 10)
        
        # 初始化摄像头
        self.cap = cv2.VideoCapture(2)
        # 设置摄像头分辨率为640x480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # HSV参数固定值
        self.h_min, self.h_max = 16, 80
        self.s_min, self.s_max = 20, 255
        self.v_min, self.v_max = 100, 255
        
        # 定义绿色HSV范围
        self.lower_green = np.array([self.h_min, self.s_min, self.v_min])
        self.upper_green = np.array([self.h_max, self.s_max, self.v_max])
        
        # 定义形态学操作的kernel
        self.kernel = np.ones((3,3), np.uint8)
        
        # 创建定时器，每50ms执行一次图像处理（约20Hz）
        self.timer = self.create_timer(0.05, self.process_frame)
        
        self.get_logger().info('绿色检测节点已启动，发布话题：zhibao')

    def process_frame(self):
        # 读取摄像头画面
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn("无法读取摄像头")
            return
        
        # 确保画面大小为640x480
        frame = cv2.resize(frame, (640, 480))
        
        # 计算9宫格中间区域的坐标
        # 每个格子大小: 640/3 ≈ 213, 480/3 = 160
        grid_width = 640 // 3  # 213
        grid_height = 480 // 3  # 160
        
        # 中间区域坐标 (从第2行第2列开始)
        x1 = grid_width  # 213
        y1 = grid_height  # 160
        x2 = 2 * grid_width  # 426
        y2 = 2 * grid_height  # 320
        
        # 提取中间区域
        center_region = frame[y1:y2, x1:x2]
        
        # 转换为HSV颜色空间
        hsv = cv2.cvtColor(center_region, cv2.COLOR_BGR2HSV)
        
        # 创建绿色掩码
        mask_green = cv2.inRange(hsv, self.lower_green, self.upper_green)
        
        # 形态学操作：腐蚀膨胀、开闭运算
        # 1. 腐蚀操作：去除噪声
        mask_green = cv2.erode(mask_green, self.kernel, iterations=1)
        # 2. 膨胀操作：连接断开的区域
        mask_green = cv2.dilate(mask_green, self.kernel, iterations=1)
        # 3. 开运算：先腐蚀后膨胀，去除小噪声
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, self.kernel)
        # 4. 闭运算：先膨胀后腐蚀，填补空洞
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, self.kernel)
        
        # 计算绿色像素的面积
        green_area = cv2.countNonZero(mask_green)
        
        # 创建Float64消息
        msg = Float64()
        
        # 如果绿色面积大于20000，发布1.0，否则发布0.0
        if green_area > 20000:
            msg.data = 1.0
            self.get_logger().info(f'检测到绿色，面积: {green_area}, 发布: 1.0')
        else:
            msg.data = 0.0
            self.get_logger().info(f'未检测到绿色，面积: {green_area}, 发布: 0.0')
        
        # 发布消息
        self.publisher.publish(msg)
        
        # 可视化处理（可选，用于调试）
        display_frame = frame.copy()
        # 画垂直线
        cv2.line(display_frame, (grid_width, 0), (grid_width, 480), (255, 255, 255), 1)
        cv2.line(display_frame, (2*grid_width, 0), (2*grid_width, 480), (255, 255, 255), 1)
        # 画水平线
        cv2.line(display_frame, (0, grid_height), (640, grid_height), (255, 255, 255), 1)
        cv2.line(display_frame, (0, 2*grid_height), (640, 2*grid_height), (255, 255, 255), 1)
        # 高亮中间区域
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 显示绿色区域面积
        cv2.putText(display_frame, f"Green Area: {green_area}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(display_frame, f"HSV Range: H({self.h_min}-{self.h_max}) S({self.s_min}-{self.s_max}) V({self.v_min}-{self.v_max})",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # 显示画面
        cv2.imshow('Camera Feed', display_frame)
        cv2.imshow('Center Region', center_region)
        cv2.imshow('Green Mask', mask_green)
        
        # 按ESC键退出
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC键
            self.destroy_node()
            rclpy.shutdown()

    def destroy_node(self):
        # 释放摄像头资源
        if hasattr(self, 'cap'):
            self.cap.release()
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = GreenDetectionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()