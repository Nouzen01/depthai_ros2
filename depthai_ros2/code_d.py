#!/usr/bin/env python3

import cv2
import numpy as np
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Header
from geometry_msgs.msg import Point
from rclpy.qos import QoSProfile, QoSHistoryPolicy
from pyzbar import pyzbar  # 用于二维码识别

class QRCodeDetector(Node):
    def __init__(self):
        super().__init__('qr_code_detector')
        # 创建发布者 (保持原有结构)
        self.center_pub = self.create_publisher(Point, 'zzjnp', 10)
        self.pub3 = self.create_publisher(Float64, 'pose_yaw', 10)
        
        # 创建订阅者
        self.task_mode = 1  # 默认设置为任务模式1
        
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        
        # 初始化摄像头
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.center_point = Point(x=0.0, y=0.0, z=0.0)
        
        # 创建定时器
        self.timer = self.create_timer(0.05, self.process_frame)
        self.get_logger().info('QR Code detector started with mode: {}'.format(self.task_mode))

    def vs_tf_callback(self, msg):
        new_mode = int(msg.data)
        if new_mode != self.task_mode:
            self.task_mode = new_mode
            self.get_logger().info('Mode changed to: {}'.format(self.task_mode))
        
    def process_frame(self):
        """处理帧并检测二维码"""
        ret, frame = self.cap.read()
        angle = 0
        
        if not ret:
            self.get_logger().error('Failed to capture frame')
            return
        
        # 如果是模式2,只显示摄像头画面
        if self.task_mode == 2:
            cv2.imshow('Frame', frame)
            cv2.waitKey(1)
            return
            
        # 模式1的二维码检测逻辑
        height, width = frame.shape[:2]
        center_x, center_y = width // 2, height // 2
        
        # 转换为灰度图用于二维码检测
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 检测二维码
        qr_codes = pyzbar.decode(gray)
        
        # 初始化中心点
        qr_center = None
        
        if len(qr_codes) > 0 and self.task_mode == 1:
            # 取第一个检测到的二维码
            qr = qr_codes[0]
            
            # 获取二维码的边界框坐标
            (x, y, w, h) = qr.rect
            
            # 计算二维码中心点
            qr_center_x = x + w // 2
            qr_center_y = y + h // 2
            qr_center = (qr_center_x, qr_center_y)
            
            # 计算相对于图像中心的偏移
            dx = qr_center_x - center_x
            dy = center_y - qr_center_y  # OpenCV坐标系y向下为正，所以需要反转
            
            # 计算角度 (保持原有逻辑)
            angle = math.degrees(math.atan2(dx, dy))
            angle = 0.00 if angle == -0 else angle
            
            # 发布二维码中心点坐标
            self.center_point = Point(
                x=float(qr_center_x),  # OpenCV x坐标
                y=float(qr_center_y),  # OpenCV y坐标
                z=0.0
            )
            
            msg3 = Float64(data=float(angle))
            
            # 在图像上绘制二维码边界和中心点
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.circle(frame, qr_center, 5, (0, 0, 255), -1)
            cv2.line(frame, (center_x, center_y), qr_center, (0, 255, 255), 2)
            
            # 解码二维码数据
            qr_data = qr.data.decode("utf-8")
            cv2.putText(frame, f"Data: {qr_data}", (x, y - 10), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            # 未检测到二维码时，所有值置为0
            self.center_point = Point(x=320.0, y=240.0, z=0.0)
            msg3 = Float64(data=0.0)
                    
        self.center_pub.publish(self.center_point)
        self.pub3.publish(msg3)
            
        # 显示角度和坐标
        if qr_center is not None:
            cv2.putText(frame, f"angle: {angle:.1f}", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"center: ({qr_center[0]}, {qr_center[1]})", (10, 70),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 显示图像中心参考线
        cv2.line(frame, (center_x, center_y), (center_x, center_y - 100), (255, 0, 0), 2)
        
        # 显示结果
        cv2.imshow('Frame', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    qr_detector = QRCodeDetector()
    try:
        rclpy.spin(qr_detector)
    except KeyboardInterrupt:
        pass
    finally:
        if qr_detector.cap is not None:
            qr_detector.cap.release()
        cv2.destroyAllWindows()
        qr_detector.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()