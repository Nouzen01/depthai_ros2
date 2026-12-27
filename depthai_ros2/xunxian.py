import cv2
import numpy as np
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64,Header
from geometry_msgs.msg import  Point
from rclpy.qos import QoSProfile, QoSHistoryPolicy

class LineDetector(Node):
    def __init__(self):
        super().__init__('line_detector')
        # 创建发布者
        self.center_pub = self.create_publisher(Point, 'zzjnp', 10)
        self.pub3 = self.create_publisher(Float64, 'pose_yaw', 10)
        
        # 创建订阅者
        self.task_mode = 1 # 默认设置为任务模式1
        
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.cap = cv2.VideoCapture(0)  # 直接初始化摄像头
        # 设置摄像头分辨率为640x480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.center_point=Point(x=0.0,y=0.0,z=0.0)
        # 创建定时器，定期执行主要逻辑
        self.timer = self.create_timer(0.05, self.process_frame)
        self.get_logger().info('Line detector started with mode: {}'.format(self.task_mode))

    def vs_tf_callback(self, msg):
        new_mode = int(msg.data)
        if new_mode != self.task_mode:
            self.task_mode = new_mode
            self.get_logger().info('Mode changed to: {}'.format(self.task_mode))
        
    def process_frame(self):
        """定时处理帧的方法，替代原来的循环"""
        last_published_timestamp = None
        current_timestamp = None
        ret, frame = self.cap.read()
        angle = 0
        if not ret:
            self.get_logger().error('Failed to capture frame')
            return
        
        # 如果是模式2,只显示摄像头画面
        if self.task_mode == 2:
            #cv2.imshow('Frame', frame)
            cv2.waitKey(1)
            return
            
        # 以下是模式1的检测逻辑
        height, width = frame.shape[:2]
        center_x, center_y = width // 2, height // 2
        inner_radius = 120
        outer_radius = 125
        
        # 转换为灰度图并二值化
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        
        # 进行腐蚀和膨胀
        kernel = np.ones((7,7), np.uint8)
        binary = cv2.erode(binary, kernel, iterations=1)
        binary = cv2.dilate(binary, kernel, iterations=1)
        
        # 画两个圆
        cv2.circle(frame, (center_x, center_y), inner_radius, (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), outer_radius, (255, 0, 0), 2)
        
        # 检测圆环区域内的黑色点
        top_point = None
        min_y = float('inf')  # 在OpenCV坐标系中，越往上y值越小
        
        # 扫描整个上半圆
        for x_screen in range(center_x - outer_radius, center_x + outer_radius + 1):
            for y_screen in range(max(0, center_y - outer_radius), center_y + 1):  # 确保不超出图像边界
                # 计算点到圆心的距离
                dx = x_screen - center_x
                dy = y_screen - center_y
                distance = math.sqrt(dx*dx + dy*dy)
                
                # 检查点是否在两个圆之间
                if inner_radius <= distance <= outer_radius:
                    if 0 <= x_screen < width and 0 <= y_screen < height:
                        if binary[y_screen, x_screen] == 255:  # 如果是黑色点
                            # 找最上方的点(在原始坐标系中是y最小的点)
                            if y_screen < min_y or top_point is None:
                                current_timestamp = rclpy.clock.Clock().now()
                                min_y = y_screen
                                top_point = (x_screen, y_screen)  # 存储原始OpenCV坐标系下的坐标

        if top_point is not None and self.task_mode == 1:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            
            # 计算相对于中心点的偏移
            dx = top_point[0] - center_x
            dy = center_y - top_point[1]  # 在OpenCV坐标系中，y向下为正，所以需要反转
            
            # 计算角度 - 保持原有逻辑的角度计算方式
            angle = math.degrees(math.atan2(dx, dy))
            angle = 0.00 if angle == -0 else angle
            
            # 发布原始像素坐标
            self.center_point = Point(
                x=float(top_point[0]),  # OpenCV x坐标
                y=float(top_point[1]),  # OpenCV y坐标
                z=0.0
            )
            
            msg3 = Float64(data=float(angle))
        else:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            
            # 未检测到点时，所有值置为0
            self.center_point = Point(x=320.0, y=240.0, z=0.0)
            msg3 = Float64(data=0.0)
                    
        if last_published_timestamp is None or current_timestamp > last_published_timestamp:
            self.center_pub.publish(self.center_point)
            self.pub3.publish(msg3)
            last_published_timestamp = current_timestamp
            
        # 画出检测线
        if top_point is not None:
            cv2.line(frame, (center_x, center_y), top_point, (0, 255, 255), 2)
            
        # 画出竖直参考线
        cv2.line(frame, (center_x, center_y), (center_x, center_y - 100), (255, 0, 0), 2)
        
        # 显示角度和坐标（显示原始OpenCV坐标系下的坐标）
        if top_point is not None:
            cv2.putText(frame, f"angle: {angle:.1f}", (10, 30),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"point: ({top_point[0]}, {top_point[1]})", (10, 70),
                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 标记检测点
        if top_point is not None:
            cv2.circle(frame, top_point, 5, (0, 0, 255), -1)
        
        # 显示结果
        cv2.imshow('Frame', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    line_detector = LineDetector()
    rclpy.spin(line_detector)
    
    if line_detector.cap is not None:
        line_detector.cap.release()
    cv2.destroyAllWindows()
    line_detector.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
