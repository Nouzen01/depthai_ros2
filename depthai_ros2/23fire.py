import cv2
import numpy as np
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64,Header
from rclpy.qos import QoSProfile, QoSHistoryPolicy
from geometry_msgs.msg import  Point

class LineDetector(Node):
    def __init__(self):
        super().__init__('line_detector')
        # 创建发布者
        self.pub1 = self.create_publisher(Float64, 'pose_x', 10)
        self.pub2 = self.create_publisher(Float64, 'pose_y', 10)
        self.center_pub = self.create_publisher(Point, 'pose_xy', 10)
        # 创建订阅者
        self.task_mode = 1  # 默认设置为任务模式2
        
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.cap = cv2.VideoCapture(0)  # 直接初始化摄像头
        # 设置摄像头分辨率为640x480
        self.center_point=Point(x=0.0,y=0.0,z=0.0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # 创建定时器，定期执行主要逻辑
        self.timer = self.create_timer(0.05, self.process_frame)
        self.get_logger().info('Line detector started with mode: {}'.format(self.task_mode))

    def vs_tf_callback(self, msg):
        new_mode = int(msg.data)
        if new_mode != self.task_mode:
            self.task_mode = new_mode
            self.get_logger().info('Mode changed to: {}'.format(self.task_mode))
        
    def process_frame(self):
        """定时处理帧的方法"""
        
        last_published_timestamp = None
        current_timestamp = None
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().error('Failed to capture frame')
            return
        
        # 如果是模式2,只显示摄像头画面
        if self.task_mode == 2:
            cv2.imshow('Frame', frame)
            cv2.waitKey(1)
            return
            
        # 以下是模式1的检测逻辑
        # 获取图像中心点
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2
        
        # 转换到HSV颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 定义红色的HSV范围（红色在HSV中有两个范围）
        lower_red1 = np.array([0, 71, 60])
        upper_red1 = np.array([13, 255, 255])
        lower_red2 = np.array([156, 43, 46])
        upper_red2 = np.array([180, 255, 255])
        
        # 创建红色掩码
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask = cv2.bitwise_or(mask1, mask2)
        
        # 进行形态学操作
        kernel = np.ones((7,7), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 找到最大的轮廓
        top_point = None
        top_point_screen = None
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 1:  # 面积阈值

                current_timestamp = rclpy.clock.Clock().now()
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    top_point_screen = (cx, cy)

                    top_point = (cx , cy )
                    cv2.line(frame, (332, 158), (748,158), (0, 255, 255), 2)
                    cv2.line(frame, (332, 562), (748,562), (0, 255, 255), 2)
                    cv2.line(frame, (332, 158), (332,562), (0, 255, 255), 2)
                    cv2.line(frame,(748, 158), (748,562), (0, 255, 255), 2)
                    cv2.line(frame, (center_x, center_y), top_point_screen, (0, 255, 255), 2)
            # 标记检测点
                    cv2.circle(frame, top_point_screen, 5, (0, 0, 255), -1)
            # 显示坐标
                   # cv2.putText(frame, f"point: ({top_point[0]}, {top_point[1]})", (, 30),
                   # cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # 发布坐标信息
        if top_point is not None and self.task_mode == 1 and float(332)<top_point[0]<float(748) and float(158)<top_point[1]<float(562):
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            dx = top_point[0]
            dy = top_point[1] 
            self.center_point = Point(
                x=float(top_point[0]),  # OpenCV x坐标
                y=float(top_point[1]),  # OpenCV y坐标
                z=0.0
            )
            msg1 = Float64(data=float(dx))
            msg2 = Float64(data=float(dy))
        else:
            header = Header()
            header.stamp = self.get_clock().now().to_msg()
            self.center_point = Point(x=540.0, y=360.0, z=0.0)
            msg1 = Float64(data=540.0)
            msg2 = Float64(data=360.0)
        
        if last_published_timestamp is None or current_timestamp > last_published_timestamp:
            self.center_pub.publish(self.center_point)
            self.pub1.publish(msg1)
            self.pub2.publish(msg2)
            last_published_timestamp = current_timestamp
        
       


        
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







