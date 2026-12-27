#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np

class ImageSubscriber(Node):
    def __init__(self):
        super().__init__('image_subscriber')
        self.bridge = CvBridge()
        self.latest_depth_image = None  # 添加深度图像存储
        
        # 创建彩色图像订阅器
        self.color_sub = self.create_subscription(
            Image,
            '/camera/color/image_raw',
            self.color_callback,
            10)
            
        # 创建深度图像订阅器
        self.depth_sub = self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_callback,
            10)
            
    def color_callback(self, msg):
        try:
            # 转换ROS图像消息为OpenCV格式
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 获取图像中心点坐标
            height, width = cv_image.shape[:2]
            center_x = width // 2
            center_y = height // 2
            
            # 在中心点画十字线
            cv2.line(cv_image, (center_x - 10, center_y), (center_x + 10, center_y), (0, 255, 0), 2)
            cv2.line(cv_image, (center_x, center_y - 10), (center_x, center_y + 10), (0, 255, 0), 2)
            
            # 如果有深度图像，获取中心点深度值
            if self.latest_depth_image is not None:
                depth_value = self.latest_depth_image[center_y, center_x]
                depth_text = f"Depth: {depth_value}mm"
                cv2.putText(cv_image, depth_text, (center_x + 20, center_y + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 显示彩色图像
            cv2.imshow("Color Image", cv_image)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().error(f'Color image error: {str(e)}')
            
    def depth_callback(self, msg):
        try:
            # 保存原始深度图像数据
            self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "16UC1")
            
            # 显示深度图像的可视化效果
            depth_image_norm = cv2.normalize(self.latest_depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_colormap = cv2.applyColorMap(depth_image_norm, cv2.COLORMAP_JET)
            cv2.imshow("Depth Image", depth_colormap)
            cv2.waitKey(1)
        except Exception as e:
            self.get_logger().error(f'Depth image error: {str(e)}')

def main(args=None):
    rclpy.init(args=args)
    image_subscriber = ImageSubscriber()
    try:
        rclpy.spin(image_subscriber)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        image_subscriber.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
