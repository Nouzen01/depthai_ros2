#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo

class CameraInfoSubscriber(Node):
    def __init__(self):
        super().__init__('camera_info_subscriber')
        # 订阅彩色相机的 camera_info 话题
        self.subscription = self.create_subscription(
            CameraInfo,
            '/camera/color/camera_info',  # 话题名称，根据实际情况可能需要修改
            self.camera_info_callback,
            10)
        
    def camera_info_callback(self, msg):
        # 从相机信息中获取内参矩阵
        fx = msg.k[0]  # 焦距 x
        fy = msg.k[4]  # 焦距 y
        cx = msg.k[2]  # 主点 x
        cy = msg.k[5]  # 主点 y
        
        # 打印内参信息
        self.get_logger().info('相机内参:')
        self.get_logger().info(f'fx: {fx}')
        self.get_logger().info(f'fy: {fy}')
        self.get_logger().info(f'cx: {cx}')
        self.get_logger().info(f'cy: {cy}')
        
def main(args=None):
    rclpy.init(args=args)
    camera_info_subscriber = CameraInfoSubscriber()
    rclpy.spin(camera_info_subscriber)
    camera_info_subscriber.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()