import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import time

class VsTfPublisher(Node):
    def __init__(self):
        super().__init__('vs_tf_publisher')
        self.publisher = self.create_publisher(Float64, 'vs_tf', 10)
        self.start_time = time.time()
        self.timer = self.create_timer(0.1, self.timer_callback)  # 100ms 的定时器
        self.get_logger().info('VS_TF Publisher has been started')

    def timer_callback(self):
        msg = Float64()
        current_time = time.time()
        elapsed_time = current_time - self.start_time

        if elapsed_time <= 20.0:  # 前10秒发布1
            msg.data = 1.0
        else:  # 10秒后发布2
            msg.data = 2.0

        self.publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    vs_tf_publisher = VsTfPublisher()
    rclpy.spin(vs_tf_publisher)
    vs_tf_publisher.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
