#!/usr/bin/env python3
# coding=utf-8

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json

class ClassStatsSubscriber(Node):
    def __init__(self):
        super().__init__('class_stats_subscriber')
        
        # 订阅类别统计话题
        self.subscription = self.create_subscription(
            String,
            'class_statistics',
            self.class_stats_callback,
            10
        )
        
        self.get_logger().info("Class statistics subscriber initialized")
        self.get_logger().info("Subscribed to topic: class_statistics")

    def class_stats_callback(self, msg):
        """处理接收到的类别统计数据"""
        try:
            # 解析JSON数据
            stats_data = json.loads(msg.data)
            
            # 提取基本信息
            timestamp = stats_data.get("timestamp", 0)
            total_objects = stats_data.get("total_objects", 0)
            class_counts = stats_data.get("class_counts", {})
            
            # 打印总体信息
            self.get_logger().info(f"=== 类别统计信息 ===")
            self.get_logger().info(f"时间戳: {timestamp:.3f}")
            self.get_logger().info(f"总目标数量: {total_objects}")
            
            # 提取并打印每个类别的详细信息
            if class_counts:
                self.get_logger().info("类别详情:")
                for label_id, class_info in class_counts.items():
                    label_name = class_info.get("name", "unknown")
                    count = class_info.get("count", 0)
                    
                    self.get_logger().info(f"  标签号: {label_id}, 名称: {label_name}, 数量: {count}")
                    
                    # 如果您需要单独处理每个类别，可以在这里添加逻辑
                    self.process_single_class(int(label_id), label_name, count)
            else:
                self.get_logger().info("当前没有检测到任何目标")
            
            self.get_logger().info("=" * 30)
            
        except json.JSONDecodeError as e:
            self.get_logger().error(f"JSON解析错误: {e}")
        except Exception as e:
            self.get_logger().error(f"处理类别统计数据时出错: {e}")

    def process_single_class(self, label_id, label_name, count):
        """处理单个类别的数据"""
        # 在这里您可以根据不同的标签号执行不同的操作
        
        if label_id == 0:  # duck
            self.get_logger().info(f"检测到 {count} 只鸭子")
            # 在这里添加处理鸭子的逻辑
            
        elif label_id == 1:  # dog
            self.get_logger().info(f"检测到 {count} 只狗")
            # 在这里添加处理狗的逻辑
            
        # 您可以根据需要添加更多类别的处理逻辑

    def get_all_labels_and_counts(self, stats_data):
        """提取所有标签号和数量，返回字典"""
        class_counts = stats_data.get("class_counts", {})
        result = {}
        
        for label_id, class_info in class_counts.items():
            count = class_info.get("count", 0)
            result[int(label_id)] = count
            
        return result

    def get_specific_class_count(self, stats_data, target_label_id):
        """获取特定标签号的数量"""
        class_counts = stats_data.get("class_counts", {})
        
        if str(target_label_id) in class_counts:
            return class_counts[str(target_label_id)].get("count", 0)
        else:
            return 0


def main(args=None):
    try:
        rclpy.init(args=args)
        
        # 创建订阅节点
        subscriber = ClassStatsSubscriber()
        
        try:
            # 开始订阅
            rclpy.spin(subscriber)
        except KeyboardInterrupt:
            subscriber.get_logger().info("接收到键盘中断信号，正在关闭...")
        finally:
            subscriber.destroy_node()
            rclpy.shutdown()
            
    except Exception as e:
        print(f"Error in main: {e}")
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
