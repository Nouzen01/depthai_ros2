from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='depthai_ros2',
            executable='juxing1_node',
            name='juxing1_node',
            output='screen'
        )
    ])
