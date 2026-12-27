from setuptools import setup
from setuptools import find_packages
package_name = 'depthai_ros2'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test', 'test.*']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/juxing1_launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jiuming',
    maintainer_email='your_email@example.com',
    description='ROS2 package for depthai integration',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fire = depthai_ros2.fire:main',
            '23robot = depthai_ros2.robot:main',
            '23robot_bizhang = depthai_ros2.bizhang:main',
            'rknn = depthai_ros2.25rknn_d:main',
            'three = depthai_ros2.Three_shape:main',
            '24jifen2 = depthai_ros2.24jifen2:main',
            'ui = depthai_ros2.23guo_ui:main',
            'xunxian = depthai_ros2.xunxian:main',
            '24jifen = depthai_ros2.24jifen1:main',
            'rknn_oak = depthai_ros2.rknn:main',
            'zhuanquan = depthai_ros2.zhuanquan:main',
            'code_gan = depthai_ros2.code_gan:main',
            'oak_gan_code = depthai_ros2.oak_gan_code:main',
            '23sheng = depthai_ros2.23sheng:main',
            'circle = depthai_ros2.oak_circle:main',
            'ob = depthai_ros2.ob_circle_depth:main',
            'oba = depthai_ros2.ob_demo:main',
            'fxfycxcy = depthai_ros2.fxfycxcy:main',
            'obc = depthai_ros2.ob_code:main',
            'code = depthai_ros2.6:main',
        ],
    },
)
        
           
           
            
            

