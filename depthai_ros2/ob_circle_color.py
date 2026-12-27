import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from std_msgs.msg import Float64, Int32, ColorRGBA
from sensor_msgs.msg import Image, CameraInfo
from rclpy.qos import QoSProfile, QoSHistoryPolicy
import math
import threading
import queue
import time
from typing import Optional, Dict, Any

class Juxing1Node(Node):
    def vs_tf_callback(self, msg):
        self.vs_tf = msg.data
        self.get_logger().info(f'Received vs_tf: {self.vs_tf}')

    def camera_info_callback(self, msg):
        """从相机信息中获取内参矩阵"""
        fx = msg.k[0]  # 焦距 x
        fy = msg.k[4]  # 焦距 y
        cx = msg.k[2]  # 主点 x
        cy = msg.k[5]  # 主点 y
        
        # 更新相机内参
        self.camera_params = {
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy
        }
        
        # 打印内参信息
        self.get_logger().info('相机内参:')
        self.get_logger().info(f'fx: {fx}')
        self.get_logger().info(f'fy: {fy}')
        self.get_logger().info(f'cx: {cx}')
        self.get_logger().info(f'cy: {cy}')

    def color_image_callback(self, msg):
        """彩色图像回调函数"""
        try:
            # 将ROS图像消息转换为OpenCV图像
            color_frame = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 获取时间戳
            timestamp = time.time()
            
            # 将彩色图像放入队列，等待深度图像
            with self.frame_lock:
                self.latest_color_frame = color_frame
                self.latest_color_timestamp = timestamp
                
                # 如果有对应的深度图像，进行处理
                if hasattr(self, 'latest_depth_frame') and \
                   abs(self.latest_depth_timestamp - timestamp) < 0.1:  # 100ms内的图像认为是同步的
                    self.process_frame_pair(color_frame, self.latest_depth_frame, timestamp)
                    
        except Exception as e:
            self.get_logger().error(f"彩色图像处理错误: {e}")

    def depth_image_callback(self, msg):
        """深度图像回调函数"""
        try:
            # 将ROS图像消息转换为OpenCV图像
            # 深度图像通常使用16UC1编码，如果失败则尝试其他编码
            try:
                depth_frame = self.cv_bridge.imgmsg_to_cv2(msg, "16UC1")
            except Exception as e1:
                self.get_logger().warn(f"尝试16UC1编码失败: {e1}")
                try:
                    depth_frame = self.cv_bridge.imgmsg_to_cv2(msg, "passthrough")
                except Exception as e2:
                    self.get_logger().warn(f"尝试passthrough编码失败: {e2}")
                    depth_frame = self.cv_bridge.imgmsg_to_cv2(msg)  # 使用默认编码
            
            # 获取时间戳
            timestamp = time.time()
            
            # 将深度图像放入队列，等待彩色图像
            with self.frame_lock:
                self.latest_depth_frame = depth_frame
                self.latest_depth_timestamp = timestamp
                
                # 如果有对应的彩色图像，进行处理
                if hasattr(self, 'latest_color_frame') and \
                   abs(self.latest_color_timestamp - timestamp) < 0.1:  # 100ms内的图像认为是同步的
                    self.process_frame_pair(self.latest_color_frame, depth_frame, timestamp)
                    
        except Exception as e:
            self.get_logger().error(f"深度图像处理错误: {e}")
            # 打印更详细的错误信息
            import traceback
            self.get_logger().error(f"详细错误: {traceback.format_exc()}")

    def process_frame_pair(self, color_frame, depth_frame, timestamp):
        """处理配对的彩色和深度图像"""
        try:
            # **重要修改：在这里就处理深度图用于显示**
            depth_display = self.process_depth_for_display(depth_frame)
            
            frame_data = {
                'color': color_frame,
                'depth': depth_frame,
                'depth_display': depth_display,  # 添加处理后的深度图
                'timestamp': timestamp
            }
            
            # 非阻塞方式放入队列
            try:
                self.image_queue.put_nowait(frame_data)
            except queue.Full:
                # 如果队列满了，丢弃最老的帧
                try:
                    self.image_queue.get_nowait()
                    self.image_queue.put_nowait(frame_data)
                except queue.Empty:
                    pass
                    
        except Exception as e:
            self.get_logger().error(f"图像配对处理错误: {e}")

    def process_depth_for_display(self, depth_frame):
        """处理深度图用于显示，解决闪烁问题"""
        try:
            # 过滤掉无效值（0和过大的值）
            valid_depth = depth_frame[depth_frame > 0]
            
            if len(valid_depth) == 0:
                # 如果没有有效深度值，返回空图像
                return np.zeros_like(depth_frame, dtype=np.uint8)
            
            # **关键修改：使用固定的深度范围进行归一化**
            # 可以根据你的相机规格调整这些值
            min_depth = 500   # 最小深度值（毫米）
            max_depth = 5000  # 最大深度值（毫米）
            
            # 如果是第一次处理，或者需要动态调整范围
            if not hasattr(self, 'depth_range_initialized'):
                # 使用当前帧的有效深度值来初始化范围
                percentile_5 = np.percentile(valid_depth, 5)
                percentile_95 = np.percentile(valid_depth, 95)
                
                self.min_depth_range = max(percentile_5, 100)  # 至少100mm
                self.max_depth_range = min(percentile_95, 8000)  # 最多8m
                self.depth_range_initialized = True
                
                self.get_logger().info(f"初始化深度范围: {self.min_depth_range} - {self.max_depth_range}")
            
            # 使用固定范围进行归一化
            depth_normalized = np.clip(depth_frame, self.min_depth_range, self.max_depth_range)
            depth_normalized = ((depth_normalized - self.min_depth_range) / 
                              (self.max_depth_range - self.min_depth_range) * 255).astype(np.uint8)
            
            # 应用颜色映射
            depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_JET)
            
            return depth_colormap
            
        except Exception as e:
            self.get_logger().error(f"深度图处理错误: {e}")
            return np.zeros((480, 640, 3), dtype=np.uint8)  # 返回黑色图像

    def __init__(self, name):
        super().__init__(name)
   
        # ROS发布器
        self.pub_target_pose = self.create_publisher(ColorRGBA, "target_pose", 15)  # 发布x,y,z和angle
        self.pub_target_color = self.create_publisher(Int32, "target_color", 15)
        self.pub_shape_type = self.create_publisher(Float64, "shape_type", 15)  # 新增的发布器，用于发布形状类型
        
        self.cv_bridge = CvBridge()
        self.vs_tf = 0.0
        
        # QoS配置
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        
        # 订阅者
        self.sub_vs_tf = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")
        
        # 订阅相机话题
        self.sub_color_image = self.create_subscription(
            Image, 
            '/camera/color/image_raw', 
            self.color_image_callback, 
            qos_profile)
        self.get_logger().info("Subscription created for /camera/color/image_raw")
        
        self.sub_depth_image = self.create_subscription(
            Image, 
            '/camera/depth/image_raw', 
            self.depth_image_callback, 
            qos_profile)
        self.get_logger().info("Subscription created for /camera/depth/image_raw")
        
        self.sub_camera_info = self.create_subscription(
            CameraInfo, 
            '/camera/color/camera_info', 
            self.camera_info_callback, 
            qos_profile)
        self.get_logger().info("Subscription created for /camera/color/camera_info")

        # 多线程相关
        self.running = True
        self.frame_lock = threading.Lock()
        
        # 线程间通信队列
        self.image_queue = queue.Queue(maxsize=2)  # 减小队列避免延迟
        self.display_queue = queue.Queue(maxsize=2)  # 显示队列
        
        # 共享变量
        self.latest_target_info = None
        self.latest_color_frame = None
        self.latest_depth_frame = None
        self.latest_color_timestamp = 0
        self.latest_depth_timestamp = 0
        
        # **新增：深度图显示相关变量**
        self.depth_range_initialized = False
        self.min_depth_range = 200
        self.max_depth_range = 5000
        
        # FPS计算相关
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # 默认相机内参（会被camera_info更新）
        self.camera_params = {
            'fx': 1075.0, 'fy': 1075.0, 'cx': 960.0, 'cy': 540.0
        }

        # 启动处理线程
        self.start_threads()

    def start_threads(self):
        """启动所有处理线程"""
        # 目标检测线程
        self.target_processing_thread = threading.Thread(target=self.target_processing_worker, daemon=True)
        self.target_processing_thread.start()
        
        # 结果发布线程
        self.publish_thread = threading.Thread(target=self.publish_worker, daemon=True)
        self.publish_thread.start()
        
        # 显示线程
        self.display_thread = threading.Thread(target=self.display_worker, daemon=True)
        self.display_thread.start()

    def target_processing_worker(self):
        """目标检测工作线程"""
        self.get_logger().info("目标检测线程启动")
        
        while self.running:
            try:
                # 获取图像数据
                frame_data = self.image_queue.get(timeout=0.1)
                color_frame = frame_data['color']
                depth_frame = frame_data['depth']
                depth_display = frame_data['depth_display']  # 获取预处理的深度图
                
                # 只做目标检测
                target_info = self.detect_targets_fast(color_frame, depth_frame)
                
                if target_info:
                    # 更新共享变量
                    with self.frame_lock:
                        self.latest_target_info = target_info
                    
                    # 将处理后的图像放入显示队列
                    try:
                        display_data = {
                            'frame': target_info['annotated_frame'],
                            'depth_display': depth_display,  # 传递预处理的深度图
                            'timestamp': frame_data['timestamp']
                        }
                        self.display_queue.put_nowait(display_data)
                    except queue.Full:
                        try:
                            self.display_queue.get_nowait()
                            self.display_queue.put_nowait(display_data)
                        except queue.Empty:
                            pass
                            
            except queue.Empty:
                continue
            except Exception as e:
                self.get_logger().error(f"目标检测处理错误: {e}")

    def detect_targets_fast(self, color_frame, depth_frame):
        """快速目标检测（检测圆圈并找出关键点）"""
        try:
            # 复制一份用于标注
            annotated_frame = color_frame.copy()
            
            # 转换为HSV
            hsv = cv2.cvtColor(color_frame, cv2.COLOR_BGR2HSV)
            
            # 扩展颜色范围：红色 + 橙色 + 棕色
            # 红色范围1 (0-10)
            lower_red1 = np.array([0, 43, 43])
            upper_red1 = np.array([10, 255, 255])
            mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
            
            # 红色范围2 (170-180)
            lower_red2 = np.array([156, 43, 43])
            upper_red2 = np.array([180, 255, 255])
            mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
            
            # 合并所有颜色掩码
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            
            # 保存当前的HSV图像和红色掩码供关键点提取使用
            with self.frame_lock:
                self.current_hsv = hsv
                self.current_red_mask = mask_red
            
            # 形态学操作 - 优化参数
            kernel_thin = np.ones((3,3), np.uint8)
            
            # 先进行开运算去除噪点
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_thin, iterations=1)
            
            # 然后进行闭运算连接断开的部分
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel_thin, iterations=2)
            
            # 初始化目标列表
            all_targets = []
            
            # 直接进行轮廓检测
            contours, hierarchy = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 筛选合适的轮廓
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                print(f"轮廓 {i}: 面积 = {area}")  # 调试信息
                
                if area > 22000:  # 面积阈值
                    # 计算轮廓的周长
                    perimeter = cv2.arcLength(contour, True)
                    
                    # 计算圆度 (4π * area / perimeter^2)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        print(f"轮廓 {i}: 圆度 = {circularity}")  # 调试信息
                        
                        # 圆度阈值（完美圆形为1）
                        if circularity > 0.3:  # 进一步降低圆度阈值
                            # 计算最小外接圆
                            (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
                            center_x, center_y = int(center_x), int(center_y)
                            radius = int(radius)
                            
                            print(f"检测到圆形目标: 中心({center_x}, {center_y}), 半径={radius}")  # 调试信息
                            
                            # 改进的关键点提取方法
                            key_points = self.extract_key_points(contour)
                            
                            # 计算中心点的3D坐标
                            center_coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                            print(f"3D坐标计算结果: {center_coords}")  # 添加调试信息
                            
                            if center_coords:
                                target_info = {
                                    'x': center_coords['x'], 'y': center_coords['y'], 'z': center_coords['z'],
                                    'color': 'red', 'color_code': 1,  # 改为红色
                                    'center_x': center_x, 'center_y': center_y,
                                    'bbox': (int(center_x-radius), int(center_y-radius), int(radius*2), int(radius*2)),
                                    'area': area,
                                    'contour': contour,
                                    'key_points': key_points,
                                    'radius': radius,
                                    'circularity': circularity
                                }
                                all_targets.append(target_info)
                                
                                # 绘制标注
                                self.draw_target_annotation(annotated_frame, target_info, (0, 0, 255))  # 红色
                                
                                print(f"成功添加目标，3D坐标: {center_coords}")  # 调试信息
                            else:
                                print(f"3D坐标计算失败，跳过此目标")  # 添加失败信息
                                # 即使3D坐标失败，也尝试添加目标用于显示
                                target_info = {
                                    'x': 0, 'y': 0, 'z': 0,
                                    'color': 'red', 'color_code': 1,
                                    'center_x': center_x, 'center_y': center_y,
                                    'bbox': (int(center_x-radius), int(center_y-radius), int(radius*2), int(radius*2)),
                                    'area': area,
                                    'contour': contour,
                                    'key_points': key_points,
                                    'radius': radius,
                                    'circularity': circularity
                                }
                                all_targets.append(target_info)
                                self.draw_target_annotation(annotated_frame, target_info, (0, 0, 255))
            
            # 选择最近的目标
            nearest_target = None
            if all_targets:
                # 过滤掉z=0的目标，然后按距离排序
                valid_targets = [t for t in all_targets if t['z'] > 0]
                if valid_targets:
                    valid_targets.sort(key=lambda t: t['z'])
                    nearest_target = valid_targets[0]
                    nearest_target['angle'] = math.degrees(math.atan2(nearest_target['x'], nearest_target['z'])) if nearest_target['z'] != 0 else 0.0
                    print(f"最近目标: Z={nearest_target['z']}, 角度={nearest_target['angle']}")
                elif all_targets:
                    # 如果没有有效的3D坐标，至少选择第一个用于显示
                    nearest_target = all_targets[0]
                    nearest_target['angle'] = 0.0
                    print(f"选择了没有3D坐标的目标用于显示")
            
            return {
                'nearest_target': nearest_target,
                'all_targets': all_targets,
                'annotated_frame': annotated_frame,
                'target_count': len(all_targets),
                'hsv_frame': hsv,
                'mask_red': mask_red
            }
            
        except Exception as e:
            self.get_logger().error(f"目标检测错误: {e}")
            import traceback
            traceback.print_exc()  # 打印详细错误信息
            return None

    def extract_key_points(self, contour):
        """改进的关键点提取方法，如果关键点不在红色区域，寻找最近的红色点"""
        try:
            # 确保轮廓不为空
            if len(contour) == 0:
                return {}
            
            # 将轮廓reshape为2D数组 (n_points, 2)
            points = contour.reshape(-1, 2)
            
            # 获取当前的HSV图像和红色掩码
            with self.frame_lock:
                if hasattr(self, 'current_hsv') and hasattr(self, 'current_red_mask'):
                    hsv = self.current_hsv
                    red_mask = self.current_red_mask
                else:
                    print("没有可用的HSV图像或红色掩码")
                    return {}
            
            # 找到极值点
            leftmost_idx = np.argmin(points[:, 0])
            rightmost_idx = np.argmax(points[:, 0])
            
            # 初始化关键点字典
            key_points = {}
            
            # 只保留左右两个点
            point_candidates = [
                ('left', points[leftmost_idx]),
                ('right', points[rightmost_idx])
            ]
            
            # 检查每个关键点
            for point_name, point in point_candidates:
                x, y = int(point[0]), int(point[1])
                
                # 确保坐标在图像范围内
                if 0 <= y < red_mask.shape[0] and 0 <= x < red_mask.shape[1]:
                    if red_mask[y, x] > 0:
                        # 点在红色区域内，直接使用
                        key_points[point_name] = {
                            'point': (x, y),
                            'coords': self.calculate_3d_coordinates(x, y, None)
                        }
                        print(f"找到有效的{point_name}关键点: ({x}, {y})")
                    else:
                        # 点不在红色区域内，寻找最近的红色点
                        nearest_red_point = self.find_nearest_red_point(x, y, red_mask)
                        if nearest_red_point:
                            nx, ny = nearest_red_point
                            key_points[point_name] = {
                                'point': (nx, ny),
                                'coords': self.calculate_3d_coordinates(nx, ny, None)
                            }
                            print(f"{point_name}点不在红色区域，使用最近的红色点: ({nx}, {ny})")
                        else:
                            print(f"无法为{point_name}点 ({x}, {y}) 找到附近的红色点")
                else:
                    print(f"{point_name}点 ({x}, {y}) 超出图像范围")
            
            return key_points
            
        except Exception as e:
            print(f"关键点提取错误: {e}")
            import traceback
            traceback.print_exc()
            return {}

    def find_nearest_red_point(self, x, y, red_mask, search_radius=50):
        """在给定点附近搜索最近的红色点"""
        try:
            height, width = red_mask.shape
            min_dist = float('inf')
            nearest_point = None
            
            # 定义搜索范围
            start_x = max(0, x - search_radius)
            end_x = min(width, x + search_radius + 1)
            start_y = max(0, y - search_radius)
            end_y = min(height, y + search_radius + 1)
            
            # 在搜索范围内寻找最近的红色点
            for cy in range(start_y, end_y):
                for cx in range(start_x, end_x):
                    if red_mask[cy, cx] > 0:
                        dist = (cx - x) ** 2 + (cy - y) ** 2
                        if dist < min_dist:
                            min_dist = dist
                            nearest_point = (cx, cy)
            
            return nearest_point
            
        except Exception as e:
            print(f"寻找最近红色点错误: {e}")
            return None

    def calculate_3d_coordinates(self, center_x, center_y, depth_frame):
        """计算3D坐标"""
        try:
            # 如果没有传入深度图，使用共享的深度信息
            if depth_frame is None:
                with self.frame_lock:
                    if hasattr(self, 'current_depth_frame'):
                        depth_frame = self.current_depth_frame
                    else:
                        print("没有可用的深度图")
                        return None
            else:
                # 保存当前深度图用于关键点计算
                with self.frame_lock:
                    self.current_depth_frame = depth_frame
            
            if depth_frame is None:
                print("深度图为None")
                return None
                
            # 确保坐标在图像范围内
            height, width = depth_frame.shape[:2]
            x, y = int(center_x), int(center_y)
            
            print(f"计算3D坐标: 图像尺寸({width}, {height}), 点坐标({x}, {y})")
            
            if x < 0 or x >= width or y < 0 or y >= height:
                print(f"坐标超出范围: ({x}, {y}) not in (0, 0) - ({width}, {height})")
                return None
            
            # 尝试从周围区域获取深度值（避免单点深度值为0的问题）
            depth_values = []
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        depth_val = depth_frame[ny, nx]
                        if depth_val > 0:
                            depth_values.append(depth_val)
            
            if not depth_values:
                print(f"在点({x}, {y})周围找不到有效深度值")
                return None
            
            # 使用中位数作为深度值
            depth_value = np.median(depth_values)
            print(f"使用深度值: {depth_value} (从{len(depth_values)}个有效值中选择)")
            
            if depth_value > 0:
                # 检查深度图的单位
                # 如果深度值很大（>10000），可能是以毫米为单位
                # 如果深度值较小（<10），可能是以米为单位
                # 否则可能是以厘米或其他单位
                if depth_value > 10000:
                    Z = depth_value / 1000.0  # 毫米转米
                elif depth_value < 10:
                    Z = depth_value  # 已经是米
                else:
                    Z = depth_value / 1000.0  # 假设是毫米
                
                # 计算像素偏移
                fx, fy = self.camera_params['fx'], self.camera_params['fy']
                cx, cy = self.camera_params['cx'], self.camera_params['cy']
                
                dx_pixel = x - cx
                dy_pixel = y - cy
                
                # 计算实际坐标
                X = (dx_pixel * Z) / fx
                Y = -(dy_pixel * Z) / fy
                
                # 转换为厘米
                coords = {'x': int(X * 100), 'y': int(Y * 100), 'z': int(Z * 100)}
                print(f"成功计算3D坐标: {coords}, 原始深度值: {depth_value}")
                return coords
            else:
                print(f"深度值无效: {depth_value}")
                return None
                
        except Exception as e:
            print(f"3D坐标计算错误: {e}")
            import traceback
            traceback.print_exc()
        return None

    def draw_target_annotation(self, frame, target_info, color):
        """绘制目标标注"""
        try:
            # 绘制轮廓 - 使用更明显的线条
            cv2.drawContours(frame, [target_info['contour']], -1, color, 3)
            
            # 绘制圆形 - 使用更明显的线条
            cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 
                      target_info['radius'], color, 3)
            
            # 绘制中心点
            cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 8, (255, 255, 255), -1)
            cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 8, color, 2)
            
            # 绘制关键点和标注
            key_points = target_info['key_points']
            point_colors = {
                'left': (255, 255, 0),   # 青色
                'right': (0, 255, 255)   # 黄色
            }
            
            # 计算左右点的平均xyz坐标
            if 'left' in key_points and 'right' in key_points:
                left_coords = key_points['left']['coords']
                right_coords = key_points['right']['coords']
                if left_coords and right_coords:  # 确保两个点都有有效的坐标
                    # 计算平均坐标
                    avg_x = (left_coords['x'] + right_coords['x']) / 2
                    avg_y = (left_coords['y'] + right_coords['y']) / 2
                    avg_z = (left_coords['z'] + right_coords['z']) / 2
                    
                    # 保存计算出的中心点坐标
                    target_info['calculated_center'] = {
                        'x': int(avg_x),
                        'y': int(avg_y),
                        'z': int(avg_z)
                    }
                    
                    # 在图像上绘制计算出的中心点
                    cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 
                             12, (0, 255, 0), -1)  # 绿色实心圆
                    cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 
                             12, (0, 0, 0), 2)  # 黑色边框
            
            y_offset = 30  # 文本垂直偏移量
            text_line = 0
            
            for point_name, point_data in key_points.items():
                if 'point' in point_data and point_data['point']:
                    point = point_data['point']
                    coords = point_data['coords']
                    
                    # 绘制关键点 - 使用更大的圆点
                    cv2.circle(frame, point, 8, point_colors[point_name], -1)
                    cv2.circle(frame, point, 8, (0, 0, 0), 2)  # 黑色边框
                    
                    # 绘制从中心到关键点的线
                    cv2.line(frame, (target_info['center_x'], target_info['center_y']), 
                            point, point_colors[point_name], 2)
                    
                    # 绘制坐标信息
                    if coords:
                        text = f"{point_name}: X={coords['x']}, Y={coords['y']}, Z={coords['z']}"
                    else:
                        text = f"{point_name}: ({point[0]}, {point[1]})"
                    
                    cv2.putText(frame, text, (10, y_offset + text_line * 25),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, point_colors[point_name], 2)
                    text_line += 1
            
            # 绘制目标信息
            info_texts = [
                f"Area: {int(target_info['area'])}",
                f"Radius: {target_info['radius']}",
                f"Circularity: {target_info['circularity']:.2f}",
                f"Center 2D: ({target_info['center_x']}, {target_info['center_y']})"
            ]
            
            # 添加计算出的中心点坐标信息
            if 'calculated_center' in target_info:
                center = target_info['calculated_center']
                info_texts.append(f"Calculated Center 3D: ({center['x']}, {center['y']}, {center['z']})")
            
            # 只有在有有效3D坐标时才显示3D信息
            if target_info['z'] > 0:
                info_texts.append(f"Center 3D: ({target_info['x']}, {target_info['y']}, {target_info['z']})")
            else:
                info_texts.append("3D: No depth data")
            
            for i, text in enumerate(info_texts):
                cv2.putText(frame, text, (10, y_offset + (text_line + i) * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                           
        except Exception as e:
            print(f"绘制标注错误: {e}")

    def publish_worker(self):
        """发布工作线程"""
        self.get_logger().info("发布线程启动")
        
        while self.running:
            try:
                # 发布目标信息
                with self.frame_lock:
                    if self.latest_target_info and self.latest_target_info['nearest_target']:
                        target = self.latest_target_info['nearest_target']
                        # 发布目标信息，即使3D坐标为0也发布（用于调试）
                        pose_msg = ColorRGBA()
                        pose_msg.r = float(target['x'])  # x存储在r中
                        pose_msg.g = float(target['y'])  # y存储在g中
                        pose_msg.b = float(target['z'])  # z存储在b中
                        
                        # 计算新的角度
                        key_points = target['key_points']
                        if 'left' in key_points and 'right' in key_points:
                            left_coords = key_points['left']['coords']
                            right_coords = key_points['right']['coords']
                            if left_coords and right_coords:  # 确保两个点都有有效的坐标
                                # 计算zj (左右点x坐标绝对值之和)
                                zj = abs(left_coords['x']) + abs(right_coords['x'])
                                
                                # 计算dz (右点z值减去左点z值)
                                dz = right_coords['z'] - left_coords['z']
                                
                                # 计算角度 (弧度转度数)
                                if zj != 0:  # 避免除以零
                                    angle = math.degrees(math.atan(dz/zj))
                                else:
                                    angle = 0.0
                            else:
                                angle = 0.0
                        else:
                            angle = 0.0
                            
                        pose_msg.a = float(angle)  # 角度存储在a中
                        self.pub_target_pose.publish(pose_msg)
                        
                        self.pub_target_color.publish(Int32(data=target['color_code']))
                        self.pub_shape_type.publish(Float64(data=100.0))
                        
                        # 只有在有有效3D坐标时才记录日志
                        if target['z'] > 0:
                            self.get_logger().info(f"发布目标: ({target['x']}, {target['y']}, {target['z']}, angle={angle})")
                    else:
                        # 没有目标时发布零值
                        pose_msg = ColorRGBA()
                        pose_msg.r = 0.0  # x
                        pose_msg.g = 0.0  # y
                        pose_msg.b = 0.0  # z
                        pose_msg.a = 0.0  # angle
                        self.pub_target_pose.publish(pose_msg)
                        self.pub_target_color.publish(Int32(data=0))
                        self.pub_shape_type.publish(Float64(data=0.0))
                
                time.sleep(0.02)  # 50Hz发布频率
                
            except Exception as e:
                self.get_logger().error(f"发布错误: {e}")
                time.sleep(0.1)

    def calculate_fps(self):
        """计算实际FPS"""
        current_time = time.time()
        self.fps_counter += 1
        
        # 每秒更新一次FPS
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
        
        return self.current_fps

    def display_worker(self):
        """显示工作线程 - 修复深度图闪烁问题"""
        self.get_logger().info("显示线程启动")
        
        while self.running:
            try:
                display_data = self.display_queue.get(timeout=0.1)
                color_frame = display_data['frame']
                depth_display = display_data['depth_display']  # 使用预处理的深度图
                
                # 计算并显示FPS
                fps = self.calculate_fps()
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(color_frame, fps_text, (color_frame.shape[1] - 150, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # 显示检测到的目标数量
                with self.frame_lock:
                    if self.latest_target_info:
                        target_count = self.latest_target_info['target_count']
                        count_text = f"Targets: {target_count}"
                        cv2.putText(color_frame, count_text, (color_frame.shape[1] - 150, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # 显示彩色图
                cv2.imshow("RGB", color_frame)
                
                # **关键修改：直接使用预处理的深度图，避免重新处理**
                if depth_display is not None and depth_display.size > 0:
                    cv2.imshow("Depth", depth_display)
                
                if cv2.waitKey(1) == ord('q'):
                    self.running = False
                    break
                    
            except queue.Empty:
                continue
            except Exception as e:
                self.get_logger().error(f"显示错误: {e}")

    def destroy_node(self):
        """清理资源"""
        self.get_logger().info("正在关闭节点...")
        self.running = False
        
        # 等待线程结束
        threads = ['target_processing_thread', 'publish_thread', 'display_thread']
        for thread_name in threads:
            if hasattr(self, thread_name):
                getattr(self, thread_name).join(timeout=2)
        
        # 只关闭彩色图和深度图窗口
        cv2.destroyWindow("RGB")
        cv2.destroyWindow("Depth")
        super().destroy_node()

def main(args=None):                                       
    rclpy.init(args=args)     
    
    try:                              
        node = Juxing1Node("big_bomb")
        rclpy.spin(node)
    except KeyboardInterrupt:
        print("程序被用户中断")
    finally:
        if 'node' in locals():
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()