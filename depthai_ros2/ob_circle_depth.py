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

    # 新增：雷达数据回调函数
    def radar_x_callback(self, msg):
        self.radar_x = msg.data
        self.get_logger().debug(f'Received radar_x: {self.radar_x}')

    def radar_y_callback(self, msg):
        self.radar_y = msg.data
        self.get_logger().debug(f'Received radar_y: {self.radar_y}')

    def radar_z_callback(self, msg):
        self.radar_z = msg.data
        self.get_logger().debug(f'Received radar_z: {self.radar_z}')

    def camera_info_callback(self, msg):
        """从相机信息中获取内参矩阵 - 只获取一次"""
        # 如果已经获取过相机内参，直接返回
        if self.camera_params_received:
            return
            
        fx = msg.k[0]  # 焦距 x
        fy = msg.k[4]  # 焦距 y
        cx = msg.k[2]  # 主点 x
        cy = msg.k[5]  # 主点 y
        
        # 验证内参是否有效
        if fx > 0 and fy > 0 and cx > 0 and cy > 0:
            # 更新相机内参
            self.camera_params = {
                'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy
            }
            
            # 标记已接收到有效内参
            self.camera_params_received = True
            
            # 打印内参信息
            self.get_logger().info('成功获取相机内参:')
            self.get_logger().info(f'fx: {fx}')
            self.get_logger().info(f'fy: {fy}')
            self.get_logger().info(f'cx: {cx}')
            self.get_logger().info(f'cy: {cy}')
            
            # 销毁相机信息订阅器，不再需要接收
            self.destroy_subscription(self.sub_camera_info)
            self.get_logger().info('相机内参获取完成，已停止监听camera_info话题')
        else:
            self.get_logger().warn(f'接收到无效的相机内参: fx={fx}, fy={fy}, cx={cx}, cy={cy}')

    def color_image_callback(self, msg):
        """彩色图像回调函数"""
        try:
            # 检查是否已获取相机内参
            if not self.camera_params_received:
                self.get_logger().warn('等待相机内参...')
                return
                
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
            # 检查是否已获取相机内参
            if not self.camera_params_received:
                return
                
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

    def process_frame_pair(self, color_frame, depth_frame, timestamp):
        """处理配对的彩色和深度图像"""
        try:
            # 处理深度图用于显示
            depth_display = self.process_depth_for_display(depth_frame)
            
            frame_data = {
                'color': color_frame,
                'depth': depth_frame,
                'depth_display': depth_display,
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
            
            # 如果是第一次处理，或者需要动态调整范围
            if not hasattr(self, 'depth_range_initialized'):
                # 使用当前帧的有效深度值来初始化范围
                percentile_5 = np.percentile(valid_depth, 5)
                percentile_95 = np.percentile(valid_depth, 95)
                
                self.min_depth_range = max(percentile_5, 200)  # 至少200mm
                self.max_depth_range = min(percentile_95, 2500)  # 最多5m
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
        self.pub_target_first = self.create_publisher(ColorRGBA, "target_first", 15)  # 发布x,y,z和angle
        self.pub_target_last = self.create_publisher(ColorRGBA, "target_last", 15)  # 发布x,y,z和angle
        self.pub_target_color = self.create_publisher(Int32, "target_color", 15)
        self.pub_shape_type = self.create_publisher(Float64, "shape_type", 15)  # 新增的发布器，用于发布形状类型
        self.cv_bridge = CvBridge()
        self.vs_tf = 0.0
        
        # 新增：雷达数据变量
        self.radar_x = 0.0  # 雷达X坐标（米）
        self.radar_y = 0.0  # 雷达Y坐标（米）
        self.radar_z = 0.0  # 雷达Z坐标（米）
        
        # 相机内参获取标志
        self.camera_params_received = False
        
        # 显示选项
        self.show_hsv = True
        self.show_mask = True
        
        # QoS配置
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        
        # 订阅者
        self.sub_vs_tf = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")
        
        # 新增：订阅雷达数据
        self.sub_radar_x = self.create_subscription(Float64, 'pose_mid_x', self.radar_x_callback, qos_profile)
        self.sub_radar_y = self.create_subscription(Float64, 'pose_mid_y', self.radar_y_callback, qos_profile)
        self.sub_radar_z = self.create_subscription(Float64, 'pose_mid_z', self.radar_z_callback, qos_profile)
        self.get_logger().info("Subscription created for radar pose topics")
        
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
        self.get_logger().info("等待相机内参...")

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
        self.current_annotated_frame = None  # 新增：保存当前标注的图像帧
        self.current_hsv = None  # 新增：保存当前HSV图像
        self.current_red_mask = None  # 新增：保存当前红色掩码
        
        # 深度图显示相关变量
        self.depth_range_initialized = False
        self.min_depth_range = 200
        self.max_depth_range = 2500
        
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
                # 检查是否已获取相机内参
                if not self.camera_params_received:
                    time.sleep(0.1)
                    continue
                    
                # 获取图像数据
                frame_data = self.image_queue.get(timeout=0.1)
                color_frame = frame_data['color']
                depth_frame = frame_data['depth']
                depth_display = frame_data['depth_display']
                
                # 同时在彩色图和深度图上进行目标检测
                target_info = self.detect_targets_on_depth(color_frame, depth_frame)
                
                if target_info:
                    # 更新共享变量
                    with self.frame_lock:
                        self.latest_target_info = target_info
                        # 保存当前的彩色图像帧，供发布线程使用
                        self.current_annotated_frame = color_frame.copy()
                    
                    # 将处理后的图像放入显示队列
                    try:
                        display_data = {
                            'frame': target_info['annotated_frame'],
                            'depth_display': depth_display,
                            'depth_processed': target_info['depth_processed'],  # 处理后的深度图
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

    def detect_targets_on_depth(self, color_frame, depth_frame):
        """同时在彩色图和深度图上检测目标"""
        try:
            # 复制一份用于标注
            annotated_frame = color_frame.copy()
            
            # 对深度图进行预处理
            if depth_frame is None:
                return None
            
            # === 彩色图检测部分 ===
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
            kernel_thin = np.ones((3, 3), np.uint8)
            # 先进行开运算去除噪点
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_thin, iterations=1)
            # 然后进行闭运算连接断开的部分
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel_thin, iterations=2)
            
            # === 深度图检测部分 ===
            # 创建深度图的8位版本用于处理
            depth_8bit = cv2.normalize(depth_frame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            
            # 使用轮廓检测方法处理深度图
            depth_contours_data = self.detect_contours(depth_8bit, depth_frame)
            
            # 保存处理后的深度图用于显示
            depth_processed = depth_8bit.copy()
            
            # === 彩色图轮廓检测 ===
            color_targets = []
            contours_color, hierarchy = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 筛选合适的轮廓
            for i, contour in enumerate(contours_color):
                area = cv2.contourArea(contour)
                self.get_logger().debug(f"彩色轮廓 {i}: 面积 = {area}")
                
                if area > 22000:  # 面积阈值
                    # 计算轮廓的周长
                    perimeter = cv2.arcLength(contour, True)
                    # 计算圆度 (4π * area / perimeter^2)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        self.get_logger().debug(f"彩色轮廓 {i}: 圆度 = {circularity}")
                        
                        # 圆度阈值（完美圆形为1）
                        if circularity > 0.3:  # 进一步降低圆度阈值
                            # 计算最小外接圆
                            (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
                            center_x, center_y = int(center_x), int(center_y)
                            radius = int(radius)
                            
                            # 验证轮廓是否有效（在图像范围内）
                            height, width = color_frame.shape[:2]
                            if (0 <= center_x < width and 0 <= center_y < height):
                                
                                # 计算中心点的3D坐标
                                center_coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                                
                                if center_coords:
                                    # 提取关键点（轮廓的最上、最下、最左、最右点）
                                    key_points = self.extract_key_points_from_contour(contour, depth_frame)
                                    
                                    # 获取边界框
                                    bbox = cv2.boundingRect(contour)
                                    
                                    target_info = {
                                        'x': center_coords['x'], 'y': center_coords['y'], 'z': center_coords['z'],
                                        'color': 'red', 'color_code': 1,
                                        'center_x': center_x, 'center_y': center_y,
                                        'bbox': bbox,
                                        'area': area,
                                        'key_points': key_points,
                                        'contour': contour,
                                        'circularity': circularity,
                                        'radius': radius,
                                        'detection_source': 'color'  # 标记检测来源
                                    }
                                    color_targets.append(target_info)
                                    
                                    # 在彩色图上绘制检测结果
                                    cv2.drawContours(annotated_frame, [contour], -1, (0, 255, 0), 3)  # 绿色轮廓表示彩色检测
                                    cv2.circle(annotated_frame, (center_x, center_y), 8, (0, 255, 0), -1)
                                    cv2.putText(annotated_frame, 'COLOR', (center_x-30, center_y-20), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # === 深度图目标处理 ===
            depth_targets = []
            if depth_contours_data is not None and len(depth_contours_data) > 0:
                for contour_info in depth_contours_data:
                    contour = contour_info['contour']
                    center_x, center_y = contour_info['center']
                    bbox = contour_info['bbox']
                    area = contour_info['area']
                    circularity = contour_info['circularity']
                    
                    # 验证轮廓是否有效（在图像范围内）
                    height, width = depth_frame.shape[:2]
                    if (0 <= center_x < width and 0 <= center_y < height):
                        
                        # 计算中心点的3D坐标
                        center_coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                        
                        if center_coords:
                            # 提取关键点（轮廓的最上、最下、最左、最右点）
                            key_points = self.extract_key_points_from_contour(contour, depth_frame)
                            
                            target_info = {
                                'x': center_coords['x'], 'y': center_coords['y'], 'z': center_coords['z'],
                                'color': 'blue', 'color_code': 2,
                                'center_x': center_x, 'center_y': center_y,
                                'bbox': bbox,
                                'area': area,
                                'key_points': key_points,
                                'contour': contour,
                                'circularity': circularity,
                                'detection_source': 'depth'  # 标记检测来源
                            }
                            depth_targets.append(target_info)
                            
                            # 在彩色图上绘制深度检测结果
                            cv2.drawContours(annotated_frame, [contour], -1, (255, 0, 0), 2)  # 蓝色轮廓表示深度检测
                            cv2.circle(annotated_frame, (center_x, center_y), 6, (255, 0, 0), -1)
                            cv2.putText(annotated_frame, 'DEPTH', (center_x-30, center_y+30), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # === 合并检测结果 ===
            all_targets = []
            
            # 优先使用彩色检测结果，如果彩色检测失败则使用深度检测
            if color_targets:
                all_targets.extend(color_targets)
                self.get_logger().info(f"使用彩色检测结果，检测到 {len(color_targets)} 个目标")
            
            if depth_targets:
                # 检查深度检测的目标是否与彩色检测的目标重叠
                for depth_target in depth_targets:
                    is_duplicate = False
                    for color_target in color_targets:
                        # 计算中心点距离
                        distance = math.sqrt((depth_target['center_x'] - color_target['center_x'])**2 + 
                                           (depth_target['center_y'] - color_target['center_y'])**2)
                        if distance < 50:  # 如果中心点距离小于50像素，认为是同一个目标
                            is_duplicate = True
                            break
                    
                    if not is_duplicate:
                        all_targets.append(depth_target)
                
                self.get_logger().info(f"深度检测到 {len(depth_targets)} 个目标")
            
            # 选择最近的目标
            nearest_target = None
            if all_targets:
                # 过滤掉z=0的目标，然后按距离排序
                valid_targets = [t for t in all_targets if t['z'] > 0]
                if valid_targets:
                    valid_targets.sort(key=lambda t: t['z'])
                    nearest_target = valid_targets[0]
                    nearest_target['angle'] = math.degrees(math.atan2(nearest_target['x'], nearest_target['z'])) if nearest_target['z'] != 0 else 0.0
                    
                    # 在图像上突出显示最近的目标
                    cv2.drawContours(annotated_frame, [nearest_target['contour']], -1, (0, 255, 255), 4)  # 黄色粗轮廓
                    cv2.putText(annotated_frame, 'NEAREST', (nearest_target['center_x']-40, nearest_target['center_y']-40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                    
                elif all_targets:
                    # 如果没有有效的3D坐标，至少选择第一个用于显示
                    nearest_target = all_targets[0]
                    nearest_target['angle'] = 0.0
            
            # 在图像上显示统计信息
            info_y = 120
            cv2.putText(annotated_frame, f"Color Detections: {len(color_targets)}", 
                       (10, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Depth Detections: {len(depth_targets)}", 
                       (10, info_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
            cv2.putText(annotated_frame, f"Total Targets: {len(all_targets)}", 
                       (10, info_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            return {
                'nearest_target': nearest_target,
                'all_targets': all_targets,
                'color_targets': color_targets,
                'depth_targets': depth_targets,
                'annotated_frame': annotated_frame,
                'target_count': len(all_targets),
                'depth_processed': depth_processed,
                'color_mask': mask_red  # 返回颜色掩码用于调试
            }
            
        except Exception as e:
            self.get_logger().error(f"双重检测目标错误: {e}")
            return None

    def detect_contours(self, depth_8bit, depth_frame):
        """检测轮廓，保持原始形状"""
        try:
            # 对深度图进行边缘检测
            edges = cv2.Canny(depth_8bit, 50, 150, apertureSize=3)
            
            # 形态学操作，连接断开的边缘
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            # 寻找轮廓
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            contours_data = []
            for contour in contours:
                area = cv2.contourArea(contour)
                
                if area > 15000:  # 面积阈值
                    # 计算轮廓的周长和圆度
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        
                        if circularity > 0.3:  # 圆度阈值
                            # 计算轮廓的几何中心
                            M = cv2.moments(contour)
                            if M["m00"] != 0:
                                center_x = int(M["m10"] / M["m00"])
                                center_y = int(M["m01"] / M["m00"])
                            else:
                                # 如果无法计算重心，使用边界框中心
                                x, y, w, h = cv2.boundingRect(contour)
                                center_x = x + w // 2
                                center_y = y + h // 2
                            
                            # 获取边界框
                            bbox = cv2.boundingRect(contour)
                            
                            contours_data.append({
                                'contour': contour,
                                'center': (center_x, center_y),
                                'bbox': bbox,
                                'area': area,
                                'circularity': circularity
                            })
            
            return contours_data if contours_data else None
            
        except Exception as e:
            self.get_logger().error(f"轮廓检测错误: {e}")
            return None

    def extract_key_points_from_contour(self, contour, depth_frame):
        """从检测到的轮廓中提取关键点（最上、最下、最左、最右的点）"""
        try:
            # 获取轮廓的所有点
            contour_points = contour.reshape(-1, 2)
            
            # 找到最上、最下、最左、最右的点
            top_point_idx = np.argmin(contour_points[:, 1])     # y坐标最小的点
            bottom_point_idx = np.argmax(contour_points[:, 1])  # y坐标最大的点
            left_point_idx = np.argmax(contour_points[:, 0])   
            right_point_idx = np.argmin(contour_points[:, 0]) 
            
            top_point = tuple(contour_points[top_point_idx])
            bottom_point = tuple(contour_points[bottom_point_idx])
            left_point = tuple(contour_points[left_point_idx])
            right_point = tuple(contour_points[right_point_idx])
            
            key_points = {}
            
            # 获取上点的3D坐标
            top_coords = self.calculate_3d_coordinates(top_point[0], top_point[1], depth_frame)
            if top_coords:
                key_points['top'] = {
                    'point': top_point,
                    'coords': top_coords
                }
            
            # 获取下点的3D坐标
            bottom_coords = self.calculate_3d_coordinates(bottom_point[0], bottom_point[1], depth_frame)
            if bottom_coords:
                key_points['bottom'] = {
                    'point': bottom_point,
                    'coords': bottom_coords
                }
            
            # 获取左点的3D坐标
            left_coords = self.calculate_3d_coordinates(left_point[0], left_point[1], depth_frame)
            if left_coords:
                key_points['left'] = {
                    'point': left_point,
                    'coords': left_coords
                }
            
            # 获取右点的3D坐标
            right_coords = self.calculate_3d_coordinates(right_point[0], right_point[1], depth_frame)
            if right_coords:
                key_points['right'] = {
                    'point': right_point,
                    'coords': right_coords
                }
            
            return key_points
            
        except Exception as e:
            self.get_logger().error(f"轮廓关键点提取错误: {e}")
            return {}

    def calculate_3d_coordinates(self, center_x, center_y, depth_frame):
        """计算3D坐标"""
        try:
            if depth_frame is None:
                return None
                
            # 确保坐标在图像范围内
            height, width = depth_frame.shape[:2]
            x, y = int(center_x), int(center_y)
            
            if x < 0 or x >= width or y < 0 or y >= height:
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
                return None
            
            # 使用中位数作为深度值
            depth_value = np.median(depth_values)
            
            if depth_value > 0:
                # 检查深度图的单位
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
                return coords
            else:
                return None
                
        except Exception as e:
            return None

    def draw_target_annotation(self, frame, target_info, color):
        """绘制目标标注，使用原始轮廓形状"""
        try:
            # 绘制原始轮廓
            cv2.drawContours(frame, [target_info['contour']], -1, color, 3)
            
            # 绘制中心点
            cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 8, (255, 255, 255), -1)
            cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 8, color, 2)
            
            # 绘制边界框（可选）
            x, y, w, h = target_info['bbox']
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)  # 青色边界框
            
            # 绘制关键点和标注
            key_points = target_info['key_points']
            point_colors = {
                'top': (255, 0, 255),     # 紫色
                'bottom': (0, 255, 255),  # 黄色
                'left': (255, 255, 0),    # 青色
                'right': (0, 255, 0)      # 绿色
            }
            
            # 计算上下点的平均xyz坐标
            if 'top' in key_points and 'bottom' in key_points:
                top_coords = key_points['top']['coords']
                bottom_coords = key_points['bottom']['coords']
                if top_coords and bottom_coords:  # 确保两个点都有有效的坐标
                    # 计算平均坐标
                    avg_x = (top_coords['x'] + bottom_coords['x']) / 2
                    avg_y = (top_coords['y'] + bottom_coords['y']) / 2
                    avg_z = (top_coords['z'] + bottom_coords['z']) / 2
                    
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
                    
                    # 绘制关键点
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
                f"Circularity: {target_info['circularity']:.2f}",
                f"Center 2D: ({target_info['center_x']}, {target_info['center_y']})",
                f"BBox: {target_info['bbox']}",
                f"Source: {target_info.get('detection_source', 'unknown')}"
            ]
            
            # 添加计算出的中心点坐标信息
            if 'calculated_center' in target_info:
                center = target_info['calculated_center']
                info_texts.append(f"Calculated Center 3D: ({center['x']}, {center['y']}, {center['z']})")
            
            # 添加左右点角度计算信息
            if 'left' in key_points and 'right' in key_points:
                left_coords = key_points['left']['coords']
                right_coords = key_points['right']['coords']
                if left_coords and right_coords:
                    zj = abs(left_coords['x']) + abs(right_coords['x'])
                    d = right_coords['z'] - left_coords['z']
                    if zj != 0:
                        angle_rad = math.atan(d / zj)
                        angle_deg = math.degrees(angle_rad)
                        info_texts.append(f"L-R Angle: d={d}, zj={zj}, angle={angle_deg:.2f}°")
            
            # 只有在有有效3D坐标时才显示3D信息
            if target_info['z'] > 0:
                info_texts.append(f"Center 3D: ({target_info['x']}, {target_info['y']}, {target_info['z']})")
            else:
                info_texts.append("3D: No depth data")
            
            for i, text in enumerate(info_texts):
                cv2.putText(frame, text, (10, y_offset + (text_line + i) * 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                           
        except Exception as e:
            self.get_logger().error(f"绘制标注错误: {e}")

    def publish_worker(self):
        """发布工作线程"""
        self.get_logger().info("发布线程启动")
        
        while self.running:
            try:
                # 检查是否已获取相机内参
                if not self.camera_params_received:
                    time.sleep(0.1)
                    continue
                    
                # 发布目标信息
                with self.frame_lock:
                    if self.latest_target_info and self.latest_target_info['nearest_target']:
                        target = self.latest_target_info['nearest_target']
                        
                        # 使用通过上下两点计算的中心坐标
                        key_points = target['key_points']
                        if 'top' in key_points and 'bottom' in key_points:
                            top_coords = key_points['top']['coords']
                            bottom_coords = key_points['bottom']['coords']
                            
                            if (top_coords and bottom_coords and 
                                85 < abs(top_coords['y'] - bottom_coords['y']) < 115 and 
                                abs(top_coords['z'] - bottom_coords['z']) < 25):  # 确保两个点都有有效的坐标
                                
                                if self.current_annotated_frame is not None:
                                    # 复制当前帧用于标注
                                    annotated_frame = self.current_annotated_frame.copy()
                                    
                                    # 绘制满足条件的目标轮廓
                                    self.draw_target_annotation(annotated_frame, target, (0, 255, 0))  # 绿色轮廓表示满足条件
                                    
                                    # 在图像上添加满足条件的标识
                                    cv2.putText(annotated_frame, "TARGET VALID", (10, 50), 
                                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
                       
                                    avg_x = (top_coords['x'] + bottom_coords['x']) / 2
                                    avg_y = (top_coords['y'] + bottom_coords['y']) / 2
                                    avg_z = (top_coords['z'] + bottom_coords['z']) / 2
                                    self.get_logger().info(f"计算的中心坐标: X={avg_x:.1f}, Y={avg_y:.1f}, Z={avg_z:.1f}")
                                    
                                    # 打印角度信息
                                    if 'left' in key_points and 'right' in key_points:
                                        left_coords = key_points['left']['coords']
                                        right_coords = key_points['right']['coords']
                                        if left_coords and right_coords:
                                            zj = abs(left_coords['x']) + abs(right_coords['x'])
                                            d = right_coords['z'] - left_coords['z']
                                            if zj != 0:
                                                angle_rad = math.atan(d / zj)
                                                angle_deg = math.degrees(angle_rad)
                                                self.get_logger().info(f"角度计算: zj={zj}, d={d}, angle={angle_deg:.2f}°")
                                    
                                    # 将标注后的图像放入显示队列（如果队列不满的话）
                                    try:
                                        display_data = {
                                            'frame': annotated_frame,
                                            'depth_display': None,  # 这里可以传入深度图如果需要的话
                                            'depth_processed': None,
                                            'timestamp': time.time()
                                        }
                                        self.display_queue.put_nowait(display_data)
                                    except queue.Full:
                                        pass  # 队列满了就跳过
                                
                                # 计算平均坐标作为中心点
                                camera_center_x = (top_coords['x'] + bottom_coords['x']) / 2
                                camera_center_y = (top_coords['y'] + bottom_coords['y']) / 2
                                camera_center_z = (top_coords['z'] + bottom_coords['z']) / 2
                                
                                # 转换单位：相机坐标从厘米转换为米
                                camera_x_m = camera_center_x / 100.0  # 厘米转米
                                camera_y_m = camera_center_y / 100.0  # 厘米转米
                                camera_z_m = camera_center_z / 100.0  # 厘米转米
                                
                                # 新的坐标计算方式（结合雷达数据）
                                final_x = self.radar_x + camera_z_m + float(0.13) # 雷达x（米）+ 相机z（米）
                                final_y = self.radar_y - camera_x_m  # 雷达y（米）+ 相机x（米）
                                final_z = self.radar_z + camera_y_m             # 雷达z（米）
                                
                                # 计算新的角度 - 基于左右两点的z坐标差值和x坐标绝对值之和
                                angle = 0.0  # 默认角度
                                if 'left' in key_points and 'right' in key_points:
                                    left_coords = key_points['left']['coords']
                                    right_coords = key_points['right']['coords']
                                    
                                    if left_coords and right_coords:
                                        # zj = 左右两点x坐标绝对值之和
                                        zj = abs(left_coords['x']) + abs(right_coords['x'])
                                        
                                        # d = 右边z值 - 左边z值
                                        d = right_coords['z'] - left_coords['z']
                                        
                                        # 计算角度: atan(d/zj) 转为度数
                                        if zj != 0:  # 避免除以零
                                            angle_rad = math.atan(d / zj)
                                            angle = -(math.degrees(angle_rad))                          
                                            radians = math.radians(angle)  # 将角度转换为弧度
                                            juili = 0.7
                                            # 计算正弦值

                                            if angle>0:
                                                sina = abs(math.sin(radians))
                                                cosa = abs(math.cos(radians))
                                                first_x = final_x - (juili * cosa)
                                                first_y = final_y - (juili * sina)
                                                first_z = final_z
                                                last_x = final_x + (juili * cosa)
                                                last_y = final_y + (juili * sina)
                                                last_z = final_z
                                            if angle<0:
                                                sina = abs(math.sin(radians))
                                                cosa = abs(math.cos(radians))
                                                first_x = final_x -(juili * cosa)
                                                first_y = final_y + (juili * sina)
                                                first_z  = final_z   
                                                last_x = final_x +(juili * cosa)
                                                last_y = final_y - (juili * sina) 
                                                last_z = final_z
                                
                                pose_msg = ColorRGBA()
                                pose_msg.r = float(final_x)
                                pose_msg.g = float(final_y)
                                pose_msg.b = float(final_z)
                                pose_msg.a = float(angle)
                                self.pub_target_pose.publish(pose_msg)
                                
                                # 发布第一个点坐标
                                first_msg = ColorRGBA()
                                first_msg.r = float(first_x)
                                first_msg.g = float(first_y)
                                first_msg.b = float(first_z)
                                first_msg.a = float(angle)
                                self.pub_target_first.publish(first_msg)
                                
                                # 发布最后一个点坐标
                                last_msg = ColorRGBA()
                                last_msg.r = float(last_x)
                                last_msg.g = float(last_y)
                                last_msg.b = float(last_z)
                                last_msg.a = float(angle)
                                self.pub_target_last.publish(last_msg)
                                
                                # 发布其他信息
                                self.pub_target_color.publish(Int32(data=target['color_code']))
                                self.pub_shape_type.publish(Float64(data=100.0))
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
        """显示工作线程 - 增强版，显示多个窗口"""
        self.get_logger().info("显示线程启动")
        
        while self.running:
            try:
                display_data = self.display_queue.get(timeout=0.1)
                color_frame = display_data['frame']
                depth_display = display_data['depth_display']
                depth_processed = display_data['depth_processed']  # 处理后的深度图
                
                # 计算并显示FPS
                fps = self.calculate_fps()
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(color_frame, fps_text, (color_frame.shape[1] - 150, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # 显示检测到的目标数量和来源信息
                with self.frame_lock:
                    if self.latest_target_info:
                        target_count = self.latest_target_info['target_count']
                        color_count = len(self.latest_target_info.get('color_targets', []))
                        depth_count = len(self.latest_target_info.get('depth_targets', []))
                        
                        count_text = f"Total: {target_count} (C:{color_count}, D:{depth_count})"
                        cv2.putText(color_frame, count_text, (color_frame.shape[1] - 300, 70), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # 显示最近目标的检测源
                        if self.latest_target_info['nearest_target']:
                            source = self.latest_target_info['nearest_target'].get('detection_source', 'unknown')
                            source_text = f"Nearest from: {source.upper()}"
                            cv2.putText(color_frame, source_text, (color_frame.shape[1] - 250, 110), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                # 显示相机内参状态
                camera_status = "Camera Params: OK" if self.camera_params_received else "Camera Params: Waiting..."
                status_color = (0, 255, 0) if self.camera_params_received else (0, 255, 255)
                cv2.putText(color_frame, camera_status, (10, color_frame.shape[0] - 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
                
                # 显示雷达数据
                radar_text = f"Radar: X={self.radar_x:.3f}, Y={self.radar_y:.3f}, Z={self.radar_z:.3f}"
                cv2.putText(color_frame, radar_text, (10, color_frame.shape[0] - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
                # 显示主要的RGB检测结果
                cv2.imshow("RGB Detection", color_frame)
                
                # 显示深度图
                if depth_display is not None and depth_display.size > 0:
                    cv2.imshow("Depth Original", depth_display)
                
                # 显示处理后的深度图（带轮廓检测结果）
                #if depth_processed is not None and depth_processed.size > 0:
                 #   cv2.imshow("Depth Processed", depth_processed)
                
                # 显示颜色掩码（如果存在）
                with self.frame_lock:
                    if (hasattr(self, 'current_red_mask') and 
                        self.current_red_mask is not None and 
                        self.current_red_mask.size > 0):
                        
                        # 创建彩色版本的掩码用于更好的可视化
                        mask_colored = cv2.cvtColor(self.current_red_mask, cv2.COLOR_GRAY2BGR)
                        mask_colored[self.current_red_mask > 0] = [0, 0, 255]  # 红色区域显示为红色
                        
                  #      cv2.imshow("Red Mask", mask_colored)
                    
                    # 显示HSV图像（可选，用于调试）
                   # if (hasattr(self, 'current_hsv') and 
                    #    self.current_hsv is not None and 
                     #   self.current_hsv.size > 0 and
                      #  self.show_hsv):
                        
                        # 将HSV转换回BGR用于显示
                       # hsv_display = cv2.cvtColor(self.current_hsv, cv2.COLOR_HSV2BGR)
                        #cv2.imshow("HSV", hsv_display)
                
                # 检测按键
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    self.running = False
                    break
                #elif key == ord('h'):  # 按H键切换HSV显示
                 #   self.show_hsv = not getattr(self, 'show_hsv', True)
                  #  if not self.show_hsv:
                   #     cv2.destroyWindow("HSV")
                elif key == ord('m'):  # 按M键切换掩码显示
                    self.show_mask = not getattr(self, 'show_mask', True)
                    if not self.show_mask:
                        cv2.destroyWindow("Red Mask")
                        
            except queue.Empty:
                continue
            except Exception as e:
                self.get_logger().error(f"显示错误: {e}")

    def destroy_node(self):
        """清理资源 - 增强版"""
        self.get_logger().info("正在关闭节点...")
        self.running = False
        
        # 等待线程结束
        threads = ['target_processing_thread', 'publish_thread', 'display_thread']
        for thread_name in threads:
            if hasattr(self, thread_name):
                getattr(self, thread_name).join(timeout=2)
        
        # 关闭所有窗口
        window_names = [
            "RGB Detection", 
            "Depth Original", 
            "Depth Processed", 
            "Red Mask", 
            "HSV"
        ]
        
        for window_name in window_names:
            try:
                cv2.destroyWindow(window_name)
            except:
                pass
        
        cv2.destroyAllWindows()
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