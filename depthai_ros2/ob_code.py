from pyzbar.pyzbar import decode
import rclpy
from rclpy.node import Node
import cv2
import numpy as np
from cv_bridge import CvBridge
from std_msgs.msg import Float64, Int32, ColorRGBA  # Added ColorRGBA import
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

    def color_image_callback(self, msg):
        """彩色图像回调函数"""
        try:
            # 将ROS图像消息转换为OpenCV格式
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # 将图像数据放入队列，与深度图同步
            with self.image_sync_lock:
                self.latest_color_frame = cv_image
                self.latest_color_timestamp = msg.header.stamp
                self.check_and_process_images()
                
        except Exception as e:
            self.get_logger().error(f'彩色图像处理错误: {e}')

    def depth_image_callback(self, msg):
        """深度图像回调函数"""
        try:
            # 将ROS深度图像消息转换为OpenCV格式
            cv_image = self.cv_bridge.imgmsg_to_cv2(msg, "16UC1")
            
            # 将图像数据放入队列，与彩色图同步
            with self.image_sync_lock:
                self.latest_depth_frame = cv_image
                self.latest_depth_timestamp = msg.header.stamp
                self.check_and_process_images()
                
        except Exception as e:
            self.get_logger().error(f'深度图像处理错误: {e}')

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

    def check_and_process_images(self):
        """检查并处理同步的图像数据"""
        if (self.latest_color_frame is not None and 
            self.latest_depth_frame is not None and
            self.camera_params_received):
            
            # 检查时间戳是否接近（允许小的时间差）
            if abs((self.latest_color_timestamp.sec + self.latest_color_timestamp.nanosec * 1e-9) - 
                   (self.latest_depth_timestamp.sec + self.latest_depth_timestamp.nanosec * 1e-9)) < 0.1:
                
                # 调用新的图像配对处理函数
                self.process_frame_pair(
                    self.latest_color_frame.copy(),
                    self.latest_depth_frame.copy(),
                    time.time()
                )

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
                self.max_depth_range = min(percentile_95, 2000)  # 最多2.5m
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
            return np.zeros_like(depth_frame, dtype=np.uint8)

    def __init__(self, name):
        super().__init__(name)
        
        # ROS发布器
        self.pub_barcode = self.create_publisher(Float64, "barcode_value", 15)
        self.pub_qrcode = self.create_publisher(Float64, "qrcode_value", 15)
        self.pub_target_x = self.create_publisher(Float64, "target_pose_x", 15)
        self.pub_target_y = self.create_publisher(Float64, "target_pose_y", 15)
        self.pub_target_z = self.create_publisher(Float64, "target_pose_z", 15)
        self.pub_target_color = self.create_publisher(Int32, "target_color", 15)
        self.pub_target_angle = self.create_publisher(Float64, "target_angle", 15)
        # 新增：ColorRGBA发布器用于发布融合后的坐标
        self.pub_target_pose = self.create_publisher(ColorRGBA, "target_pose", 15)
        
        self.cv_bridge = CvBridge()
        self.vs_tf = 0.0
        
        # 新增：雷达数据初始化
        self.radar_x = 0.0
        self.radar_y = 0.0  
        self.radar_z = 0.0
        
        # QoS配置
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        
        # 订阅vs_tf话题
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")

        # 新增：订阅雷达数据
        self.sub_radar_x = self.create_subscription(Float64, 'pose_mid_x', self.radar_x_callback, qos_profile)
        self.sub_radar_y = self.create_subscription(Float64, 'pose_mid_y', self.radar_y_callback, qos_profile)
        self.sub_radar_z = self.create_subscription(Float64, 'pose_mid_z', self.radar_z_callback, qos_profile)
        self.get_logger().info("Subscriptions created for radar data (pose_mid_x, pose_mid_y, pose_mid_z)")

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
        self.barcode_lock = threading.Lock()
        self.image_sync_lock = threading.Lock()
        
        # 图像同步相关
        self.latest_color_frame = None
        self.latest_depth_frame = None
        self.latest_color_timestamp = None
        self.latest_depth_timestamp = None
        
        # 线程间通信队列
        self.image_queue = queue.Queue(maxsize=2)  # 减小队列避免延迟
        self.barcode_queue = queue.Queue(maxsize=2)  # 条码识别队列
        self.display_queue = queue.Queue(maxsize=2)  # 显示队列
        
        # 共享变量
        self.latest_target_info = None
        self.latest_barcode_results = []  # 存储条码识别结果
        
        # FPS计算相关
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # 相机内参初始化（默认值，会被camera_info覆盖）
        self.camera_params = {
            'fx': 1075.0, 'fy': 1075.0, 'cx': 960.0, 'cy': 540.0
        }
        self.camera_params_received = False
        
        # 深度图显示相关
        self.depth_range_initialized = False
        self.min_depth_range = 200
        self.max_depth_range = 2000
        
        # 距离限制设置（添加120cm的距离限制）
        self.max_detection_distance = 120  # 120厘米
        
        # 启动处理线程
        self.start_threads()

    def start_threads(self):
        """启动所有处理线程"""
        # 快速目标检测线程
        self.target_processing_thread = threading.Thread(target=self.target_processing_worker, daemon=True)
        self.target_processing_thread.start()
        
        # 异步条码识别线程
        self.barcode_thread = threading.Thread(target=self.barcode_processing_worker, daemon=True)
        self.barcode_thread.start()
        
        # 结果发布线程
        self.publish_thread = threading.Thread(target=self.publish_worker, daemon=True)
        self.publish_thread.start()
        
        # 显示线程
        self.display_thread = threading.Thread(target=self.display_worker, daemon=True)
        self.display_thread.start()

    def target_processing_worker(self):
        """快速目标检测工作线程"""
        print("目标检测线程启动")
        
        while self.running:
            try:
                # 获取图像数据
                frame_data = self.image_queue.get(timeout=0.1)
                color_frame = frame_data['color']
                depth_frame = frame_data['depth']
                depth_display = frame_data.get('depth_display')
                
                # 只做目标检测，不做条码识别
                target_info = self.detect_targets_fast(color_frame, depth_frame)
                
                # 准备显示帧
                if target_info:
                    # 更新共享变量
                    with self.frame_lock:
                        self.latest_target_info = target_info
                    
                    # 异步发送条码识别任务
                    try:
                        barcode_data = {
                            'frame': color_frame.copy(),  # 这里复制用于条码识别
                            'timestamp': frame_data['timestamp']
                        }
                        self.barcode_queue.put_nowait(barcode_data)
                    except queue.Full:
                        pass  # 条码识别队列满了就跳过，不影响主流程
                    
                    # 合并条码结果到显示帧
                    display_frame = target_info['annotated_frame'].copy()
                else:
                    # 没有目标检测结果时，使用原始彩色帧
                    display_frame = color_frame.copy()
                    
                    # 清空共享变量
                    with self.frame_lock:
                        self.latest_target_info = None
                
                # 无论是否有目标，都添加条码标注
                with self.barcode_lock:
                    for barcode_result in self.latest_barcode_results:
                        display_frame = self.draw_barcode(display_frame, barcode_result)
                
                # 将处理后的图像放入显示队列
                try:
                    display_data = {
                        'frame': display_frame,
                        'timestamp': frame_data['timestamp']
                    }
                    
                    # 如果有深度显示数据，也加入
                    if depth_display is not None:
                        display_data['depth_display'] = depth_display
                        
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
                print(f"目标检测处理错误: {e}")

    def detect_targets_fast(self, color_frame, depth_frame):
        """快速目标检测（使用二值化识别黑色目标）- 添加距离限制"""
        try:
            # 复制一份用于标注
            annotated_frame = color_frame.copy()
            
            # 转换为灰度图
            gray = cv2.cvtColor(color_frame, cv2.COLOR_BGR2GRAY)
            
            # 方法1: 简单阈值化 - 识别较暗的区域作为黑色目标
            # 阈值可以根据实际情况调整，这里使用50作为阈值
            _, binary_simple = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY_INV)
            
            # 方法2: Otsu阈值化 - 自动选择最佳 阈值
            _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # 选择使用简单阈值化
            binary_mask = binary_simple
            
            # 形态学操作去除噪声
            kernel = np.ones((5,5), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)  # 去除小噪点
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)  # 填充小孔洞
            
            # 可选：进一步的噪声过滤
            kernel_large = np.ones((7,7), np.uint8)
            binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_large)
            
            all_targets = []
            
            # 查找轮廓
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 过滤轮廓：面积大小和形状比例
            valid_contours = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 8000:  # 最小面积阈值
                    # 获取边界矩形
                    x, y, w, h = cv2.boundingRect(cnt)
                    aspect_ratio = w / h if h != 0 else 0
                    
                    # 过滤掉太细长或太扁的目标
                    if 0 < aspect_ratio < 0.15:  # 调整比例范围
                        valid_contours.append(cnt)
            
            # 如果有多个目标，选择面积最大的几个
            if len(valid_contours) > 1:
                valid_contours = sorted(valid_contours, key=cv2.contourArea, reverse=True)[:1]
            
            # 处理每个有效轮廓
            for cnt in valid_contours:
                x, y, w, h = cv2.boundingRect(cnt)
                center_x = x + w//2
                center_y = y + h//2
                
                # 计算3D坐标
                coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                if coords:
                    # 检查距离限制：只有z值小于120厘米才处理
                    if coords['z'] < self.max_detection_distance:
                        target_info = {
                            'x': coords['x'], 
                            'y': coords['y'], 
                            'z': coords['z'],
                            'color': 'black',  # 标识为黑色目标
                            'color_code': 3,   # 使用3作为黑色的颜色代码
                            'center_x': center_x, 
                            'center_y': center_y,
                            'bbox': (x, y, w, h), 
                            'area': cv2.contourArea(cnt)
                        }
                        all_targets.append(target_info)
                        
                        # 绘制标注（使用白色边框以便在深色背景上可见）
                        self.draw_target_annotation(annotated_frame, target_info, (255, 255, 255))
                    else:
                        # 距离超过120cm，绘制红色边框表示超出范围，但不添加到目标列表
                        cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                        cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)
                        # 显示距离信息
                        distance_text = f"Too far: {coords['z']}cm (>{self.max_detection_distance}cm)"
                        cv2.putText(annotated_frame, distance_text, (x, y-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # 选择最近的目标
            nearest_target = None
            if all_targets:
                all_targets.sort(key=lambda t: t['z'])
                nearest_target = all_targets[0]
                nearest_target['angle'] = math.degrees(math.atan2(nearest_target['x'], nearest_target['z'])) if nearest_target['z'] != 0 else 0.0
            
            return {
                'nearest_target': nearest_target,
                'all_targets': all_targets,
                'annotated_frame': annotated_frame,
                'target_count': len(all_targets),
                'binary_mask': binary_mask  # 返回二值化掩码用于调试
            }
            
        except Exception as e:
            print(f"目标检测错误: {e}")
            return None

    def barcode_processing_worker(self):
        """异步条码识别工作线程"""
        print("条码识别线程启动")
        
        while self.running:
            try:
                barcode_data = self.barcode_queue.get(timeout=0.2)
                frame = barcode_data['frame']
                
                # 执行多尺度条码识别
                barcode_results = self.process_barcodes_multiscale(frame)
                
                # 更新共享的条码结果
                with self.barcode_lock:
                    self.latest_barcode_results = barcode_results
                        
            except queue.Empty:
                continue
            except Exception as e:
                print(f"条码识别错误: {e}")

    def process_barcodes_multiscale(self, frame):
        """优化的多尺度条码识别（简化但高效）"""
        try:
            all_barcodes = []
            
            # 转换为灰度图
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 精选的处理方法（只保留最有效的）
            processed_frames = []
            
            # 1. 原始灰度图
            processed_frames.append(("original", gray_frame))
            
            # 2. 锐化处理
            kernel_sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            sharpened = cv2.filter2D(gray_frame, -1, kernel_sharpen)
            processed_frames.append(("sharpened", sharpened))
            
            # 3. 对比度增强
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray_frame)
            processed_frames.append(("enhanced", enhanced))
            
            # 4. 组合处理（锐化+增强）
            sharp_enhanced = cv2.filter2D(enhanced, -1, kernel_sharpen)
            processed_frames.append(("sharp_enhanced", sharp_enhanced))
            
            # 5. 适度的多尺度检测（避免过度处理）
            scales = [1.0, 1.5, 2.0, 0.8]  # 保持适度的缩放
            
            for scale in scales:
                if scale != 1.0:
                    h, w = gray_frame.shape
                    new_h, new_w = int(h * scale), int(w * scale)
                    
                    # 使用合适的插值方法
                    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
                    scaled_frame = cv2.resize(gray_frame, (new_w, new_h), interpolation=interpolation)
                    
                    # 对缩放后的图像只做基本处理
                    processed_frames.append((f"scaled_{scale}", scaled_frame))
                    
                    # 只对放大的图像做锐化
                    if scale > 1.0:
                        scaled_sharp = cv2.filter2D(scaled_frame, -1, kernel_sharpen)
                        processed_frames.append((f"scaled_sharp_{scale}", scaled_sharp))
            
            # 6. 尝试一些二值化方法（但限制数量）
            # 自适应阈值
            try:
                adaptive_thresh = cv2.adaptiveThreshold(gray_frame, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
                processed_frames.append(("adaptive", adaptive_thresh))
            except:
                pass
            
            # 在每个处理后的图像上尝试识别
            found_codes = set()  # 避免重复识别同一个码
            
            for process_name, processed_frame in processed_frames:
                try:
                    barcodes = decode(processed_frame)
                    for barcode in barcodes:
                        if barcode.type == "I25":
                            continue
                        
                        code_text = barcode.data.decode('utf-8')
                        
                        # 避免重复
                        code_key = f"{barcode.type}_{code_text}"
                        if code_key not in found_codes:
                            found_codes.add(code_key)
                            
                            # 调整坐标（如果是缩放的图像）
                            polygon = barcode.polygon
                            if "scaled_" in process_name:
                                # 提取缩放因子
                                parts = process_name.split("_")
                                for part in parts:
                                    try:
                                        scale_factor = float(part)
                                        polygon = [(int(p[0] / scale_factor), int(p[1] / scale_factor)) for p in polygon]
                                        break
                                    except ValueError:
                                        continue
                            
                            barcode_result = {
                                'type': barcode.type,
                                'text': code_text,
                                'polygon': polygon,
                                'method': process_name
                            }
                            all_barcodes.append(barcode_result)
                            
                            print(f"识别到{barcode.type}码：{code_text} (方法: {process_name})")
                            
                            # 尝试发布数值
                            try:
                                code_value = float(code_text)
                                if barcode.type in ["EAN13", "CODE128", "CODE39", "EAN8", "UPCA", "UPCE"]:
                                    self.pub_barcode.publish(Float64(data=code_value))
                                elif barcode.type in ["QRCODE"]:
                                    self.pub_qrcode.publish(Float64(data=code_value))
                            except ValueError:
                                pass
                                
                except Exception as e:
                    # 静默处理错误，避免干扰
                    continue
            
            return all_barcodes
            
        except Exception as e:
            print(f"条码处理错误: {e}")
            return []

    def calculate_3d_coordinates(self, center_x, center_y, depth_frame):
        """计算3D坐标"""
        try:
            depth_value = depth_frame[int(center_y), int(center_x)]
            if depth_value > 0:
                Z = depth_value / 10.0  # 转换为厘米
                
                # 计算像素偏移
                fx, fy = self.camera_params['fx'], self.camera_params['fy']
                cx, cy = self.camera_params['cx'], self.camera_params['cy']
                
                dx_pixel = center_x - cx
                dy_pixel = center_y - cy
                
                # 计算实际坐标
                X = (dx_pixel * Z) / fx
                Y = -(dy_pixel * Z) / fy
                
                return {'x': int(X), 'y': int(Y), 'z': int(Z)}
        except Exception as e:
            print(f"3D坐标计算错误: {e}")
        return None

    def draw_target_annotation(self, frame, target_info, color):
        """绘制目标标注（针对黑色目标优化）"""
        x, y, w, h = target_info['bbox']
        
        # 绘制边框和中心点
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)  # 加粗边框
        cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 8, color, -1)
        
        # 绘制信息文本，添加距离限制状态
        texts = [
            f"{target_info['color'].capitalize()} Area: {int(target_info['area'])}",
            f"X: {target_info['x']} cm",
            f"Y: {target_info['y']} cm", 
            f"Z: {target_info['z']} cm (Valid: <{self.max_detection_distance}cm)"
        ]
        
        # 为文本添加背景以提高可读性
        for i, text in enumerate(texts):
            text_y = y - 15 + i * 25
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            
            # 绘制文本背景
            cv2.rectangle(frame, (x, text_y - text_height - 5), 
                         (x + text_width, text_y + 5), (0, 0, 0), -1)
            
            # 绘制文本
            cv2.putText(frame, text, (x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    def draw_barcode(self, frame, barcode_result):
        """在图像上绘制条码位置和信息"""
        try:
            if barcode_result['polygon']:
                # 绘制边框
                points = np.array(barcode_result['polygon'], dtype=np.int32)
                points = points.reshape((-1, 1, 2))
                cv2.polylines(frame, [points], True, (0, 255, 0), 3)
                
                # 绘制数据标签
                x = points[0][0][0]
                y = points[0][0][1]
                font = cv2.FONT_HERSHEY_SIMPLEX
                text = f"{barcode_result['text']} ({barcode_result['method']})"
                (text_width, text_height), _ = cv2.getTextSize(text, font, 0.8, 2)
                cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), (0, 0, 0), -1)
                cv2.putText(frame, text, (x, y - 10), font, 0.8, (0, 255, 0), 2)
        except Exception as e:
            print(f"绘制条码错误: {e}")
        
        return frame

    def publish_worker(self):
        """发布工作线程"""
        print("发布线程启动")
        
        while self.running:
            try:
                # 发布目标信息
                with self.frame_lock:
                    if self.latest_target_info and self.latest_target_info['nearest_target']:
                        target = self.latest_target_info['nearest_target']
                        # 只有距离小于120cm的目标才发布坐标信息
                        if target['z'] < self.max_detection_distance:
                            self.pub_target_x.publish(Float64(data=float(target['x'])))
                            self.pub_target_y.publish(Float64(data=float(target['y'])))
                            self.pub_target_z.publish(Float64(data=float(target['z'])))
                            self.pub_target_color.publish(Int32(data=target['color_code']))
                            self.pub_target_angle.publish(Float64(data=target['angle']))
                            
                            # 新的坐标计算方式（结合雷达数据）
                            # 将相机坐标从厘米转换为米
                            camera_x_m = target['x'] / 100.0  # 厘米转米
                            camera_y_m = target['y'] / 100.0  # 厘米转米
                            camera_z_m = target['z'] / 100.0  # 厘米转米
                            
                            # 计算融合后的最终坐标
                            final_x = self.radar_x + camera_z_m + 0.22  # 雷达x（米）+ 相机z（米）+ 偏移
                            final_y = self.radar_y - camera_x_m         # 雷达y（米）- 相机x（米）
                            final_z = self.radar_z + camera_y_m         # 雷达z（米）+ 相机y（米）
                            
                            # 发布融合后的坐标，使用ColorRGBA消息
                            target_pose_msg = ColorRGBA()
                            target_pose_msg.r = float(final_x)  # 最终x坐标
                            target_pose_msg.g = float(final_y)  # 最终y坐标
                            target_pose_msg.b = float(final_z)  # 最终z坐标
                            target_pose_msg.a = 1.0             # 找到目标标志
                            
                            self.pub_target_pose.publish(target_pose_msg)
                            
                            # 打印调试信息
                            self.get_logger().debug(f'融合坐标 - X: {final_x:.3f}m, Y: {final_y:.3f}m, Z: {final_z:.3f}m')
                            
                        else:
                            # 距离超过限制时发布零值
                            self.pub_target_x.publish(Float64(data=0.0))
                            self.pub_target_y.publish(Float64(data=0.0))
                            self.pub_target_z.publish(Float64(data=0.0))
                            self.pub_target_color.publish(Int32(data=0))
                            self.pub_target_angle.publish(Float64(data=0.0))
                            
                            # 融合坐标也发布零值
                            target_pose_msg = ColorRGBA()
                            target_pose_msg.r = 0.0
                            target_pose_msg.g = 0.0
                            target_pose_msg.b = 0.0
                            target_pose_msg.a = 0.0  # 目标太远标志
                            self.pub_target_pose.publish(target_pose_msg)
                            
                    else:
                        # 没有目标时发布零值
                        self.pub_target_x.publish(Float64(data=0.0))
                        self.pub_target_y.publish(Float64(data=0.0))
                        self.pub_target_z.publish(Float64(data=0.0))
                        self.pub_target_color.publish(Int32(data=0))
                        self.pub_target_angle.publish(Float64(data=0.0))
                        
                        # 融合坐标也发布零值
                        target_pose_msg = ColorRGBA()
                        target_pose_msg.r = 0.0
                        target_pose_msg.g = 0.0
                        target_pose_msg.b = 0.0
                        target_pose_msg.a = 0.0  # 无目标标志
                        self.pub_target_pose.publish(target_pose_msg)
                
                time.sleep(0.02)  # 50Hz发布频率
                
            except Exception as e:
                print(f"发布错误: {e}")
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
        """显示工作线程"""
        print("显示线程启动")
        
        while self.running:
            try:
                display_data = self.display_queue.get(timeout=0.1)
                frame = display_data['frame']
                
                # 计算并显示FPS
                fps = self.calculate_fps()
                fps_text = f"FPS: {fps:.1f}"
                cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # 显示距离限制信息
                distance_limit_text = f"Max Distance: {self.max_detection_distance}cm"
                cv2.putText(frame, distance_limit_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                
                # 显示雷达数据
                radar_text = f"Radar: X={self.radar_x:.2f}m, Y={self.radar_y:.2f}m, Z={self.radar_z:.2f}m"
                cv2.putText(frame, radar_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
                
                # 显示条码识别数量
                with self.barcode_lock:
                    barcode_count = len(self.latest_barcode_results)
                if barcode_count > 0:
                    barcode_text = f"Barcodes: {barcode_count}"
                    cv2.putText(frame, barcode_text, (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # 显示相机内参状态
                if not self.camera_params_received:
                    cv2.putText(frame, "Waiting for camera params...", (10, 190), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                # 显示当前检测状态和融合坐标
                with self.frame_lock:
                    if self.latest_target_info and self.latest_target_info['nearest_target']:
                        target = self.latest_target_info['nearest_target']
                        if target['z'] < self.max_detection_distance:
                            # 计算融合坐标用于显示
                            camera_x_m = target['x'] / 100.0
                            camera_y_m = target['y'] / 100.0  
                            camera_z_m = target['z'] / 100.0
                            final_x = self.radar_x + camera_z_m + 0.13
                            final_y = self.radar_y - camera_x_m
                            final_z = self.radar_z + camera_y_m
                            
                            status_text = f"Target Valid: Z={target['z']}cm"
                            status_color = (0, 255, 0)  # 绿色
                            fusion_text = f"Fusion: X={final_x:.2f}m, Y={final_y:.2f}m, Z={final_z:.2f}m"
                            cv2.putText(frame, fusion_text, (10, 270), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        else:
                            status_text = f"Target Too Far: Z={target['z']}cm"
                            status_color = (0, 0, 255)  # 红色
                    else:
                        status_text = "No Target Detected"
                        status_color = (128, 128, 128)  # 灰色
                    
                    cv2.putText(frame, status_text, (10, 230), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                
                # 显示RGB图像
                cv2.imshow("RGB", frame)
                
                # 如果有深度图显示数据，也显示深度图
                if 'depth_display' in display_data:
                    depth_display = display_data['depth_display']
                    if depth_display is not None:
                        cv2.imshow("Depth", depth_display)
                
                if cv2.waitKey(1) == ord('q'):
                    self.running = False
                    break
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"显示错误: {e}")

    def destroy_node(self):
        """清理资源"""
        print("正在关闭节点...")
        self.running = False
        
        # 等待线程结束
        threads = ['target_processing_thread', 'barcode_thread', 'publish_thread', 'display_thread']
        for thread_name in threads:
            if hasattr(self, thread_name):
                getattr(self, thread_name).join(timeout=2)
        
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