from pyzbar.pyzbar import decode
import rclpy
from rclpy.node import Node
import depthai as dai
import cv2
import numpy as np
from cv_bridge import CvBridge
from std_msgs.msg import Float64, Int32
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
        
        self.cv_bridge = CvBridge()
        self.vs_tf = 0.0
        
        # 订阅者
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")

        # 多线程相关
        self.running = True
        self.frame_lock = threading.Lock()
        self.barcode_lock = threading.Lock()
        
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
        
        # 相机内参（根据分辨率自动设置）
        self.camera_params = {
            'fx': 1075.0, 'fy': 1075.0, 'cx': 960.0, 'cy': 540.0
        }

        # 创建并启动管道
        self.pipeline = self.create_pipeline()
        
        # 启动所有线程
        self.start_threads()

    def create_pipeline(self):
        """创建DepthAI管道"""
        print("Creating pipeline...")
        downscaleColor = True
        fps = 35  # 提高FPS
        extended_disparity = True
        subpixel = False
        lr_check = True
        median_filter = dai.MedianFilter.KERNEL_7x7
        pipeline = dai.Pipeline()

        # RGB相机配置
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setInterleaved(False)
        cam.setFps(fps)
        cam.initialControl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
        cam.initialControl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.AUTO)

        #if downscaleColor:
         #   cam.setIspScale(1, 3)

        # 控制输入
        controlIn = pipeline.create(dai.node.XLinkIn)
        controlIn.setStreamName('control')
        controlIn.out.link(cam.inputControl)

        # 立体相机配置
        left = pipeline.create(dai.node.MonoCamera)
        left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        left.setBoardSocket(dai.CameraBoardSocket.LEFT)

        right = pipeline.create(dai.node.MonoCamera)
        right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        right.setBoardSocket(dai.CameraBoardSocket.RIGHT)

        # 深度估计配置
        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setDepthAlign(dai.CameraBoardSocket.RGB)
        stereo.initialConfig.setExtendedDisparity(extended_disparity)
        stereo.initialConfig.setSubpixel(subpixel)
        stereo.initialConfig.setLeftRightCheck(lr_check)
        stereo.initialConfig.setMedianFilter(median_filter)

        # 简化深度后处理配置以提高速度
        config = stereo.initialConfig.get()
        config.postProcessing.speckleFilter.enable = False  # 关闭以提高速度
        config.postProcessing.temporalFilter.enable = True
        config.postProcessing.spatialFilter.enable = True
        config.postProcessing.spatialFilter.holeFillingRadius = 2
        config.postProcessing.spatialFilter.numIterations = 1
        config.postProcessing.thresholdFilter.minRange = 100
        config.postProcessing.thresholdFilter.maxRange = 1000
        config.postProcessing.decimationFilter.decimationFactor = 1
        stereo.initialConfig.set(config)

        # 连接节点
        left.out.link(stereo.left)
        right.out.link(stereo.right)

        # 输出配置
        cam_xout = pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("rgb")
        cam.video.link(cam_xout.input)

        depth_xout = pipeline.create(dai.node.XLinkOut)
        depth_xout.setStreamName("depth")
        stereo.depth.link(depth_xout.input)

        print("Pipeline created.")
        return pipeline

    def start_threads(self):
        """启动所有处理线程"""
        # 图像获取线程
        self.capture_thread = threading.Thread(target=self.image_capture_worker, daemon=True)
        self.capture_thread.start()
        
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

    def image_capture_worker(self):
        """图像获取工作线程"""
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=3, blocking=False)
            colorQueue = device.getOutputQueue(name="rgb", maxSize=3, blocking=False)
            
            print("图像获取线程启动")
            
            while self.running and rclpy.ok():
                try:
                    # 获取最新帧
                    depthDataObj = depthQueue.get()
                    colorDataObj = colorQueue.get()
                    
                    if depthDataObj is not None and colorDataObj is not None:
                        depthFrame = depthDataObj.getFrame()
                        colorFrame = colorDataObj.getCvFrame()
                        
                        if depthFrame is not None and colorFrame is not None:
                            # 更新相机内参
                            self.update_camera_params(depthFrame.shape)
                            
                            frame_data = {
                                'color': colorFrame,  # 不复制，直接传递引用提高速度
                                'depth': depthFrame,
                                'timestamp': time.time()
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
                    print(f"图像获取错误: {e}")
                    time.sleep(0.01)

    def update_camera_params(self, depth_shape):
        """根据图像尺寸更新相机内参"""
        height, width = depth_shape[:2]
        
        if width == 1920 and height == 1080:  # 1080p
            self.camera_params = {'fx': 1075.0, 'fy': 1075.0, 'cx': 960.0, 'cy': 540.0}
        elif width == 1280 and height == 720:  # 720p
            self.camera_params = {'fx': 716.0, 'fy': 716.0, 'cx': 640.0, 'cy': 360.0}
        else:
            # 估算参数
            self.camera_params = {
                'fx': width * 0.8, 'fy': width * 0.8,
                'cx': width / 2, 'cy': height / 2
            }

    def target_processing_worker(self):
        """快速目标检测工作线程"""
        print("目标检测线程启动")
        
        while self.running:
            try:
                # 获取图像数据
                frame_data = self.image_queue.get(timeout=0.1)
                color_frame = frame_data['color']
                depth_frame = frame_data['depth']
                
                # 只做目标检测，不做条码识别
                target_info = self.detect_targets_fast(color_frame, depth_frame)
                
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
                    with self.barcode_lock:
                        for barcode_result in self.latest_barcode_results:
                            display_frame = self.draw_barcode(display_frame, barcode_result)
                    
                    # 将处理后的图像放入显示队列
                    try:
                        display_data = {
                            'frame': display_frame,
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
                print(f"目标检测处理错误: {e}")

    def detect_targets_fast(self, color_frame, depth_frame):
        """快速目标检测（优化版本）"""
        try:
            # 复制一份用于标注
            annotated_frame = color_frame.copy()
            
            # 转换为HSV
            hsv = cv2.cvtColor(color_frame, cv2.COLOR_BGR2HSV)
            
            # 颜色掩码
            lower_green = np.array([35, 40, 40])
            upper_green = np.array([85, 255, 255])
            mask_green = cv2.inRange(hsv, lower_green, upper_green)
            
            lower_red1 = np.array([0, 43, 46])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([170, 43, 46])
            upper_red2 = np.array([180, 255, 255])
            mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            
            # 简化形态学操作
            kernel = np.ones((3,3), np.uint8)  # 减小kernel大小提高速度
            mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
            mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
            
            all_targets = []
            
            # 处理绿色目标
            green_contours, _ = cv2.findContours(mask_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            green_valid_contours = [cnt for cnt in green_contours if cv2.contourArea(cnt) > 1500]
            if green_valid_contours:
                green_valid_contours = [max(green_valid_contours, key=cv2.contourArea)]
                
            for cnt in green_valid_contours:
                x, y, w, h = cv2.boundingRect(cnt)
                ratio = w / h if h != 0 else 0
                if 0 < ratio < 1/1.5:
                    center_x = x + w//2
                    center_y = y + h//2
                    
                    # 计算3D坐标
                    coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                    if coords:
                        target_info = {
                            'x': coords['x'], 'y': coords['y'], 'z': coords['z'],
                            'color': 'green', 'color_code': 1,
                            'center_x': center_x, 'center_y': center_y,
                            'bbox': (x, y, w, h), 'area': cv2.contourArea(cnt)
                        }
                        all_targets.append(target_info)
                        
                        # 绘制标注
                        self.draw_target_annotation(annotated_frame, target_info, (0, 255, 0))
            
            # 处理红色目标
            red_contours, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            red_valid_contours = [cnt for cnt in red_contours if cv2.contourArea(cnt) > 1500]
            if red_valid_contours:
                red_valid_contours = [max(red_valid_contours, key=cv2.contourArea)]
                
            for cnt in red_valid_contours:
                x, y, w, h = cv2.boundingRect(cnt)
                ratio = w / h if h != 0 else 0
                if 0 < ratio < 1/1.5:
                    center_x = x + w//2
                    center_y = y + h//2
                    
                    # 计算3D坐标
                    coords = self.calculate_3d_coordinates(center_x, center_y, depth_frame)
                    if coords:
                        target_info = {
                            'x': coords['x'], 'y': coords['y'], 'z': coords['z'],
                            'color': 'red', 'color_code': 2,
                            'center_x': center_x, 'center_y': center_y,
                            'bbox': (x, y, w, h), 'area': cv2.contourArea(cnt)
                        }
                        all_targets.append(target_info)
                        
                        # 绘制标注
                        self.draw_target_annotation(annotated_frame, target_info, (0, 0, 255))
            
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
                'target_count': len(all_targets)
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
        """绘制目标标注"""
        x, y, w, h = target_info['bbox']
        
        # 绘制边框和中心点
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.circle(frame, (target_info['center_x'], target_info['center_y']), 5, color, -1)
        
        # 绘制信息文本
        texts = [
            f"{target_info['color'].capitalize()} Area: {int(target_info['area'])}",
            f"X: {target_info['x']} cm",
            f"Y: {target_info['y']} cm",
            f"Z: {target_info['z']} cm"
        ]
        
        for i, text in enumerate(texts):
            cv2.putText(frame, text, (x, y - 10 + i * 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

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
                        self.pub_target_x.publish(Float64(data=float(target['x'])))
                        self.pub_target_y.publish(Float64(data=float(target['y'])))
                        self.pub_target_z.publish(Float64(data=float(target['z'])))
                        self.pub_target_color.publish(Int32(data=target['color_code']))
                        self.pub_target_angle.publish(Float64(data=target['angle']))
                    else:
                        # 没有目标时发布零值
                        self.pub_target_x.publish(Float64(data=0.0))
                        self.pub_target_y.publish(Float64(data=0.0))
                        self.pub_target_z.publish(Float64(data=0.0))
                        self.pub_target_color.publish(Int32(data=0))
                        self.pub_target_angle.publish(Float64(data=0.0))
                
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
                
                # 显示条码识别数量
                with self.barcode_lock:
                    barcode_count = len(self.latest_barcode_results)
                if barcode_count > 0:
                    barcode_text = f"Barcodes: {barcode_count}"
                    cv2.putText(frame, barcode_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                cv2.imshow("rgb", frame)
                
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
        threads = ['capture_thread', 'target_processing_thread', 'barcode_thread', 'publish_thread', 'display_thread']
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