#!/usr/bin/env python3
# coding=utf-8
from pathlib import Path
import rclpy
from rclpy.node import Node
import cv2
import depthai as dai
import numpy as np
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Point
from geometry_msgs.msg import PointStamped
import time
import threading
from collections import deque
import json

numClasses = 1
blob = Path(__file__).parent.joinpath("/home/kevin/shijue_ws/src/depthai_ros2dds/depthai_ros2/best_openvino_2022.1_6shave.blob")
model = dai.OpenVINO.Blob(blob)
dim = next(iter(model.networkInputs.values())).dims
W, H = dim[:2]

output_name, output_tenser = next(iter(model.networkOutputs.items()))
if "yolov6" in output_name:
    numClasses = output_tenser.dims[2] - 5
else:
    numClasses = output_tenser.dims[2] // 3 - 5

# fmt: off
labelMap = [
"hou", "hu", "kongque", "lang", "xiang"
]
# fmt: on
topLeft = dai.Point2f(0.4, 0.4)
bottomRight = dai.Point2f(0.6, 0.6)

def create_pipeline(device=None):
    # Create pipeline
    pipeline = dai.Pipeline()

    # Define sources and outputs
    camRgb = pipeline.create(dai.node.ColorCamera)
    detectionNetwork = pipeline.create(dai.node.YoloDetectionNetwork)

    xoutRgb = pipeline.create(dai.node.XLinkOut)
    xoutNN = pipeline.create(dai.node.XLinkOut)

    xoutRgb.setStreamName("image")
    xoutNN.setStreamName("detections")

    # Properties
    camRgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setFps(30)
    camRgb.setIspScale(2, 3)
    camRgb.setPreviewSize(W, H)
    camRgb.setInterleaved(False)
    camRgb.setPreviewKeepAspectRatio(False)
    
    # 添加自动白平衡和自动对焦
    camRgb.initialControl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
    camRgb.initialControl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.AUTO)

    # Network specific settings
    detectionNetwork.setBlob(model)
    detectionNetwork.setConfidenceThreshold(0.55)

    # Yolo specific parameters
    detectionNetwork.setNumClasses(numClasses)
    detectionNetwork.setCoordinateSize(4)
    detectionNetwork.setAnchors([])
    detectionNetwork.setAnchorMasks({})
    detectionNetwork.setIouThreshold(0.5)

    # Linking
    camRgb.isp.link(xoutRgb.input)
    camRgb.preview.link(detectionNetwork.input)
    detectionNetwork.out.link(xoutNN.input)

    return pipeline


class VisionNode(Node):
    def __init__(self, name):
        super().__init__(name)
        # 发布者设置
        self.center_pub = self.create_publisher(Point, 'zzjnp', 10)  # 中心点像素坐标
        self.pub4 = self.create_publisher(Float64, "pose_label", 15)  # 改为物品标签序号
        
        # 新增发布者：目标数量
        self.target_count_pub = self.create_publisher(Float64, 'pose_count', 10)  # 目标数量
        
        # 新增发布者：每个类别的统计数量
        self.class_stats_pub = self.create_publisher(String, 'class_statistics', 10)  # 类别统计
        
        # 添加缓冲区用于滤波
        self.buffer_size = 5
        self.x_buffer = deque(maxlen=self.buffer_size)
        self.y_buffer = deque(maxlen=self.buffer_size)
        
        # 帧率计算相关
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        
        # 物体坐标数据
        self.objectX = 0
        self.objectY = 0
        self.label_id = 404  # 物品标签序号，默认404表示无目标
        
        # 画面尺寸相关
        self.frame_width = W  # 使用预览尺寸宽度
        self.frame_height = H  # 使用预览尺寸高度
        self.frame_center_x = self.frame_width // 2
        self.frame_center_y = self.frame_height // 2
        
        # 定义中间正方形识别区域 (边长为画面最小边的50%)
        roi_size_ratio = 0.55
        # 取画面宽度和高度的最小值作为基准，确保正方形完全在画面内
        min_dimension = min(self.frame_width, self.frame_height)
        self.roi_size = int(min_dimension * roi_size_ratio)
        self.roi_width = self.roi_size
        self.roi_height = self.roi_size
        self.roi_x1 = (self.frame_width - self.roi_width) // 2
        self.roi_y1 = (self.frame_height - self.roi_height) // 2
        self.roi_x2 = self.roi_x1 + self.roi_width
        self.roi_y2 = self.roi_y1 + self.roi_height
        
        # 初始化中心点坐标为画面中心
        self.center_point = Point(
            x=float(self.frame_center_x),
            y=float(self.frame_center_y),
            z=0.0
        )
        
        # 消息初始化
        self.msg_label = Float64()  # 物品标签序号
        self.msg_target_count = Float64()  # 目标数量消息
        
        # 存储所有检测到的目标信息
        self.detected_targets = []
        
        # 存储类别统计信息
        self.class_counts = {}
        
        # 目标发布轮换控制 - 快速切换策略
        self.publish_count = 0  # 当前目标已发布次数
        self.current_target_index = 0  # 当前发布的目标索引
        self.target_publish_cycles = {  # 每个目标需要发布的次数（快速轮换）
            1: 0,   # 1个目标：持续发布同一个目标
            2: 18,  # 2个目标：每个发布1秒 (18次)，快速切换
            3: 12   # 3个目标：每个发布0.67秒 (12次)，快速切换
        }
        
        # 5帧检测结果缓存
        self.frame_buffer_size = 8
        self.detection_buffer = deque(maxlen=self.frame_buffer_size)  # 存储5帧的检测结果
        self.best_detection_result = None  # 存储最佳检测结果
        
        # 类别统计相关变量
        self.class_stats_buffer = deque(maxlen=self.frame_buffer_size)  # 存储5帧的类别统计结果
        self.stable_class_stats = None  # 稳定的类别统计结果
        
        # 设置初始值（当没有物体检测时）
        self.reset_messages()
        
        # 创建定时器，每55.6ms发布一次数据 (18Hz)
        self.publish_timer = self.create_timer(1.0/18.0, self.publish_data)
        
        # 启动视觉处理线程
        self.vision_thread = threading.Thread(target=self.process_frames, daemon=True)
        self.vision_thread.start()
        
        self.get_logger().info(f"Vision node initialized - Frame center: ({self.frame_center_x}, {self.frame_center_y}), Default label: 404")
        self.get_logger().info(f"ROI detection area: ({self.roi_x1}, {self.roi_y1}) to ({self.roi_x2}, {self.roi_y2}) - Size: {self.roi_width}x{self.roi_height}")
        self.get_logger().info("Publishers: zzjnp (only single target), pose_label/pose_count (when detected), class_statistics (stable results)")
        self.get_logger().info("zzjnp publishing strategy: Single target=target coordinates, Other cases=default center")
        self.get_logger().info("class_statistics: Published when stable results found in 5-frame buffer")
        self.get_logger().info("All targets ordered by x-coordinate (left to right), only ROI targets processed")

    def reset_messages(self):
        """重置所有消息，没有目标时设置默认值"""
        self.detected_targets = []  # 清空目标列表
        self.class_counts = {}  # 清空类别统计
        
        # 重置轮换发布计数器
        self.publish_count = 0
        self.current_target_index = 0

    def update_best_detection(self):
        """更新最佳检测结果（目标数量最多的一帧）"""
        if len(self.detection_buffer) == 0:
            return
            
        # 找出目标数量最多的检测结果
        best_frame = max(self.detection_buffer, key=lambda x: len(x['targets']))
        
        # 更新最佳检测结果
        self.best_detection_result = best_frame
        
        # 使用最佳检测结果更新当前数据
        if len(best_frame['targets']) > 0:
            # 按照x坐标从小到大排序目标列表
            sorted_targets = sorted(best_frame['targets'], key=lambda target: target['pixel_x'])
            
            # 检查目标数量是否发生变化，如果变化则重置轮换计数器
            if len(sorted_targets) != len(self.detected_targets):
                self.publish_count = 0
                self.current_target_index = 0
            
            # 更新目标列表和类别统计
            self.detected_targets = sorted_targets
            self.class_counts = best_frame['class_counts']
            
            # 使用第一个目标（x坐标最小的）作为主要目标
            first_target = sorted_targets[0]
            
            # 更新消息数据
            self.msg_label.data = float(first_target['label'])
            self.msg_target_count.data = float(len(sorted_targets))
            
            # 更新中心点坐标为主要目标中心点
            self.center_point = Point(
                x=float(first_target['pixel_x']),
                y=float(first_target['pixel_y']),
                z=0.0
            )
        else:
            # 没有检测到目标时重置
            self.reset_messages()
            self.center_point = Point(
                x=float(self.frame_center_x),
                y=float(self.frame_center_y),
                z=0.0
            )

    def update_stable_class_stats(self):
        """更新稳定的类别统计结果"""
        if len(self.class_stats_buffer) < self.frame_buffer_size:
            return
        
        # 统计最近5帧中每种统计结果出现的次数
        stats_frequency = {}
        
        for frame_stats in self.class_stats_buffer:
            total_count = sum(frame_stats.values()) if frame_stats else 0
            
            # 将统计结果转换为可哈希的字符串格式
            stats_key = json.dumps(frame_stats, sort_keys=True)
            
            if stats_key not in stats_frequency:
                stats_frequency[stats_key] = {
                    'count': 0,
                    'total_objects': total_count,
                    'class_counts': frame_stats
                }
            stats_frequency[stats_key]['count'] += 1
        
        # 检查是否有相同总数量的统计结果
        if len(stats_frequency) > 0:
            # 按出现次数排序，取出现次数最多的结果
            most_frequent = max(stats_frequency.values(), key=lambda x: x['count'])
            
            # 只有当出现次数大于1时才认为是稳定的
            if most_frequent['count'] > 1:
                self.stable_class_stats = most_frequent['class_counts']
            else:
                self.stable_class_stats = None
        else:
            self.stable_class_stats = None

    def apply_buffer_filter(self, x, y):
        """应用缓冲区滤波"""
        self.x_buffer.append(x)
        self.y_buffer.append(y)
        
        # 返回缓冲区的平均值
        filtered_x = sum(self.x_buffer) / len(self.x_buffer)
        filtered_y = sum(self.y_buffer) / len(self.y_buffer)
        
        return filtered_x, filtered_y

    def update_fps(self):
        """更新帧率计算"""
        self.frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        if elapsed_time >= 1.0:  # 每秒更新一次FPS
            self.fps = self.frame_count / elapsed_time
            self.frame_count = 0
            self.start_time = current_time

    def publish_data(self):
        """定时发布数据"""
        try:
            # 发布中心点坐标到zzjnp话题（有目标时发布目标坐标，无目标时发布默认值）
            if len(self.detected_targets) > 0:
                # 有目标时发布第一个目标的坐标（按x坐标排序后的第一个）
                target = self.detected_targets[0]
                target_center_point = Point(
                    x=float(target['pixel_x']),
                    y=float(target['pixel_y']),
                    z=float(0)  # 目标序号
                )
                self.center_pub.publish(target_center_point)
                if len(self.detected_targets) == 1:
                    print(f"📍 单目标发布: ({target['pixel_x']},{target['pixel_y']})")
                else:
                    print(f"📍 多目标发布第一个: ({target['pixel_x']},{target['pixel_y']}) (共{len(self.detected_targets)}个目标)")
            else:
                # 无目标时发布默认值
                default_center_point = Point(
                    x=540.0,
                    y=360.0,
                    z=0.0
                )
                self.center_pub.publish(default_center_point)
                print(f"📍 无目标发布默认值: (540,360)")
            
            # 只在有目标检测时发布标签，pose_count只在目标数量>=2时发布2
            if len(self.detected_targets) > 0:
                self.pub4.publish(self.msg_label)
                
            # pose_count话题：只有目标数量>=2时才发布2，其他情况不发布
            if len(self.detected_targets) >= 2:
                count_msg = Float64()
                count_msg.data = 2.0
                self.target_count_pub.publish(count_msg)

            # 发布类别统计信息 - 使用稳定的检测结果
            if self.stable_class_stats is not None and sum(self.stable_class_stats.values()) > 0:
                class_stats_data = {
                    "timestamp": time.time(),
                    "total_objects": sum(self.stable_class_stats.values()),
                    "class_counts": {},
                    "status": "stable"  # 标记为稳定状态
                }
                
                # 按照固定顺序添加所有类别信息（即使数量为0）
                for label_id, label_name in enumerate(labelMap):
                    count = self.stable_class_stats.get(label_id, 0)  # 如果没有检测到，数量为0
                    
                    class_stats_data["class_counts"][str(label_id)] = {
                        "name": label_name,
                        "count": count
                    }
                
                # 发布JSON格式的类别统计信息
                class_stats_msg = String()
                class_stats_msg.data = json.dumps(class_stats_data)
                self.class_stats_pub.publish(class_stats_msg)
                print(f"📊 发布稳定类别统计: 总目标数={sum(self.stable_class_stats.values())}")
                
        except Exception as e:
            self.get_logger().error(f"Error publishing data: {e}")

    def process_frames(self):
        """处理视频帧的主函数"""
        try:
            with dai.Device() as device:
                pipeline = create_pipeline(device)
                device.startPipeline(pipeline)
                
                # 获取队列
                imageQueue = device.getOutputQueue("image")
                detectQueue = device.getOutputQueue(name="detections")
                
                # 窗口设置
                rgbWindowName = "rgb"
                cv2.namedWindow(rgbWindowName)
                
                # 数据存储
                frameRgb = None
                detections = []
                
                self.get_logger().info("Starting frame processing loop")
                
                while not device.isClosed():
                    # 获取数据
                    imageData = imageQueue.tryGet()
                    detData = detectQueue.tryGet()

                    if detData is not None:
                        detections = detData.detections

                    if imageData is not None:
                        frameRgb = imageData.getCvFrame()
                        
                        # 更新实际帧尺寸（第一次获取帧时）
                        if self.frame_width != frameRgb.shape[1] or self.frame_height != frameRgb.shape[0]:
                            self.frame_width = frameRgb.shape[1]
                            self.frame_height = frameRgb.shape[0]
                            self.frame_center_x = self.frame_width // 2
                            self.frame_center_y = self.frame_height // 2
                            
                            # 重新计算ROI区域 (正方形)
                            roi_size_ratio = 0.55
                            min_dimension = min(self.frame_width, self.frame_height)
                            self.roi_size = int(min_dimension * roi_size_ratio)
                            self.roi_width = self.roi_size
                            self.roi_height = self.roi_size
                            self.roi_x1 = (self.frame_width - self.roi_width) // 2
                            self.roi_y1 = (self.frame_height - self.roi_height) // 2
                            self.roi_x2 = self.roi_x1 + self.roi_width
                            self.roi_y2 = self.roi_y1 + self.roi_height
                            
                            self.get_logger().info(f"Updated frame center: ({self.frame_center_x}, {self.frame_center_y})")
                            self.get_logger().info(f"Updated ROI area: ({self.roi_x1}, {self.roi_y1}) to ({self.roi_x2}, {self.roi_y2})")
                        
                        # 绘制识别区域矩形框
                        self.draw_roi_region(frameRgb)
                        
                        # 绘制画面中心点标记
                        cv2.circle(frameRgb, (self.frame_center_x, self.frame_center_y), 3, (255, 255, 255), -1)
                        cv2.circle(frameRgb, (self.frame_center_x, self.frame_center_y), 8, (255, 255, 255), 1)
                        
                        # 更新帧率
                        self.update_fps()
                        
                        # 处理检测结果
                        self.draw_detection(frameRgb, detections)
                        self.draw_fps(frameRgb, self.fps)
                        
                        cv2.imshow(rgbWindowName, frameRgb)

                    key = cv2.waitKey(1)
                    if key == ord("q"):
                        break
                        
        except Exception as e:
            self.get_logger().error(f"Error in frame processing: {e}")

    def draw_roi_region(self, frame):
        """绘制识别区域矩形框"""
        # 绘制半透明的识别区域背景
        overlay = frame.copy()
        cv2.rectangle(overlay, (self.roi_x1, self.roi_y1), (self.roi_x2, self.roi_y2), (0, 255, 0), -1)
        alpha = 0.1  # 透明度
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # 绘制识别区域边框
        cv2.rectangle(frame, (self.roi_x1, self.roi_y1), (self.roi_x2, self.roi_y2), (0, 255, 0), 2)
        
        # 添加文字标识
        self.draw_text(frame, "Detection ROI (Square)", (self.roi_x1 + 10, self.roi_y1 - 10), (0, 255, 0))
        
        # 在四个角添加标记
        corner_size = 20
        # 左上角
        cv2.line(frame, (self.roi_x1, self.roi_y1), (self.roi_x1 + corner_size, self.roi_y1), (0, 255, 0), 3)
        cv2.line(frame, (self.roi_x1, self.roi_y1), (self.roi_x1, self.roi_y1 + corner_size), (0, 255, 0), 3)
        # 右上角
        cv2.line(frame, (self.roi_x2, self.roi_y1), (self.roi_x2 - corner_size, self.roi_y1), (0, 255, 0), 3)
        cv2.line(frame, (self.roi_x2, self.roi_y1), (self.roi_x2, self.roi_y1 + corner_size), (0, 255, 0), 3)
        # 左下角
        cv2.line(frame, (self.roi_x1, self.roi_y2), (self.roi_x1 + corner_size, self.roi_y2), (0, 255, 0), 3)
        cv2.line(frame, (self.roi_x1, self.roi_y2), (self.roi_x1, self.roi_y2 - corner_size), (0, 255, 0), 3)
        # 右下角
        cv2.line(frame, (self.roi_x2, self.roi_y2), (self.roi_x2 - corner_size, self.roi_y2), (0, 255, 0), 3)
        cv2.line(frame, (self.roi_x2, self.roi_y2), (self.roi_x2, self.roi_y2 - corner_size), (0, 255, 0), 3)

    def is_target_in_roi(self, center_x, center_y):
        """检查目标中心点是否在ROI区域内"""
        return (self.roi_x1 <= center_x <= self.roi_x2 and 
                self.roi_y1 <= center_y <= self.roi_y2)

    def draw_text(self, frame, text, org, color=(255, 255, 255)):
        """绘制文本"""
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def draw_fps(self, frame, fps):
        """在帧上绘制FPS"""
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    def frame_norm(self, frame, bbox):
        """标准化边界框坐标"""
        normVals = np.full(len(bbox), frame.shape[0])
        normVals[::2] = frame.shape[1]
        return (np.clip(np.array(bbox), 0, 1) * normVals).astype(int)

    def draw_detection(self, frame, detections):
        """绘制检测结果"""
        object_detected = False  # 标志是否检测到物体
        current_targets = []  # 当前帧的目标列表
        current_class_counts = {}  # 当前帧的类别统计
        roi_target_count = 0  # ROI区域内的目标数量
        
        # 处理所有检测到的目标
        for i, detection in enumerate(detections):
            bbox = self.frame_norm(frame, (detection.xmin, detection.ymin, detection.xmax, detection.ymax))
            
            # 计算检测框的中心点像素坐标
            center_x_pixel = (bbox[0] + bbox[2]) // 2
            center_y_pixel = (bbox[1] + bbox[3]) // 2
            
            # 检查目标是否在ROI区域内
            is_in_roi = self.is_target_in_roi(center_x_pixel, center_y_pixel)
            
            # 获取标签名
            label_name = "unknown"
            if 0 <= detection.label < len(labelMap):
                label_name = labelMap[detection.label]
            
            # 根据是否在ROI区域内设置不同的显示样式
            if is_in_roi:
                # ROI区域内的目标用红色边框和实心圆点
                bbox_color = (0, 0, 255)  # 红色
                circle_color = (0, 0, 255)  # 红色
                roi_target_count += 1
                roi_status = "[ROI]"
            else:
                # ROI区域外的目标用灰色边框和空心圆点
                bbox_color = (128, 128, 128)  # 灰色
                circle_color = (128, 128, 128)  # 灰色
                roi_status = "[OUT]"
       
            # 显示标签名、置信度、标签序号和ROI状态
            self.draw_text(frame, f"{roi_status} {label_name}[{detection.label}]: {detection.confidence:.2%}", 
                          (bbox[0] + 10, bbox[1] + 20))
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), bbox_color, 2)
            
            # 绘制中心点
            if is_in_roi:
                cv2.circle(frame, (center_x_pixel, center_y_pixel), 5, circle_color, -1)  # 实心圆
            else:
                cv2.circle(frame, (center_x_pixel, center_y_pixel), 5, circle_color, 2)  # 空心圆
            
            # 显示目标编号
            self.draw_text(frame, f"Target {i+1}", (bbox[0] + 10, bbox[1] + 35))
            
            # 只处理ROI区域内的目标
            if is_in_roi:
                # 存储ROI区域内的目标信息（只包含像素坐标）
                target_info = {
                    'pixel_x': center_x_pixel,
                    'pixel_y': center_y_pixel,
                    'spatial_x': 0,  # 没有深度信息，设置为0
                    'spatial_y': 0,  # 没有深度信息，设置为0
                    'label': detection.label,
                    'confidence': detection.confidence
                }
                current_targets.append(target_info)
                
                # 统计ROI区域内的类别数量
                if detection.label in current_class_counts:
                    current_class_counts[detection.label] += 1
                else:
                    current_class_counts[detection.label] = 1
                
                # ROI区域内第一个检测到的物体作为主要目标
                if len(current_targets) == 1:
                    # 应用缓冲区滤波（只处理像素坐标）
                    filtered_x, filtered_y = self.apply_buffer_filter(center_x_pixel, center_y_pixel)
                    
                    self.objectX = int(filtered_x)
                    self.objectY = int(filtered_y)
                
                object_detected = True
        
        # 在画面上显示ROI区域内的目标统计信息
        roi_info_text = f"ROI Targets: {roi_target_count}/{len(detections)}"
        self.draw_text(frame, roi_info_text, (10, self.frame_height - 30), (0, 255, 0))
        
        # 将当前帧的检测结果添加到缓冲区（只包含ROI区域内的目标）
        frame_detection = {
            'targets': current_targets,
            'class_counts': current_class_counts,
            'timestamp': time.time()
        }
        self.detection_buffer.append(frame_detection)
        
        # 将当前帧的类别统计添加到类别统计缓冲区
        self.class_stats_buffer.append(current_class_counts)
        
        # 更新最佳检测结果
        self.update_best_detection()
        
        # 更新稳定的类别统计结果
        self.update_stable_class_stats()
        
        # 如果ROI区域内没有检测到物体，清空缓冲区并重置
        if not object_detected:
            # 添加空检测结果到缓冲区
            empty_detection = {
                'targets': [],
                'class_counts': {},
                'timestamp': time.time()
            }
            self.detection_buffer.append(empty_detection)
            
            # 添加空的类别统计到缓冲区
            self.class_stats_buffer.append({})
            
            # 如果缓冲区中所有帧都没有检测到目标，则重置
            if all(len(frame['targets']) == 0 for frame in self.detection_buffer):
                self.center_point = Point(
                    x=float(self.frame_center_x),
                    y=float(self.frame_center_y),
                    z=0.0
                )
                self.reset_messages()

def main(args=None):
    try:
        rclpy.init(args=args)
        node = VisionNode("vision_node")
        
        # 使用多线程执行器
        executor = rclpy.executors.MultiThreadedExecutor()
        executor.add_node(node)
        
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass
        finally:
            node.destroy_node()
            rclpy.shutdown()
            cv2.destroyAllWindows()
            
    except Exception as e:
        print(f"Error in main: {e}")
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()