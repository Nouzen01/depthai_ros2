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
blob = Path(__file__).parent.joinpath("/home/dj/ros2_ws/src/depthai_ros2/depthai_ros2/all_openvino_2022.1_9shave.blob")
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
    monoResolution = dai.MonoCameraProperties.SensorResolution.THE_400_P
    # Create pipeline
    pipeline = dai.Pipeline()

    # Define sources and outputs
    camRgb = pipeline.create(dai.node.ColorCamera)
    left = pipeline.create(dai.node.MonoCamera)
    right = pipeline.create(dai.node.MonoCamera)
    stereo = pipeline.create(dai.node.StereoDepth)
    spatialLocationCalculator = pipeline.create(dai.node.SpatialLocationCalculator)
    spatialDetectionNetwork = pipeline.create(dai.node.YoloSpatialDetectionNetwork)

    xoutRgb = pipeline.create(dai.node.XLinkOut)
    disparityOut = pipeline.create(dai.node.XLinkOut)
    xoutNN = pipeline.create(dai.node.XLinkOut)

    xoutSpatialData = pipeline.create(dai.node.XLinkOut)
    xinSpatialCalcConfig = pipeline.create(dai.node.XLinkIn)

    xoutRgb.setStreamName("image")
    disparityOut.setStreamName("disp")
    xoutNN.setStreamName("detections")

    xoutSpatialData.setStreamName("spatialData")
    xinSpatialCalcConfig.setStreamName("spatialCalcConfig")

    # Properties
    camRgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
    camRgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    camRgb.setFps(30)
    camRgb.setIspScale(1, 3)
    camRgb.setPreviewSize(W, H)
    camRgb.setInterleaved(False)
    camRgb.setPreviewKeepAspectRatio(False)
    
    # 添加自动白平衡和自动对焦
    camRgb.initialControl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
    camRgb.initialControl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.AUTO)

    left.setResolution(monoResolution)
    left.setBoardSocket(dai.CameraBoardSocket.CAM_B)
    left.setFps(30)
    right.setResolution(monoResolution)
    right.setBoardSocket(dai.CameraBoardSocket.CAM_C)
    right.setFps(30)

    # 添加深度滤波器
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
    stereo.setMedianFilter(dai.MedianFilter.KERNEL_7x7)  # 添加中值滤波器
    # LR-check is required for depth alignment
    stereo.setLeftRightCheck(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)

    # Network specific settings
    spatialDetectionNetwork.setBlob(model)
    spatialDetectionNetwork.setConfidenceThreshold(0.5)

    # Yolo specific parameters
    spatialDetectionNetwork.setNumClasses(numClasses)
    spatialDetectionNetwork.setCoordinateSize(4)
    spatialDetectionNetwork.setAnchors([])
    spatialDetectionNetwork.setAnchorMasks({})
    spatialDetectionNetwork.setIouThreshold(0.5)

    # spatial specific parameters
    spatialDetectionNetwork.setBoundingBoxScaleFactor(1)
    spatialDetectionNetwork.setDepthLowerThreshold(10)
    spatialDetectionNetwork.setDepthUpperThreshold(1500)

    # Config
    config = dai.SpatialLocationCalculatorConfigData()
    config.depthThresholds.lowerThreshold = 10
    config.depthThresholds.upperThreshold = 1500
    config.roi = dai.Rect(topLeft, bottomRight)

    spatialLocationCalculator.inputConfig.setWaitForMessage(False)
    spatialLocationCalculator.initialConfig.addROI(config)

    # Linking
    camRgb.isp.link(xoutRgb.input)
    camRgb.preview.link(spatialDetectionNetwork.input)

    left.out.link(stereo.left)
    right.out.link(stereo.right)

    stereo.disparity.link(disparityOut.input)

    stereo.depth.link(spatialDetectionNetwork.inputDepth)

    spatialDetectionNetwork.passthroughDepth.link(spatialLocationCalculator.inputDepth)
    spatialDetectionNetwork.out.link(xoutNN.input)

    spatialLocationCalculator.out.link(xoutSpatialData.input)

    xinSpatialCalcConfig.out.link(spatialLocationCalculator.inputConfig)

    return pipeline, stereo.initialConfig.getMaxDisparity()


class VisionNode(Node):
    def __init__(self, name):
        super().__init__(name)
        # 发布者设置
        self.center_pub = self.create_publisher(Point, 'zzjnp', 10)  # 中心点像素坐标
        self.pub1 = self.create_publisher(Float64, "pose_x", 15)  
        self.pub2 = self.create_publisher(Float64, "pose_y", 15)
        self.pub3 = self.create_publisher(Float64, "pose_d", 15)
        self.pub4 = self.create_publisher(Float64, "pose_label", 15)  # 改为物品标签序号
        self.pub5 = self.create_publisher(Float64, "pose_yaw", 15)
        
        # 新增发布者：所有目标的像素点和目标数量
        self.all_targets_pub = self.create_publisher(PointStamped, 'all_targets_pixels', 10)  # 所有目标像素点
        self.target_count_pub = self.create_publisher(Float64, 'pose_count', 10)  # 目标数量
        
        # 新增发布者：每个类别的统计数量
        self.class_stats_pub = self.create_publisher(String, 'class_statistics', 10)  # 类别统计
        
        # 添加缓冲区用于滤波
        self.buffer_size = 5
        self.x_buffer = deque(maxlen=self.buffer_size)
        self.y_buffer = deque(maxlen=self.buffer_size)
        self.d_buffer = deque(maxlen=self.buffer_size)
        
        # 帧率计算相关
        self.frame_count = 0
        self.start_time = time.time()
        self.fps = 0
        
        # 物体坐标数据
        self.objectX = 0
        self.objectY = 0
        self.objectd = 0
        self.label_id = 404  # 物品标签序号，默认404表示无目标
        self.yaw = 0
        
        # 画面尺寸相关
        self.frame_width = W  # 使用预览尺寸宽度
        self.frame_height = H  # 使用预览尺寸高度
        self.frame_center_x = self.frame_width // 2
        self.frame_center_y = self.frame_height // 2
        
        # 定义中间正方形识别区域 (边长为画面最小边的60%)
        roi_size_ratio = 0.6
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
        self.msg_x = Float64()
        self.msg_y = Float64()
        self.msg_d = Float64()
        self.msg_label = Float64()  # 物品标签序号
        self.msg_yaw = Float64()
        self.msg_target_count = Float64()  # 目标数量消息
        
        # 存储所有检测到的目标信息
        self.detected_targets = []
        
        # 存储类别统计信息
        self.class_counts = {}
        
        # 5帧检测结果缓存
        self.frame_buffer_size = 5
        self.detection_buffer = deque(maxlen=self.frame_buffer_size)  # 存储5帧的检测结果
        self.best_detection_result = None  # 存储最佳检测结果
        
        # 设置初始值（当没有物体检测时）
        self.reset_messages()
        
        # 创建定时器，每33ms发布一次数据 (30Hz)
        self.publish_timer = self.create_timer(0.033, self.publish_data)
        
        # 启动视觉处理线程
        self.vision_thread = threading.Thread(target=self.process_frames, daemon=True)
        self.vision_thread.start()
        
        self.get_logger().info(f"Vision node initialized - Frame center: ({self.frame_center_x}, {self.frame_center_y}), Default label: 404")
        self.get_logger().info(f"ROI detection area: ({self.roi_x1}, {self.roi_y1}) to ({self.roi_x2}, {self.roi_y2}) - Size: {self.roi_width}x{self.roi_height}")
        self.get_logger().info("Publishers: zzjnp (all targets pixel coords), pose_x/y (all targets spatial coords), pose_d/yaw (always), pose_label/pose_count (only when targets detected), all_targets_pixels, class_statistics")
        self.get_logger().info("All topics will publish targets in order of x-coordinate (left to right)")
        self.get_logger().info("zzjnp topic: z field contains target index, pose_x/y topics: publish spatial coordinates for each target")
        self.get_logger().info("Only targets within the ROI (center square) will be processed for pose estimation")

    def reset_messages(self):
        """重置所有消息，没有目标时设置默认值"""
        self.msg_x.data = 0.0
        self.msg_y.data = 0.0
        self.msg_d.data = 0.0
        # self.msg_label.data = 404.0  # 不重置标签，保持上次检测值
        self.msg_yaw.data = 0.0
        # self.msg_target_count.data = 0.0  # 不重置目标数量，保持上次检测值
        self.detected_targets = []  # 清空目标列表
        self.class_counts = {}  # 清空类别统计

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
            
            # 更新目标列表和类别统计
            self.detected_targets = sorted_targets
            self.class_counts = best_frame['class_counts']
            
            # 使用第一个目标（x坐标最小的）作为主要目标
            first_target = sorted_targets[0]
            
            # 更新消息数据
            self.msg_x.data = float(first_target['spatial_x'])
            self.msg_y.data = float(first_target['spatial_y'])
            self.msg_d.data = float(first_target['spatial_z'])
            self.msg_label.data = float(first_target['label'])
            self.msg_yaw.data = 0.0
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

    def apply_buffer_filter(self, x, y, d):
        """应用缓冲区滤波"""
        self.x_buffer.append(x)
        self.y_buffer.append(y)
        self.d_buffer.append(d)
        
        # 返回缓冲区的平均值
        filtered_x = sum(self.x_buffer) / len(self.x_buffer)
        filtered_y = sum(self.y_buffer) / len(self.y_buffer)
        filtered_d = sum(self.d_buffer) / len(self.d_buffer)
        
        return filtered_x, filtered_y, filtered_d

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
            # 发布所有目标的中心点坐标到zzjnp话题（按x坐标排序）
            if len(self.detected_targets) > 0:
                # 按x坐标顺序发布每个目标的像素坐标
                for i, target in enumerate(self.detected_targets):
                    target_center_point = Point(
                        x=float(target['pixel_x']),
                        y=float(target['pixel_y']),
                        z=float(i)  # 使用z字段存储目标序号（从0开始）
                    )
                    self.center_pub.publish(target_center_point)
            else:
                # 没有目标时发布画面中心点
                self.center_pub.publish(self.center_point)
            
            # 发布所有目标的空间坐标到pose_x和pose_y话题（按x坐标排序）
            if len(self.detected_targets) > 0:
                # 按x坐标顺序发布每个目标的空间坐标
                for target in self.detected_targets:
                    pose_x_msg = Float64()
                    pose_y_msg = Float64()
                    pose_x_msg.data = float(target['spatial_x'])
                    pose_y_msg.data = float(target['spatial_y'])
                    self.pub1.publish(pose_x_msg)
                    self.pub2.publish(pose_y_msg)
            else:
                # 没有目标时发布默认值
                self.pub1.publish(self.msg_x)
                self.pub2.publish(self.msg_y)
            
            self.pub3.publish(self.msg_d)
            # 只在有目标检测时发布标签和数量，否则不发布
            if len(self.detected_targets) > 0:
                self.pub4.publish(self.msg_label)
                self.target_count_pub.publish(self.msg_target_count)
            self.pub5.publish(self.msg_yaw)
            
            # 发布所有目标的像素点到all_targets_pixels话题
            for target in self.detected_targets:
                target_msg = PointStamped()
                target_msg.header.stamp = self.get_clock().now().to_msg()
                target_msg.header.frame_id = f"target_{target['label']}"
                target_msg.point.x = float(target['pixel_x'])
                target_msg.point.y = float(target['pixel_y'])
                target_msg.point.z = float(target['label'])  # 将标签信息存储在z字段
                self.all_targets_pub.publish(target_msg)
            
            # 发布类别统计信息 - 一次性发送所有类别统计
            # 检查是否有任何类别的数量大于0
            has_targets = sum(self.class_counts.values()) > 0 if self.class_counts else False
            
            if has_targets:
                class_stats_data = {
                    "timestamp": time.time(),
                    "total_objects": sum(self.class_counts.values()),
                    "class_counts": {}
                }
                
                # 按照固定顺序添加所有类别信息（即使数量为0）
                for label_id, label_name in enumerate(labelMap):
                    count = self.class_counts.get(label_id, 0)  # 如果没有检测到，数量为0
                    
                    class_stats_data["class_counts"][str(label_id)] = {
                        "name": label_name,
                        "count": count
                    }
                
                # 发布JSON格式的类别统计信息
                class_stats_msg = String()
                class_stats_msg.data = json.dumps(class_stats_data)
                self.class_stats_pub.publish(class_stats_msg)
                
        except Exception as e:
            self.get_logger().error(f"Error publishing data: {e}")

    def process_frames(self):
        """处理视频帧的主函数"""
        try:
            with dai.Device() as device:
                pipeline, maxDisparity = create_pipeline(device)
                device.startPipeline(pipeline)
                
                # 获取队列
                imageQueue = device.getOutputQueue("image")
                dispQueue = device.getOutputQueue("disp")
                spatialDataQueue = device.getOutputQueue("spatialData")
                detectQueue = device.getOutputQueue(name="detections")
                spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
                
                # 窗口设置
                rgbWindowName = "rgb"
                depthWindowName = "depth"
                cv2.namedWindow(rgbWindowName)
                cv2.namedWindow(depthWindowName)
                
                # 数据存储
                frameRgb = None
                frameDisp = None
                depthDatas = []
                detections = []
                
                self.get_logger().info("Starting frame processing loop")
                
                while not device.isClosed():
                    # 获取数据
                    imageData = imageQueue.tryGet()
                    dispData = dispQueue.tryGet()
                    spatialData = spatialDataQueue.tryGet()
                    detData = detectQueue.tryGet()

                    if spatialData is not None:
                        depthDatas = spatialData.getSpatialLocations()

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
                            roi_size_ratio = 0.6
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
                        self.draw_spatial_locations(frameRgb, depthDatas)
                        self.draw_fps(frameRgb, self.fps)
                        
                        cv2.imshow(rgbWindowName, frameRgb)

                    if dispData is not None:
                        frameDisp = dispData.getFrame()
                        frameDisp = (frameDisp * (255 / maxDisparity)).astype(np.uint8)
                        frameDisp = cv2.applyColorMap(frameDisp, cv2.COLORMAP_JET)
                        frameDisp = np.ascontiguousarray(frameDisp)
                        
                        # 在深度图上也显示识别区域矩形框
                        self.draw_roi_region(frameDisp)
                        
                        # 在深度图上也显示画面中心点
                        cv2.circle(frameDisp, (self.frame_center_x, self.frame_center_y), 3, (255, 255, 255), -1)
                        cv2.circle(frameDisp, (self.frame_center_x, self.frame_center_y), 8, (255, 255, 255), 1)
                        
                        # 在深度图上也显示检测结果和FPS
                        self.draw_detection(frameDisp, detections)
                        self.draw_spatial_locations(frameDisp, depthDatas)
                        self.draw_fps(frameDisp, self.fps)

                        cv2.imshow(depthWindowName, frameDisp)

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
            
            if hasattr(detection, "boundingBoxMapping"):
                self.draw_text(frame, f"X: {int(detection.spatialCoordinates.x)} mm", (bbox[0] + 10, bbox[1] + 50))
                self.draw_text(frame, f"Y: {int(detection.spatialCoordinates.y)} mm", (bbox[0] + 10, bbox[1] + 65))
                self.draw_text(frame, f"Z: {int(detection.spatialCoordinates.z)} mm", (bbox[0] + 10, bbox[1] + 80))
               
                raw_x = int(detection.spatialCoordinates.x / 10)
                raw_y = int(detection.spatialCoordinates.y / 10)
                raw_d = int(detection.spatialCoordinates.z / 10)
                
                # 只处理ROI区域内的目标
                if is_in_roi:
                    # 存储ROI区域内的目标信息
                    target_info = {
                        'pixel_x': center_x_pixel,
                        'pixel_y': center_y_pixel,
                        'spatial_x': raw_x,
                        'spatial_y': raw_y,
                        'spatial_z': raw_d,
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
                        # 应用缓冲区滤波
                        filtered_x, filtered_y, filtered_d = self.apply_buffer_filter(raw_x, raw_y, raw_d)
                        
                        self.objectX = int(filtered_x)
                        self.objectY = int(filtered_y)
                        self.objectd = int(filtered_d)
                    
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
        
        # 更新最佳检测结果
        self.update_best_detection()
        
        # 如果ROI区域内没有检测到物体，清空缓冲区并重置
        if not object_detected:
            # 添加空检测结果到缓冲区
            empty_detection = {
                'targets': [],
                'class_counts': {},
                'timestamp': time.time()
            }
            self.detection_buffer.append(empty_detection)
            
            # 如果缓冲区中所有帧都没有检测到目标，则重置
            if all(len(frame['targets']) == 0 for frame in self.detection_buffer):
                self.center_point = Point(
                    x=float(self.frame_center_x),
                    y=float(self.frame_center_y),
                    z=0.0
                )
                self.reset_messages()

    def draw_spatial_locations(self, frame, spatialLocations):
        """绘制空间位置"""
        for depthData in spatialLocations:
            roi = depthData.config.roi
            roi = roi.denormalize(width=frame.shape[1], height=frame.shape[0])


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