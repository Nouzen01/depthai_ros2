#写一起但是蓝色不发坐标，发类型，一旦发现蓝色矩形发布话题2进行切换，只识别蓝色矩形，并给出xy
# 识别蓝色矩形，发布pose_x,pose_y,pose_j,pose_c,pose_l,pose_d话题进行绕杆时，发布话题3进行切换扫描条形码内容，扫完后切换回话题2回话题4单独巡线代码并且给坐标。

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
angle_threshold_4 = (70, 110)
angle_threshold_3 = (40, 80)

class Juxing1Node(Node):
    def vs_tf_callback(self, msg):
        self.vs_tf = msg.data
        self.get_logger().info(f'Received vs_tf: {self.vs_tf}')

    def __init__(self, name):
        super().__init__(name)
        self.pub1 = self.create_publisher(Float64, "pose_x", 15)
        self.pub2 = self.create_publisher(Float64, "pose_y", 15)
        self.pub3 = self.create_publisher(Float64, "pose_j", 15)
        self.pub4 = self.create_publisher(Float64, "pose_c", 15)
        self.pub5 = self.create_publisher(Float64, "pose_l", 15)
        self.pub6 = self.create_publisher(Float64, "pose_d", 15)
        self.cv_bridge = CvBridge()
        self.objectX = 0
        self.objectY = 0
        self.objectd = 0
        self.c = 0
        self.shape = 0
        self.j = 0
        self.l = 0
        self.d = 0
        self.valid_d_counter = 0
        self.required_valid_counts = 6
            
        self.vs_tf = 0.0
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")

        self.pipeline = self.create_pipeline()
        self.process_frames()

    def create_pipeline(self):
        print("Creating pipeline...")
        downscaleColor = True
        fps = 35
        self.buffer_size = 5
        extended_disparity = True
        subpixel = False
        lr_check = True
        median_filter = dai.MedianFilter.KERNEL_7x7
        pipeline = dai.Pipeline()

        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setInterleaved(False)

        controlIn = pipeline.create(dai.node.XLinkIn)
        controlIn.setStreamName('control')
        controlIn.out.link(cam.inputControl)

        left = pipeline.create(dai.node.MonoCamera)
        left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        left.setBoardSocket(dai.CameraBoardSocket.LEFT)  # 改为 LEFT

        right = pipeline.create(dai.node.MonoCamera)
        right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        right.setBoardSocket(dai.CameraBoardSocket.RIGHT)  # 改为 RIGHT

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setDepthAlign(dai.CameraBoardSocket.RGB)  # 改为 RGB
        cam.setFps(fps)
        if downscaleColor:
            cam.setIspScale(1, 3)

        stereo.initialConfig.setExtendedDisparity(extended_disparity)
        stereo.initialConfig.setSubpixel(subpixel)
        stereo.initialConfig.setLeftRightCheck(lr_check)
        stereo.initialConfig.setMedianFilter(median_filter)
        config = stereo.initialConfig.get()
        config.postProcessing.speckleFilter.enable = True
        config.postProcessing.speckleFilter.speckleRange = 180
        config.postProcessing.temporalFilter.enable = True
        config.postProcessing.spatialFilter.enable = True
        config.postProcessing.spatialFilter.holeFillingRadius = 2
        config.postProcessing.spatialFilter.numIterations = 1
        config.postProcessing.thresholdFilter.minRange = 100
        config.postProcessing.thresholdFilter.maxRange = 1500
        config.postProcessing.decimationFilter.decimationFactor = 1
        stereo.initialConfig.set(config)
        left.out.link(stereo.left)
        right.out.link(stereo.right)

        cam_xout = pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("rgb")
        cam.video.link(cam_xout.input)

        depth_xout = pipeline.create(dai.node.XLinkOut)
        depth_xout.setStreamName("depth")
        stereo.depth.link(depth_xout.input)

        config = dai.SpatialLocationCalculatorConfigData()
        spatialLocationCalculator = pipeline.create(dai.node.SpatialLocationCalculator)
        spatialLocationCalculator.inputConfig.setWaitForMessage(False)
        stereo.setRuntimeModeSwitch(True)
        spatialLocationCalculator.initialConfig.addROI(config)

        stereo.depth.link(spatialLocationCalculator.inputDepth)

        spatialDataOut = pipeline.create(dai.node.XLinkOut)
        spatialDataOut.setStreamName("spatialData")
        spatialLocationCalculator.out.link(spatialDataOut.input)

        spatialCalcConfigIn = pipeline.create(dai.node.XLinkIn)
        spatialCalcConfigIn.setStreamName("spatialCalcConfig")
        spatialCalcConfigIn.out.link(spatialLocationCalculator.inputConfig)

        print("Pipeline created.")
        return pipeline

    def process_frames(self):
        last_published_timestamp = None
        current_timestamp = None
        frame_counter = 0  # 帧计数器
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=6, blocking=False)
            colorQueue = device.getOutputQueue(name="rgb", maxSize=6, blocking=False)
            spatialDataQueue = device.getOutputQueue(name="spatialData", maxSize=6, blocking=False)
            spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")

            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.1)  # 确保订阅者能够处理消息
                depthFrame = depthQueue.get().getFrame()
                colorFrame = colorQueue.get().getCvFrame()
                if depthFrame is not None:
                    displayDepthFrame = cv2.normalize(depthFrame, None, 255, 0, cv2.NORM_INF, cv2.CV_8UC1)
                    displayDepthFrame = cv2.equalizeHist(displayDepthFrame)
                    displayDepthFrame = cv2.applyColorMap(displayDepthFrame, cv2.COLORMAP_JET)
                    spatialData = spatialDataQueue.get().getSpatialLocations()
                    spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
                   
                    if self.vs_tf == 1:
                        # 重置检测标志
                        self.l = 0  # 在每次检测开始时重置l的值
                        
                        # 第一部分：在整个画面中检测蓝色矩形
                        hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)
                        lower_blue = np.array([100, 43, 46])
                        upper_blue = np.array([155, 255, 255])
                        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
                        kernel_blue = np.ones((5,5), np.uint8)
                        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel_blue)
                        mask_blue = cv2.dilate(mask_blue, kernel_blue, iterations=1)
                    
                        contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                   
                        
                        # 蓝色矩形检测逻辑
                        for cnt in contours_blue:
                            area = cv2.contourArea(cnt)
                            if area > 2000:
                                x_blue, y_blue, w_blue, h_blue = cv2.boundingRect(cnt)
                                aspect_ratio = w_blue / h_blue
                                approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)
                                
                                if len(approx) == 4 and 0.80 < aspect_ratio < 1.2:
                                    angles = []
                                    for i in range(4):
                                        p1 = approx[i][0]
                                        p2 = approx[(i + 1) % 4][0]
                                        p3 = approx[(i + 2) % 4][0]
                                        v1 = p1 - p2
                                        v2 = p3 - p2
                                        dot_product = np.dot(v1, v2)
                                        magnitude_product = np.linalg.norm(v1) * np.linalg.norm(v2)
                                        angle = math.degrees(math.acos(dot_product / magnitude_product))
                                        angles.append(angle)
                                    
                                    if all(angle_threshold_4[0] < angle < angle_threshold_4[1] for angle in angles):
                                        
                                        self.l = 40  
                                        self.j = 1
                                        cv2.drawContours(colorFrame, [cnt], -1, (255, 0, 0), 2)
                                        cv2.putText(colorFrame, "Blue Rectangle", (x_blue, y_blue - 10),
                                                  cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

                        height, width = colorFrame.shape[:2]

                        # 定义ROI区域（上三分之一高度，中间三分之一宽度）
                        roi_height = int(height / 2.5)          # 高度为图像高度的三分之一
                        roi_width = int(width / 2)            # 宽度为图像宽度的三分之一
                        roi_y = 0                             # 从顶部开始
                        roi_x = int((width - roi_width) / 2)  # 水平居中

                        # 裁剪ROI区域
                        roi = colorFrame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]

                        # 将ROI转换为灰度图像
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                        # 高斯模糊，减少噪声
                        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

                        # 二值化处理（假设黑线在亮色背景上）
                        _, thresh = cv2.threshold(blurred, 140, 255, cv2.THRESH_BINARY_INV)

                        # 形态学操作，先腐蚀后膨胀，去除线内噪点
                        kernel = np.ones((7, 7), np.uint8)
                        thresh = cv2.erode(thresh, kernel, iterations=2)
                        thresh = cv2.dilate(thresh, kernel, iterations=2)

                        # 寻找轮廓
                        contours_line, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)                    
                        valid_contours = [cnt for cnt in contours_line if cv2.contourArea(cnt) > 1600]                 
                        if valid_contours:
                            current_timestamp = rclpy.clock.Clock().now()
                            # 找到面积最大的轮廓，假设为目标线
                            c = max(valid_contours, key=cv2.contourArea)

                            # 计算轮廓的外接矩形
                            x, y, w, h = cv2.boundingRect(c)
                            # 将ROI中的坐标转换为原图坐标
                            x_global = x + roi_x
                            y_global = y + roi_y

                            # 在原图上绘制外接矩形
                            cv2.rectangle(colorFrame, (x_global, y_global), (x_global + w, y_global + h), (0, 255, 255), 2)

                            # 计算轮廓中心点
                            M = cv2.moments(c)
                            if M['m00'] != 0:
                                cx = int(M['m10'] / M['m00']) + roi_x
                                cy = int(M['m01'] / M['m00']) + roi_y
                                center = (cx, cy)
                                # 在原图绘制中心点
                                cv2.circle(colorFrame, center, 5, (0, 0, 255), -1)
                          
                            else:
                                print("无法计算中心点")

                            # 将ROI中的轮廓坐标转换回原图坐标
                            c_global = c + np.array([[roi_x, roi_y]])
                            # 绘制轮廓
                            cv2.drawContours(colorFrame, [c_global], -1, (0, 255, 0), 2)
                    

                        # 绘制ROI区域矩形框
                            cv2.rectangle(colorFrame, (roi_x, roi_y), (roi_x + roi_width, roi_y + roi_height), (255, 0, 0), 2)
                        
                            centerX, centerY = x + w // 2, y + h // 2
                            if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                distance = depthFrame[centerY, centerX]
                                if 0 < distance < 2000:
                                    din = []                   
                                    
                                    self.centers = []
                                    
                                    cv2.putText(colorFrame, f"Distance: {distance} mm", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Coordinates: ({centerX}, {centerY})", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    centerX_norm = centerX / depthFrame.shape[1]
                                    centerY_norm = centerY / depthFrame.shape[0]
                                    width_norm = min(w / depthFrame.shape[1], 0.3)  # 限制最大宽度为30%
                                    height_norm = min(h / depthFrame.shape[0], 0.3)  # 限制最大高度为30%
                                    
                                    # 将ROI坐标转换为原始画面坐标
                                    roi_config = dai.SpatialLocationCalculatorConfigData()
                                    roi_config.depthThresholds.lowerThreshold = 100
                                    roi_config.depthThresholds.upperThreshold = 1500
                                    
                                    # 使用原始画面的坐标
                                    absolute_centerX = centerX + roi_x
                                    absolute_centerY = centerY + roi_y
                                    absolute_centerX_norm = absolute_centerX / colorFrame.shape[1]
                                    absolute_centerY_norm = absolute_centerY / colorFrame.shape[0]
                                    
                                    topLeft = dai.Point2f(
                                        max(0.0, min(absolute_centerX_norm - width_norm/2, 0.95)),
                                        max(0.0, min(absolute_centerY_norm - height_norm/2, 0.95))
                                    )
                                    bottomRight = dai.Point2f(
                                        max(0.05, min(absolute_centerX_norm + width_norm/2, 1.0)),
                                        max(0.05, min(absolute_centerY_norm + height_norm/2, 1.0))
                                    )
                                    
                                    if (0 <= topLeft.x < bottomRight.x <= 1 and 
                                        0 <= topLeft.y < bottomRight.y <= 1):
                                        roi_config.roi = dai.Rect(topLeft, bottomRight)
                                        cfg = dai.SpatialLocationCalculatorConfig()
                                        cfg.addROI(roi_config)
                                        spatialCalcConfigInQueue.send(cfg)

                                    spatialData = spatialDataQueue.get().getSpatialLocations()

                                for depthData in spatialData:
                                    roi = depthData.config.roi
                                    # 将标准化坐标转换为原始画面像素坐标
                                    abs_roi = roi.denormalize(width=colorFrame.shape[1], height=colorFrame.shape[0])
                                    abs_xmin = int(abs_roi.topLeft().x)
                                    abs_ymin = int(abs_roi.topLeft().y)
                                    abs_xmax = int(abs_roi.bottomRight().x)
                                    abs_ymax = int(abs_roi.bottomRight().y)
                                    
                                    # 使用原始画面的绝对坐标绘制矩形
                                    cv2.rectangle(colorFrame, (abs_xmin, abs_ymin), (abs_xmax, abs_ymax), (255, 255, 255), 5)
                                    cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x / 10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y / 10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z / 10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    self.objectX = int(depthData.spatialCoordinates.x / 10)
                                    self.objectY = int(depthData.spatialCoordinates.y / 10)
                                    self.d = int(depthData.spatialCoordinates.z / 10)
                                    x1 = int(depthData.spatialCoordinates.x / 10)
                                    y1 = int(depthData.spatialCoordinates.y / 10)
                                    z1 = int(depthData.spatialCoordinates.z / 10)
                                    cv2.putText(colorFrame, f"color: {'B'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    
                                    self.c = 0
                                    self.j = 1

                        # 绘制ROI边界
                        cv2.rectangle(colorFrame, (roi_x, roi_y),
                                    (roi_x + roi_width, roi_y + roi_height), (255, 0, 0), 2)
                    

                    if self.vs_tf == 2:
                  
                        height, width = colorFrame.shape[:2]

                        # 定义ROI区域（上三分之一高度，中间三分之一宽度）
                        roi_height = int(height / 2.5)          # 高度为图像高度的三分之一
                        roi_width = int(width / 2)            # 宽度为图像宽度的三分之一
                        roi_y = 0                             # 从顶部开始
                        roi_x = int((width - roi_width) / 2)  # 水平居中

                        # 裁剪ROI区域
                        roi = colorFrame[roi_y:roi_y + roi_height, roi_x:roi_x + roi_width]

                        # 将ROI转换为灰度图像
                        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

                        # 高斯模糊，减少噪声
                        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

                        # 二值化处理（假设黑线在亮色背景上）
                        _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)

                        # 形态学操作，先腐蚀后膨胀，去除线内噪点
                        kernel = np.ones((5, 5), np.uint8)
                        thresh = cv2.erode(thresh, kernel, iterations=2)
                        thresh = cv2.dilate(thresh, kernel, iterations=2)

                        # 寻找轮廓
                        contours_line, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   
                        valid_contours = [cnt for cnt in contours_line if cv2.contourArea(cnt) > 1600]                 
                        if valid_contours:
                            
                            # 找到面积最大的轮廓，假设为目标线
                            c = max(valid_contours, key=cv2.contourArea)

                            # 计算轮廓的外接矩形
                            x, y, w, h = cv2.boundingRect(c)
                            # 将ROI中的坐标转换为原图坐标
                            x_global = x + roi_x
                            y_global = y + roi_y

                            # 在原图上绘制外接矩形
                            cv2.rectangle(colorFrame, (x_global, y_global), (x_global + w, y_global + h), (0, 255, 255), 2)

                            # 计算轮廓中心点
                            M = cv2.moments(c)
                            if M['m00'] != 0:
                                cx = int(M['m10'] / M['m00']) + roi_x
                                cy = int(M['m01'] / M['m00']) + roi_y
                                center = (cx, cy)
                                # 在原图绘制中心点
                                cv2.circle(colorFrame, center, 5, (0, 0, 255), -1)
                          
                            else:
                                print("无法计算中心点")

                            # 将ROI中的轮廓坐标转换回原图坐标
                            c_global = c + np.array([[roi_x, roi_y]])
                            # 绘制轮廓
                            cv2.drawContours(colorFrame, [c_global], -1, (0, 255, 0), 2)
                    

                        # 绘制ROI区域矩形框
                            cv2.rectangle(colorFrame, (roi_x, roi_y), (roi_x + roi_width, roi_y + roi_height), (255, 0, 0), 2)
                        
                            centerX, centerY = x + w // 2, y + h // 2
                            if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                distance = depthFrame[centerY, centerX]
                                if 0 < distance < 2000:
                                    current_timestamp = rclpy.clock.Clock().now()
                                    din = []                   
                                    
                                    self.centers = []
                                    
                                    cv2.putText(colorFrame, f"Distance: {distance} mm", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Coordinates: ({centerX}, {centerY})", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    centerX_norm = centerX / depthFrame.shape[1]
                                    centerY_norm = centerY / depthFrame.shape[0]
                                    width_norm = min(w / depthFrame.shape[1], 0.3)  # 限制最大宽度为30%
                                    height_norm = min(h / depthFrame.shape[0], 0.3)  # 限制最大高度为30%
                                    
                                    # 将ROI坐标转换为原始画面坐标
                                    roi_config = dai.SpatialLocationCalculatorConfigData()
                                    roi_config.depthThresholds.lowerThreshold = 100
                                    roi_config.depthThresholds.upperThreshold = 1500
                                    
                                    # 使用原始画面的坐标
                                    absolute_centerX = centerX + roi_x
                                    absolute_centerY = centerY + roi_y
                                    absolute_centerX_norm = absolute_centerX / colorFrame.shape[1]
                                    absolute_centerY_norm = absolute_centerY / colorFrame.shape[0]
                                    
                                    topLeft = dai.Point2f(
                                        max(0.0, min(absolute_centerX_norm - width_norm/2, 0.95)),
                                        max(0.0, min(absolute_centerY_norm - height_norm/2, 0.95))
                                    )
                                    bottomRight = dai.Point2f(
                                        max(0.05, min(absolute_centerX_norm + width_norm/2, 1.0)),
                                        max(0.05, min(absolute_centerY_norm + height_norm/2, 1.0))
                                    )
                                    
                                    if (0 <= topLeft.x < bottomRight.x <= 1 and 
                                        0 <= topLeft.y < bottomRight.y <= 1):
                                        roi_config.roi = dai.Rect(topLeft, bottomRight)
                                        cfg = dai.SpatialLocationCalculatorConfig()
                                        cfg.addROI(roi_config)
                                        spatialCalcConfigInQueue.send(cfg)

                                    spatialData = spatialDataQueue.get().getSpatialLocations()

                                for depthData in spatialData:
                                    roi = depthData.config.roi
                                    # 将标准化坐标转换为原始画面像素坐标
                                    abs_roi = roi.denormalize(width=colorFrame.shape[1], height=colorFrame.shape[0])
                                    abs_xmin = int(abs_roi.topLeft().x)
                                    abs_ymin = int(abs_roi.topLeft().y)
                                    abs_xmax = int(abs_roi.bottomRight().x)
                                    abs_ymax = int(abs_roi.bottomRight().y)
                                    
                                    # 使用原始画面的绝对坐标绘制矩形
                                    cv2.rectangle(colorFrame, (abs_xmin, abs_ymin), (abs_xmax, abs_ymax), (255, 255, 255), 5)
                                    cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x / 10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y / 10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z / 10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    self.objectX = int(depthData.spatialCoordinates.x / 10)
                                    self.objectY = int(depthData.spatialCoordinates.y / 10)
                                    self.d = int(depthData.spatialCoordinates.z / 10)
                                    x1 = int(depthData.spatialCoordinates.x / 10)
                                    y1 = int(depthData.spatialCoordinates.y / 10)
                                    z1 = int(depthData.spatialCoordinates.z / 10)
                                   
                                    self.l = 11
                                    self.c = 0
                                    self.j = 1
                    if self.vs_tf == 3:
                        hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)
                        lower_blue = np.array([100, 43, 46])
                        upper_blue = np.array([155, 255, 255])
                        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
                        kernel = np.ones((5,5), np.uint8)      # (5,5)   iterations
                        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
                        mask_blue = cv2.dilate(mask_blue, kernel, iterations=1)        #
                    
                        contours, hierarchy = cv2.findContours (mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        for cnt in contours:
                            area = cv2.contourArea(cnt)
                            
                            x, y, w, h = cv2.boundingRect(cnt)
                            rect_area = w * h  
                            area_ratio = area / rect_area
                            aspect_ratio = w / h
                            approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)
                            
                            if area > 2000:
                                if len(approx) == 4 and 0.80<aspect_ratio<1.2:
                                    angles = []
                                    self.j=1
                                    for i in range(4):
                                        p1 = approx[i][0]
                                        p2 = approx[(i + 1) % 4][0]
                                        p3 = approx[(i + 2) % 4][0]

                                        v1 = p1 - p2
                                        v2 = p3 - p2
                                        x, y, w, h = cv2.boundingRect(cnt)
                                        dot_product = np.dot(v1, v2)
                                        magnitude_product = np.linalg.norm(v1) * np.linalg.norm(v2)

                                        angle = math.degrees(math.acos(dot_product / magnitude_product))
                                        angles.append(angle)
                                    
                                        centerX, centerY = x + w // 2, y + h // 2
                                        self.centers = []
                                    
                                    if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                        distance = depthFrame[centerY, centerX]
                                        
                                        if 0 < distance < 2000:
                                            rect = cv2.minAreaRect(approx)
                                            center, size, angle = rect
                                            din = []
                                            
                                            
                                            if angle_threshold_4[0] < angles[0] < angle_threshold_4[1] and angle_threshold_4[0] < angles[1] < angle_threshold_4[1] and angle_threshold_4[0] < angles[2] < angle_threshold_4[1] and angle_threshold_4[0] < angles[3] < angle_threshold_4[1]:
                                                current_timestamp = rclpy.clock.Clock().now()
                                                self.l =40
                                                centerX_norm = centerX / depthFrame.shape[1]
                                                centerY_norm = centerY / depthFrame.shape[0]
                                                width_norm = min(w / depthFrame.shape[1], 0.3)  # 限制最大宽度为30%
                                                height_norm = min(h / depthFrame.shape[0], 0.3)  # 限制最大高度为30%
                                                
                                                # 确保 ROI 在有效范围内
                                                topLeft = dai.Point2f(
                                                    max(0.0, min(centerX_norm - width_norm/2, 0.95)),
                                                    max(0.0, min(centerY_norm - height_norm/2, 0.95))
                                                )
                                                bottomRight = dai.Point2f(
                                                    max(0.05, min(centerX_norm + width_norm/2, 1.0)),
                                                    max(0.05, min(centerY_norm + height_norm/2, 1.0))
                                                )
                                                
                                                # 验证 ROI 的有效性
                                                if (0 <= topLeft.x < bottomRight.x <= 1 and 
                                                    0 <= topLeft.y < bottomRight.y <= 1):
                                                    config = dai.SpatialLocationCalculatorConfigData()
                                                    config.roi = dai.Rect(topLeft, bottomRight)
                                                 
                                                    cfg = dai.SpatialLocationCalculatorConfig()
                                                    cfg.addROI(config)
                                                    spatialCalcConfigInQueue.send(cfg)

                                                    spatialData = spatialDataQueue.get().getSpatialLocations()
                                                    for depthData in spatialData:
                                                        roi = depthData.config.roi
                                                        roi = roi.denormalize(width=depthFrame.shape[1], height=depthFrame.shape[0])
                                                        xmin = int(roi.topLeft().x)
                                                        ymin = int(roi.topLeft().y)
                                                        xmax = int(roi.bottomRight().x)
                                                        ymax = int(roi.bottomRight().y)

                                                        cv2.rectangle(colorFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                                        cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                                        cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 25, 78), 15)
                                                        cv2.circle(colorFrame, (int(depthData.spatialCoordinates.x ), int(depthData.spatialCoordinates.y)), 5, (0, 0, 0), 5)
                
                                                        cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x /10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                        cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y /10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                        cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z /10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                        self.objectX = int(depthData.spatialCoordinates.x / 10)
                                                        self.objectY = int(depthData.spatialCoordinates.y / 10)
                                                        self.objectd = int(depthData.spatialCoordinates.z /10)
                                                        x1 = int(depthData.spatialCoordinates.x / 10)
                                                        y1 = int(depthData.spatialCoordinates.y / 10)
                                                        z1 = int(depthData.spatialCoordinates.z / 10)

                                                        din.append(z1)
                                                        self.centers.append((x1, y1))
                                                        cv2.drawContours(colorFrame, [cnt], 0, (0, 255, 0), 2)
                                                        cv2.putText(colorFrame, f"Coordinates: ({centerX}, {centerY})", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                        cv2.circle(colorFrame, (centerX, centerY), 5, (0, 0, 255), -1)    
                                                        cv2.putText(colorFrame, f"color: {'B'}", (x, y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                        self.c = 0
                   
                    if self.vs_tf == 4:
                    
                        # 将图像转换为HSV
                        hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)
    
                        # 定义绿色的HSV范围
                        lower_green = np.array([35, 40, 40])
                        upper_green = np.array([85, 255, 255])
                        
                        # 创建掩码
                        mask = cv2.inRange(hsv, lower_green, upper_green)
                        
                        # 形态学操作去除噪声
                        kernel = np.ones((5,5), np.uint8)
                        mask = cv2.erode(mask, kernel, iterations=1)
                        mask = cv2.dilate(mask, kernel, iterations=2)
                        
                        # 找到轮廓
                        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        # 筛选面积大于2000的轮廓
                        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > 2000]
                        
                        if valid_contours:
                            # 找到最大的有效轮廓
                            largest_contour = max(valid_contours, key=cv2.contourArea)
                            
                            # 获取轮廓的矩形边界
                            x, y, w, h = cv2.boundingRect(largest_contour)
                            
                            # 计算杆子的中心点
                            center_x = x + w//2
                            center_y = y + h//2
                            
                            # 在原图上画出矩形和中心点
                            cv2.rectangle(colorFrame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                            cv2.circle(colorFrame, (center_x, center_y), 5, (0, 0, 255), -1)
                            
                            # 添加面积显示
                            area = cv2.contourArea(largest_contour)
                            cv2.putText(colorFrame, f"Area: {int(area)}", (x, y - 10),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                            
                            centerX, centerY = x + w // 2, y + h // 2
                            if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                distance = depthFrame[centerY, centerX]
                                if 0 < distance < 2000:
                                        
                                            current_timestamp = rclpy.clock.Clock().now()
                                        
                                            centerX_norm = centerX / depthFrame.shape[1]
                                            centerY_norm = centerY / depthFrame.shape[0]
                                            width_norm = min(w / depthFrame.shape[1], 0.3)  # 限制最大宽度为30%
                                            height_norm = min(h / depthFrame.shape[0], 0.3)  # 限制最大高度为30%
                                            
                                            # 确保 ROI 在有效范围内
                                            topLeft = dai.Point2f(
                                                max(0.0, min(centerX_norm - width_norm/2, 0.95)),
                                                max(0.0, min(centerY_norm - height_norm/2, 0.95))
                                            )
                                            bottomRight = dai.Point2f(
                                                max(0.05, min(centerX_norm + width_norm/2, 1.0)),
                                                max(0.05, min(centerY_norm + height_norm/2, 1.0))
                                            )
                                            
                                            # 验证 ROI 的有效性
                                            if (0 <= topLeft.x < bottomRight.x <= 1 and 
                                                0 <= topLeft.y < bottomRight.y <= 1):
                                                config = dai.SpatialLocationCalculatorConfigData()
                                                config.roi = dai.Rect(topLeft, bottomRight)
                                          
                                                cfg = dai.SpatialLocationCalculatorConfig()
                                                cfg.addROI(config)
                                                spatialCalcConfigInQueue.send(cfg)

                                                spatialData = spatialDataQueue.get().getSpatialLocations()
                                                for depthData in spatialData:
                                                    roi = depthData.config.roi
                                                    roi = roi.denormalize(width=depthFrame.shape[1], height=depthFrame.shape[0])
                                                    xmin = int(roi.topLeft().x)
                                                    ymin = int(roi.topLeft().y)
                                                    xmax = int(roi.bottomRight().x)
                                                    ymax = int(roi.bottomRight().y)

                                                    cv2.rectangle(colorFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                                    cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                                    cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 25, 78), 15)
                                                    cv2.circle(colorFrame, (int(depthData.spatialCoordinates.x ), int(depthData.spatialCoordinates.y)), 5, (0, 0, 0), 5)
            
                                                    cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x /10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                    cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y /10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                    cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z /10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                    self.objectX = int(depthData.spatialCoordinates.x / 10)
                                                    self.objectY = int(depthData.spatialCoordinates.y / 10)
                                                    self.objectd = int(depthData.spatialCoordinates.z /10)
                                                    x1 = int(depthData.spatialCoordinates.x / 10)
                                                    y1 = int(depthData.spatialCoordinates.y / 10)
                                                    z1 = int(depthData.spatialCoordinates.z / 10)
                                                    self.l =111
                                                  
                                                  
                         
                        gray = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2GRAY)
                        
                        # 使用pyzbar解码条形码
                        barcodes = decode(gray)
                        
                        # 遍历检测到的所有条形码
                        for barcode in barcodes:
                            # 提取条形码的边界框坐标
                            (x, y, w, h) = barcode.rect
                            
                            # 在图像上绘制条形码边界框
                            cv2.rectangle(colorFrame, (x, y), (x + w, y + h), (0, 255, 0), 2) 
                            
                            # 提取条形码数据并转换为字符串
                            barcode_data = barcode.data.decode("utf-8")
                            barcode_type = barcode.type
                            
                            # 在图像上显示条形码内容和类型
                            text = f"{barcode_data} ({barcode_type})"
                            cv2.putText(colorFrame, text, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                           
                            self.c = float(barcode_data)  # 设置条形码类型标识
                            self.j = 1  # 设置检测标志
                                        
                            current_timestamp = rclpy.clock.Clock().now()
        # 仅在每第二帧发布
                frame_counter += 1
                if frame_counter % 2 == 0:
                    msg = Float64(data=float(self.objectX))
                    msg1 = Float64(data=float(self.objectY))
                    msg2 = Float64(data=float(self.j))
                    msg3 = Float64(data=float(self.c))
                    msg4 = Float64(data=float(self.l))
                    msg5 = Float64(data=0.00)
                    msg6 = Float64(data=float(self.d))
                    #c为二维码数字，j为检测标志，l为检测类型，d为深度
                    
                    if last_published_timestamp is None or current_timestamp > last_published_timestamp:
                        self.pub1.publish(msg)
                        self.pub2.publish(msg1)
                        self.pub3.publish(msg2)
                        self.pub4.publish(msg3)
                        self.pub5.publish(msg4)
                        self.pub6.publish(msg6)

                        last_published_timestamp = current_timestamp
                    
                    else :
                        self.pub1.publish(msg5)
                        self.pub2.publish(msg5)
                        self.pub3.publish(msg5)
                        self.pub4.publish(msg5)
                        self.pub5.publish(msg5)
                        self.pub6.publish(msg5)
                cv2.imshow("rgb", colorFrame)
                cv2.imshow("depth", displayDepthFrame)
                if cv2.waitKey(1) == ord('q'):
                    break

        cv2.destroyAllWindows()

def main(args=None):                                       
    rclpy.init(args=args)     
                                  
    node = Juxing1Node("big_bomb")              
    rclpy.spin(node)                                        
    node.destroy_node()                                     
    rclpy.shutdown()
