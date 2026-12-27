import rclpy
from rclpy.node import Node
import depthai as dai
import cv2
import numpy as np
from cv_bridge import CvBridge
from std_msgs.msg import Float64, Int32
from rclpy.qos import QoSProfile, QoSHistoryPolicy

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
        left.setBoardSocket(dai.CameraBoardSocket.CAM_B)

        right = pipeline.create(dai.node.MonoCamera)
        right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        right.setBoardSocket(dai.CameraBoardSocket.CAM_C)

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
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
                
                if depthFrame is not None:
                    displayDepthFrame = cv2.normalize(depthFrame, None, 255, 0, cv2.NORM_INF, cv2.CV_8UC1)
                    displayDepthFrame = cv2.equalizeHist(displayDepthFrame)
                    displayDepthFrame = cv2.applyColorMap(displayDepthFrame, cv2.COLORMAP_JET)
                    spatialData = spatialDataQueue.get().getSpatialLocations()
                    spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
                    print(self.vs_tf)
                    # Use the value from the vs_tf topic
                    if self.vs_tf == 1.0:  
                        self.get_logger().info("vs_tf is 1.0, executing first task")
                        hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)

                        lower_red = np.array([0, 43, 46])
                        upper_red = np.array([25, 255, 255])
                        lower_red2 = np.array([156, 43, 46])
                        upper_red2 = np.array([180, 255, 255])
                        lower_blue = np.array([100, 43, 46])
                        upper_blue = np.array([155, 255, 255])
                        lower_green = np.array([35, 43, 46])
                        upper_green = np.array([90, 255, 255])

                        mask_red1 = cv2.inRange(hsv, lower_red, upper_red)
                        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
                        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
                        mask_green = cv2.inRange(hsv, lower_green, upper_green)
                        mask_red = mask_red1 + mask_red2 + mask_green

                        kernel_blue = np.ones((4,4), np.uint8)
                        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel_blue)
                        mask_blue = cv2.dilate(mask_blue, kernel_blue, iterations=1)

                        kernel_red = np.ones((4, 4), np.uint8)
                        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel_red)
                        mask_red = cv2.dilate(mask_red, kernel_red, iterations=1)

                        mask = cv2.add(mask_blue, mask_red)
                        contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                        for cnt in contours:
                            area = cv2.contourArea(cnt)
                            x, y, w, h = cv2.boundingRect(cnt)
                            rect_area = w * h  
                            area_ratio = area / rect_area
                            aspect_ratio = w / h
                            approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)

                            if area > 2000:                                                   
                                if 0.60 < area_ratio < 0.87 and len(approx) > 5 and 0.75 < aspect_ratio < 1.25:
                                    self.l = 10
                                    current_timestamp = rclpy.clock.Clock().now()
                                    M = cv2.moments(cnt)
                                    centerX, centerY = x + w // 2, y + h // 2
                                    if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                        distance = depthFrame[centerY, centerX]
                                        if 0 < distance < 2000:
                                            din = []                   
                                            self.shape = 10
                                            self.centers = []
                                            rect = cv2.minAreaRect(approx)
                                            cv2.drawContours(colorFrame, [cnt], -1, (0, 255, 0), 2)
                                            cv2.putText(colorFrame, f"Distance: {distance} mm", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            cv2.putText(colorFrame, f"Coordinates: ({centerX}, {centerY})", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            topLeft = dai.Point2f((centerX - h / 2) / depthFrame.shape[1], (centerY - w / 2) / depthFrame.shape[0])
                                            bottomRight = dai.Point2f((centerX + w / 2) / depthFrame.shape[1], (centerY + h / 2) / depthFrame.shape[0])
                                            
                                            config = dai.SpatialLocationCalculatorConfigData()
                                            config.depthThresholds.lowerThreshold = 100
                                            config.depthThresholds.upperThreshold = 1500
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
                    
                        

                                            cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x / 10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y / 10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z / 10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            self.objectX = int(depthData.spatialCoordinates.x / 10)
                                            self.objectY = int(depthData.spatialCoordinates.y / 10)
                                            self.d = int(depthData.spatialCoordinates.z / 10)
                                            x1 = int(depthData.spatialCoordinates.x / 10)
                                            y1 = int(depthData.spatialCoordinates.y / 10)
                                            z1 = int(depthData.spatialCoordinates.z / 10)
                                   
                                            h, s, v = hsv[centerY, centerX]
                                            self.get_logger().info(f'H value: {h}')
                                            if h >= 90 and h <= 155:  # 蓝色
                                                cv2.putText(colorFrame, f"color: {'B'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                self.c = 1
                                                self.j = 1
                                            elif h >= 35 and h <= 82:
                                                self.c = 3
                                                self.j = 1
                                            elif  0 <= h <= 25 or 156 <= h <= 180:
                                                cv2.putText(colorFrame, f"color: {'R'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                self.c = 2
                                                self.j = 1
                    if self.vs_tf == 2.0:
                        self.get_logger().info("self.a is 2, executing first task")
                        rois = [
                            (dai.Point2f(0.32, 0.52), dai.Point2f(0.44, 0.55)),
                            (dai.Point2f(0.44, 0.52), dai.Point2f(0.56, 0.55)),
                            (dai.Point2f(0.56, 0.52), dai.Point2f(0.68, 0.55))
                        ]

                        
                        configs = []
                        for topLeft, bottomRight in rois:
                            config = dai.SpatialLocationCalculatorConfigData()
                            config.depthThresholds.lowerThreshold = 500  
                            config.depthThresholds.upperThreshold = 1200  
                            config.roi = dai.Rect(topLeft, bottomRight)
                            configs.append(config)

                        cfg = dai.SpatialLocationCalculatorConfig()
                        for config in configs:
                            cfg.addROI(config)

                        spatialCalcConfigInQueue.send(cfg)

                        
                        spatialData = spatialDataQueue.get().getSpatialLocations()

                
                        roi_depths = []
                        for depthData in spatialData:
                            z = depthData.spatialCoordinates.z
                            if 30 < z < 1000:
                                roi_depths.append((depthData.config.roi, z))

                        if roi_depths:
                        
                            closest_roi, closest_depth = min(roi_depths, key=lambda x: x[1])

                            
                            valid_depths = [depth for _, depth in roi_depths if 30 < depth < 1000]
                            if valid_depths:
                                median_depth = np.median(valid_depths)
                                std_dev = np.std(valid_depths)

                                if std_dev == 0:
                                    filtered_depths = valid_depths
                                else:
                                    filtered_depths = [z for z in valid_depths if abs(z - median_depth) < 3 * std_dev]

                                if filtered_depths:
                                    average_z = np.median(filtered_depths)  

                            
                                    roi = closest_roi.denormalize(width=colorFrame.shape[1], height=colorFrame.shape[0])
                                    xmin = int(roi.topLeft().x)
                                    ymin = int(roi.topLeft().y)
                                    xmax = int(roi.bottomRight().x)
                                    ymax = int(roi.bottomRight().y)

                                    cv2.rectangle(colorFrame, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
                                    cv2.putText(colorFrame, f"Avg Z: {average_z / 10:.1f} cm", (xmin + 10, ymin + 20), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                                    offset_x = int(depthData.spatialCoordinates.x)
                                    offset_y = int(depthData.spatialCoordinates.y)
                                    cv2.putText(colorFrame, f"Offset X: {offset_x / 10:.1f} cm", (xmin + 10, ymin + 40), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                    cv2.putText(colorFrame, f"Offset Y: {offset_y / 10:.1f} cm", (xmin + 10, ymin + 60), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

                                
                                    if 300 < average_z < 1000:
                                        self.valid_d_counter += 1
                                    
                                        if self.valid_d_counter >= self.required_valid_counts:
                                            current_timestamp = rclpy.clock.Clock().now()
                                            self.d = average_z / 10
                                            self.objectX = offset_x / 10
                                            self.objectY = offset_y / 10
                                    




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
