import rclpy
from rclpy.node import Node
import depthai as dai
import cv2
import numpy as np
import math
from cv_bridge import CvBridge      # ROS与OpenCV图像转换类
from sensor_msgs.msg import Image 
from learning_interface.msg import ObjectPosition

angle_threshold_4 = (70, 110)
angle_threshold_3 = (40, 80)

class Juxing1Node(Node):
    def __init__(self, name):
        super().__init__(name)
        self.pub = self.create_publisher(ObjectPosition, "get_position_juxing", 15)
        self.cv_bridge = CvBridge()
        self.objectX = 0
        self.objectY = 0
        self.objectd = 0
        self.c = 0
        self.shape = 0
        self.j = 0
        self.pipeline = self.create_pipeline()
        self.process_frames()

    def create_pipeline(self):
        print("Creating pipeline...")
        pipeline = dai.Pipeline()

        # ColorCamera
        print("Creating Color Camera...")
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setPreviewSize(1920, 1080)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setVideoSize(1920, 1080)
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
        stereo.setOutputSize(1920, 1080)
        stereo.setSubpixel(True)
        stereo.setLeftRightCheck(True)
        stereo.setSubpixel(True)
        left.out.link(stereo.left)
        right.out.link(stereo.right)

        cam_xout = pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("color")
        cam.video.link(cam_xout.input)

        depth_xout = pipeline.create(dai.node.XLinkOut)
        depth_xout.setStreamName("depth")
        stereo.depth.link(depth_xout.input)

        config = dai.SpatialLocationCalculatorConfigData()
        calculationAlgorithm = dai.SpatialLocationCalculatorAlgorithm.MEDIAN

        spatialLocationCalculator = pipeline.create(dai.node.SpatialLocationCalculator)
        spatialLocationCalculator.inputConfig.setWaitForMessage(False)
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
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=4, blocking=False)
            colorQueue = device.getOutputQueue(name="color", maxSize=4, blocking=False)
            spatialDataQueue = device.getOutputQueue(name="spatialData", maxSize=4, blocking=False)
            spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")

            while rclpy.ok():
                depthFrame = depthQueue.get().getFrame()
                colorFrame = colorQueue.get().getCvFrame()
                displayDepthFrame = cv2.normalize(depthFrame, None, 255, 0, cv2.NORM_INF, cv2.CV_8UC1)
                displayDepthFrame = cv2.equalizeHist(displayDepthFrame)
                displayDepthFrame = cv2.applyColorMap(displayDepthFrame, cv2.COLORMAP_JET)
                
                hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)

                lower_red = np.array([0, 43, 46])
                upper_red = np.array([10, 255, 255])
                lower_red2 = np.array([156, 43, 46])
                upper_red2 = np.array([180, 255, 255])
                lower_blue = np.array([100, 43, 46])
                upper_blue = np.array([155, 255, 255])

                mask_red1 = cv2.inRange(hsv, lower_red, upper_red)
                mask_red2 = cv2.inRange(hsv,lower_red2,upper_red2)
                mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
                
                mask_red = mask_red1 + mask_red2
            

                # 蓝色掩膜开运算
                kernel = np.ones((5,5), np.uint8)      # (5,5)   iterations
                mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
                mask_blue = cv2.dilate(mask_blue, kernel, iterations=1)        #
                # 红色掩膜开运算
                kernel = np.ones((4,4), np.uint8)      # (3,3)   iterations
                mask_red = cv2.morphologyEx(mask_red1 + mask_red2, cv2.MORPH_OPEN, kernel)
                mask_red = cv2.dilate(mask_red, kernel, iterations=1)
                mask = cv2.add(mask_blue, mask_red)
                contours, hierarchy = cv2.findContours (mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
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
                                        
                                        self.shape =40
                                        topLeft = dai.Point2f(centerX / depthFrame.shape[1], centerY / depthFrame.shape[0])
                                        bottomRight = dai.Point2f((centerX + w) / depthFrame.shape[1], (centerY + h) / depthFrame.shape[0])
                                        if 0 <= topLeft.x <= 1 and 0 <= topLeft.y <= 1 and 0 <= bottomRight.x <= 1 and 0 <= bottomRight.y <= 1:
                                                config = dai.SpatialLocationCalculatorConfigData()
                                                config.roi = dai.Rect(topLeft, bottomRight)
                                                print(topLeft.x,topLeft.y)
                                                print(bottomRight.x,bottomRight.y)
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
                                                    #if xmin<int(depthData.spatialCoordinates.x) <xmax  and ymin < int(depthData.spatialCoordinates.y) < ymax:
                                                    if 1:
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
                                                        h, s, v = hsv[centerY, centerX]
                                                                                        
                                                        if h >= 100 and h <= 155:  # 蓝色
                                                            cv2.putText(colorFrame, f"color: {'B'}", (x, y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                            self.c = 1
                                                        else:
                                                            cv2.putText(colorFrame, f"color: {'R'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                            self.c = 2
                                   
                        if len(approx) == 3:
                            self.j=1
                            angles = []
                            for i in range(3):
                                p1 = approx[i][0] 
                                p2 = approx[(i + 1) % 3][0] 
                                p3 = approx[(i + 2) % 3][0]
                                v1 = p1 - p2 
                                v2 = p3 - p2 

                                dot_product = np.dot(v1, v2) 
                                magnitude_product = np.linalg.norm(v1) * np.linalg.norm(v2) # 计算两个向量的模乘
                                x, y, w, h = cv2.boundingRect(cnt)
                                angle = math.degrees(math.acos(dot_product / magnitude_product))
                                angles.append(angle)
                            
                                centerX, centerY = x + w // 2, y + h // 2
                                
                            if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                distance = depthFrame[centerY, centerX]
                                if 0 < distance < 2000:
                                    rect = cv2.minAreaRect(approx)
                                    center, size, angle = rect
                                    din = []
                                    
                                    
                                    if angle_threshold_3[0] < angles[0] < angle_threshold_3[1] and angle_threshold_3[0] < angles[1] < angle_threshold_3[1] and angle_threshold_3[0] < angles[2] < angle_threshold_3[1] :        
                                        self.shape =30
                                        self.centers = []
                                        cv2.drawContours(colorFrame, [cnt], 0, (0, 255, 0), 2)
                                        cv2.putText(colorFrame, f"Distance: {distance} mm", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                        cv2.circle(colorFrame, (centerX, centerY), 5, (0, 0, 255), -1)
                                        topLeft = dai.Point2f(centerX / depthFrame.shape[1], centerY / depthFrame.shape[0])
                                        bottomRight = dai.Point2f((centerX + w) / depthFrame.shape[1], (centerY + h) / depthFrame.shape[0])
                                        config = dai.SpatialLocationCalculatorConfigData()
                                        config.roi = dai.Rect(topLeft, bottomRight)
                                        cfg = dai.SpatialLocationCalculatorConfig()
                                        cfg.addROI(config)
                                        spatialCalcConfigInQueue.send(cfg)

                                        spatialData = spatialDataQueue.get().getSpatialLocations()
                                        for depthData in spatialData:
                                            roi = depthData.config.roi
                                            roi = roi.denormalize(width=depthFrame.shape[1], height=depthFrame.shape[0])
                                            cv2.rectangle(colorFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                            cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                            #if int(depthData.spatialCoordinates.x) !=0 and int(depthData.spatialCoordinates.y)!=0 and int(depthData.spatialCoordinates.z):
                                            if 1:    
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
                                                h, s, v = hsv[centerY, centerX]
                                                                                
                                                if h >= 100 and h <= 155:  # 蓝色
                                                    cv2.putText(colorFrame, f"color: {'B'}", (x, y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                    self.c = 1
                                                else:
                                                    cv2.putText(colorFrame, f"color: {'R'}", (x, y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                    self.c = 2
                        if 0.76 < area_ratio < 0.80 and len (approx) > 6 and 0.94<aspect_ratio<1.05:
                            self.j=1
                            M = cv2.moments(cnt)
                            x, y, w, h = cv2.boundingRect(cnt)
                            centerX, centerY = x + w // 2, y + h // 2
                            if 0 <= centerX < depthFrame.shape[1] and 0 <= centerY < depthFrame.shape[0]:
                                distance = depthFrame[centerY, centerX]
                                if 0<distance<2000:
                                    din = []                   
                                    self.shape =10
                                    self.centers = []
                                    rect = cv2.minAreaRect(approx)
                                    center, size, angle = rect
                                    cv2.drawContours(colorFrame, [cnt], -1, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Distance: {distance} mm", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.putText(colorFrame, f"Coordinates: ({centerX}, {centerY})", (x, y + h + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                    cv2.circle(colorFrame, (centerX, centerY), 5, (0, 0, 255), -1)
                                    topLeft = dai.Point2f(centerX / depthFrame.shape[1], centerY / depthFrame.shape[0])
                                    bottomRight = dai.Point2f((centerX + w) / depthFrame.shape[1], (centerY + h) / depthFrame.shape[0])
                                    config = dai.SpatialLocationCalculatorConfigData()
                                    config.roi = dai.Rect(topLeft, bottomRight)
                                    cfg = dai.SpatialLocationCalculatorConfig()
                                    cfg.addROI(config)
                                    spatialCalcConfigInQueue.send(cfg)

                                    spatialData = spatialDataQueue.get().getSpatialLocations()
                                    for depthData in spatialData:
                                        roi = depthData.config.roi
                                        roi = roi.denormalize(width=depthFrame.shape[1], height=depthFrame.shape[0])
                                        cv2.rectangle(colorFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                        cv2.rectangle(depthFrame, (xmin, ymin), (xmax, ymax), (255, 255, 255), 5)
                                            #if int(depthData.spatialCoordinates.x) !=0 and int(depthData.spatialCoordinates.y)!=0 and int(depthData.spatialCoordinates.z):
                                        if 1:   
                                        #if int(depthData.spatialCoordinates.x) !=0 and int(depthData.spatialCoordinates.y)!=0 and int(depthData.spatialCoordinates.z):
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
                                            h, s, v = hsv[centerY, centerX]

                                            if h >= 100 and h <= 155:  # 蓝色
                                                cv2.putText(colorFrame, f"color: {'B'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                self.c = 1
                                            else:
                                                cv2.putText(colorFrame, f"color: {'R'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                                self.c = 2
                    else:
                        self.j=0
                       
                position = ObjectPosition()   
                position.x, position.y ,position.d,position.c,position.shape,position.j = int(self.objectX), int(self.objectY),int(self.objectd),int(self.c),int(self.shape),int(self.j)
                self.pub.publish(position)
                cv2.namedWindow("color", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("color", 1280,720) 
                cv2.namedWindow("depth", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("depth", 1280,720)
                cv2.imshow("color", colorFrame)
                cv2.imshow("depth", displayDepthFrame)
                if cv2.waitKey(1) == ord('q'):
                    break

        cv2.destroyAllWindows()


def main(args=None):                                        # ROS2节点主入口main函数
    rclpy.init(args=args)                                   # ROS2 Python接口初始化
    node = Juxing1Node("juxing1_node")              # 创建ROS2节点对象并进行初始化
    rclpy.spin(node)                                        # 循环等待ROS2退出
    node.destroy_node()                                     # 销毁节点对象
    rclpy.shutdown()                                        # 关闭ROS2 Python接口
