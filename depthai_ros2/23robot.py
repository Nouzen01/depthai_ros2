import rclpy
from rclpy.node import Node
import depthai as dai
import cv2
import numpy as np
from cv_bridge import CvBridge      
from std_msgs.msg import Float64

class Juxing1Node(Node):
    def __init__(self, name):
        super().__init__(name)
        self.pub1 = self.create_publisher(Float64, "pose_x", 15)  
        self.pub2 = self.create_publisher(Float64, "pose_y", 15)
        self.pub3 = self.create_publisher(Float64, "pose_j", 15)
        self.pub4 = self.create_publisher(Float64, "pose_c", 15)
        self.pub5 = self.create_publisher(Float64, "pose_l", 15)                  
        self.cv_bridge = CvBridge()
        self.objectX = 0
        self.objectY = 0
        self.objectd = 0
        self.c = 0
        self.shape = 0
        self.j = 0
        self.l = 0
        self.pipeline = self.create_pipeline()
        self.process_frames()

    def create_pipeline(self):
        print("Creating pipeline...")
        pipeline = dai.Pipeline()

        cam = pipeline.create(dai.node.ColorCamera)
        cam.setPreviewSize(720, 720)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setVideoSize(720, 720)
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
        stereo.setOutputSize(720, 720)
        stereo.setSubpixel(True)
        stereo.setLeftRightCheck(True)
        left.out.link(stereo.left)
        right.out.link(stereo.right)

        cam_xout = pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("color")
        cam.video.link(cam_xout.input)

        depth_xout = pipeline.create(dai.node.XLinkOut)
        depth_xout.setStreamName("depth")
        stereo.depth.link(depth_xout.input)

        config = dai.SpatialLocationCalculatorConfigData()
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
        last_published_timestamp = None
        current_timestamp = None
        frame_counter = 0  # 帧计数器
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=6, blocking=False)
            colorQueue = device.getOutputQueue(name="color", maxSize=6, blocking=False)
            spatialDataQueue = device.getOutputQueue(name="spatialData", maxSize=6, blocking=False)
            spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")

            while rclpy.ok():
                depthFrame = depthQueue.get().getFrame()
                colorFrame = colorQueue.get().getCvFrame()
                displayDepthFrame = cv2.normalize(depthFrame, None, 255, 0, cv2.NORM_INF, cv2.CV_8UC1)
                displayDepthFrame = cv2.equalizeHist(displayDepthFrame)
                displayDepthFrame = cv2.applyColorMap(displayDepthFrame, cv2.COLORMAP_JET)

                hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)

                lower_red = np.array([0, 43, 46])
                upper_red = np.array([25, 255, 255])
                lower_red2 = np.array([156, 43, 46])
                upper_red2 = np.array([180, 255, 255])
                lower_blue = np.array([100, 43, 46])
                upper_blue = np.array([155, 255, 255])
                lower_green = np.array([35, 43, 46])
                upper_green = np.array([99, 255, 255])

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

                xmin, ymin, xmax, ymax = 0, 0, 0, 0
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    x, y, w, h = cv2.boundingRect(cnt)
                    rect_area = w * h  
                    area_ratio = area / rect_area
                    aspect_ratio = w / h
                    approx = cv2.approxPolyDP(cnt, 0.01 * cv2.arcLength(cnt, True), True)

                    if area > 2000:                                                   
                        if 0.70 < area_ratio < 0.85 and len(approx) > 5 and 0.85 < aspect_ratio < 1.2:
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
                                        cv2.putText(colorFrame, f"X: {int(depthData.spatialCoordinates.x / 10)} cm", (x, y + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                        cv2.putText(colorFrame, f"Y: {int(depthData.spatialCoordinates.y / 10)} cm", (x, y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                        cv2.putText(colorFrame, f"Z: {int(depthData.spatialCoordinates.z / 10)} cm", (x, y + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                        self.objectX = int(depthData.spatialCoordinates.x / 10)
                                        self.objectY = int(depthData.spatialCoordinates.y / 10)
                                        self.objectd = int(depthData.spatialCoordinates.z / 10)
                                        x1 = int(depthData.spatialCoordinates.x / 10)
                                        y1 = int(depthData.spatialCoordinates.y / 10)
                                        z1 = int(depthData.spatialCoordinates.z / 10)

                                        din.append(z1)
                                        self.centers.append((x1, y1))                                    
                                        h, s, v = hsv[centerY, centerX]

                                        
                                        if h >= 35 and h <= 79:
                                            self.c = 3
                                            self.j = 1
                                        else: # 蓝色
                                            cv2.putText(colorFrame, f"color: {'B'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                            self.c = 1
                                            self.j = 1
                                        #else:
                                         #   cv2.putText(colorFrame, f"color: {'R'}", (x, y + h + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                          #  self.c = 2
                                           # self.j = 1
                                        
                # 仅在每第三帧发布
                frame_counter += 1
                if frame_counter % 2 == 0:
                    msg = Float64(data=float(self.objectX))
                    msg1 = Float64(data=float(self.objectY))
                    msg2 = Float64(data=float(self.j))
                    msg3 = Float64(data=float(self.c))
                    msg4 = Float64(data=float(self.l))
                    msg5 = Float64(data=0.00)
                    
                    
                    if last_published_timestamp is None or current_timestamp > last_published_timestamp:
                        self.pub1.publish(msg)
                        self.pub2.publish(msg1)
                        self.pub3.publish(msg2)
                        self.pub4.publish(msg3)
                        self.pub5.publish(msg4)
                        last_published_timestamp = current_timestamp
                    
                    else :
                        self.pub1.publish(msg5)
                        self.pub2.publish(msg5)
                        self.pub3.publish(msg5)
                        self.pub4.publish(msg5)
                        self.pub5.publish(msg5)

                cv2.namedWindow("color", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("color", 720, 720) 
                #cv2.namedWindow("depth", cv2.WINDOW_NORMAL)
                #cv2.resizeWindow("depth", 720, 720)
                cv2.imshow("color", colorFrame)
                #cv2.imshow("depth", displayDepthFrame)
                if cv2.waitKey(1) == ord('q'):
                    break

        cv2.destroyAllWindows()

def main(args=None):                                       
    rclpy.init(args=args)                                   
    node = Juxing1Node("big_bomb")              
    rclpy.spin(node)                                        
    node.destroy_node()                                     
    rclpy.shutdown()