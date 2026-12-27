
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

class Juxing1Node(Node):
    def vs_tf_callback(self, msg):
        self.vs_tf = msg.data
        self.get_logger().info(f'Received vs_tf: {self.vs_tf}')

    def __init__(self, name):
        super().__init__(name)
   
        self.pub_barcode = self.create_publisher(Float64, "barcode_value", 15)
        self.pub_qrcode = self.create_publisher(Float64, "qrcode_value", 15)

        # 为合并的目标创建发布器
        self.pub_target_x = self.create_publisher(Float64, "target_pose_x", 15)
        self.pub_target_y = self.create_publisher(Float64, "target_pose_y", 15)
        self.pub_target_z = self.create_publisher(Float64, "target_pose_z", 15)
        self.pub_target_color = self.create_publisher(Int32, "target_color", 15)  # 0=无目标, 1=绿色, 2=红色
        self.pub_target_angle = self.create_publisher(Float64, "target_angle", 15)
        self.cv_bridge = CvBridge()
        self.objectX = 0
        self.objectY = 0
        self.objectd = 0
        self.c = 0
        self.valid_d_counter = 0
   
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

        cam.initialControl.setAutoWhiteBalanceMode(dai.CameraControl.AutoWhiteBalanceMode.AUTO)
        cam.initialControl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.AUTO)
        # cam.initialControl.setManualFocus(self.manual_focus)
        # --- 新增结束 ---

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
        config.postProcessing.speckleFilter.speckleRange = 150
        config.postProcessing.temporalFilter.enable = True
        config.postProcessing.spatialFilter.enable = True
        config.postProcessing.spatialFilter.holeFillingRadius = 2
        config.postProcessing.spatialFilter.numIterations = 1
        config.postProcessing.thresholdFilter.minRange = 100
        config.postProcessing.thresholdFilter.maxRange = 1000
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
            # --- 新增: 控制队列用于手动对焦 ---
            # self.controlInQueue = device.getInputQueue('control')
            # --- 新增: 创建拖动条 ---
            # cv2.namedWindow("rgb")
            # cv2.createTrackbar('Focus', 'rgb', self.manual_focus, 255, self.set_focus)
            # --- 新增结束 ---

            while rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.1)  # 确保订阅者能够处理消息
                depthDataObj = depthQueue.get()
                colorDataObj = colorQueue.get()
                if depthDataObj is not None and colorDataObj is not None:
                    depthFrame = depthDataObj.getFrame()
                    colorFrame = colorDataObj.getCvFrame()
                    if depthFrame is not None:
                        displayDepthFrame = np.zeros_like(depthFrame, dtype=np.uint8)
                        displayDepthFrame = cv2.normalize(depthFrame, displayDepthFrame, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)
                        displayDepthFrame = cv2.equalizeHist(displayDepthFrame)
                        displayDepthFrame = cv2.applyColorMap(displayDepthFrame, cv2.COLORMAP_JET)
                        
                        # 将图像转换为HSV
                        hsv = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2HSV)
                        
                        # 绿色掩码
                        lower_green = np.array([35, 40, 40])
                        upper_green = np.array([85, 255, 255])
                        mask_green = cv2.inRange(hsv, lower_green, upper_green)
                        
                        # 红色掩码（分两段）
                        lower_red1 = np.array([0, 43, 46])
                        upper_red1 = np.array([10, 255, 255])
                        lower_red2 = np.array([170, 43, 46])
                        upper_red2 = np.array([180, 255, 255])
                        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
                        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
                        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
                        
                        # 分别处理绿色和红色矩形
                        green_targets = []
                        red_targets = []
                        
                        # 处理绿色矩形
                        kernel = np.ones((5,5), np.uint8)
                        mask_green_processed = cv2.erode(mask_green, kernel, iterations=1)
                        mask_green_processed = cv2.dilate(mask_green_processed, kernel, iterations=2)
                        green_contours, _ = cv2.findContours(mask_green_processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        green_valid_contours = [cnt for cnt in green_contours if cv2.contourArea(cnt) > 1500]
                        # 只取面积最大的绿色矩形
                        green_valid_contours = [max(green_valid_contours, key=cv2.contourArea)] if green_valid_contours else []
                        
                        # 处理红色矩形
                        mask_red_processed = cv2.erode(mask_red, kernel, iterations=1)
                        mask_red_processed = cv2.dilate(mask_red_processed, kernel, iterations=2)
                        red_contours, _ = cv2.findContours(mask_red_processed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        red_valid_contours = [cnt for cnt in red_contours if cv2.contourArea(cnt) > 1500]
                        # 只取面积最大的红色矩形
                        red_valid_contours = [max(red_valid_contours, key=cv2.contourArea)] if red_valid_contours else []
                        
                        # 存储所有目标的坐标信息
                        target_coordinates = []
                        
                        # 处理绿色矩形
                        green_coordinates = []
                        green_roi_configs = []
                        for cnt in green_valid_contours:
                            x, y, w, h = cv2.boundingRect(cnt)
                            w_rect = w
                            h_rect = h
                            ratio = w_rect / h_rect if h_rect != 0 else 0
                            if ratio > 0 and ratio < 1/1.5:
                                # 计算中心点
                                center_x = x + w//2
                                center_y = y + h//2
                                # 画绿色矩形和中心点
                                cv2.rectangle(colorFrame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                                cv2.circle(colorFrame, (center_x, center_y), 5, (0, 255, 0), -1)
                                area = cv2.contourArea(cnt)
                                cv2.putText(colorFrame, f"Green Area: {int(area)}", (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                
                                                                # 存储绿色目标信息
                                green_roi_configs.append({
                                    'center_x': center_x,
                                    'center_y': center_y,
                                    'x': x,
                                    'y': y,
                                    'w': w,
                                    'h': h
                                })
                        
                        # 处理红色矩形
                        red_coordinates = []
                        red_roi_configs = []
                        for cnt in red_valid_contours:
                            x, y, w, h = cv2.boundingRect(cnt)
                            w_rect = w
                            h_rect = h
                            ratio = w_rect / h_rect if h_rect != 0 else 0
                            if ratio > 0 and ratio < 1/1.5:
                            
                                # 计算中心点
                                center_x = x + w//2
                                center_y = y + h//2
                                # 画红色矩形和中心点
                                cv2.rectangle(colorFrame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                                cv2.circle(colorFrame, (center_x, center_y), 5, (0, 0, 255), -1)
                                area = cv2.contourArea(cnt)
                                cv2.putText(colorFrame, f"Red Area: {int(area)}", (x, y - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                                
                                # 存储红色目标信息
                                red_roi_configs.append({
                                    'center_x': center_x,
                                    'center_y': center_y,
                                    'x': x,
                                    'y': y,
                                    'w': w,
                                    'h': h
                                })
                        
                        # 使用OAK相机的标准内参值
                        # OAK-D相机的标准内参（1080p分辨率）
                        if depthFrame.shape[1] == 1920 and depthFrame.shape[0] == 1080:  # 1080p
                            fx = 1075.0
                            fy = 1075.0
                            cx = 960.0  # 1920/2
                            cy = 540.0  # 1080/2
                        elif depthFrame.shape[1] == 1280 and depthFrame.shape[0] == 720:  # 720p
                            fx = 716.0
                            fy = 716.0
                            cx = 640.0  # 1280/2
                            cy = 360.0  # 720/2
                        else:
                            # 使用图像中心作为主点
                            fx = depthFrame.shape[1] * 0.8  # 估算焦距
                            fy = depthFrame.shape[1] * 0.8
                            cx = depthFrame.shape[1] / 2
                            cy = depthFrame.shape[0] / 2
                        
                        print(f"使用相机内参 - fx: {fx}, fy: {fy}, cx: {cx}, cy: {cy}")
                        
                        # 处理绿色目标坐标计算
                        for i, roi_info in enumerate(green_roi_configs):
                            # 获取轮廓中心点
                            center_x = roi_info['center_x']
                            center_y = roi_info['center_y']
                            
                            # 计算深度（从深度图中获取）
                            depth_value = depthFrame[int(center_y), int(center_x)]
                            if depth_value > 0:
                                Z = depth_value / 10.0  # 转换为厘米
                                
                                # 计算像素偏移
                                dx_pixel = center_x - cx
                                dy_pixel = center_y - cy
                                
                                # 计算实际X和Y坐标（厘米）
                                X = (dx_pixel * Z) / fx
                                Y = -(dy_pixel * Z) / fy
                                
                                # 存储绿色目标的坐标信息
                                green_coordinates.append({
                                    'x': int(X),
                                    'y': int(Y),
                                    'z': int(Z),
                                    'center_x': center_x,
                                    'center_y': center_y,
                                    'color': 'green'
                                })
                                
                                # 显示坐标信息
                                cv2.putText(colorFrame, f"Green X: {int(X)} cm", (roi_info['x'], roi_info['y'] + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                cv2.putText(colorFrame, f"Green Y: {int(Y)} cm", (roi_info['x'], roi_info['y'] + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                cv2.putText(colorFrame, f"Green Z: {int(Z)} cm", (roi_info['x'], roi_info['y'] + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                                
                                print(f"绿色目标{i}坐标: X={int(X)}, Y={int(Y)}, Z={int(Z)}")
                            else:
                                print(f"绿色目标{i}深度值无效")
                        
                        # 处理红色目标坐标计算
                        for i, roi_info in enumerate(red_roi_configs):
                            # 获取轮廓中心点
                            center_x = roi_info['center_x']
                            center_y = roi_info['center_y']
                            
                            # 计算深度（从深度图中获取）
                            depth_value = depthFrame[int(center_y), int(center_x)]
                            if depth_value > 0:
                                Z = depth_value / 10.0  # 转换为厘米
                                
                                # 计算像素偏移
                                dx_pixel = center_x - cx
                                dy_pixel = center_y - cy
                                
                                # 计算实际X和Y坐标（厘米）
                                X = (dx_pixel * Z) / fx
                                Y = -(dy_pixel * Z) / fy
                                
                                # 存储红色目标的坐标信息
                                red_coordinates.append({
                                    'x': int(X),
                                    'y': int(Y),
                                    'z': int(Z),
                                    'center_x': center_x,
                                    'center_y': center_y,
                                    'color': 'red'
                                })
                                
                                # 显示坐标信息
                                cv2.putText(colorFrame, f"Red X: {int(X)} cm", (roi_info['x'], roi_info['y'] + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                                cv2.putText(colorFrame, f"Red Y: {int(Y)} cm", (roi_info['x'], roi_info['y'] + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                                cv2.putText(colorFrame, f"Red Z: {int(Z)} cm", (roi_info['x'], roi_info['y'] + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                                
                                print(f"红色目标{i}坐标: X={int(X)}, Y={int(Y)}, Z={int(Z)}")
                            else:
                                print(f"红色目标{i}深度值无效")
                        
                        
                        
                        # 合并所有目标并选择最近的目标
                        all_targets = green_coordinates + red_coordinates
                        
                        # 打印调试信息
                        print(f"检测到 {len(green_coordinates)} 个绿色目标和 {len(red_coordinates)} 个红色目标")
                        
                        # 选择最近的目标
                        if all_targets:
                            # 按Z坐标排序，选择最近的目标
                            all_targets.sort(key=lambda t: t['z'])
                            nearest_target = all_targets[0]
                            
                            # 确定目标颜色
                            target_color = 0  # 0=无目标
                            if nearest_target['color'] == 'green':
                                target_color = 1  # 1=绿色
                                print(f"最近目标(绿色)坐标 - X: {nearest_target['x']}, Y: {nearest_target['y']}, Z: {nearest_target['z']}")
                            elif nearest_target['color'] == 'red':
                                target_color = 2  # 2=红色
                                print(f"最近目标(红色)坐标 - X: {nearest_target['x']}, Y: {nearest_target['y']}, Z: {nearest_target['z']}")
                            
                            # 计算角度
                            angle = 0.0
                            if nearest_target['z'] != 0:
                                angle = math.degrees(math.atan2(nearest_target['x'], nearest_target['z']))
                            
                            # 每一帧都发布目标坐标、颜色和角度
                            self.pub_target_x.publish(Float64(data=float(nearest_target['x'])))
                            self.pub_target_y.publish(Float64(data=float(nearest_target['y'])))
                            self.pub_target_z.publish(Float64(data=float(nearest_target['z'])))
                            self.pub_target_color.publish(Int32(data=target_color))
                            self.pub_target_angle.publish(Float64(data=angle))
                            print(f"发布目标信息 - X: {nearest_target['x']}, Y: {nearest_target['y']}, Z: {nearest_target['z']}, 颜色: {target_color}, 角度: {angle}")
                        else:
                            # 没有目标时发布零值
                            self.pub_target_x.publish(Float64(data=0.0))
                            self.pub_target_y.publish(Float64(data=0.0))
                            self.pub_target_z.publish(Float64(data=0.0))
                            self.pub_target_color.publish(Int32(data=0))
                            self.pub_target_angle.publish(Float64(data=0.0))
                            print("没有检测到目标")
                        

                    
                    # 在process_frames主循环中调用process_frame时传入publisher
                    colorFrame = process_frame(colorFrame, "main_camera", self.pub_barcode, self.pub_qrcode)
                    cv2.imshow("rgb", colorFrame)
                    #cv2.imshow("depth", displayDepthFrame)
                          
                    if cv2.waitKey(1) == ord('q'):
                        break
            cv2.destroyAllWindows()

def draw_barcode(frame, barcode):
    """在图像上绘制条码位置和信息"""
    if barcode.polygon:
        # 绘制边框
        points = np.array(barcode.polygon, dtype=np.int32)
        points = points.reshape((-1, 1, 2))
        cv2.polylines(frame, [points], True, (0, 255, 0), 3)  # 加粗边框
        
        # 绘制数据标签
        x = points[0][0][0]
        y = points[0][0][1]
        font = cv2.FONT_HERSHEY_SIMPLEX
        # 添加黑色背景使文字更清晰
        text = barcode.data.decode('utf-8')
        (text_width, text_height), _ = cv2.getTextSize(text, font, 1.0, 2)
        cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), (0, 0, 0), -1)
        cv2.putText(frame, text, (x, y - 10), font, 1.0, (0, 255, 0), 2)
    
    return frame

def process_frame(frame, camera_name, barcode_pub=None, qrcode_pub=None):
    """处理单个相机帧"""
    try:
        # 转换为灰度图进行识别
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # --- 新增: 图像锐化 ---
        kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
        sharpened = cv2.filter2D(gray_frame, -1, kernel)
        # --- 新增: 对比度增强 ---
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(sharpened)
        # 尝试增强后识别
        barcodes = decode(enhanced)
        if not barcodes:
            # 如果增强后识别失败，尝试原灰度
            barcodes = decode(gray_frame)
        for barcode in barcodes:
            code_text = barcode.data.decode('utf-8')
            # 判断类型
            if barcode.type == "I25":
                continue  # 跳过该码
            frame = draw_barcode(frame, barcode)
            print(f"{camera_name}识别到{barcode.type}码：{code_text}")
            # 尝试将内容转为float64并发布
            try:
                code_value = float(code_text)
                if barcode.type in ["EAN13", "CODE128", "CODE39", "EAN8", "UPCA", "UPCE"]:
                    if barcode_pub:
                        barcode_pub.publish(Float64(data=code_value))
                elif barcode.type in ["QRCODE"]:
                    if qrcode_pub:
                        qrcode_pub.publish(Float64(data=code_value))
            except Exception as e:
                print(f"无法将条码内容转为float64: {code_text}, 错误: {e}")
        return frame
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        return frame

def main(args=None):                                       
    rclpy.init(args=args)     
                                  
    node = Juxing1Node("big_bomb")              
    rclpy.spin(node)                                        
    node.destroy_node()                                     
    rclpy.shutdown()
