#!/usr/bin/env python3
import cv2
import depthai as dai
import numpy as np
from pyzbar.pyzbar import decode
import warnings
import os

# 屏蔽警告信息
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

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

def process_frame(frame, camera_name):
    """处理单个相机帧"""
    try:
        # 转换为灰度图进行识别
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 尝试直接识别
        barcodes = decode(gray_frame)
        
        if not barcodes:
            # 如果直接识别失败，尝试调整对比度后再识别
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            gray_frame = clahe.apply(gray_frame)
            barcodes = decode(gray_frame)
        
        for barcode in barcodes:
            code_text = barcode.data.decode('utf-8')
            if barcode.type == "I25" :
                continue  # 跳过该码
            frame = draw_barcode(frame, barcode)
            print(f"{camera_name}识别到{barcode.type}码：{code_text}")
            
        return frame
        
    except Exception as e:
        print(f"处理过程中出现错误: {e}")
        return frame

class DepthAICamera:
    def __init__(self):
        self.buffer_size = 5
        self.pipeline = self.create_pipeline()
        # 用于计算平均帧率的队列
        self.frame_times = []
        self.max_frame_times = 30  # 保存最近30帧的时间用于计算平均帧率

    def create_pipeline(self):
        print("Creating pipeline...")
        downscaleColor = True
        fps = 25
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
        left.setBoardSocket(dai.CameraBoardSocket.LEFT)

        right = pipeline.create(dai.node.MonoCamera)
        right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        right.setBoardSocket(dai.CameraBoardSocket.RIGHT)

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setDepthAlign(dai.CameraBoardSocket.RGB)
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
        config.postProcessing.thresholdFilter.minRange = 200
        config.postProcessing.thresholdFilter.maxRange = 1100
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
     
        # 设置固定的深度范围（毫米）
        MIN_DEPTH = 20
        MAX_DEPTH = 1100
        BINARY_THRESH = 70
         # 创建形态学操作的核
        kernel = np.ones((7,7), np.uint8)
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=6, blocking=False)
            colorQueue = device.getOutputQueue(name="rgb", maxSize=6, blocking=False)
            spatialDataQueue = device.getOutputQueue(name="spatialData", maxSize=6, blocking=False)
            spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
            q_rgb = device.getOutputQueue(name="rgb", maxSize=10, blocking=False)
            
            # 用于计算FPS
        
            while True:
                # 获取RGB相机帧
                in_rgb = q_rgb.get()
                depth_data = depthQueue.get()
                depthFrame = depth_data.getFrame()
                
             
                # 转换为OpenCV格式
                frame = in_rgb.getCvFrame()
                
                # 处理画面
                frame = process_frame(frame, "RGB相机")
                
      
                # 创建深度掩码
                depth_mask = (depthFrame >= MIN_DEPTH) & (depthFrame <= MAX_DEPTH)
                # 将不在范围内的深度值设为0
                depthFrame = np.where(depth_mask, depthFrame, 0)
                
                # 将深度图像归一化到0-255范围
                depthFrameNorm = cv2.normalize(depthFrame, np.zeros_like(depthFrame, dtype=np.uint8), 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                
                # 进行二值化处理
                _, depthFrameBinary = cv2.threshold(depthFrameNorm, BINARY_THRESH, 255, cv2.THRESH_BINARY)
                    # 应用中值滤波去除噪点
                depthFrameBinary = cv2.medianBlur(depthFrameBinary, 5)
                
                # 应用形态学操作
                # 先腐蚀后膨胀（开运算）去除小噪点
                depthFrameBinary = cv2.morphologyEx(depthFrameBinary, cv2.MORPH_OPEN, kernel)
                # 先膨胀后腐蚀（闭运算）填充小孔
                depthFrameBinary = cv2.morphologyEx(depthFrameBinary, cv2.MORPH_CLOSE, kernel)
           
       
                # 只处理纵向中间三分之一区域
                h, w = depthFrameBinary.shape
                y_start = h // 3
                y_end = 2 * h // 3
                depthFrameBinary_middle = depthFrameBinary[y_start:y_end, :]

                # 在RGB图像上画出中间区域的矩形框
                cv2.rectangle(frame, (0, y_start), (w, y_end), (255, 0, 0), 2)
                
                # 在中间区域查找轮廓
                contours, _ = cv2.findContours(depthFrameBinary_middle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # 如果找到轮廓
                if contours:
                    # 找到最大的轮廓
                    largest_contour = max(contours, key=cv2.contourArea)
                    area = cv2.contourArea(largest_contour)
                    if area > 1000:  # 可以调整这个阈值
                        x, y, w_rect, h_rect = cv2.boundingRect(largest_contour)
                        M = cv2.moments(largest_contour)
                        # 只在中间区域判断矩形比例
                        if w_rect / h_rect > 1/8 and w_rect / h_rect < 1/1.5:
                            # 画出矩形（y坐标加y_start映射回全图）
                            cv2.rectangle(frame, (x, y + y_start), (x + w_rect, y + y_start + h_rect), (0, 255, 0), 2)
                            if M["m00"] != 0:
                                cx = int(M["m10"] / M["m00"])
                                cy = int(M["m01"] / M["m00"])
                                cx_full = cx
                                cy_full = cy + y_start
                                depth_value = depthFrame[cy_full, cx_full]
                                cv2.circle(frame, (cx_full, cy_full), 5, (0, 0, 255), -1)
                                cv2.circle(frame, (cx_full, cy_full), 8, (0, 0, 255), 2)
                                cv2.putText(frame, f"X: {cx_full}, Y: {cy_full}, D: {depth_value/10:.1f}cm", (cx_full - 100, cy_full - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                                cv2.circle(depthFrameBinary, (cx_full, cy_full), 5, (128, 128, 128), -1)
                    
            
                cv2.imshow("Camera", frame)
              
                cv2.imshow("Depth Binary", depthFrameBinary)  # 显示二值化深度图
                # 按'q'键退出
                if cv2.waitKey(1) == ord('q'):
                    break

            cv2.destroyAllWindows()

if __name__ == "__main__":
    camera = DepthAICamera()
    camera.process_frames()

