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
            frame = draw_barcode(frame, barcode)
            print(f"{camera_name}识别到{barcode.type}码：{barcode.data.decode('utf-8')}")
            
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
        fps = 35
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
        config.postProcessing.speckleFilter.speckleRange = 180
        config.postProcessing.temporalFilter.enable = True
        config.postProcessing.spatialFilter.enable = True
        config.postProcessing.spatialFilter.holeFillingRadius = 2
        config.postProcessing.spatialFilter.numIterations = 1
        config.postProcessing.thresholdFilter.minRange = 200
        config.postProcessing.thresholdFilter.maxRange = 700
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
        
        # 设置固定的深度范围（毫米）
        MIN_DEPTH = 100
        MAX_DEPTH = 700
        BINARY_THRESH = 50
        
        # 创建形态学操作的核
        kernel = np.ones((7,7), np.uint8)
        
        with dai.Device(self.pipeline) as device:
            depthQueue = device.getOutputQueue(name="depth", maxSize=7, blocking=False)
            colorQueue = device.getOutputQueue(name="rgb", maxSize=7, blocking=False)
            spatialDataQueue = device.getOutputQueue(name="spatialData", maxSize=6, blocking=False)
            spatialCalcConfigInQueue = device.getInputQueue("spatialCalcConfig")
            q_rgb = device.getOutputQueue(name="rgb", maxSize=10, blocking=False)
            
            # 用于计算FPS
            prev_frame_time = cv2.getTickCount()
            
            while True:
                # 获取RGB相机帧
                in_rgb = q_rgb.get()
                depth_data = depthQueue.get()
                depthFrame = depth_data.getFrame()
                
                # 计算当前帧的时间间隔并更新平均帧率
                curr_frame_time = cv2.getTickCount()
                if prev_frame_time > 0:
                    time_diff = (curr_frame_time - prev_frame_time) / cv2.getTickFrequency()
                    self.frame_times.append(time_diff)
                    # 保持队列长度不超过max_frame_times
                    if len(self.frame_times) > self.max_frame_times:
                        self.frame_times.pop(0)
                    # 计算平均帧率
                    if self.frame_times:
                        avg_time = sum(self.frame_times) / len(self.frame_times)
                        fps = 1 / avg_time if avg_time > 0 else 0
                prev_frame_time = curr_frame_time
                
                # 转换为OpenCV格式
                frame = in_rgb.getCvFrame()
                
                # 处理画面
                frame = process_frame(frame, "RGB相机")
                
                # 处理深度图像
                # 创建深度掩码
                depth_mask = (depthFrame >= MIN_DEPTH) & (depthFrame <= MAX_DEPTH)
                # 将不在范围内的深度值设为0
                depthFrame = np.where(depth_mask, depthFrame, 0)
                
                # 将深度图像归一化到0-255范围
                depthFrameNorm = cv2.normalize(depthFrame, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
                
                # 进行二值化处理
                _, depthFrameBinary = cv2.threshold(depthFrameNorm, BINARY_THRESH, 255, cv2.THRESH_BINARY)
                
                # 应用中值滤波去除噪点
                depthFrameBinary = cv2.medianBlur(depthFrameBinary, 9)
                
                # 应用形态学操作
                # 先腐蚀后膨胀（开运算）去除小噪点
                depthFrameBinary = cv2.morphologyEx(depthFrameBinary, cv2.MORPH_OPEN, kernel)
                # 先膨胀后腐蚀（闭运算）填充小孔
                depthFrameBinary = cv2.morphologyEx(depthFrameBinary, cv2.MORPH_CLOSE, kernel)
                
                # 寻找轮廓
                contours, _ = cv2.findContours(depthFrameBinary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                # 如果找到轮廓
                if contours:
                    # 找到最大的轮廓
                    largest_contour = max(contours, key=cv2.contourArea)
                    # 计算轮廓面积
                    area = cv2.contourArea(largest_contour)
                    
                    # 如果轮廓面积大于阈值（避免检测太小的区域）
                    if area > 1000:  # 可以调整这个阈值
                        # 计算轮廓的中心点
                        M = cv2.moments(largest_contour)
                        if M["m00"] != 0:
                            cx = int(M["m10"] / M["m00"])
                            
                            # 获取中心点的深度值（单位：毫米）
                            depth_value = depthFrame[240, cx]  # 使用固定的y=240，x为检测到的cx
                            
                            cv2.circle(frame, (cx, 240), 5, (0, 0, 255), -1)  # 红色实心圆
                            cv2.circle(frame, (cx, 240), 8, (0, 0, 255), 2)   # 红色空心圆
                            
                            # 显示坐标和深度信息
                            cv2.putText(frame, f"X: {cx}, Y: 240, D: {depth_value/10:.1f}cm", 
                                      (cx - 100, 220),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            
                            # 在二值图上也画出中心点（用于调试）
                            cv2.circle(depthFrameBinary, (cx, 240), 5, (128, 128, 128), -1)
                
                # 应用彩色映射以便更好地可视化原始深度图
                depthFrameColor = cv2.applyColorMap(depthFrameNorm, cv2.COLORMAP_JET)
                
                # 在深度图上显示当前的深度范围
                cv2.putText(depthFrameColor, f"Range: {MIN_DEPTH/10:.1f}-{MAX_DEPTH/10:.1f}cm", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                
                # 显示平均帧率
                cv2.putText(frame, f"Avg FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # 显示图像
                cv2.imshow("Camera", frame)
                cv2.imshow("Depth Color", depthFrameColor)  # 显示彩色深度图
                cv2.imshow("Depth Binary", depthFrameBinary)  # 显示二值化深度图
                # 按'q'键退出
                if cv2.waitKey(1) == ord('q'):
                    break

            cv2.destroyAllWindows()

if __name__ == "__main__":
    camera = DepthAICamera()
    camera.process_frames()

