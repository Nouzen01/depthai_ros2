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
import time
import os
import socket
import threading
import queue
import json

class Juxing1Node(Node):
    def vs_tf_callback(self, msg):
        new_value = msg.data
        # 仅当值改变时才记录并更新模式
        if self.vs_tf != new_value:
            self.vs_tf = new_value
            self.get_logger().info(f'Received vs_tf: {self.vs_tf}')
            
            # 根据接收到的值设置任务模式
            if self.vs_tf == 1.0:
                self.task_mode = "preview"
                self.get_logger().info('切换到预览模式')
            elif self.vs_tf == 2.0:
                self.task_mode = "scan"
                self.get_logger().info('切换到扫描模式')

    def __init__(self, name):
        super().__init__(name)
        # 添加任务模式标志位
        self.task_mode = "scan"  # 默认为预览模式
        
        # 添加条形码和二维码类型定义
        self.barcode_types = ['CODE128']  # 定义条形码类型
        self.qrcode_types = ['QRCODE']    # 定义二维码类型
        
        # 修改保存截图的目录路径
        self.base_dir = "/media/orangepi/3963-3862"
        self.barcode_dir = os.path.join(self.base_dir, "barcode_screenshots")
        self.qrcode_dir = os.path.join(self.base_dir, "qrcode_screenshots")
        
        # 确保目录存在
        try:
            os.makedirs(self.barcode_dir, exist_ok=True)
            os.makedirs(self.qrcode_dir, exist_ok=True)
            self.get_logger().info(f"创建目录成功: {self.base_dir}")
        except Exception as e:
            self.get_logger().error(f"创建目录失败: {str(e)}")
            raise
   
        # 创建发布者
        self.pub1 = self.create_publisher(Float64, "code_stop", 15)  # 二维码，条形码暂停，条形码发1,二维码发2,只发1次
    
        self.cv_bridge = CvBridge()
        self.l = 0
       
        self.valid_d_counter = 0
        self.required_valid_counts = 6
        
        # 新增截图相关变量
        self.barcode_detected = False
        self.qrcode_detected = False
        self.barcode_screenshots_taken = False
        self.qrcode_screenshots_taken = False
        self.last_screenshot_time = 0
        self.screenshot_count = 0
        
        # 初始化vs_tf值
        self.vs_tf = 0.0
        
        # WiFi传输相关设置
        self.wifi_enabled = True
        self.receiver_ip = "10.42.0.49"  # 接收端IP地址
        self.receiver_port = 12345          # 接收端端口
        self.image_queue = queue.Queue(maxsize=10)  # 图像传输队列
        
        # 启动WiFi传输线程
        if self.wifi_enabled:
            self.wifi_thread = threading.Thread(target=self.wifi_sender_thread, daemon=True)
            self.wifi_thread.start()
            self.get_logger().info(f"WiFi传输线程已启动，目标: {self.receiver_ip}:{self.receiver_port}")
        
        # 设置QoS配置并创建订阅
        qos_profile = QoSProfile(depth=10, history=QoSHistoryPolicy.KEEP_LAST)
        self.sub = self.create_subscription(Float64, 'vs_tf', self.vs_tf_callback, qos_profile)
        self.get_logger().info("Subscription created for vs_tf")

        # 创建相机管道
        self.pipeline = self.create_pipeline()
        
        # 创建定时器用于处理帧，而不是使用无限循环
        self.timer = self.create_timer(0.05, self.process_frame)  # 20Hz
        
        # 初始化设备
        self.device = dai.Device(self.pipeline)
        self.colorQueue = self.device.getOutputQueue(name="rgb", maxSize=6, blocking=False)
        
        self.frame_counter = 0
        self.last_published_timestamp = None

    def wifi_sender_thread(self):
        """处理WiFi图像传输的线程"""
        while rclpy.ok():
            try:
                if not self.image_queue.empty():
                    # 从队列获取图像信息
                    img_data = self.image_queue.get(timeout=1)
                    
                    # 尝试连接到接收端
                    try:
                        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                            sock.settimeout(2.0)  # 设置超时时间
                            sock.connect((self.receiver_ip, self.receiver_port))
                            
                            # 发送图像元数据
                            metadata = {
                                'filename': img_data['filename'],
                                'code_type': img_data['code_type'],
                                'timestamp': img_data['timestamp'],
                                'size': len(img_data['image_bytes'])
                            }
                            metadata_json = json.dumps(metadata).encode('utf-8')
                            metadata_length = len(metadata_json).to_bytes(4, byteorder='big')
                            
                            # 发送元数据长度
                            sock.sendall(metadata_length)
                            # 发送元数据
                            sock.sendall(metadata_json)
                            # 发送图像数据
                            sock.sendall(img_data['image_bytes'])
                            
                            self.get_logger().info(f"成功通过WiFi发送图像: {img_data['filename']}")
                    except Exception as e:
                        self.get_logger().warning(f"WiFi发送失败: {str(e)}")
                        # 即使发送失败也继续，不影响原有功能
                else:
                    # 如果队列为空，等待一段时间
                    time.sleep(0.1)
            except Exception as e:
                self.get_logger().error(f"WiFi传输线程错误: {str(e)}")
                time.sleep(1)  # 出错后等待一段时间再继续

    def create_pipeline(self):
        print("Creating pipeline...")
        fps = 35
        pipeline = dai.Pipeline()

        # 创建RGB相机
        cam = pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setInterleaved(False)
        cam.setFps(fps)
        cam.setVideoSize(1280, 720)  # 设置输出视频大小为720p
       
        # 控制输入
        controlIn = pipeline.create(dai.node.XLinkIn)
        controlIn.setStreamName('control')
        controlIn.out.link(cam.inputControl)

        # RGB输出
        cam_xout = pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("rgb")
        cam.video.link(cam_xout.input)

        print("Pipeline created.")
        return pipeline

    def take_screenshots(self, frame, code_type):
        """每隔0.5秒截取一张图片，共三张，并通过WiFi发送"""
        current_time = time.time()
        
        # 检查是否已经完成了三张截图
        if (code_type == "barcode" and self.barcode_screenshots_taken) or \
           (code_type == "qrcode" and self.qrcode_screenshots_taken):
            return
            
        # 检查是否需要截图（距离上次截图已超过0.5秒）
        if current_time - self.last_screenshot_time >= 0.5:
            save_dir = self.barcode_dir if code_type == "barcode" else self.qrcode_dir
            # 添加时间戳到文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{code_type}_{timestamp}_{self.screenshot_count}.jpg"
            full_path = f"{save_dir}/{filename}"
            
            try:
                # 保存图像到本地
                cv2.imwrite(full_path, frame)
                self.get_logger().info(f"保存截图成功: {full_path}")
                
                # 准备通过WiFi发送图像
                if self.wifi_enabled:
                    # 将图像编码为JPEG格式的字节流
                    _, img_encoded = cv2.imencode('.jpg', frame)
                    img_bytes = img_encoded.tobytes()
                    
                    # 将图像信息添加到发送队列
                    try:
                        self.image_queue.put({
                            'filename': filename,
                            'code_type': code_type,
                            'timestamp': timestamp,
                            'image_bytes': img_bytes
                        }, block=False)
                        self.get_logger().info(f"图像已加入WiFi传输队列: {filename}")
                    except queue.Full:
                        self.get_logger().warning(f"WiFi传输队列已满，无法发送图像: {filename}")
            except Exception as e:
                self.get_logger().error(f"保存截图失败: {str(e)}")
            
            self.last_screenshot_time = current_time
            self.screenshot_count += 1
            
            # 检查是否已达到截图数量限制
            if self.screenshot_count >= 3:
                if code_type == "barcode":
                    self.barcode_screenshots_taken = True
                else:
                    self.qrcode_screenshots_taken = True
                self.screenshot_count = 0
                self.get_logger().info(f"{code_type} 截图完成")

    def process_frame(self):
        """定时器回调函数，处理单个帧"""
        if not rclpy.ok() or self.device is None:
            return
            
        colorFrame = self.colorQueue.get().getCvFrame()
        current_timestamp = None
        
        if self.task_mode == "scan":
            # 增加图像预处理以提高条形码识别率
            gray = cv2.cvtColor(colorFrame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # 使用二值化后的图像进行解码
            barcodes = decode(blur)
            
            barcode_found = False
            qrcode_found = False
            
            for barcode in barcodes:
                barcode_data = barcode.data.decode('utf-8')
                barcode_type = barcode.type
               
                # 分别处理条形码和二维码
                if barcode_type in self.barcode_types:
                    barcode_found = True
                    current_timestamp = self.get_clock().now()
                    self.l = 1
                    self.get_logger().info(f'检测到条形码: {barcode_data}')
                elif barcode_type in self.qrcode_types:
                    qrcode_found = True
                    current_timestamp = self.get_clock().now()
                    self.l = 2
                    self.get_logger().info(f'检测到二维码: {barcode_data}')
                
                # 绘制识别框和文本
                (x, y, w, h) = barcode.rect
                #cv2.rectangle(colorFrame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                #cv2.putText(colorFrame, f'{barcode_type}: {barcode_data}', 
                          #(x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # 条形码截图
            if barcode_found and not self.barcode_screenshots_taken:
                self.take_screenshots(colorFrame, "barcode")
            
            # 二维码截图
            if qrcode_found and not self.qrcode_screenshots_taken:
                self.take_screenshots(colorFrame, "qrcode")
            
            # 发布消息逻辑 - 保持原有行为，不重置值
            self.frame_counter += 1
            if self.frame_counter % 2 == 0:
                msg = Float64(data=float(self.l))
                msg1 = Float64(data=0.00)
                if current_timestamp is not None and (self.last_published_timestamp is None or 
                                                 current_timestamp > self.last_published_timestamp):
                    self.pub1.publish(msg)
                    self.last_published_timestamp = current_timestamp
                    # 移除了重置self.l值的代码，保持原有行为
                else:
                    self.pub1.publish(msg1)
        # 无论什么模式都显示图像
        #cv2.imshow("rgb", colorFrame)
        cv2.waitKey(1)

    def __del__(self):
        """析构函数，确保资源被正确释放"""
        if hasattr(self, 'device') and self.device is not None:
            self.device.close()
        cv2.destroyAllWindows()

def main(args=None):                                       
    rclpy.init(args=args)     
                                  
    node = Juxing1Node("big_bomb")              
    rclpy.spin(node)                                        
    
    # 确保资源在节点销毁前被释放
    if hasattr(node, 'device') and node.device is not None:
        node.device.close()
    cv2.destroyAllWindows()
    
    node.destroy_node()                                     
    rclpy.shutdown()

if __name__ == "__main__":
    main()