import os
import cv2
from rknnlite.api import RKNNLite
import numpy as np
import depthai as dai
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from rclpy.clock import Clock

'''
RKNN_MODEL = '/home/orangepi/shijue_Ws/src/depthai_ros2/depthai_ros2/yolo11.rknn'
CLASSES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", 
           "train", "truck", "boat", "traffic light", "fire hydrant", 
           "stop sign", "parking meter", "bench", "bird", "cat", "dog", 
           "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", 
           "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", 
           "skis", "snowboard", "sports ball", "kite", "baseball bat", 
           "baseball glove", "skateboard", "surfboard", "tennis racket", 
           "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", 
           "banana", "apple", "sandwich", "orange", "broccoli", "carrot", 
           "hot dog", "pizza", "donut", "cake", "chair", "couch", 
           "potted plant", "bed", "dining table", "toilet", "tv", 
           "laptop", "mouse", "remote", "keyboard", "cell phone", 
           "microwave", "oven", "toaster", "sink", "refrigerator", "book", 
           "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]'''
RKNN_MODEL = '/home/orangepi/shijue_Ws/src/depthai_ros2/depthai_ros2/all.rknn'
CLASSES = ["zhangpeng", "tank", "baolei", "yueyeche", "bridge", "H"]
OBJ_THRESH = 0.45
NMS_THRESH = 0.45
MODEL_SIZE = (640, 640)
color_palette = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# 工具函数（保持不变）
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def letter_box(im, new_shape, pad_color=(0, 0, 0), info_need=False):
    # 调整图像大小并填充
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    ratio = r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)
    if info_need:
        return im, ratio, (dw, dh)
    else:
        return im

def filter_boxes(boxes, box_confidences, box_class_probs):
    box_confidences = box_confidences.reshape(-1)
    candidate, class_num = box_class_probs.shape
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
    scores = (class_max_score * box_confidences)[_class_pos]
    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    return boxes, classes, scores

def nms_boxes(boxes, scores):
    x = boxes[:, 0]
    y = boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    areas = w * h
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x[i], x[order[1:]])
        yy1 = np.maximum(y[i], y[order[1:]])
        xx2 = np.minimum(x[i] + w[i], x[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y[i] + h[i], y[order[1:]] + h[order[1:]])
        w1 = np.maximum(0.0, xx2 - xx1 + 1e-5)
        h1 = np.maximum(0.0, yy2 - yy1 + 1e-5)
        inter = w1 * h1
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def softmax(x, axis=None):
    x = x - x.max(axis=axis, keepdims=True)
    y = np.exp(x)
    return y / y.sum(axis=axis, keepdims=True)

def dfl(position):
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num
    y = position.reshape(n, p_num, mc, h, w)
    y = softmax(y, axis=2)
    acc_matrix = np.arange(mc, dtype=float).reshape(1, 1, mc, 1, 1)
    y = (y * acc_matrix).sum(axis=2)
    return y

def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([MODEL_SIZE[1] // grid_h, MODEL_SIZE[0] // grid_w]).reshape(1, 2, 1, 1)
    position = dfl(position)
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)
    return xyxy

def post_process(input_data):
    boxes, scores, classes_conf = [], [], []
    default_branch = 3
    pair_per_branch = len(input_data) // default_branch
    for i in range(default_branch):
        boxes.append(box_process(input_data[pair_per_branch * i]))
        classes_conf.append(input_data[pair_per_branch * i + 1])
        scores.append(np.ones_like(input_data[pair_per_branch * i + 1][:, :1, :, :], dtype=np.float32))

    def sp_flatten(_in):
        ch = _in.shape[1]
        _in = _in.transpose(0, 2, 3, 1)
        return _in.reshape(-1, ch)

    boxes = [sp_flatten(_v) for _v in boxes]
    classes_conf = [sp_flatten(_v) for _v in classes_conf]
    scores = [sp_flatten(_v) for _v in scores]
    boxes = np.concatenate(boxes)
    classes_conf = np.concatenate(classes_conf)
    scores = np.concatenate(scores)
    boxes, classes, scores = filter_boxes(boxes, scores, classes_conf)
    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        cl = classes[inds]
        s = scores[inds]
        keep = nms_boxes(b, s)
        if len(keep) != 0:
            nboxes.append(b[keep])
            nclasses.append(cl[keep])
            nscores.append(s[keep])
    if not nclasses and not nscores:
        return None, None, None
    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)
    return boxes, classes, scores

def draw_detections(img, left, top, right, bottom, score, class_id):
    color = color_palette[int(class_id)]
    cv2.rectangle(img, (int(left), int(top)), (int(right), int(bottom)), color, 2)
    label = f"{CLASSES[int(class_id)]}: {score:.2f}"
    (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    label_x = int(left)
    label_y = int(top - 10) if int(top - 10) > label_height else int(top + 10)
    cv2.rectangle(img, (label_x, label_y - label_height),
                  (label_x + label_width, label_y + label_height), color, cv2.FILLED)
    cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1, cv2.LINE_AA)

def draw(image, boxes, scores, classes, depthFrame, fx, fy, cx, cy, publisher_dict, detection_time, clock, threshold=1.0):
    last_published_timestamp = None
    current_timestamp = None
    img_h, img_w = image.shape[:2]
    x_factor = img_w / MODEL_SIZE[1]
    y_factor = img_h / MODEL_SIZE[0]

    detections_cl = []
    detections_x = []
    detections_y = []
    detections_z = []

    for box, score, cl in zip(boxes, scores, classes):
        current_timestamp = rclpy.clock.Clock().now()
        x1, y1, x2, y2 = [int(_b) for _b in box]
        left = int(x1 * x_factor)
        top = int(y1 * y_factor)
        right = int(x2 * x_factor)
        bottom = int(y2 * y_factor)
        midx = (left + right) // 2
        midy = (top + bottom) // 2

        # 计算相对于画面中心的像素偏差
        delta_x = (midx - cx) / cx  # 归一化偏移量
        delta_y = -(midy - cy) / cy   # 使用修正后的归一化系数
        
        depth = depthFrame[midy, midx]
        

        if depth > 0 :
            dx = float(delta_x * depth) / 10  # 根据需要调整单位
            dy = float(delta_y * depth) / 10  # 根据需要调整单位
            dz = float(depth) / 10
            print(f"类别编号: {int(cl)}, 分数: {score:.2f}")
            print(f"相对于画面中心的偏差：dx = {dx:.2f}, dy = {dy:.2f}, dz = {dz:.2f}")

            # 收集检测信息
            detections_cl.append(float(cl))
            detections_x.append(dx)
            detections_y.append(dy)
            detections_z.append(dz)

            # 在图像上显示偏差信息
            position_text = f"dx:{dx:.2f} dy:{dy:.2f} dz:{dz:.2f}"
            cv2.putText(image, position_text, (left, top - 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 1, cv2.LINE_AA)

            cv2.circle(image, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.circle(image, (midx, midy), 5, (0, 0, 255), -1)
            draw_detections(image, left, top, right, bottom, score, cl)


    if detections_cl:
        if last_published_timestamp is None or current_timestamp > last_published_timestamp:
            msg_cl = Float64()
            msg_cl.data = float(detections_cl[0])
            publisher_dict['pose_l'].publish(msg_cl)

            msg_x = Float64()
            msg_x.data = float(detections_x[0])
            publisher_dict['pose_x'].publish(msg_x)

            msg_y = Float64()
            msg_y.data = float(detections_y[0])
            publisher_dict['pose_y'].publish(msg_y)

            msg_z = Float64()
            msg_z.data = float(detections_z[0])
            publisher_dict['pose_d'].publish(msg_z)

            last_published_timestamp = current_timestamp
    else:
    
        msg_x = Float64()
        msg_x.data = 0.0
        publisher_dict['pose_x'].publish(msg_x)

        msg_y = Float64()
        msg_y.data = 0.0
        publisher_dict['pose_y'].publish(msg_y)

        msg_z = Float64()
        msg_z.data = 0.0
        publisher_dict['pose_d'].publish(msg_z)

class OakRknnNode(Node):
    def __init__(self):
        super().__init__('oak_rknn_node')
        
        # 创建四个发布者
        self.publisher_cl = self.create_publisher(Float64, 'pose_l', 10)
        self.publisher_x = self.create_publisher(Float64, 'pose_x', 10)
        self.publisher_y = self.create_publisher(Float64, 'pose_y', 10)
        self.publisher_z = self.create_publisher(Float64, 'pose_d', 10)
        
        # 将发布者存储在字典中，方便在draw函数中使用
        self.publisher_dict = {
            'pose_l': self.publisher_cl,
            'pose_x': self.publisher_x,
            'pose_y': self.publisher_y,
            'pose_d': self.publisher_z,
        }
        
        self.get_logger().info('Oak RKNn Node 已启动')

        # 初始化 RKNNLite
        self.rknn_lite = RKNNLite()
        self.get_logger().info('--> 加载 RKNN 模型')
        ret = self.rknn_lite.load_rknn(RKNN_MODEL)
        if ret != 0:
            self.get_logger().error('加载 RKNN 模型失败')
            exit(ret)
        self.get_logger().info('RKNN 模型加载成功。')

        # 初始化运行时环境
        self.get_logger().info('--> 初始化运行时环境')
        ret = self.rknn_lite.init_runtime()
        if ret != 0:
            self.get_logger().error('初始化运行时环境失败！')
            exit(ret)
        self.get_logger().info('运行时环境初始化完成。')

        # 初始化 DepthAI 管道
        self.pipeline = dai.Pipeline()
        self.setup_depthai_pipeline()

        try:
            self.device = dai.Device(self.pipeline)
        except Exception as e:
            self.get_logger().error(f"无法创建 DepthAI 设备: {e}")
            exit(1)

        self.depthQueue = self.device.getOutputQueue(name="depth", maxSize=4, blocking=False)
        self.colorQueue = self.device.getOutputQueue(name="rgb", maxSize=4, blocking=False)
        
        calib = self.device.readCalibration()
        cam_intrinsics = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_A, 640, 360)
        self.fx = cam_intrinsics[0][0]
        self.fy = cam_intrinsics[1][1]
        self.cx = cam_intrinsics[0][2]
        self.cy = cam_intrinsics[1][2]

        # 初始化ROS2时钟
        self.clock = Clock()

        # 启动检测循环
        self.timer = self.create_timer(0.033, self.detect_callback)  # 约30 FPS

    def setup_depthai_pipeline(self):
        downscaleColor = True
        fps = 35
        extended_disparity = True
        subpixel = False
        lr_check = True
        median_filter = dai.MedianFilter.KERNEL_7x7

        cam = self.pipeline.create(dai.node.ColorCamera)
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        cam.setInterleaved(False)

        controlIn = self.pipeline.create(dai.node.XLinkIn)
        controlIn.setStreamName('control')
        controlIn.out.link(cam.inputControl)

        left = self.pipeline.create(dai.node.MonoCamera)
        left.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        left.setBoardSocket(dai.CameraBoardSocket.CAM_B)

        right = self.pipeline.create(dai.node.MonoCamera)
        right.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
        right.setBoardSocket(dai.CameraBoardSocket.CAM_C)

        stereo = self.pipeline.create(dai.node.StereoDepth)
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
        config.postProcessing.speckleFilter.speckleRange = 150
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

        cam_xout = self.pipeline.create(dai.node.XLinkOut)
        cam_xout.setStreamName("rgb")
        cam.video.link(cam_xout.input)

        depth_xout = self.pipeline.create(dai.node.XLinkOut)
        depth_xout.setStreamName("depth")
        stereo.depth.link(depth_xout.input)

     
    def detect_callback(self):
        if not self.depthQueue.has():
            self.get_logger().warn("Depth queue 无数据")
            return
        if not self.colorQueue.has():
            self.get_logger().warn("Color queue 无数据")
            return

        depth_frame = self.depthQueue.get().getFrame()
        color_frame = self.colorQueue.get().getCvFrame()
        
        display_depth_frame = cv2.normalize(depth_frame, None, 255, 0, cv2.NORM_INF, cv2.CV_8UC1)
        display_depth_frame = cv2.equalizeHist(display_depth_frame)
        display_depth_frame = cv2.applyColorMap(display_depth_frame, cv2.COLORMAP_JET)

        img = cv2.resize(color_frame, (MODEL_SIZE[1], MODEL_SIZE[0]), interpolation=cv2.INTER_LINEAR)
        input_data = np.expand_dims(img, axis=0)

        # 运行推理
        outputs = self.rknn_lite.inference(inputs=[input_data])

        boxes, classes, scores = post_process(outputs)
        detection_time = self.clock.now()
        if boxes is not None:
            draw(color_frame, boxes, scores, classes, depth_frame, self.fx, self.fy, self.cx, self.cy, self.publisher_dict, detection_time, self.clock)
        else:
            self.get_logger().info("未检测到对象。")

        # 显示带有检测结果的图像（可选）
        cv2.imshow("rgb", color_frame)
        cv2.imshow("depth", display_depth_frame)

        # 按 'q' 键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.get_logger().info("正在退出...")
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    oak_rknn_node = OakRknnNode()
    try:
        rclpy.spin(oak_rknn_node)
    except KeyboardInterrupt:
        oak_rknn_node.get_logger().info("节点被手动终止")
    finally:
        oak_rknn_node.destroy_node()
        rclpy.shutdown()



if __name__ == '__main__':
    main()
