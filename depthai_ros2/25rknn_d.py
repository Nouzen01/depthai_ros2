#引入卡尔曼滤波的rknn模型


import os
import cv2
from rknnlite.api import RKNNLite
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import time

RKNN_MODEL = "/home/orangepi/rknn-multi-threaded/yolo11.rknn"
MODEL_SIZE = (640, 640)

IMG_FOLDER = "./datasets"
RESULT_PATH = './result'

# 类别列表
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
           "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
OBJ_THRESH = 0.45
NMS_THRESH = 0.45

color_palette = np.random.uniform(0, 255, size=(len(CLASSES), 3))

class KalmanFilter:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)
        # 优化噪声协方差
        self.kf.processNoiseCov = np.array([[1, 0, 0, 0],
                                            [0, 1, 0, 0],
                                            [0, 0, 1, 0],
                                            [0, 0, 0, 1]], np.float32) * 0.05
        self.kf.measurementNoiseCov = np.array([[1, 0],
                                                [0, 1]], np.float32) * 0.1
        self.kf.errorCovPost = np.array([[1, 0, 0, 0],
                                         [0, 1, 0, 0],
                                         [0, 0, 1, 0],
                                         [0, 0, 0, 1]], np.float32) * 10
        self.kf.statePre = np.array([[0], [0], [0], [0]], np.float32)
        
        self.last_measurement = None
        self.last_time = None
        self.track_points = []
        self.box_size = None
        self.last_detected_id = None

    def update_transition_matrix(self, dt):
        self.kf.transitionMatrix = np.array([[1, 0, dt, 0],
                                             [0, 1, 0, dt],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)

    def initialize_state(self, measurement):
        self.kf.statePre = np.array([[measurement[0]], [measurement[1]], [0], [0]], np.float32)

    def update(self, measurement, class_id, box_size):
        current_time = time.time()
        # 计算时间间隔
        if self.last_time is not None:
            dt = current_time - self.last_time
            self.update_transition_matrix(dt)
        self.last_time = current_time

        # 如果有新测量值，初始化状态（首次）或更新滤波器
        if measurement is not None:
            if self.last_measurement is None:  # 首次测量
                self.initialize_state(measurement)
            measurement_array = np.array([[measurement[0]], [measurement[1]]], np.float32)
            self.kf.correct(measurement_array)
            self.last_measurement = measurement
            self.last_detected_id = class_id
            self.box_size = box_size
            print(f"Kalman updated with measurement: x={measurement[0]:.2f}, y={measurement[1]:.2f}, id={class_id}")
        elif self.last_time is not None and (current_time - self.last_time) > 4:
            # 目标丢失超过4秒，重置
            print("Target lost for > 4s, resetting Kalman filter")
            self.last_measurement = None
            self.last_detected_id = None
            self.track_points = []
            self.box_size = None
            return None, None, None, None

        # 进行预测
        return self.predict()

    def predict(self):
        if self.last_measurement is None or self.box_size is None:
            print("No valid measurement or box size, skipping prediction")
            return None, None, None, None
        predicted = self.kf.predict()
        pred_x, pred_y = predicted[0][0], predicted[1][0]
        self.track_points.append((int(pred_x), int(pred_y)))
        if len(self.track_points) > 50:  # 限制路径点数量
            self.track_points.pop(0)
        print(f"Kalman predicted: x={pred_x:.2f}, y={pred_y:.2f}, id={self.last_detected_id}")
        return pred_x, pred_y, self.last_detected_id, self.box_size

class ObjectDetectionNode(Node):
    def __init__(self):
        super().__init__('object_detection_node')
        
        # 创建发布者
        self.publisher_x = self.create_publisher(Float64, 'rk_x', 10)
        self.publisher_y = self.create_publisher(Float64, 'rk_y', 10)
        self.publisher_id = self.create_publisher(Float64, 'rk_id', 10)
        
        # 初始化RKNN
        self.rknn_lite = RKNNLite()
        self.get_logger().info('Loading RKNN model')
        ret = self.rknn_lite.load_rknn(RKNN_MODEL)
        if ret != 0:
            self.get_logger().error('Load RKNN model failed')
            exit(ret)
        self.get_logger().info('RKNN model loaded')

        self.get_logger().info('Initializing runtime environment')
        ret = self.rknn_lite.init_runtime()
        if ret != 0:
            self.get_logger().error('Init runtime environment failed')
            exit(ret)
        self.get_logger().info('Runtime environment initialized')
        v="/home/orangepi/shijue_Ws/src/depthai_ros2/depthai_ros2/defae3f174cf10ad5d1701aae27a7c76.mp4"
        # 初始化摄像头
        self.cap = cv2.VideoCapture(v)
        if not self.cap.isOpened():
            self.get_logger().error('Unable to open camera')
            exit()
        
        # 设置1080p分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1080)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # 初始化卡尔曼滤波
        self.kalman = KalmanFilter()

        # 主循环定时器
        self.timer = self.create_timer(0.033, self.process_frame)  # ~30fps

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def letter_box(self, im, new_shape, pad_color=(0,0,0), info_need=False):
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
        return im

    def filter_boxes(self, boxes, box_confidences, box_class_probs):
        box_confidences = box_confidences.reshape(-1)
        candidate, class_num = box_class_probs.shape
        class_max_score = np.max(box_class_probs, axis=-1)
        classes = np.argmax(box_class_probs, axis=-1)
        _class_pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
        scores = (class_max_score * box_confidences)[_class_pos]
        boxes = boxes[_class_pos]
        classes = classes[_class_pos]
        return boxes, classes, scores

    def nms_boxes(self, boxes, scores):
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
            w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
            h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
            inter = w1 * h1
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= NMS_THRESH)[0]
            order = order[inds + 1]
        return np.array(keep)

    def softmax(self, x, axis=None):
        x = x - x.max(axis=axis, keepdims=True)
        y = np.exp(x)
        return y / y.sum(axis=axis, keepdims=True)

    def dfl(self, position):
        n, c, h, w = position.shape
        p_num = 4
        mc = c // p_num
        y = position.reshape(n, p_num, mc, h, w)
        y = self.softmax(y, 2)
        acc_metrix = np.array(range(mc), dtype=float).reshape(1, 1, mc, 1, 1)
        y = (y * acc_metrix).sum(2)
        return y

    def box_process(self, position):
        grid_h, grid_w = position.shape[2:4]
        col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
        col = col.reshape(1, 1, grid_h, grid_w)
        row = row.reshape(1, 1, grid_h, grid_w)
        grid = np.concatenate((col, row), axis=1)
        stride = np.array([MODEL_SIZE[1] // grid_h, MODEL_SIZE[0] // grid_w]).reshape(1, 2, 1, 1)
        position = self.dfl(position)
        box_xy = grid + 0.5 - position[:, 0:2, :, :]
        box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
        xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)
        return xyxy

    def post_process(self, input_data):
        boxes, scores, classes_conf = [], [], []
        defualt_branch = 3
        pair_per_branch = len(input_data) // defualt_branch
        for i in range(defualt_branch):
            boxes.append(self.box_process(input_data[pair_per_branch * i]))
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
        boxes, classes, scores = self.filter_boxes(boxes, scores, classes_conf)
        nboxes, nclasses, nscores = [], [], []
        for c in set(classes):
            inds = np.where(classes == c)
            b = boxes[inds]
            c = classes[inds]
            s = scores[inds]
            keep = self.nms_boxes(b, s)
            if len(keep) != 0:
                nboxes.append(b[keep])
                nclasses.append(c[keep])
                nscores.append(s[keep])
        if not nclasses and not nscores:
            return None, None, None
        boxes = np.concatenate(nboxes)
        classes = np.concatenate(nclasses)
        scores = np.concatenate(nscores)
        return boxes, classes, scores

    def draw_detections(self, img, left=None, top=None, right=None, bottom=None, score=None, class_id=None, center_x=None, center_y=None, pred_x=None, pred_y=None, pred_box=None):
        # 绘制YOLO检测框（如果存在）
        if left is not None and top is not None and right is not None and bottom is not None:
            color = color_palette[class_id]
            cv2.rectangle(img, (int(left), int(top)), (int(right), int(bottom)), color, 2)
            label = f"{CLASSES[class_id]}: {score:.2f}"
            (label_width, label_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_x = left
            label_y = top - 10 if top - 10 > label_height else top + 10
            cv2.rectangle(img, (label_x, label_y - label_height), (label_x + label_width, label_y + label_height), color, cv2.FILLED)
            cv2.putText(img, label, (label_x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.circle(img, (int(center_x), int(center_y)), 5, (0, 0, 255), -1)
        
        # 绘制预测框和路径（如果存在）
        if pred_x is not None and pred_y is not None and pred_box is not None:
            pred_left = int(pred_x - pred_box[0])
            pred_top = int(pred_y - pred_box[1])
            pred_right = int(pred_x + pred_box[0])
            pred_bottom = int(pred_y + pred_box[1])
            # 确保预测框在图像范围内
            if pred_left >= 0 and pred_top >= 0 and pred_right < img.shape[1] and pred_bottom < img.shape[0]:
                cv2.rectangle(img, (pred_left, pred_top), (pred_right, pred_bottom), (255, 255, 255), 3)  # 白色粗线
                print(f"Drawing predicted box: [{pred_left}, {pred_top}, {pred_right}, {pred_bottom}]")
            else:
                print(f"Predicted box out of image bounds: [{pred_left}, {pred_top}, {pred_right}, {pred_bottom}]")
            # 绘制跟踪路径
            for i in range(1, len(self.kalman.track_points)):
                pt1 = self.kalman.track_points[i-1]
                pt2 = self.kalman.track_points[i]
                if (pt1[0] >= 0 and pt1[1] >= 0 and pt2[0] >= 0 and pt2[1] >= 0 and
                    pt1[0] < img.shape[1] and pt1[1] < img.shape[0] and
                    pt2[0] < img.shape[1] and pt2[1] < img.shape[0]):
                    cv2.line(img, pt1, pt2, (255, 255, 255), 2)
                else:
                    print(f"Track point out of bounds: pt1={pt1}, pt2={pt2}")

    def draw_and_publish(self, image, boxes, scores, classes):
        img_h, img_w = image.shape[:2]
        x_factor = img_w / MODEL_SIZE[0]
        y_factor = img_h / MODEL_SIZE[1]
        
        # 初始化发布消息
        msg_x = Float64()
        msg_y = Float64()
        msg_id = Float64()
        
        measurement = None
        box_size = None
        class_id = None
        left = top = right = bottom = score = center_x = center_y = None
        
        if boxes is not None and len(boxes) > 0:
            # 只处理第一个检测到的目标
            box = boxes[0]
            score = scores[0]
            cl = classes[0]
            x1, y1, x2, y2 = [int(_b) for _b in box]
            left = int(x1 * x_factor)
            top = int(y1 * y_factor)
            right = int(x2 * x_factor)
            bottom = int(y2 * y_factor)
            center_x = (left + right) / 2
            center_y = (top + bottom) / 2
            box_size = ((right - left) / 2, (bottom - top) / 2)  # 半宽和半高
            measurement = (center_x, center_y)
            class_id = cl
            
            self.get_logger().info(f'class: {CLASSES[cl]}, score: {score:.2f}')
            self.get_logger().info(f'box: [{left}, {top}, {right}, {bottom}]')
            self.get_logger().info(f'center: [{center_x:.2f}, {center_y:.2f}]')
        
        # 更新卡尔曼滤波
        pred_x, pred_y, pred_id, pred_box_size = self.kalman.update(measurement, class_id, box_size)
        
        # 绘制结果（即使没有检测到目标，也绘制预测框）
        self.draw_detections(image, left, top, right, bottom, score, class_id, center_x, center_y, pred_x, pred_y, pred_box_size)
        
        # 发布结果
        if pred_x is not None and pred_y is not None and pred_id is not None:
            msg_x.data = float(pred_x)
            msg_y.data = float(pred_y)
            msg_id.data = float(pred_id)
            self.get_logger().info(f'Publishing predicted: x={pred_x:.2f}, y={pred_y:.2f}, id={pred_id}')
        else:
            msg_x.data = 0.0
            msg_y.data = 0.0
            msg_id.data = 404.0
            self.get_logger().info('Publishing default: x=0, y=0, id=404')
        
        self.publisher_x.publish(msg_x)
        self.publisher_y.publish(msg_y)
        self.publisher_id.publish(msg_id)

    def process_frame(self):
        ret, img_src = self.cap.read()
        if not ret:
            self.get_logger().warn("Unable to read camera frame")
            return

        # 预处理图像
        img = cv2.resize(img_src, (640, 640), interpolation=cv2.INTER_LINEAR)
        input_data = np.expand_dims(img, axis=0)

        # 模型推理
        outputs = self.rknn_lite.inference([input_data])
        
        # 后处理
        boxes, classes, scores = self.post_process(outputs)

        # 复制原始图像用于绘制
        img_p = img_src.copy()

        # 绘制并发布结果
        self.draw_and_publish(img_p, boxes, scores, classes)

        # 显示结果
        cv2.imshow("Object Detection", img_p)
        cv2.waitKey(1)

    def destroy_node(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.rknn_lite.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = ObjectDetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()