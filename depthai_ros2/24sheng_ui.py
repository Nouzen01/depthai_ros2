import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import tkinter as tk
from tkinter import messagebox
import threading
from PIL import Image, ImageTk
import os
import time

class QRCodeApp(Node):
    def __init__(self, root):
        super().__init__('qr_subscriber')
        self.root = root
        self.root.title("二维码接收与显示")
        self.qr_codes = {}
        
        self.buttons_frame = tk.Frame(self.root)
        self.buttons_frame.pack(pady=10)
        
        self.search_frame = tk.Frame(self.root)
        self.search_frame.pack(pady=10)
        
        self.button_names = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'B1', 'B2', 'B3', 'B4', 'B5', 'B6']
        self.buttons = []
        self.recognition_count = 0
        self.seen_qr_codes = set()
        self.qr_code_to_button = {}
        
        self.qr_code_publisher = self.create_publisher(Float64, '/matched_qr_code', 10)
        self.fly_key_publisher = self.create_publisher(Float64, '/fly_key', 10)  # 新话题发布器

        for i, name in enumerate(self.button_names):
            button = tk.Button(self.buttons_frame, text=name, bg="red", width=10, height=2, command=lambda n=name: self.button_click(n))
            button.grid(row=(i // 4), column=(i % 4), padx=5, pady=5)
            self.qr_codes[name] = {'content': None, 'button': button, 'image_label': None}
            self.buttons.append(button)
        
        tk.Label(self.search_frame, text="搜索二维码名称:").pack(side=tk.LEFT)
        self.search_entry = tk.Entry(self.search_frame)
        self.search_entry.pack(side=tk.LEFT)
        self.search_button = tk.Button(self.search_frame, text="搜索", command=self.search_qr_code)
        self.search_button.pack(side=tk.LEFT)
        
        self.mode_switch_button = tk.Button(self.root, text="切换模式", command=self.switch_mode, bg="yellow")
        self.mode_switch_button.pack(pady=10)

        # 起飞按钮
        self.take_off_button = tk.Button(self.root, text="起飞", command=self.take_off, bg="lightblue")
        self.take_off_button.pack(pady=10)
        
        self.qr_code_subscription = self.create_subscription(
            Float64,
            '/hw_id',
            self.qr_code_listener_callback,10)
        
        self.distance_subscription = self.create_subscription(
            Float64,
            '/hw_d',
            self.distance_listener_callback,10)
        
        self.current_distance = None
        self.switch_mode_active = False
        self.stop_publishing = False  # 用于停止循环发布的标志
        self.stop_fly_key_publishing = False  # 用于停止"起飞"发布的标志

    def button_click(self, button_name):
        self.search_entry.delete(0, tk.END)
        self.search_entry.insert(0, button_name)

    def qr_code_listener_callback(self, msg):
        qr_code_content = int(msg.data)

        if self.switch_mode_active:
            self.match_qr_code(qr_code_content)
        else:
            if self.current_distance is not None:
                if qr_code_content != 0 and qr_code_content not in self.seen_qr_codes:
                    self.update_qr_code(qr_code_content)
                    self.seen_qr_codes.add(qr_code_content)

    def distance_listener_callback(self, msg):
        self.current_distance = msg.data

    def update_qr_code(self, qr_code_content):
        if self.recognition_count < len(self.button_names):
            button_name = self.button_names[self.recognition_count]
            self.recognition_count += 1
            def update_button():
                self.qr_codes[button_name]['content'] = qr_code_content
                self.qr_codes[button_name]['button'].config(bg='green')
                self.qr_code_to_button[qr_code_content] = button_name
            self.root.after(0, update_button)

    def switch_mode(self):
        self.switch_mode_active = True
        messagebox.showinfo("提示", "进入模式切换状态，请扫描一个新二维码以匹配之前的记录")

    def match_qr_code(self, qr_code_content):
        if qr_code_content in self.qr_code_to_button:
            button_name = self.qr_code_to_button[qr_code_content]

            def update_button():
                self.qr_codes[button_name]['button'].config(bg='blue')
                self.display_image(button_name)
                assigned_value = self.get_button_value(button_name)
                if assigned_value:
                    self.publish_qr_code_value(assigned_value)

            self.root.after(0, update_button)
            self.switch_mode_active = False
        else:
            messagebox.showinfo("提示", "未找到匹配的二维码")

    def get_button_value(self, button_name):
        if button_name.startswith("A"):
            return 1000 + int(button_name[1])
        elif button_name.startswith("B"):
            return 1006 + int(button_name[1])
        return None

    def publish_qr_code_value(self, value):
        def loop_publish():
            while not self.stop_publishing:
                msg = Float64()
                msg.data = float(value)
                self.qr_code_publisher.publish(msg)
                print(f"发布值: {value}")
                time.sleep(1)  
        self.stop_publishing = False  # 重置停止标志
        threading.Thread(target=loop_publish).start()

    def stop_publishing_loop(self):
        self.stop_publishing = True

    def take_off(self):
        def loop_publish_fly_key():
            while not self.stop_fly_key_publishing:
                msg = Float64()
                msg.data = 1.0
                self.fly_key_publisher.publish(msg)
                print("发布值: 1")
                time.sleep(1)
        
        self.stop_fly_key_publishing = False  # 重置停止标志
        threading.Thread(target=loop_publish_fly_key).start()

    def stop_fly_key_publishing_loop(self):
        self.stop_fly_key_publishing = True

    def search_qr_code(self):
        search_content = self.search_entry.get()
        if search_content in self.qr_codes and self.qr_codes[search_content]['button'].cget("bg") == "green":
            content = self.qr_codes[search_content]['content']
            messagebox.showinfo("搜索结果", f"{search_content} 的内容是: {content}")
        else:
            messagebox.showinfo("搜索结果", "未找到对应的二维码")

    def display_image(self, button_name):
        try:
            image_path = f"/home/liuying/ros2_ws/src/qr_code_detection/qr_code_detection/images/{button_name}.png"
            if not os.path.exists(image_path):
                print(f"图片未找到: {image_path}")
                return

            image = Image.open(image_path)
            image = image.resize((100, 100))
            photo = ImageTk.PhotoImage(image)

            if self.qr_codes[button_name]['image_label'] is not None:
                self.qr_codes[button_name]['image_label'].destroy()

            image_label = tk.Label(self.buttons_frame, image=photo)
            image_label.image = photo
            image_label.grid(row=(self.button_names.index(button_name) // 4), column=4)
            self.qr_codes[button_name]['image_label'] = image_label

        except Exception as e:
            print(f"加载图片时出错：{e}")

def main(args=None):
    rclpy.init(args=args)
    root = tk.Tk()
    app = QRCodeApp(root)
    thread = threading.Thread(target=rclpy.spin, args=(app,))
    thread.start()
    root.mainloop()
    app.stop_publishing_loop()  # 停止循环发布
    app.stop_fly_key_publishing_loop()  # 停止起飞发布
    app.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
