import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import socket
import threading
import time
from matplotlib.widgets import Button
import matplotlib.gridspec as gridspec
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64

class CoordinateUI(Node):
    def __init__(self):
        # Initialize ROS2 node
        super().__init__('coordinate_ui_node')
        
        # Create ROS2 publisher
        self.fire_area_pub = self.create_publisher(Float64, 'fire_area', 10)
        self.fire_area_value = 0.0  # Default value
        
        # Socket setup - listen on all available network interfaces
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.bind(('0.0.0.0', 12345))
        self.server_socket.listen(1)
        
        # New socket for fire area data
        self.fire_area_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.fire_area_socket.bind(('0.0.0.0', 10001))
        self.fire_area_socket.listen(1)
        
        # Variables
        self.x = None
        self.y = None
        self.prev_x = None
        self.prev_y = None
        self.total_distance = 0  # Track total distance
        
        # Setup plot
        self.setup_plot()
        
        # Start socket threads
        self.socket_thread = threading.Thread(target=self.accept_connections)
        self.socket_thread.daemon = True
        self.socket_thread.start()
        
        # Start fire area socket thread
        self.fire_area_thread = threading.Thread(target=self.accept_fire_area_connections)
        self.fire_area_thread.daemon = True
        self.fire_area_thread.start()
        
        # Start ROS2 publisher thread
        self.ros_thread = threading.Thread(target=self.publish_fire_area)
        self.ros_thread.daemon = True
        self.ros_thread.start()

    def setup_plot(self):
        plt.ion()
        
        # Create figure with custom layout
        self.fig = plt.figure(figsize=(12, 9))
        gs = gridspec.GridSpec(2, 1, height_ratios=[1, 8])
        
        # Create top subplot for button and coordinates
        self.ax_top = self.fig.add_subplot(gs[0])
        self.ax_top.axis('off')
        
        # Create button
        button_ax = plt.axes((0.35, 0.90, 0.3, 0.06))
        self.button = Button(button_ax, 'fffffffly')
        self.button.on_clicked(self.send_signal)
        
        # Add coordinate text and total distance text
        self.coord_text = self.ax_top.text(0.7, 0.5, 'X: -- dm Y: -- dm', 
                                         transform=self.ax_top.transAxes,
                                         fontsize=12)
        self.distance_text = self.ax_top.text(0.1, 0.5, 'Total Distance: 0.00 dm', 
                                            transform=self.ax_top.transAxes,
                                            fontsize=12)
        
        # Create main plot
        self.ax = self.fig.add_subplot(gs[1])
        self.ax.set_xlim(-3.5, 44.5)  # Shifted by -3.5
        self.ax.set_ylim(-3.5, 36.5)  # Shifted by -3.5
        self.ax.set_aspect('equal')
        self.ax.grid(True, linestyle='--', alpha=0.6)

        # Draw grid
        for i in range(-4, 45, 1):  # Extended range to cover shifted area
            self.ax.axhline(i, color='blue', linewidth=0.5)
            self.ax.axvline(i, color='blue', linewidth=0.5)

        # Draw white rectangles - coordinates shifted by -3.5 to match new origin
        rectangles = [
            (2.5, 7.5, 8, 9),    # Original (6, 11)
            (2.5, 22.5, 11, 9),  # Original (6, 26)
            (16.5, 7.5, 11, 9),  # Original (20, 11)
            (19.5, 22.5, 8, 9),  # Original (23, 26)
            (33.5, 1.5, 8, 15),  # Original (37, 5)
            (33.5, 22.5, 8, 9),  # Original (37, 26)
        ]

        for rect in rectangles:
            x, y, width, height = rect
            self.ax.add_patch(Rectangle((x, y), width, height, 
                                      edgecolor='black', facecolor='white', linewidth=1))

        # Draw black rectangle - centered at origin (0,0)
        self.ax.add_patch(Rectangle((-3.5, -3.5), 7, 7, 
                                  edgecolor='black', facecolor='black', linewidth=1))

        # Draw red rectangle - shifted by -3.5 to match new origin
        self.ax.add_patch(Rectangle((7.5, -3.5), 5, 5, 
                                  edgecolor='red', facecolor='red', linewidth=1))
        
        plt.tight_layout()

    def convert_to_dm(self, x_cm, y_cm):
        # Convert centimeters to decimeters (divide by 10)
        # Input: x is positive upward, y is negative rightward
        # Convert to matplotlib coordinates (x positive rightward, y positive upward)
        # Also shift the origin by -3.5, -3.5 decimeters
        x_plot = -y_cm / 10 - 3.5  # Convert to decimeters and shift origin
        y_plot = x_cm / 10 - 3.5   # Convert to decimeters and shift origin
        print(f"坐标转换: 输入厘米(x={x_cm}, y={y_cm}) -> 输出分米(x_plot={x_plot:.2f}, y_plot={y_plot:.2f})")
        return x_plot, y_plot

    def plot_point(self, x_cm, y_cm):
        x_plot, y_plot = self.convert_to_dm(x_cm, y_cm)
        print(f"绘图坐标(分米): x_plot={x_plot:.2f}, y_plot={y_plot:.2f}")
        
        # 检查坐标是否在图表范围内
        if -3.5 <= x_plot <= 44.5 and -3.5 <= y_plot <= 36.5:
            self.ax.scatter(x_plot, y_plot, color='green', s=50)
            
            # 绘制轨迹线
            if self.prev_x is not None and self.prev_y is not None:
                prev_x_plot, prev_y_plot = self.convert_to_dm(self.prev_x, self.prev_y)
                self.ax.plot([prev_x_plot, x_plot], [prev_y_plot, y_plot], 
                           color='blue', linestyle='--', alpha=0.5)
        else:
            print(f"警告：坐标点 ({x_plot:.2f}, {y_plot:.2f}) 超出显示范围 [-3.5-44.5, -3.5-36.5]")
        
        plt.draw()
        self.fig.canvas.flush_events()  # 强制更新图形

    def send_signal(self, event):
        try:
            client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket.connect(('10.220.24.91', 54321))
            signal_data = "1"  # Changed to match string format
            client_socket.send(signal_data.encode())
            client_socket.close()
            print("Sent signal value: 1.0")
        except Exception as e:
            print(f"Error sending signal: {e}")

    def accept_connections(self):
        while True:
            try:
                client_socket, _ = self.server_socket.accept()
                threading.Thread(target=self.handle_client, 
                              args=(client_socket,)).start()
            except Exception as e:
                print(f"Connection error: {e}")
                time.sleep(1)

    def calculate_distance(self, x1, y1, x2, y2):
        return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

    def handle_client(self, client_socket):
        try:
            # Create a buffer to store incomplete data
            buffer = ""
            while True:
                data = client_socket.recv(1024).decode()
                if not data:
                    break
                
                print(f"接收到的原始数据: {data}")
                print(f"原始数据类型: {type(data)}")
                
                buffer += data
                
                # Process complete lines
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    try:
                        # Parse x,y coordinates from the line
                        print(f"处理的单行数据: {line}")
                        x_str, y_str = line.strip().split(',')
                        #print(f"分割后的坐标值: x_str={x_str} (类型:{type(x_str)}), y_str={y_str} (类型:{type(y_str)})")
                        
                        self.x = float(x_str)
                        self.y = float(y_str)
                        print(f"转换后的坐标值: x={self.x} (类型:{type(self.x)}), y={self.y} (类型:{type(self.y)})")
                        
                        # Update coordinate text
                        self.coord_text.set_text(f'X: {self.x/10:.4f} dm Y: {self.y/10:.4f} dm')
                        
                        # Calculate and update total distance if we have previous coordinates
                        if self.prev_x is not None and self.prev_y is not None:
                            distance = self.calculate_distance(self.prev_x, self.prev_y, self.x, self.y)
                            self.total_distance += distance
                            self.distance_text.set_text(f'Total Distance: {self.total_distance/10:.4f} dm')
                        
                        # Plot the point
                        self.plot_point(self.x, self.y)
                        
                        # Update previous coordinates
                        self.prev_x = self.x
                        self.prev_y = self.y
                        
                        plt.draw()
                    except ValueError as e:
                        print(f"Error parsing coordinates: {e}")
                        continue
                    
        except Exception as e:
            print(f"Error handling client: {e}")
        finally:
            client_socket.close()

    def publish_fire_area(self):
        while True:
            msg = Float64()
            msg.data = self.fire_area_value
            self.fire_area_pub.publish(msg)
            time.sleep(0.1)  # Publish at 10Hz

    def accept_fire_area_connections(self):
        while True:
            try:
                client_socket, _ = self.fire_area_socket.accept()
                threading.Thread(target=self.handle_fire_area_client, 
                              args=(client_socket,)).start()
            except Exception as e:
                print(f"Fire area connection error: {e}")
                time.sleep(1)

    def handle_fire_area_client(self, client_socket):
        try:
            buffer = ""
            while True:
                data = client_socket.recv(1024).decode()
                if not data:
                    break
                
                buffer += data
                
                while '\n' in buffer:
                    line, buffer = buffer.split('\n', 1)
                    try:
                        self.fire_area_value = float(line.strip())
                        print(f"Received fire area value: {self.fire_area_value}")
                    except ValueError as e:
                        print(f"Error parsing fire area value: {e}")
                        continue
        except Exception as e:
            print(f"Error handling fire area client: {e}")
        finally:
            client_socket.close()

    def run(self):
        try:
            plt.show(block=True)
        finally:
            # Cleanup
            self.server_socket.close()
            self.fire_area_socket.close()
            rclpy.shutdown()

def main(args=None):
    rclpy.init(args=args)
    app = CoordinateUI()
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        app.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
