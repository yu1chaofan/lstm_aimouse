import csv
import time
import threading
from pynput import mouse, keyboard
from datetime import datetime

class FPSMouseRecorder:
    def __init__(self):
        self.is_recording = False
        self.recorded_data = []
        self.last_x = None
        self.last_y = None
        self.start_time = None
        self.lock = threading.Lock()
        
    def on_move(self, x, y):
        """监听鼠标移动"""
        if self.is_recording:
            current_time = time.perf_counter()
            relative_time = current_time - self.start_time
            
            # 计算相对位移
            delta_x = 0
            delta_y = 0
            if self.last_x is not None and self.last_y is not None:
                delta_x = x - self.last_x
                delta_y = y - self.last_y
            
            with self.lock:
                self.recorded_data.append({
                    'timestamp': relative_time,
                    'abs_x': x,
                    'abs_y': y,
                    'delta_x': delta_x,
                    'delta_y': delta_y,
                    'delta_time': relative_time - (self.recorded_data[-1]['timestamp'] if self.recorded_data else 0)
                })
            
            self.last_x = x
            self.last_y = y
    
    def on_press(self, key):
        """监听按键按下"""
        try:
            # 检测 'e' 或 'E' 键按下
            if key.char == 'e' or key.char == 'E':
                if not self.is_recording:
                    self.start_recording()
        except AttributeError:
            pass
    
    def on_release(self, key):
        """监听按键松开"""
        try:
            # 检测 'e' 或 'E' 键松开
            if key.char == 'e' or key.char == 'E':
                if self.is_recording:
                    self.stop_recording()
            # 按 'q' 或 'Q' 退出程序
            if key.char == 'q' or key.char == 'Q':
                return False
        except AttributeError:
            pass
    
    def start_recording(self):
        """开始录制"""
        with self.lock:
            self.is_recording = True
            self.recorded_data = []
            self.last_x = None
            self.last_y = None
            self.start_time = time.perf_counter()
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 开始记录鼠标轨迹... (按住 E 键)")
    
    def stop_recording(self):
        """停止录制并保存数据"""
        with self.lock:
            self.is_recording = False
            
            if len(self.recorded_data) > 0:
                # 生成文件名
                filename = f"fps_mouse_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                
                # 保存数据到CSV
                with open(filename, 'w', newline='') as csvfile:
                    fieldnames = ['timestamp', 'abs_x', 'abs_y', 'delta_x', 'delta_y', 'delta_time']
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(self.recorded_data)
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] 停止记录")
                print(f"✓ 已保存 {len(self.recorded_data)} 条轨迹数据到: {filename}")
                
                # 打印统计信息
                if len(self.recorded_data) > 1:
                    total_distance = sum(
                        (row['delta_x']**2 + row['delta_y']**2)**0.5 
                        for row in self.recorded_data[1:]
                    )
                    duration = self.recorded_data[-1]['timestamp']
                    avg_speed = total_distance / duration if duration > 0 else 0
                    print(f"  - 持续时间: {duration:.3f}秒")
                    print(f"  - 总移动距离: {total_distance:.2f}像素")
                    print(f"  - 平均速度: {avg_speed:.2f}像素/秒")
            else:
                print(f"[{datetime.now().strftime('%H:%M:%S')}] 停止记录 (无数据)")
    
    def run(self):
        """启动录制器"""
        print("=" * 60)
        print("FPS 鼠标轨迹记录器")
        print("=" * 60)
        print("操作说明:")
        print("  - 按住 [E] 键: 开始记录鼠标移动轨迹")
        print("  - 松开 [E] 键: 停止记录并保存数据")
        print("  - 按 [Q] 键: 退出程序")
        print("=" * 60)
        print("准备就绪，请在游戏中按住 E 键开始记录...\n")
        
        # 启动鼠标监听
        mouse_listener = mouse.Listener(on_move=self.on_move)
        mouse_listener.start()
        
        # 启动键盘监听
        with keyboard.Listener(on_press=self.on_press, on_release=self.on_release) as listener:
            listener.join()
        
        mouse_listener.stop()
        print("\n程序已退出")

if __name__ == "__main__":
    recorder = FPSMouseRecorder()
    recorder.run()
