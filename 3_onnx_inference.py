# 导入必要的库
import argparse  # 命令行参数解析
import math     # 数学运算
import time     # 时间处理
import numpy as np  # 数值计算库
import pandas as pd # 数据处理库
import pygame   # 游戏界面库，用于可视化交互
import matplotlib.pyplot as plt  # 绘图库

# 尝试导入ONNX运行时库
try:
    import onnxruntime as ort
except ImportError:
    print("Please install onnxruntime: pip install onnxruntime")
    exit(1)

# ==================== 全局配置参数 ====================
# 屏幕分辨率设置
WIDTH, HEIGHT = 1920, 1080
# WIDTH, HEIGHT = 320, 240  # 小屏幕选项（已注释）

# 模型参数
DEFAULT_WINDOW_SIZE = 24  # 默认时间窗口大小
INPUT_FEATURES = 8       # 输入特征维度
MAX_STEPS = 200          # 最大预测步数
STOP_THRESHOLD = 0.005    # 停止阈值


def clamp01(v):
    """
    将数值限制在[0,1]范围内
    用于坐标归一化，确保所有坐标值都在有效范围内
    """
    return max(0.0, min(1.0, float(v)))


def build_feature_vector(current_x, current_y, target_x, target_y, progress):
    """
    构建特征向量：为每个时间步创建8维特征
    
    参数说明：
    - current_x, current_y: 当前鼠标位置的x、y坐标（已归一化到[0,1]）
    - target_x, target_y: 目标位置的x、y坐标（已归一化到[0,1]）
    - progress: 当前进度（时间归一化值，范围[0,1]）
    
    返回值：
    8维特征向量：
    [当前位置x, 当前位置y, 目标位置x, 目标位置y, 
     x方向距离差, y方向距离差, 欧氏距离, 进度比例]
    """
    # 计算当前位置到目标位置的距离差
    dx = target_x - current_x  # x方向距离差
    dy = target_y - current_y  # y方向距离差
    # 计算欧氏距离（直线距离）
    distance = math.sqrt(dx * dx + dy * dy)
    # 返回8维特征向量
    return [current_x, current_y, target_x, target_y, dx, dy, distance, progress]


def smooth_points(points, smooth_window=5):
    """
    对轨迹点进行平滑处理，减少噪声影响
    
    参数说明：
    - points: 轨迹点列表，每个点格式为(x, y, t)
    - smooth_window: 平滑窗口大小，默认为5个点
    
    算法原理：
    使用滑动平均法，对每个点（除首尾点外）计算其周围窗口内
    所有点的平均值作为新的坐标位置
    """
    # 如果点数太少或窗口太小，直接返回原始点
    if len(points) <= 2 or smooth_window < 3:
        return points
    
    half = smooth_window // 2  # 窗口的一半大小
    smoothed = [points[0]]  # 保留第一个点不变
    
    # 对中间每个点进行平滑处理
    for i in range(1, len(points) - 1):
        # 确定窗口范围
        left = max(0, i - half)  # 左边界
        right = min(len(points), i + half + 1)  # 右边界
        chunk = points[left:right]  # 窗口内的点
        
        # 计算窗口内所有点的平均值
        xs = [p[0] for p in chunk]  # x坐标列表
        ys = [p[1] for p in chunk]  # y坐标列表
        ts = [p[2] for p in chunk]  # 时间戳列表
        
        # 添加平滑后的点
        smoothed.append((float(np.mean(xs)), float(np.mean(ys)), float(np.mean(ts))))
    
    smoothed.append(points[-1])  # 保留最后一个点不变
    return smoothed


def make_window_features(history_points, target, window_size):
    """
    从历史轨迹点中创建时间窗口特征
    
    参数说明：
    - history_points: 历史轨迹点列表，格式为[(x,y,t), ...]
    - target: 目标位置 (target_x, target_y)
    - window_size: 时间窗口大小
    
    算法原理：
    1. 如果历史点数量不足窗口大小，用第一个点填充
    2. 取最后window_size个点作为输入
    3. 为每个点构建8维特征向量
    
    返回值：
    shape=(window_size, 8)的numpy数组，包含时间窗口内的所有特征
    """
    # 复制历史点列表，避免修改原始数据
    padded = list(history_points)
    
    # 如果历史点数量不足窗口大小，用第一个点填充到窗口大小
    while len(padded) < window_size:
        padded.insert(0, padded[0])  # 在开头插入第一个点
    
    # 只保留最后window_size个点（最新的数据）
    padded = padded[-window_size:]
    
    # 为每个时间步构建特征向量
    features = []
    for x, y, t in padded:
        features.append(build_feature_vector(x, y, target[0], target[1], t))
    # 打印features的前5行
    # print("features[:5]:", features[:5])
    return np.array(features, dtype=np.float32)


class OnnxTrajectoryPredictor:
    """
    ONNX轨迹预测器类
    
    功能：
    - 加载ONNX模型
    - 执行轨迹预测
    - 管理推理会话
    """
    
    def __init__(self, onnx_model_path="aimouse.onnx", window_size=DEFAULT_WINDOW_SIZE):
        """
        初始化ONNX预测器
        
        参数说明：
        - onnx_model_path: ONNX模型文件路径
        - window_size: 时间窗口大小
        """
        self.onnx_model_path = onnx_model_path
        
        # 创建ONNX推理会话
        self.session = ort.InferenceSession(onnx_model_path)
        
        # 获取模型输入输出信息
        self.input_name = self.session.get_inputs()[0].name    # 输入张量名称
        self.output_name = self.session.get_outputs()[0].name  # 输出张量名称
        
        # 获取输入输出形状
        input_shape = self.session.get_inputs()[0].shape
        output_shape = self.session.get_outputs()[0].shape
        
        # 尝试从模型形状中推断窗口大小
        inferred_window = None
        if len(input_shape) == 3 and isinstance(input_shape[1], int):
            inferred_window = input_shape[1]
        
        # 设置实际使用的窗口大小
        self.window_size = inferred_window if inferred_window else window_size
        
        print(f"Model loaded: {onnx_model_path}")
        print(f"Input shape: {input_shape}, Output shape: {output_shape}, window_size={self.window_size}")

    def predict_normalized(self, start_norm, target_norm, max_steps=MAX_STEPS, stop_threshold=STOP_THRESHOLD):
        """
        预测归一化轨迹
        
        参数说明：
        - start_norm: 起始位置 (start_x, start_y)，已归一化到[0,1]
        - target_norm: 目标位置 (target_x, target_y)，已归一化到[0,1]
        - max_steps: 最大预测步数
        - stop_threshold: 停止阈值（距离目标多近时停止）
        
        预测逻辑：
        1. 从起始点开始，逐步预测下一个点
        2. 将预测的新点加入历史，继续预测
        3. 当接近目标或达到最大步数时停止
        
        返回值：
        预测轨迹点列表，格式为[(x, y, t), ...]
        """
        # 初始化历史轨迹，从起始点开始
        history = [(float(start_norm[0]), float(start_norm[1]), 0.0)]
        # 打印初始历史轨迹
        # print("Initial history:", history)
        # 逐步生成轨迹
        for _ in range(max_steps):
            # 构建模型输入特征
            input_data = make_window_features(history, target_norm, self.window_size)
            
            try:
                # 执行ONNX模型推理
                output = self.session.run([self.output_name], {self.input_name: input_data[np.newaxis, ...]})[0]
            except Exception as e:
                print(f"Prediction error: {e}")
                break
            
            # 处理模型输出
            flat = np.array(output).reshape(-1)  # 展平输出数组
            if len(flat) < 2:
                break  # 输出格式错误，退出
            
            # 提取预测结果
            next_x = float(flat[0])  # 下一个x坐标
            next_y = float(flat[1])  # 下一个y坐标
            step_dt = 0.02            # 默认时间间隔
            
            # 如果模型输出了时间间隔，使用模型预测值
            if len(flat) >= 3:
                step_dt = float(flat[2])
            
            # 检查时间间隔是否有效
            if not np.isfinite(step_dt):
                break
            
            # 计算下一个时间点
            next_t = history[-1][2] + step_dt
            
            # 添加停止条件检查
            # 当距离目标位置小于阈值或时间达到1.0时停止
            dist = math.sqrt((next_x - target_norm[0]) ** 2 + (next_y - target_norm[1]) ** 2)
            if dist < stop_threshold or next_t >= 1.0:
                history.append((next_x, next_y, next_t))
                break
            
            # 检查预测值是否有效
            # if not np.isfinite(next_x) or not np.isfinite(next_y) or not np.isfinite(next_t):
            #     break
            
            # 添加新点到历史
            history.append((next_x, next_y, next_t))
        
        return history


class MouseTrajectorySimulator:
    """
    鼠标轨迹模拟器类
    
    功能：
    - 提供图形化界面
    - 实时轨迹预测和显示
    - 用户交互处理
    - 轨迹动画播放
    """
    
    def __init__(self, onnx_model_path="aimouse.onnx", window_size=DEFAULT_WINDOW_SIZE):
        """
        初始化轨迹模拟器
        
        参数说明：
        - onnx_model_path: ONNX模型文件路径
        - window_size: 时间窗口大小
        """
        # 屏幕设置
        self.width = WIDTH
        self.height = HEIGHT
        
        # 创建轨迹预测器
        self.predictor = OnnxTrajectoryPredictor(onnx_model_path=onnx_model_path, window_size=window_size)
        
        # 初始化Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Mouse Trajectory Simulator")
        
        # 颜色定义
        self.BLACK = (0, 0, 0)         # 黑色背景
        self.GREEN = (0, 255, 0)       # 绿色：起始点
        self.RED = (255, 0, 0)         # 红色：目标点
        self.WHITE = (255, 255, 255)   # 白色：文字和边框
        self.BLUE = (0, 0, 255)        # 蓝色：预测轨迹
        self.FADE_BLUE = (0, 100, 255) # 淡蓝色：轨迹点
        self.YELLOW = (255, 255, 0)    # 黄色：当前位置
        
        # 字体设置
        self.small_font = pygame.font.Font(None, 24)
        
        # 模拟参数
        self.speed_multiplier = 1.0    # 速度倍数
        self.start_pos = None          # 起始位置
        self.target_pos = None         # 目标位置
        self.predicted_trajectory = [] # 预测轨迹
        self.is_simulating = False     # 是否正在模拟
        self.current_index = 0         # 当前轨迹索引
        self.last_update_time = 0.0     # 上次更新时间
        self.total_duration = 1.0      # 总持续时间
        self.base_interval = 0.012     # 基础时间间隔

    def normalize_position(self, x, y):
        """
        将屏幕坐标归一化到[0,1]范围
        
        参数说明：
        - x, y: 屏幕像素坐标
        
        返回值：
        归一化坐标 (norm_x, norm_y)
        """
        return x / self.width, y / self.height

    def denormalize_position(self, norm_x, norm_y):
        """
        将归一化坐标转换回屏幕坐标
        
        参数说明：
        - norm_x, norm_y: 归一化坐标[0,1]
        
        返回值：
        屏幕像素坐标 (pixel_x, pixel_y)
        """
        px = int(norm_x * self.width)
        py = int(norm_y * self.height)
        return px, py

    def predict_trajectory(self, start_pos, target_pos):
        """
        预测从起始位置到目标位置的轨迹
        
        参数说明：
        - start_pos: 起始屏幕坐标 (x, y)
        - target_pos: 目标屏幕坐标 (x, y)
        
        返回值：
        预测轨迹点列表，格式为[(x, y, t), ...]
        """
        # 将屏幕坐标归一化
        start_norm = self.normalize_position(*start_pos)
        target_norm = self.normalize_position(*target_pos)
        
        # 使用ONNX模型预测轨迹
        trajectory = self.predictor.predict_normalized(start_norm, target_norm)
        
        print(f"Prediction: {start_pos} -> {target_pos}, points={len(trajectory)}")
        return trajectory

    def start_simulation(self, start_pos, target_pos):
        """
        开始轨迹模拟
        
        参数说明：
        - start_pos: 起始屏幕坐标 (x, y)
        - target_pos: 目标屏幕坐标 (x, y)
        
        功能：
        1. 设置起始和目标位置
        2. 预测轨迹
        3. 计算模拟持续时间
        4. 开始动画播放
        """
        # 设置位置
        self.start_pos = start_pos
        self.target_pos = target_pos
        
        # 预测轨迹
        self.predicted_trajectory = self.predict_trajectory(start_pos, target_pos)
        if not self.predicted_trajectory:
            self.is_simulating = False
            return
        
        # 根据距离计算模拟持续时间
        # 距离越远，持续时间越长（但限制在0.2-1.8秒之间）
        distance_px = math.sqrt((target_pos[0] - start_pos[0]) ** 2 + (target_pos[1] - start_pos[1]) ** 2)
        self.total_duration = min(1.8, max(0.2, distance_px / 1200.0))
        
        # 开始模拟
        self.is_simulating = True
        self.current_index = 0
        self.last_update_time = time.time()

    def update_simulation(self):
        """
        更新模拟状态（动画播放）
        
        功能：
        1. 检查是否需要更新到下一个轨迹点
        2. 根据时间间隔控制播放速度
        3. 更新当前轨迹索引
        """
        # 检查模拟状态
        if not self.is_simulating or not self.predicted_trajectory:
            return
        
        # 检查是否播放完毕
        if self.current_index >= len(self.predicted_trajectory):
            self.is_simulating = False
            return
        
        # 计算时间间隔
        current_time = time.time()
        elapsed = current_time - self.last_update_time
        
        # 使用固定时间间隔控制播放速度
        time_interval = self.base_interval / self.speed_multiplier
        
        # 检查是否需要更新到下一个点
        if elapsed >= time_interval:
            self.current_index += 1
            self.last_update_time = current_time

    def draw_interface(self):
        """
        绘制用户界面
        
        功能：
        1. 清空屏幕
        2. 显示操作说明
        3. 绘制起始点和目标点
        4. 绘制预测轨迹
        5. 显示当前位置和进度
        """
        # 清空屏幕为黑色
        self.screen.fill(self.BLACK)
        
        # 显示操作说明
        instructions = [
            f"Speed: {self.speed_multiplier:.1f}x (Press 1-3 to change)",
            "Click: start point -> target point",
            "Press C to clear, Q to quit",
        ]
        y_offset = 10
        for text in instructions:
            surface = self.small_font.render(text, True, self.WHITE)
            self.screen.blit(surface, (10, y_offset))
            y_offset += 25
        
        # 绘制起始点（绿色圆圈）
        if self.start_pos:
            pygame.draw.circle(self.screen, self.GREEN, self.start_pos, 15)
            pygame.draw.circle(self.screen, self.WHITE, self.start_pos, 15, 2)
        
        # 绘制目标点（红色圆圈）
        if self.target_pos:
            pygame.draw.circle(self.screen, self.RED, self.target_pos, 15)
            pygame.draw.circle(self.screen, self.WHITE, self.target_pos, 15, 2)
        
        # 绘制预测轨迹
        if len(self.predicted_trajectory) > 1:
            # 绘制预测轨迹的每一个点使用淡蓝色标记
            for x, y, _ in self.predicted_trajectory:
                px, py = self.denormalize_position(x, y)
                pygame.draw.circle(self.screen, self.FADE_BLUE, (px, py), 3)
            
            # 绘制预测轨迹连线
            points = [self.denormalize_position(x, y) for x, y, _ in self.predicted_trajectory]
            pygame.draw.lines(self.screen, self.BLUE, False, points, 2)
        
        # 绘制当前位置（黄色圆圈）和进度
        if self.is_simulating and self.current_index > 0 and self.current_index <= len(self.predicted_trajectory):
            idx = min(self.current_index - 1, len(self.predicted_trajectory) - 1)
            x, y, _ = self.predicted_trajectory[idx]
            sx, sy = self.denormalize_position(x, y)
            pygame.draw.circle(self.screen, self.YELLOW, (sx, sy), 10)
            
            # 显示播放进度
            progress = self.current_index / len(self.predicted_trajectory) * 100.0
            progress_text = self.small_font.render(f"Progress: {progress:.1f}%", True, self.WHITE)
            self.screen.blit(progress_text, (10, y_offset))
        
        # 更新显示
        pygame.display.flip()

    def handle_click(self, pos):
        """
        处理鼠标点击事件
        
        参数说明：
        - pos: 点击位置 (x, y)
        
        逻辑：
        1. 第一次点击：设置起始点
        2. 第二次点击：设置目标点并开始模拟
        3. 模拟中：忽略点击
        """
        # 如果正在模拟，忽略点击
        if self.is_simulating:
            return
        
        # 第一次点击：设置起始点
        if not self.start_pos:
            self.start_pos = pos
            print(f"Start: {pos}")
        # 第二次点击：设置目标点并开始模拟
        elif not self.target_pos:
            self.target_pos = pos
            print(f"Target: {pos}")
            self.start_simulation(self.start_pos, self.target_pos)

    def clear(self):
        """
        清空界面状态
        
        功能：
        - 清除起始点和目标点
        - 清除预测轨迹
        - 停止模拟
        - 重置索引
        """
        self.start_pos = None
        self.target_pos = None
        self.predicted_trajectory = []
        self.is_simulating = False
        self.current_index = 0

    def run(self):
        """
        运行模拟器主循环
        
        功能：
        1. 显示操作说明
        2. 处理用户输入事件
        3. 更新模拟状态
        4. 绘制界面
        5. 控制帧率
        """
        # 创建时钟对象控制帧率
        clock = pygame.time.Clock()
        running = True
        
        # 显示操作说明
        print("=" * 50)
        print("Mouse Trajectory Simulator")
        print("=" * 50)
        print("1. Click to set START point (green)")
        print("2. Click to set TARGET point (red)")
        print("3. Simulation starts automatically")
        print("4. Press 1/2/3 to change speed")
        print("5. Press C to clear, Q to quit")
        print("=" * 50)
        
        # 主循环
        while running:
            # 处理事件
            for event in pygame.event.get():
                # 退出事件
                if event.type == pygame.QUIT:
                    running = False
                # 键盘事件
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        running = False  # 退出
                    elif event.key == pygame.K_c:
                        self.clear()  # 清空
                    elif event.key == pygame.K_1:
                        self.speed_multiplier = 1.0  # 1x速度
                    elif event.key == pygame.K_2:
                        self.speed_multiplier = 2.0  # 2x速度
                    elif event.key == pygame.K_3:
                        self.speed_multiplier = 3.0  # 3x速度
                # 鼠标点击事件
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self.handle_click(event.pos)
            
            # 更新模拟状态
            self.update_simulation()
            
            # 绘制界面
            self.draw_interface()
            
            # 控制帧率为60FPS
            clock.tick(60)
        
        # 退出Pygame
        pygame.quit()


def compare_prediction_with_real(onnx_model_path, csv_path, output_path="prediction_vs_real.png", group_id=None, window_size=DEFAULT_WINDOW_SIZE):
    """
    比较预测轨迹与真实轨迹
    
    参数说明：
    - onnx_model_path: ONNX模型文件路径
    - csv_path: CSV数据文件路径
    - output_path: 输出图片路径
    - group_id: 要比较的轨迹组ID（None表示使用第一个）
    - window_size: 时间窗口大小
    
    功能：
    1. 从CSV文件加载真实轨迹数据
    2. 使用模型预测轨迹
    3. 生成对比图表
    4. 保存结果图片
    """
    # 读取CSV数据
    df = pd.read_csv(csv_path)
    
    # 数据类型转换
    for col in ["group_id", "sequence_id", "type"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
    for col in ["start_time", "current_x", "current_y", "target_x", "target_y"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # 删除包含缺失值的行
    df = df.dropna(subset=["start_time", "current_x", "current_y", "target_x", "target_y"])
    
    # 选择要比较的轨迹组
    if group_id is None:
        group_id = int(df["group_id"].iloc[0])
    
    # 获取指定组的数据
    group = df[df["group_id"] == group_id].sort_values("sequence_id")
    if len(group) == 0:
        raise ValueError(f"group_id {group_id} not found")
    
    # 提取真实轨迹信息
    start_row = group[group["type"] == 1].iloc[0]  # 开始事件
    move_rows = group[group["type"] == 0].sort_values("sequence_id")  # 移动事件
    
    # 获取起始点和目标点
    target = (clamp01(start_row["target_x"]), clamp01(start_row["target_y"]))
    start = (clamp01(start_row["current_x"]), clamp01(start_row["current_y"]))
    
    # 构建真实轨迹点列表
    real_points = [(start[0], start[1])]  # 起始点
    for _, row in move_rows.iterrows():
        real_points.append((clamp01(row["current_x"]), clamp01(row["current_y"])))  # 移动点
    real_points.append((target[0], target[1]))  # 目标点
    
    # 使用模型预测轨迹
    predictor = OnnxTrajectoryPredictor(onnx_model_path=onnx_model_path, window_size=window_size)
    pred_points = predictor.predict_normalized(start, target)
    
    # 提取坐标数据用于绘图
    real_xy = np.array(real_points, dtype=np.float32)
    pred_xy = np.array([(p[0], p[1]) for p in pred_points], dtype=np.float32)
    
    # 生成对比图表
    plt.figure(figsize=(7, 6))
    plt.plot(real_xy[:, 0], real_xy[:, 1], color="green", linewidth=2, label="real")  # 真实轨迹
    plt.plot(pred_xy[:, 0], pred_xy[:, 1], color="blue", linewidth=2, label="pred")   # 预测轨迹
    plt.scatter([start[0]], [start[1]], color="lime", s=45, label="start")           # 起始点
    plt.scatter([target[0]], [target[1]], color="red", s=45, label="target")           # 目标点
    
    # 设置图表属性
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.title(f"group {group_id}: prediction vs real")
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved comparison figure: {output_path}")


def parse_args():
    """
    解析命令行参数
    
    支持的参数：
    --model: ONNX模型文件路径（默认aimouse.onnx）
    --window-size: 时间窗口大小（默认12）
    --compare-csv: CSV数据文件路径（用于对比模式）
    --group-id: 轨迹组ID（用于对比模式）
    --output: 输出图片路径（默认prediction_vs_real.png）
    
    使用示例：
    # 交互式模拟模式
    python 3_onnx_inference.py --model aimouse.onnx
    
    # 轨迹对比模式
    python 3_onnx_inference.py --compare-csv data.csv --group-id 5
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="aimouse.onnx")
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--compare-csv", default=None)
    parser.add_argument("--group-id", type=int, default=None)
    parser.add_argument("--output", default="prediction_vs_real.png")
    return parser.parse_args()


if __name__ == "__main__":
    """
    程序入口点
    
    运行模式：
    1. 交互式模拟模式：提供图形化界面进行实时轨迹预测
    2. 轨迹对比模式：将预测轨迹与真实轨迹进行对比并生成图片
    """
    # 解析命令行参数
    args = parse_args()
    
    # 轨迹对比模式
    if args.compare_csv:
        compare_prediction_with_real(
            onnx_model_path=args.model,
            csv_path=args.compare_csv,
            output_path=args.output,
            group_id=args.group_id,
            window_size=args.window_size,
        )
    # 交互式模拟模式
    else:
        simulator = MouseTrajectorySimulator(onnx_model_path=args.model, window_size=args.window_size)
        simulator.run()
