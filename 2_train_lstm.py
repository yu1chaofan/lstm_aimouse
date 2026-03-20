# 导入必要的库
import os
# 设置TensorFlow日志级别，只显示错误信息
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
# 禁用GPU，使用CPU训练（适合调试和小规模训练）
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import argparse  # 命令行参数解析
import random  # 随机数生成
import glob  # 文件路径匹配
import math  # 数学运算
import numpy as np  # 数值计算库
import pandas as pd  # 数据处理库
import tensorflow as tf  # 深度学习框架
import matplotlib.pyplot as plt  # 绘图库
from tensorflow.keras import callbacks, layers, optimizers  # Keras组件
from sklearn.model_selection import train_test_split  # 数据集划分

# ==================== 模型超参数配置 ====================
# LSTM隐藏层神经元数量
# 隐藏层越大，模型记忆能力越强，但计算成本越高
HIDDEN_SIZE = 128
# 时间窗口大小：使用过去12个时间步的数据来预测下一个位置
# 快速移动: 可以适当增大 window_size (15-20)
# 精确控制: 可以适当减小 window_size (8-10)
# 实时应用: 较小的 window_size 更适合
# 离线分析: 较大的 window_size 可能更准确
# window_size 本质上决定了模型的"记忆长度"，它控制着模型能够回顾多长的历史来做出预测，是时间序列模型中的关键超参数。
WINDOW_SIZE = 8
# 输入特征维度：每个时间步包含8个特征值
INPUT_SIZE = 8
# 输出维度：预测下一个位置的x坐标、y坐标和时间间隔
OUTPUT_SIZE = 3
# 批次大小：每次训练处理的样本数量
BATCH_SIZE = 64
# 训练轮数：完整遍历训练集的次数
EPOCHS = 120
# 最大预测步数：生成轨迹时的最大步数
MAX_ROLLOUT_STEPS = 200
# 停止阈值：当预测位置距离目标位置小于此值时停止预测
STOP_THRESHOLD = 0.008


def safe_float(v):
    """
    安全地将值转换为浮点数
    如果转换失败则返回0.0，避免程序因数据异常而崩溃
    """
    try:
        return float(v)
    except Exception:
        return 0.0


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


def clamp01(v):
    """
    将数值限制在[0,1]范围内
    用于坐标归一化，确保所有坐标值都在有效范围内
    """
    return max(0.0, min(1.0, float(v)))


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


def build_group_trajectory(group_data):
    """
    从一组鼠标数据中构建完整的轨迹
    
    数据类型说明：
    - type=1: 开始点击事件（记录目标位置）
    - type=2: 结束点击事件（记录到达目标）
    - type=0: 鼠标移动事件（记录移动轨迹）
    
    参数说明：
    - group_data: 同一个group_id的所有鼠标数据
    
    返回值：
    包含轨迹信息的字典，或None（数据无效时）
    """
    # 按序列ID排序，确保时间顺序正确
    group_data = group_data.sort_values("sequence_id")
    
    # 提取不同类型的事件
    start_rows = group_data[group_data["type"] == 1]  # 开始事件
    end_rows = group_data[group_data["type"] == 2]    # 结束事件
    move_rows = group_data[group_data["type"] == 0].sort_values("sequence_id")  # 移动事件
    
    # 数据有效性检查：必须有开始、结束事件，且至少有2个移动点
    if len(start_rows) == 0 or len(end_rows) == 0 or len(move_rows) < 2:
        return None
    
    # 获取开始和结束事件的信息
    start_row = start_rows.iloc[0]  # 第一个开始事件
    end_row = end_rows.iloc[-1]      # 最后一个结束事件
    
    # 提取并归一化目标位置和起始位置
    target_x = clamp01(start_row["target_x"])  # 目标x坐标
    target_y = clamp01(start_row["target_y"])  # 目标y坐标
    start_x = clamp01(start_row["current_x"])  # 起始x坐标
    start_y = clamp01(start_row["current_y"])  # 起始y坐标
    
    # 计算总时间，用于时间归一化
    end_t = max(safe_float(end_row["start_time"]), 
               safe_float(move_rows.iloc[-1]["start_time"]), 1e-4)
    
    # 构建轨迹点列表：起始点 + 移动点 + 目标点
    points = [(start_x, start_y, 0.0)]  # 起始点，时间为0
    
    # 添加所有移动点
    for _, row in move_rows.iterrows():
        x = clamp01(row["current_x"])  # 归一化x坐标
        y = clamp01(row["current_y"])  # 归一化y坐标
        t = safe_float(row["start_time"]) / end_t  # 归一化时间戳
        points.append((x, y, clamp01(t)))
    
    # 添加目标点，时间为1.0
    points.append((target_x, target_y, 1.0))
    
    # 确保时间戳单调递增（修复数据中的时间异常）
    for i in range(1, len(points)):
        if points[i][2] < points[i - 1][2]:
            points[i] = (points[i][0], points[i][1], points[i - 1][2])
    
    # 返回轨迹信息
    return {
        "group_id": int(group_data["group_id"].iloc[0]),  # 轨迹组ID
        "target": (target_x, target_y),                  # 目标位置
        # "points": smooth_points(points, smooth_window=5), # 平滑后的轨迹点
        "points": points, # 原始轨迹点
    }


def make_window_features(history_points, target, window_size=WINDOW_SIZE):
    """
    从历史轨迹点中创建时间窗口特征
    
    参数说明：
    - history_points: 历史轨迹点列表，格式为[(x,y,t), ...]
    - target: 目标位置 (target_x, target_y)
    - window_size: 时间窗口大小（默认12个点）
    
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
    
    return np.array(features, dtype=np.float32)


def trajectory_to_samples(trajectory, window_size=WINDOW_SIZE):
    """
    将单个轨迹转换为训练样本
    
    参数说明：
    - trajectory: 单个轨迹字典，包含points和target
    - window_size: 时间窗口大小
    
    生成逻辑：
    对于轨迹中的每个点（除最后一个点），
    使用从开始到当前点的历史作为输入，
    预测下一个点的位置和时间间隔
    
    返回值：
    - inputs: 输入样本列表，每个样本shape=(window_size, 8)
    - outputs: 输出标签列表，每个标签shape=(3,) [next_x, next_y, delta_time]
    """
    points = trajectory["points"]  # 轨迹点列表
    target = trajectory["target"]   # 目标位置
    inputs = []   # 输入样本列表
    outputs = []  # 输出标签列表
    
    # 轨迹点太少则无法生成有效样本
    if len(points) < 3:
        return inputs, outputs
    
    # 为每个点生成训练样本（除最后一个点）
    for i in range(len(points) - 1):
        # 获取从开始到当前点的历史轨迹
        history = points[: i + 1]
        
        # 构建模型输入特征
        model_input = make_window_features(history, target, window_size=window_size)
        
        # 获取当前点和下一个点的信息
        cx, cy, ct = points[i]   # 当前点
        nx, ny, nt = points[i + 1]  # 下一个点
        
        # 计算时间间隔，确保不为0
        dt = max(0.001, nt - ct)
        
        # 添加训练样本
        inputs.append(model_input)
        outputs.append([clamp01(nx), clamp01(ny), float(dt)])  # 下一个点的x,y和时间间隔
    
    return inputs, outputs


def load_trajectory_data(data_dir, window_size=WINDOW_SIZE):
    """
    加载并预处理轨迹数据
    
    参数说明：
    - data_dir: 数据目录路径
    - window_size: 时间窗口大小
    
    处理流程：
    1. 查找并加载所有CSV文件
    2. 数据清洗和类型转换
    3. 按group_id分组构建轨迹
    4. 将轨迹转换为训练样本
    
    返回值：
    - X: 输入特征数组，shape=(样本数, window_size, 8)
    - y: 输出标签数组，shape=(样本数, 3)
    - trajectories: 轨迹列表，用于可视化
    """
    # 查找所有匹配的CSV文件
    csv_files = sorted(glob.glob(os.path.join(data_dir, "mouse_data_*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    print(f"Found {len(csv_files)} CSV files")
    
    # 加载所有CSV文件并合并
    all_frames = [pd.read_csv(path) for path in csv_files]
    df = pd.concat(all_frames, ignore_index=True)
    
    # 数据类型转换：确保关键列为数值类型
    for col in ["group_id", "sequence_id", "type"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
    
    # 坐标和时间列转换为浮点数
    for col in ["start_time", "current_x", "current_y", "target_x", "target_y"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # 删除包含缺失值的行
    df = df.dropna(subset=["start_time", "current_x", "current_y", "target_x", "target_y"])
    
    # 按group_id分组构建轨迹
    trajectories = []
    for group_id, group_data in df.groupby("group_id"):
        built = build_group_trajectory(group_data)
        if built is not None:  # 只保留有效轨迹
            trajectories.append(built)
    
    # 将所有轨迹转换为训练样本
    inputs = []
    outputs = []
    for traj in trajectories:
        x, y = trajectory_to_samples(traj, window_size=window_size)
        inputs.extend(x)  # 添加输入样本
        outputs.extend(y)  # 添加输出标签
    
    # 转换为numpy数组
    X = np.array(inputs, dtype=np.float32)
    y = np.array(outputs, dtype=np.float32)
    
    # 打印数据统计信息
    print(f"Total rows: {len(df)}")
    print(f"Valid trajectories: {len(trajectories)}")
    print(f"Samples: {len(X)}")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {y.shape}")
    
    return X, y, trajectories


def trajectory_loss(y_true, y_pred):
    """
    自定义损失函数：轨迹预测损失
    
    参数说明：
    - y_true: 真实值，shape=(batch_size, 3) [x, y, delta_time]
    - y_pred: 预测值，shape=(batch_size, 3) [x, y, delta_time]
    
    损失计算：
    1. xy_loss: 位置坐标的均方误差（更重要）
    2. dt_loss: 时间间隔的均方误差（次要）
    3. 总损失 = xy_loss + 0.2 * dt_loss
    
    权重说明：
    位置预测比时间预测更重要，因此给时间损失较小的权重(0.2)
    """
    # 位置坐标损失：x和y坐标的均方误差
    xy_loss = tf.reduce_mean(tf.square(y_true[:, :2] - y_pred[:, :2]), axis=-1)
    
    # 时间间隔损失：delta_time的均方误差
    dt_loss = tf.reduce_mean(tf.square(y_true[:, 2:] - y_pred[:, 2:]), axis=-1)
    
    # 总损失：位置损失占主导，时间损失权重为0.2
    return xy_loss + 0.2 * dt_loss


class MouseTrajectoryModel(tf.keras.Model):
    """
    鼠标轨迹预测LSTM模型
    
    模型架构：
    输入(window_size, 8) -> LSTM1 -> Dropout -> LSTM2 -> Dropout -> 
    Dense -> 分支输出：xy_head(2维) + dt_head(1维) -> 输出(3维)
    
    输出说明：
    - xy_head: 预测下一个点的x,y坐标（使用sigmoid激活，确保在[0,1]范围）
    - dt_head: 预测时间间隔（使用softplus激活，确保为正值）
    """
    
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        
        # 第一层LSTM：处理时间序列，返回所有时间步的输出
        self.lstm1 = layers.LSTM(hidden_size, return_sequences=True)
        
        # Dropout层：防止过拟合，随机丢弃15%的神经元
        # self.dropout1 = layers.Dropout(0.15)
        
        self.fc = layers.Dense(hidden_size, activation="relu")
        
        # 第二层LSTM：进一步提取特征，只返回最后一个时间步的输出
        self.lstm2 = layers.LSTM(hidden_size // 2, return_sequences=False)
        
        # Dropout层：防止过拟合
        # self.dropout2 = layers.Dropout(0.15)
        
        # 全连接层：特征融合和降维
        self.fc = layers.Dense(hidden_size // 2, activation="relu")
        
        # 位置预测头：输出下一个点的x,y坐标
        # sigmoid确保输出在[0,1]范围内（归一化坐标）
        self.xy_head = layers.Dense(2, activation="sigmoid")
        
        # 时间间隔预测头：输出时间间隔
        # softplus确保输出为正值（时间间隔不能为负）
        self.dt_head = layers.Dense(1, activation="softplus")

    def call(self, inputs, training=None):
        """
        模型前向传播
        
        参数说明：
        - inputs: 输入张量，shape=(batch_size, window_size, 8)
        - training: 是否为训练模式（影响Dropout行为）
        
        返回值：
        输出张量，shape=(batch_size, 3) [x, y, delta_time]
        """
        # 第一层LSTM处理
        x = self.lstm1(inputs, training=training)
        # x = self.dropout1(x, training=training)
        
        # 第二层LSTM处理
        x = self.lstm2(x, training=training)
        # x = self.dropout2(x, training=training)
        
        # 全连接层特征融合
        x = self.fc(x, training=training)
        
        # 分支输出：位置和时间间隔
        xy = self.xy_head(x, training=training)  # 位置预测
        dt = self.dt_head(x, training=training)  # 时间间隔预测
        
        # 合并输出
        return tf.concat([xy, dt], axis=-1)


class MouseTrajectoryModelSimple(tf.keras.Model):
    """
    鼠标轨迹预测LSTM模型（简化版）
    
    模型架构：
    输入(window_size, 8) -> LSTM1 -> Dropout -> 
    Dense -> 分支输出：xy_head(2维) + dt_head(1维) -> 输出(3维)
    
    输出说明：
    - xy_head: 预测下一个点的x,y坐标（使用sigmoid激活，确保在[0,1]范围）
    - dt_head: 预测时间间隔（使用softplus激活，确保为正值）
    
    修改说明：
    - 简化了模型架构，移除了第二层LSTM
    - 使用单层LSTM + 全连接层的简化结构
    - 适合小规模数据集和快速原型验证
    """
    
    def __init__(self, hidden_size=HIDDEN_SIZE):
        super().__init__()
        
        # 第一层LSTM：处理时间序列，只返回最后一个时间步的输出
        # 注意：将 return_sequences=True 改为 False，因为后面是全连接层
        self.lstm1 = layers.LSTM(hidden_size, return_sequences=False)
        
        # Dropout层：防止过拟合，随机丢弃15%的神经元
        # self.dropout1 = layers.Dropout(0.15)
        
        # 全连接层：特征融合，保持维度不变
        self.fc = layers.Dense(hidden_size, activation="relu")
        
        # 位置预测头：输出下一个点的x,y坐标
        # sigmoid确保输出在[0,1]范围内（归一化坐标）
        self.xy_head = layers.Dense(2, activation="sigmoid")
        
        # 时间间隔预测头：输出时间间隔
        # softplus确保输出为正值（时间间隔不能为负）
        self.dt_head = layers.Dense(1, activation="softplus")

    def call(self, inputs, training=None):
        """
        模型前向传播
        
        参数说明：
        - inputs: 输入张量，shape=(batch_size, window_size, 8)
        - training: 是否为训练模式（影响Dropout行为）
        
        返回值：
        输出张量，shape=(batch_size, 3) [x, y, delta_time]
        """
        # 第一层LSTM处理（只返回最后一个时间步的输出）
        x = self.lstm1(inputs, training=training)
        # x = self.dropout1(x, training=training)
        
        # 全连接层特征融合
        x = self.fc(x, training=training)
        
        # 分支输出：位置和时间间隔
        xy = self.xy_head(x, training=training)  # 位置预测
        dt = self.dt_head(x, training=training)  # 时间间隔预测
        
        # 合并输出
        return tf.concat([xy, dt], axis=-1)

def create_model(window_size=WINDOW_SIZE):
    """
    创建并编译模型
    
    参数说明：
    - window_size: 时间窗口大小
    
    处理步骤：
    1. 实例化模型
    2. 使用虚拟输入进行一次前向传播（初始化模型权重）
    3. 编译模型（设置优化器、损失函数、评估指标）
    
    返回值：
    编译好的Keras模型
    """
    # 实例化鼠标轨迹模型
    model = MouseTrajectoryModel()
    # model = MouseTrajectoryModelSimple()
    
    # 使用虚拟输入进行一次前向传播，初始化模型权重
    dummy = tf.zeros((1, window_size, INPUT_SIZE), dtype=tf.float32)
    _ = model(dummy)
    
    # 编译模型
    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),  # Adam优化器，学习率0.001
        loss=trajectory_loss,                           # 自定义轨迹损失函数
        metrics=["mae"],                               # 平均绝对误差作为评估指标
    )
    
    return model


def rollout_trajectory(model, start, target, window_size=WINDOW_SIZE, 
                      max_steps=MAX_ROLLOUT_STEPS, stop_threshold=STOP_THRESHOLD):
    """
    使用训练好的模型生成完整轨迹
    
    参数说明：
    - model: 训练好的LSTM模型
    - start: 起始位置 (start_x, start_y)
    - target: 目标位置 (target_x, target_y)
    - window_size: 时间窗口大小
    - max_steps: 最大生成步数
    - stop_threshold: 停止阈值（距离目标多近时停止）
    
    生成逻辑：
    1. 从起始点开始，逐步预测下一个点
    2. 将预测的新点加入历史，继续预测
    3. 当接近目标或达到最大步数时停止
    4. 对生成的轨迹进行平滑处理
    
    返回值：
    生成的轨迹点列表，格式为[(x, y, t), ...]
    """
    # 初始化历史轨迹，从起始点开始
    history = [(start[0], start[1], 0.0)]
    
    # 逐步生成轨迹
    for _ in range(max_steps):
        # 构建模型输入特征
        model_input = make_window_features(history, target, window_size=window_size)
        
        # 预测下一个点
        output = model.predict(model_input[np.newaxis, ...], verbose=0)[0]
        
        # 提取预测结果
        next_x = clamp01(output[0])  # 下一个x坐标
        next_y = clamp01(output[1])  # 下一个y坐标
        step_dt = min(0.1, max(0.002, float(output[2])))  # 时间间隔，限制在合理范围
        next_t = min(1.0, history[-1][2] + step_dt)  # 下一个时间点
        
        # 计算移动距离
        prev_x, prev_y = history[-1][0], history[-1][1]
        move = math.sqrt((next_x - prev_x) ** 2 + (next_y - prev_y) ** 2)
        
        # 添加新点到历史
        history.append((next_x, next_y, next_t))
        
        # 检查停止条件
        dist = math.sqrt((next_x - target[0]) ** 2 + (next_y - target[1]) ** 2)
        if dist < stop_threshold or move < 0.0005 or next_t >= 1.0:
            break  # 接近目标、移动太小或时间结束时停止
    
    # 如果没有到达目标，强制添加目标点
    # if len(history) < 2 or math.sqrt((history[-1][0] - target[0]) ** 2 + 
    #                                (history[-1][1] - target[1]) ** 2) > stop_threshold:
    #     history.append((target[0], target[1], 1.0))
    
    # 时间归一化
    total_t = max(history[-1][2], 1e-6)
    normalized = [(x, y, t / total_t) for x, y, t in history]
    
    # 返回平滑后的轨迹
    return smooth_points(normalized, smooth_window=5)


def save_training_history(history):
    """
    保存训练历史图表
    
    参数说明：
    - history: Keras训练历史对象，包含loss和mae等信息
    
    生成图表：
    1. 训练损失和验证损失随epoch的变化
    2. 训练MAE和验证MAE随epoch的变化
    """
    plt.figure(figsize=(12, 4))
    
    # 第一个子图：损失函数变化
    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    
    # 第二个子图：MAE变化
    plt.subplot(1, 2, 2)
    plt.plot(history.history["mae"], label="Training MAE")
    plt.plot(history.history["val_mae"], label="Validation MAE")
    plt.title("Model MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()
    
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches="tight")


def save_comparison_plot(model, trajectories, window_size=WINDOW_SIZE, sample_count=6):
    """
    保存真实轨迹与预测轨迹的对比图
    
    参数说明：
    - model: 训练好的模型
    - trajectories: 真实轨迹列表
    - window_size: 时间窗口大小
    - sample_count: 要显示的样本数量
    
    图表内容：
    - 绿色线条：真实轨迹
    - 蓝色线条：模型预测轨迹
    - 绿色圆点：起始位置
    - 红色圆点：目标位置
    """
    if not trajectories:
        return
    
    # 随机选择sample_count个轨迹
    selected = random.sample(trajectories, sample_count)
    cols = 3  # 每行显示3个图
    rows = int(math.ceil(len(selected) / cols))
    
    plt.figure(figsize=(5 * cols, 4 * rows))
    
    # 为每个轨迹生成对比图
    for idx, traj in enumerate(selected, start=1):
        true_points = traj["points"]  # 真实轨迹点
        start = (true_points[0][0], true_points[0][1])  # 起始位置
        target = traj["target"]  # 目标位置
        
        # 使用模型生成预测轨迹
        pred_points = rollout_trajectory(model, start, target, window_size=window_size)
        
        # 创建子图
        ax = plt.subplot(rows, cols, idx)
        
        # 提取坐标数据
        tx = [p[0] for p in true_points]  # 真实x坐标
        ty = [p[1] for p in true_points]  # 真实y坐标
        px = [p[0] for p in pred_points]  # 预测x坐标
        py = [p[1] for p in pred_points]  # 预测y坐标
        
        # 绘制轨迹
        ax.plot(tx, ty, color="green", linewidth=2, label="real")  # 真实轨迹
        ax.plot(px, py, color="blue", linewidth=2, label="pred")   # 预测轨迹
        ax.scatter([start[0]], [start[1]], color="lime", s=40)      # 起始点
        ax.scatter([target[0]], [target[1]], color="red", s=40)     # 目标点
        
        # 设置图表属性
        ax.set_xlim(0, 1)  # x坐标范围
        ax.set_ylim(0, 1)  # y坐标范围
        ax.set_title(f"group {traj['group_id']}")
        ax.grid(True, alpha=0.3)  # 网格
        ax.legend(loc="lower right")  # 图例
    
    plt.tight_layout()
    plt.savefig("trajectory_comparison.png", dpi=150, bbox_inches="tight")


def train_model(data_dir=".", epochs=EPOCHS, batch_size=BATCH_SIZE, window_size=WINDOW_SIZE):
    """
    训练模型的主函数
    
    参数说明：
    - data_dir: 数据目录路径
    - epochs: 训练轮数
    - batch_size: 批次大小
    - window_size: 时间窗口大小
    
    训练流程：
    1. 加载和预处理数据
    2. 划分训练集和测试集
    3. 创建并编译模型
    4. 设置回调函数
    5. 训练模型
    6. 评估模型性能
    7. 保存模型和结果
    
    返回值：
    - model: 训练好的模型
    - history: 训练历史
    """
    print("Loading and preprocessing data...")
    
    # 1. 加载和预处理数据
    X, y, trajectories = load_trajectory_data(data_dir, window_size=window_size)
    if len(X) == 0:
        raise RuntimeError("No valid training samples generated")
    
    # 2. 划分训练集和测试集（80%训练，20%测试）
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: X {X_train.shape}, y {y_train.shape}")
    print(f"Test set: X {X_test.shape}, y {y_test.shape}")
    
    # 3. 创建并编译模型
    model = create_model(window_size=window_size)
    model.summary()  # 打印模型结构
    
    # 4. 设置回调函数
    # 模型检查点：保存验证集上表现最好的模型
    checkpoint_cb = callbacks.ModelCheckpoint(
        "mouse_lstm_best.weights.h5",
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        verbose=1,
    )
    
    # 早停：当验证损失15轮没有改善时停止训练
    early_stopping_cb = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=15,
        restore_best_weights=True,
        verbose=1,
    )
    
    # 学习率调度：当验证损失5轮没有改善时，学习率减半
    reduce_lr_cb = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1,
    )
    
    # 5. 训练模型
    print("Starting training...")
    history = model.fit(
        X_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(X_test, y_test),
        callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb],
        verbose=1,
    )
    
    # 6. 评估模型性能
    print("\nEvaluating model...")
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.6f}")
    print(f"Test MAE: {test_mae:.6f}")
    
    # 7. 保存模型和结果
    model.save_weights("mouse_lstm_final.weights.h5")  # 保存模型权重
    model.save("saved_model")                          # 保存完整模型
    print("Saved: mouse_lstm_final.weights.h5")
    print("Saved: saved_model")
    
    # 8. 生成可视化结果
    save_training_history(history)  # 保存训练历史图表
    save_comparison_plot(model, trajectories, window_size=window_size, sample_count=6)  # 保存轨迹对比图
    
    return model, history


def export_to_onnx(model, window_size=WINDOW_SIZE):
    """
    将训练好的模型导出为ONNX格式
    
    参数说明：
    - model: 训练好的Keras模型
    - window_size: 时间窗口大小
    
    ONNX格式优势：
    - 跨平台兼容性好
    - 推理速度快
    - 支持多种深度学习框架
    """
    try:
        from tf2onnx import convert
        
        # 定义输入签名
        input_signature = [
            tf.TensorSpec(
                shape=[None, window_size, INPUT_SIZE], 
                dtype=tf.float32, 
                name="input"
            )
        ]
        
        # 转换模型为ONNX格式
        onnx_model, _ = convert.from_keras(model, input_signature, opset=13)
        
        # 保存ONNX模型
        with open("mouse_lstm.onnx", "wb") as f:
            f.write(onnx_model.SerializeToString())
        
        print("Model exported to mouse_lstm.onnx")
    except Exception as e:
        print(f"ONNX export failed: {e}")


def parse_args():
    """
    解析命令行参数
    
    支持的参数：
    --data-dir: 数据目录路径（默认当前目录）
    --epochs: 训练轮数（默认120）
    --batch-size: 批次大小（默认64）
    --window-size: 时间窗口大小（默认12）
    
    使用示例：
    python 2_train_lstm.py --data-dir ./data --epochs 200 --batch-size 32
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    """
    程序入口点
    
    执行流程：
    1. 解析命令行参数
    2. 调用训练函数
    3. （可选）导出ONNX模型
    """
    # 解析命令行参数
    args = parse_args()
    WINDOW_SIZE = args.window_size  # 更新全局窗口大小
    
    # 训练模型
    model, history = train_model(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        window_size=args.window_size,
    )
    
    """
    ONNX导出命令（可选）：
    python -m tf2onnx.convert --saved-model saved_model --output aimouse.onnx --opset 12
    
    说明：
    - saved_model: 训练时保存的TensorFlow模型目录
    - aimouse.onnx: 导出的ONNX模型文件名
    - --opset 12: 使用ONNX操作集版本12
    """
