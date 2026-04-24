# AI 鼠标移动模拟

本项目使用 LSTM（长短期记忆网络）来学习和模拟人类鼠标移动轨迹，生成自然逼真的鼠标运动路径。可用于游戏自动化、UI 测试、反检测等场景。

## 项目特点

- 🎯 **LSTM 模型训练**：使用 TensorFlow 2.2.0 训练序列预测模型
- 🔄 **ONNX 推理**：支持模型导出为 ONNX 格式，实现跨平台推理
- 📊 **数据收集与可视化**：完整的鼠标轨迹数据采集和查看工具
- 🎮 **实时交互**：基于 Pygame 的可视化界面，支持实时轨迹预览
- 📈 **轨迹对比**：支持真实轨迹与模拟轨迹的对比分析

## 项目结构

```
├── 1_collect_data.py          # 数据收集脚本（Pygame 界面）
├── 1.1_view_data.py           # 数据可视化查看器
├── 2_train_lstm.py            # LSTM 模型训练脚本
├── 3_onnx_inference.py        # ONNX 模型推理与可视化
├── fps_mouse_recorder.py      # 高帧率鼠标录制器（pynput）
├── simulate_trajectory.py     # 轨迹模拟工具（非深度学习方式）
├── aimouse.onnx               # 预训练的 ONNX 模型
├── saved_model/               # TensorFlow 保存的模型目录
├── training_history.png       # 训练过程可视化图
├── trajectory_comparison.png  # 轨迹对比图
└── requirements.txt           # Python 依赖包列表
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 工作流程

#### 步骤 1：收集训练数据

使用 Pygame 界面收集鼠标移动数据：

```bash
python 1_collect_data.py [可选：csv 文件名]
```

**操作说明：**
- 屏幕上会显示目标点（红色）和起始点
- 移动鼠标从起点到终点并点击，完成一次数据采集
- 数据自动保存为 CSV 格式

或者使用高帧率录制器：

```bash
python fps_mouse_recorder.py
```

**快捷键：**
- `E` 键：开始/停止录制
- `S` 键：保存数据到 CSV

#### 步骤 2：查看采集的数据（可选）

```bash
python 1.1_view_data.py <csv_file>
```

**功能：**
- 可视化查看采集的鼠标轨迹
- 按组浏览不同的移动记录
- 支持键盘导航切换数据组

#### 步骤 3：训练 LSTM 模型

```bash
python 2_train_lstm.py --data_dir <数据目录> --output_model <输出路径>
```

**主要参数：**
- `--data_dir`: CSV 数据文件所在目录
- `--output_model`: 模型输出路径
- `--window_size`: 时间窗口大小（默认 8）
- `--epochs`: 训练轮数（默认 120）
- `--hidden_size`: LSTM 隐藏层大小（默认 128）

**训练配置说明：**
- **Window Size**: 控制模型的"记忆长度"
  - 快速移动：建议 15-20
  - 精确控制：建议 8-10
  - 实时应用：较小的值更合适

训练完成后会自动：
- 保存 TensorFlow 模型到 `saved_model/`
- 转换为 ONNX 格式 (`aimouse.onnx`)
- 生成训练历史图表 (`training_history.png`)

#### 步骤 4：使用模型进行推理

```bash
python 3_onnx_inference.py --model aimouse.onnx --start <x,y> --target <x,y>
```

**参数说明：**
- `--model`: ONNX 模型文件路径
- `--start`: 起始坐标（归一化，如 0.5,0.5）
- `--target`: 目标坐标（归一化，如 0.8,0.8）
- `--window_size`: 时间窗口大小（需与训练时一致）

**功能：**
- 加载 ONNX 模型进行轨迹预测
- Pygame 界面实时显示预测轨迹
- 支持真实轨迹与预测轨迹对比
- 自动生成对比图 (`trajectory_comparison.png`)

### 3. 其他工具

#### 轨迹模拟（非深度学习方法）

```bash
python simulate_trajectory.py
```

使用启发式算法模拟人类鼠标轨迹，包含：
- 爆发阶段（Flick）：快速移动
- 修正阶段（Correction）：过冲/欠冲调整
- 微调阶段（Micro-adjustment）：精细收敛

## 数据格式

CSV 文件包含以下列：

| 列名 | 说明 | 范围/类型 |
|------|------|-----------|
| `group_id` | 移动组标识符 | 整数 |
| `sequence_id` | 组内序列号 | 整数 |
| `start_time` | 距离首次点击的时间偏移（秒） | 浮点数 |
| `current_x` | 当前鼠标位置 X（归一化） | 0.0-1.0 |
| `current_y` | 当前鼠标位置 Y（归一化） | 0.0-1.0 |
| `target_x` | 目标位置 X（归一化） | 0.0-1.0 |
| `target_y` | 目标位置 Y（归一化） | 0.0-1.0 |
| `type` | 事件类型 | 0=移动，1=开始点击，2=结束点击 |

### 特征向量说明

模型使用 8 维特征向量：
1. `current_x`: 当前位置 X
2. `current_y`: 当前位置 Y
3. `target_x`: 目标位置 X
4. `target_y`: 目标位置 Y
5. `dx`: X 方向距离差
6. `dy`: Y 方向距离差
7. `distance`: 欧氏距离
8. `progress`: 时间进度比例（0-1）

## 模型架构

```
输入：(batch_size, window_size, 8)
  ↓
LSTM (hidden_size=128)
  ↓
Dense (OUTPUT_SIZE=3)
  ↓
输出：[next_x, next_y, delta_time]
```

**关键超参数：**
- `WINDOW_SIZE`: 8（时间步）
- `HIDDEN_SIZE`: 128（LSTM 神经元）
- `INPUT_SIZE`: 8（特征维度）
- `OUTPUT_SIZE`: 3（预测值）
- `BATCH_SIZE`: 64
- `EPOCHS`: 120

## 依赖包

主要依赖：

| 包名 | 版本 | 用途 |
|------|------|------|
| tensorflow-gpu | 2.2.0 | 深度学习框架 |
| onnx | 1.7.0 | 模型格式 |
| onnxruntime | 1.7.0 | ONNX 推理引擎 |
| tf2onnx | 1.8.1 | TF→ONNX 转换 |
| numpy | 1.19.5 | 数值计算 |
| pandas | 1.4.4 | 数据处理 |
| matplotlib | 3.6.0 | 数据可视化 |
| opencv-python | 4.4.0.42 | 图像处理 |
| pygame | 2.6.1 | 交互界面 |
| scikit-learn | 1.3.2 | 机器学习工具 |
| scipy | 1.4.1 | 科学计算 |

完整依赖列表见 `requirements.txt`。

## 输出文件说明

- **`aimouse.onnx`**: 转换后的 ONNX 模型，可用于跨平台部署
- **`saved_model/`**: TensorFlow SavedModel 格式，包含完整模型架构和权重
- **`training_history.png`**: 训练过程中的损失和准确率曲线
- **`trajectory_comparison.png`**: 真实轨迹与模型预测轨迹的对比图

## 注意事项

1. **坐标归一化**: 所有坐标值都已归一化到 [0, 1] 范围，使用时需要根据实际屏幕分辨率转换
2. **窗口大小一致性**: 推理时的 `window_size` 必须与训练时保持一致
3. **GPU 支持**: 训练脚本默认使用 CPU，如需 GPU 加速请修改 `2_train_lstm.py` 中的配置
4. **数据质量**: 采集的数据质量直接影响模型效果，建议采集多样化的移动轨迹

## 许可证

本项目仅供学习和研究使用。
