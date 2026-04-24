# AI 鼠标移动模拟

本项目使用 LSTM 来模拟鼠标移动轨迹。

## 项目结构

- `1_collect_data.py` - 数据收集脚本，用于捕获鼠标移动
- `2_train_lstm.py` - LSTM 模型训练脚本
- `3_onnx_inference.py` - ONNX 模型推理脚本

## 数据格式

CSV 格式，包含以下列：
- group_id: 相关移动的组标识符
- sequence_id: 组内序列号
- start_time: 距离首次点击的时间偏移
- current_x, current_y: 当前鼠标位置（归一化）
- target_x, target_y: 目标位置（归一化）
- type: 0=移动, 1=开始点击, 2=结束点击

## 使用方法

1. 运行 `1_collect_data.py` 收集训练数据
2. 运行 `2_train_lstm.py` 训练 LSTM 模型
3. 运行 `3_onnx_inference.py` 测试模型

## 依赖包

项目所需依赖已在 `requirements.txt` 中列出，安装方法：

```bash
pip install -r requirements.txt
```

主要依赖包括：
- `tensorflow-gpu==2.2.0` - 深度学习框架
- `onnx==1.7.0` 和 `onnxruntime==1.7.0` - 模型格式转换和推理
- `tf2onnx==1.8.1` - TensorFlow 到 ONNX 转换
- `numpy==1.19.5`、`pandas==1.4.4` - 数据处理
- `matplotlib==3.6.0`、`opencv-python==4.4.0.42` - 可视化和图像处理
- `scikit-learn==1.3.2`、`scipy==1.4.1` - 机器学习工具
- `pygame==2.6.1` - 鼠标事件捕获