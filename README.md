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
Package                  Version
------------------------ -----------
absl-py                  2.3.1
astunparse               1.6.3
cachetools               4.2.4
certifi                  2026.1.4
charset-normalizer       3.4.4
colorama                 0.4.6
coloredlogs              15.0.1
contourpy                1.1.1
cycler                   0.12.1
flatbuffers              1.12
fonttools                4.57.0
gast                     0.3.3
google-auth              1.35.0
google-auth-oauthlib     0.4.6
google-pasta             0.2.0
grpcio                   1.70.0
h5py                     2.10.0
humanfriendly            10.0
idna                     3.11
imageio                  2.9.0
importlib_metadata       8.5.0
joblib                   1.4.2
Keras-Preprocessing      1.1.2
kiwisolver               1.4.7
Markdown                 3.7
MarkupSafe               2.1.5
matplotlib               3.6.0
mpmath                   1.3.0
numpy                    1.19.5
oauthlib                 3.3.1
onnx                     1.7.0
onnxruntime              1.7.0
opencv-python            4.4.0.42
opt_einsum               3.4.0
packaging                25.0
pandas                   1.4.4
pillow                   10.4.0
pip                      24.2
protobuf                 3.20.3
pyasn1                   0.6.1
pyasn1_modules           0.4.2
pygame                   2.6.1
pyparsing                3.1.4
pyreadline3              3.5.4
python-dateutil          2.9.0.post0
pytz                     2025.2
requests                 2.32.4
requests-oauthlib        2.0.0
rsa                      4.9.1
scikit-learn             1.3.2
scipy                    1.4.1
setuptools               75.1.0
six                      1.17.0
sympy                    1.13.3
tensorboard              2.2.2
tensorboard-plugin-wit   1.8.1
tensorflow-gpu           2.2.0
tensorflow-gpu-estimator 2.2.0
termcolor                2.4.0
tf2onnx                  1.8.1
threadpoolctl            3.5.0
tqdm                     4.67.1
typing_extensions        4.13.2
urllib3                  2.2.3
Werkzeug                 3.0.6
wheel                    0.44.0
wrapt                    2.0.1
zipp                     3.20.2