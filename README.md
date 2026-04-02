# 基于深度学习的跌倒检测系统

这是一个基于深度学习的人体跌倒检测项目，使用PyTorch框架实现，支持两种模型架构：全连接神经网络（MLP）和长短时记忆网络（LSTM）。系统通过MediaPipe进行人体姿态估计，从视频流中提取特征并实时检测跌倒行为。

## 项目结构

```
moshi_keshe/
├── dataset/                          # 数据集和模型文件
│   ├── urfall-cam0-adls.csv         # 日常活动数据
│   ├── urfall-cam0-falls.csv        # 跌倒数据
│   ├── fall_detection_model.pth     # MLP模型权重
│   ├── fall_detection_lstm_model.pth # LSTM模型权重
│   ├── fall1.mp4                    # 测试视频
│   └── output_video_*.mp4           # 输出视频
├── fall_detection_train.py          # MLP模型训练脚本
├── fall_detection_train_lstm.py     # LSTM模型训练脚本
├── fall_detection_predict.py        # MLP模型预测脚本
├── fall_detection_predict_lstm.py   # LSTM模型预测脚本
├── generate_results.py              # 结果生成和评估脚本
└── Result/                          # 结果输出目录
    ├── 性能指标/
    ├── 混淆矩阵/
    ├── ROC曲线/
    ├── 训练过程/
    ├── 数据分布/
    ├── 模型对比/
    ├── 参数对比/
    └── 时间统计/
```

## 功能特性

- **双模型支持**：全连接神经网络（MLP）和LSTM模型
- **实时检测**：支持视频文件和摄像头实时检测
- **特征提取**：基于MediaPipe的人体姿态估计，提取8维特征
- **数据增强**：通过添加噪声进行数据增强，提升模型泛化能力
- **可视化输出**：实时显示骨骼关节点、边界框和跌倒概率
- **性能评估**：完整的评估指标和可视化图表

## 环境要求

```bash
# Python 3.8+
pip install torch torchvision
pip install opencv-python
pip install mediapipe
pip install pandas numpy scikit-learn
pip install matplotlib seaborn
pip install psutil
```

## 使用方法

### 1. 训练模型

**训练MLP模型：**
```bash
python fall_detection_train.py --adls dataset/urfall-cam0-adls.csv --falls dataset/urfall-cam0-falls.csv --output dataset/fall_detection_model.pth
```

**训练LSTM模型：**
```bash
python fall_detection_train_lstm.py --adls dataset/urfall-cam0-adls.csv --falls dataset/urfall-cam0-falls.csv --output dataset/fall_detection_lstm_model.pth
```

**参数说明：**
- `--adls`：日常活动数据CSV文件路径
- `--falls`：跌倒数据CSV文件路径
- `--output`：模型保存路径

### 2. 跌倒检测

**使用MLP模型检测视频：**
```bash
python fall_detection_predict.py --model dataset/fall_detection_model.pth --video dataset/fall1.mp4
```

**使用LSTM模型检测视频：**
```bash
python fall_detection_predict_lstm.py --model dataset/fall_detection_lstm_model.pth --video dataset/fall1.mp4
```

**使用LSTM模型进行摄像头实时检测：**
```bash
python fall_detection_predict_lstm.py --model dataset/fall_detection_lstm_model.pth --camera 0
```

**参数说明：**
- `--model`：模型文件路径
- `--video`：视频文件路径
- `--camera`：摄像头编号（默认0）

### 3. 生成评估结果

```bash
python generate_results.py
```

## 模型架构

### MLP模型
- 输入层 → 128 → 256 → 128 → 输出层(2)
- 使用BatchNorm和Dropout防止过拟合
- ReLU激活函数

### LSTM模型
- 双向LSTM（3层，128隐藏单元）
- 序列长度：10帧
- 复杂分类器：256 → 128 → 64 → 2

## 特征提取

从视频帧中提取的8维特征：
1. 高宽比（height_width_ratio）
2. 高宽比（重复）
3. 边界框占空比（bbox_occupancy）
4. 归一化宽度
5. 归一化高度
6. 边界框高度
7. 底部距离（帧底部到边界框底部的距离）
8. 归一化底部距离

## 评估指标

系统生成的评估结果包括：
- 准确率、精确率、召回率、F1分数
- 混淆矩阵
- ROC曲线和AUC值
- 训练过程曲线（损失和准确率）
- 模型对比分析
- 推理时间统计

## 实时检测功能

- **骨骼绘制**：蓝色骨骼关节点和连接线
- **边界框**：红色矩形框标注人体位置
- **状态显示**：实时显示跌倒概率和检测状态
- **帧率显示**：显示当前处理帧率
- **跌倒警告**：检测到跌倒时显示警告文字

## 数据集

使用UR Fall Detection数据集：
- `urfall-cam0-adls.csv`：日常生活活动数据
- `urfall-cam0-falls.csv`：跌倒事件数据

## 注意事项

1. 确保已安装所有依赖包
2. 首次运行需要下载MediaPipe模型
3. 检测时按'q'键退出
4. 模型文件较大，训练需要一定时间
5. 建议使用GPU加速训练过程

## 许可证

本项目仅供学习和研究使用。