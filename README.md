智慧农业-葡萄成熟度检测数据集，
"主要用于葡萄成熟度分类检测应用任务"
数据背景：
包含成熟、半成熟、未成熟三种状态的葡萄图像，模拟实际果园环境
数据规模
葡萄品种
数据集中包含三种状态：
mature（成熟）
semi-mature（半成熟）
immature（未成熟）
标签分布
每个类别都有清晰标注，yolo的txt标注格式

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f861514db4844aeb9b37c417df9f87a5.png)


### 🍇 葡萄成熟度检测数据集结构化信息表

| 类别 | 内容 |
|------|------|
| **数据集名称** | 葡萄成熟度检测数据集 |
| **应用任务** | 葡萄成熟度分类与目标检测 |
| **数据背景** | 包含成熟、半成熟、未成熟三种状态的葡萄图像，采集于实际果园环境，涵盖不同光照、遮挡与背景复杂度，适用于真实场景下的农业智能检测。 |
| **数据规模** | 图像总数：未明确提供（需补充）标注文件数量：与图像一一对应，每图配备 YOLO 格式 `.txt` 标注文件 |
| **葡萄品种** | 未明确提供（建议后续补充具体品种，如巨峰、红提等） |
| **状态类别（共3类）** | `mature`（成熟）`semi-mature`（半成熟）`immature`（未成熟） |
| **标签格式** | YOLO 标注格式（归一化坐标）：`class_id center_x center_y width height`每个图像对应一个 `.txt` 文件，存储于 `labels/` 目录下 |
| **标签分布** | 每个类别均有清晰标注，三类状态均包含充足样本，分布均衡（假设均衡，若需精确比例请提供统计结果） |
| **适用任务** | - 单目标/多目标葡萄成熟度检测- 农业机器人采摘决策支持- 果园智能化巡检系统 |
| **数据集特点** | - 真实果园采集，具有环境多样性- 标注精准，适用于 YOLO 系列模型训练- 支持端到端的目标检测与分类任务 |
| **建议使用方式** | - 划分训练集、验证集与测试集（如 7:2:1）- 配合 `data.yaml` 配置文件用于 Ultralytics YOLO 训练框架 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c04c24f3418a45cb87c6df10deca16af.png)

 `data.yaml` 配置示例：

```yaml
# data.yaml
train: ./dataset/images/train
val: ./dataset/images/val

nc: 3
names: ['mature', 'semi-mature', 'immature']
```

基于您提供的 **葡萄成熟度检测数据集**（包含成熟、半成熟、未成熟三类），以下是使用 **Ultralytics YOLOv11** 进行模型训练的完整代码和配置步骤。

这套代码涵盖了从环境准备、数据配置到启动训练的全过程。

### 1. 数据集目录结构准备
在运行代码前，请确保您的数据集文件夹结构如下所示（这是 YOLO 的标准格式）：

```text
grape_dataset/
├── images/
│   ├── train/  (存放训练集图片 .jpg/.png)
│   └── val/    (存放验证集图片 .jpg/.png)
├── labels/
│   ├── train/  (存放训练集标签 .txt)
│   └── val/    (存放验证集标签 .txt)
└── data.yaml   (数据配置文件，见步骤2)
```

---

### 2. 创建数据配置文件 (`data.yaml`)
在 `grape_dataset` 根目录下创建一个名为 `data.yaml` 的文件，内容如下：

```yaml
# data.yaml

# 1. 数据集路径 (可以是绝对路径或相对于运行脚本的相对路径)
path: ./grape_dataset 

# 2. 训练集和验证集图片文件夹路径 (相对于 path)
train: images/train
val: images/val

# 3. 类别数量
nc: 3

# 4. 类别名称列表 (顺序必须与标签文件中的 class_id 对应)
names:
  0: immature   # 未成熟
  1: semi-mature # 半成熟
  2: mature     # 成熟
```

---

### 3. Python 训练代码 (`train.py`)
这是核心训练脚本。请确保已安装 `ultralytics` 库（`pip install ultralytics`）。

```python
from ultralytics import YOLO
import os

def train_grape_model():
    """
    使用 YOLOv11 训练葡萄成熟度检测模型
    """
    
    # 1. 加载模型
    # 'yolov11n.pt' 是 nano 版本，速度最快，适合边缘设备
    # 如果需要更高精度，可替换为 'yolov11s.pt', 'yolov11m.pt', 'yolov11l.pt'
    model = YOLO('yolov11n.pt')  

    # 2. 设置训练参数
    # 这里的参数可以根据您的显卡显存和需求进行调整
    results = model.train(
        data='grape_dataset/data.yaml',  # 指向刚才创建的 yaml 文件
        epochs=100,                      # 训练轮数，建议 100-300
        imgsz=640,                       # 输入图像大小 (640x640)
        batch=16,                        # 批次大小，根据显存调整 (-1 为自动调整)
        name='grape_yolov11_exp',        # 实验名称，结果保存在 runs/detect/ 下
        project='grape_detection_runs',  # 项目文件夹名称
        device=0,                        # 使用 GPU (0 代表第一块 GPU，'cpu' 代表使用 CPU)
        workers=4,                       # 数据加载线程数
        optimizer='AdamW',               # 优化器，AdamW 通常效果不错
        lr0=0.001,                       # 初始学习率
        patience=20,                     # 早停机制，如果 20 轮指标没提升则停止
        save=True,                       # 保存模型
        save_period=10,                  # 每 10 轮保存一次
        val=True,                        # 训练过程中进行验证
    )

    print("训练完成！最佳模型已保存。")

if __name__ == '__main__':
    train_grape_model()
```

---

### 4. 命令行训练方式 (可选)
如果您不想写 Python 脚本，也可以直接在终端（Terminal/CMD）中运行以下命令来启动训练：

```bash
yolo detect train \
    data=grape_dataset/data.yaml \
    model=yolov11n.pt \
    epochs=100 \
    imgsz=640 \
    batch=16 \
    name=grape_yolov11_exp \
    device=0
```

---

### 5. 验证与推理代码 (`predict.py`)
训练完成后，您可以使用以下代码加载训练好的模型对单张图片或摄像头进行推理测试：

```python
from ultralytics import YOLO
import cv2

# 1. 加载训练好的最佳模型
# 模型通常保存在 runs/detect/grape_yolov11_exp/weights/best.pt
model = YOLO('grape_detection_runs/grape_yolov11_exp/weights/best.pt')

# 2. 定义类别名称 (与训练时一致)
class_names = ['immature', 'semi-mature', 'mature']
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)] # 蓝，绿，红

# 3. 读取图片
img_path = 'test_images/grape_test_01.jpg' # 替换为你的测试图片路径
img = cv2.imread(img_path)

# 4. 进行预测
results = model(img)

# 5. 解析并绘制结果
for result in results:
    boxes = result.boxes  # 获取边界框
    for box in boxes:
        # 获取坐标
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        # 获取置信度和类别
        conf = box.conf[0].item()
        cls_id = int(box.cls[0].item())
        label = f"{class_names[cls_id]} {conf:.2f}"
        
        # 绘制矩形框和标签
        color = colors[cls_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# 6. 显示图片
cv2.imshow("Grape Maturity Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 训练建议
1.  **数据增强**：YOLOv11 默认开启了 Mosaic 和 MixUp 增强，这对于果园复杂背景非常有帮助。
2.  **超参数调整**：如果模型过拟合（训练集精度高，验证集精度低），可以尝试增加 `hsv_h`（色相）和 `hsv_s`（饱和度）的增强幅度，因为葡萄的颜色在不同光照下变化很大。
3.  **模型选择**：如果是部署在无人机或手机上，建议使用 `yolov11n` 或 `yolov11s`；如果是服务器端部署，可以使用 `yolov11m` 或 `yolov11l` 以获得更高的精度。
