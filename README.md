# Knowledge Distillation Toy Project

这是一个简易的知识蒸馏（Knowledge Distillation）演示项目，旨在将一个较大的教师模型（Teacher）的知识迁移到一个较小的学生模型（Student）中。

## 任务列表

1. [x] 实现一个简易的知识蒸馏算法, 将一个大的模型蒸馏到一个较小的模型
2. [x] 实现工具比较两个模型, 包括但不限于精度、速度等
3. [x] README.md增加创建conda环境的过程，并生成requirements.txt

## 环境设置

使用 Conda 创建并激活虚拟环境：

```bash
# 创建名为 distill_env 的环境，指定 python 版本
conda create -n distill_env python=3.8

# 激活环境
conda activate distill_env

# 安装依赖
pip install -r requirements.txt
```

## 运行步骤

你可以按照以下顺序运行脚本来复现实验结果：

1.  **训练教师模型**
    ```bash
    python3 train_teacher.py
    ```
    训练一个高精度的 Teacher 网络，模型保存为 `teacher_model.pth`。

2.  **训练学生基准模型 (可选)**
    ```bash
    python3 train_student.py
    ```
    从头训练一个 Student 网络（不使用蒸馏），作为性能基准，模型保存为 `student_baseline.pth`。

3.  **执行知识蒸馏**
    ```bash
    python3 distill.py
    ```
    使用 Teacher 网络指导 Student 网络的训练。结合了 Soft Target (KL Div) 和 Hard Target (Cross Entropy) 损失，模型保存为 `student_distilled.pth`。

4.  **模型比较**
    ```bash
    python3 compare.py
    ```
    加载上述三个模型，对比它们的参数量、存储大小、准确率和推理速度。

## 文件说明

*   `models.py`: 定义 TeacherNet 和 StudentNet 模型结构。
*   `utils.py`: 数据加载辅助函数 (MNIST)。
*   `train_teacher.py`: 教师模型训练脚本。
*   `train_student.py`: 学生模型基准训练脚本。
*   `distill.py`: 知识蒸馏核心实现脚本。
*   `compare.py`: 模型性能评估与对比脚本。
