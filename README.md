### 1. `requirements.txt` 内容
请将以下内容复制并保存为名为 `requirements.txt` 的文件。这些版本号是根据你提供的列表精确匹配的。

```text
numpy==1.19.2
pandas==1.4.2
matplotlib==3.5.1
scipy==1.8.0
scikit-learn==1.0.2
```

---
# Test3 数据分析与插值项目

本项目包含用于数据处理、三次样条插值 (Cubic Spline) 及极值分析的 Python 脚本。

## 📋 功能描述

`test3.py` 脚本主要包含以下功能：
*   **数据处理**：使用 Pandas 和 NumPy 进行数据读取与矩阵运算。
*   **数据插值**：利用 Scipy 的 `CubicSpline` 进行平滑插值处理。
*   **信号处理**：使用 `argrelextrema` 寻找数据的相对极值点。
*   **数据归一化**：使用 Sklearn 的 `MinMaxScaler` 进行数据标准化。
*   **误差评估**：计算 MSE, MAE, R2 Score 等指标评估模型或拟合效果。
*   **可视化**：使用 Matplotlib 绘制分析结果图表。

## ⚙️ 环境要求

*   **Python 版本**: 3.8
*   **操作系统**: Linux / Windows / MacOS

## 🚀 快速开始

### 1. 创建虚拟环境 (推荐)

为了避免依赖冲突，建议使用 Conda 创建一个新的 Python 3.8 环境：

```bash
conda create -n test3_env python=3.8
conda activate test3_env
```

### 2. 安装依赖

本项目依赖 `numpy`, `pandas`, `matplotlib`, `scipy`, 和 `scikit-learn`。请使用以下命令安装精确匹配的版本：

```bash
pip install -r requirements.txt
```

如果没有 `requirements.txt`，也可以手动安装核心库：

```bash
pip install numpy==1.19.2 pandas==1.4.2 matplotlib==3.5.1 scipy==1.8.0 scikit-learn==1.0.2
```

### 3. 运行脚本

确保 `test3.py` 在当前目录下，直接运行以下命令：

```bash
python test3.py
```

## 📦 依赖库详情

基于开发环境的详细版本信息：

| 库名称 | 版本 | 说明 |
| :--- | :--- | :--- |
| **Python** | 3.8.8 | 核心语言环境 |
| **NumPy** | 1.19.2 | 矩阵运算与科学计算 |
| **Pandas** | 1.4.2 | 数据结构与数据分析 |
| **Matplotlib** | 3.5.1 | 数据可视化绘图 |
| **SciPy** | 1.8.0 | 插值与信号处理算法 |
| **Scikit-learn** | 1.0.2 | 归一化与评估指标 |

## ⚠️ 注意事项

*   脚本运行时可能会产生 `warnings`，代码中已包含警告处理模块。
*   如果遇到图形界面显示问题（如 `UserWarning: Matplotlib is currently using agg...`），请确保你的环境支持 GUI 显示，或者在代码中保存图片而不是直接 `plt.show()`。

---
