"""
风电功率预测模型调参脚本
作者：DeepSeek助手
"""

# ============================
# 1. 环境检查和自动安装
# ============================
import subprocess
import sys
import importlib


def install_package(package_name, import_name=None):
    """安装指定的Python包"""
    if import_name is None:
        import_name = package_name

    try:
        return importlib.import_module(import_name)
    except ImportError:
        print(f"正在安装 {package_name}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
            print(f"✓ {package_name} 安装成功")
            return importlib.import_module(import_name)
        except subprocess.CalledProcessError:
            print(f"✗ {package_name} 安装失败，尝试使用国内镜像源...")
            try:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install",
                    package_name, "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"
                ])
                return importlib.import_module(import_name)
            except:
                print(f"✗ {package_name} 安装失败，请手动安装: pip install {package_name}")
                sys.exit(1)


# 安装必要的依赖包
print("=" * 50)
print("检查并安装依赖包...")
print("=" * 50)

# 安装optuna
optuna = install_package("optuna")

# 安装其他可能需要的包
install_package("matplotlib")
install_package("scikit-learn")
install_package("pandas")
install_package("numpy")
install_package("torch")

# ============================
# 2. 导入标准库
# ============================
# 设置matplotlib后端为Agg，避免PyCharm显示问题
import matplotlib

matplotlib.use('Agg')  # 使用非交互式后端

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import warnings
import os
import time
from datetime import datetime

warnings.filterwarnings('ignore')


# ============================
# 3. 调参主函数
# ============================
def hyperparameter_tuning():
    """主调参函数"""

    print("\n" + "=" * 50)
    print("风电功率预测模型 - 超参数调优")
    print("=" * 50)

    # 记录开始时间
    start_time = time.time()

    # 设置随机种子以保证结果可复现
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. 读取数据
    print("\n1. 读取数据...")
    try:
        df = pd.read_csv('ETT1.csv', encoding='gbk')
        print("✓ 使用gbk编码成功读取文件")
    except:
        try:
            df = pd.read_csv('ETT1.csv', encoding='utf-8')
            print("✓ 使用utf-8编码成功读取文件")
        except:
            df = pd.read_csv('ETT1.csv', encoding='latin1', errors='ignore')
            print("✓ 使用latin1编码（忽略错误）读取文件")

    print(f"数据形状: {df.shape}")
    print(f"数据列: {df.columns.tolist()}")

    # 2. 数据预处理
    print("\n2. 数据预处理...")

    # 处理日期列
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date').reset_index(drop=True)

    # 选择特征和目标
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'power' in numeric_cols:
        target_col = 'power'
    elif 'OT' in numeric_cols:
        target_col = 'OT'  # ETT数据集的目标列
    else:
        # 如果没有找到标准列名，使用最后一列作为目标
        target_col = numeric_cols[-1]
        print(f"未找到'power'列，使用'{target_col}'作为目标变量")

    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    print(f"使用的特征: {numeric_cols}")
    print(f"目标变量: {target_col}")

    X = df[numeric_cols].values
    y = df[target_col].values.reshape(-1, 1)

    # 数据标准化
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    # 3. 创建Optuna目标函数
    def create_sequences(features, target, seq_length):
        """创建时间序列数据集"""
        X_seq, y_seq = [], []
        for i in range(len(features) - seq_length):
            X_seq.append(features[i:i + seq_length])
            y_seq.append(target[i + seq_length])
        return np.array(X_seq), np.array(y_seq)

    def objective(trial):
        """Optuna调参目标函数"""

        # 定义超参数搜索空间
        seq_length = trial.suggest_categorical('seq_length', [12, 24, 48, 72])
        hidden_size = trial.suggest_int('hidden_size', 32, 256, step=32)
        num_layers = trial.suggest_int('num_layers', 1, 3)
        dropout_rate = trial.suggest_float('dropout_rate', 0.1, 0.5)
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])

        # 创建序列数据
        X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length)

        # 划分数据集
        train_size = int(len(X_seq) * 0.7)
        val_size = int(len(X_seq) * 0.15)

        X_train, y_train = X_seq[:train_size], y_seq[:train_size]
        X_val, y_val = X_seq[train_size:train_size + val_size], y_seq[train_size:train_size + val_size]

        # 转换为PyTorch张量
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val)

        # 创建数据加载器
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # 定义LSTM模型
        class TunedLSTM(nn.Module):
            def __init__(self, input_size, hidden_size, num_layers, dropout_rate):
                super(TunedLSTM, self).__init__()
                self.hidden_size = hidden_size
                self.num_layers = num_layers

                self.lstm = nn.LSTM(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=dropout_rate if num_layers > 1 else 0
                )

                self.dropout = nn.Dropout(dropout_rate)
                self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
                self.fc2 = nn.Linear(hidden_size // 2, 1)
                self.relu = nn.ReLU()

            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                lstm_out = lstm_out[:, -1, :]
                lstm_out = self.dropout(lstm_out)
                out = self.relu(self.fc1(lstm_out))
                out = self.fc2(out)
                return out

        # 创建模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = TunedLSTM(
            input_size=X_train.shape[2],
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout_rate=dropout_rate
        ).to(device)

        # 训练设置
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # 训练模型（简化版本，只训练10轮以加快调参速度）
        num_epochs = 10
        best_val_loss = float('inf')

        for epoch in range(num_epochs):
            # 训练
            model.train()
            train_loss = 0
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)

                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_X.size(0)

            train_loss = train_loss / len(train_loader.dataset)

            # 验证
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                    outputs = model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_X.size(0)

            val_loss = val_loss / len(val_loader.dataset)

            # 保存最佳验证损失
            if val_loss < best_val_loss:
                best_val_loss = val_loss

        return best_val_loss

    # 4. 运行Optuna调参
    print("\n3. 开始Optuna超参数调优...")
    print("   注意：这可能需要一些时间，请耐心等待...")

    # 创建Optuna研究
    study = optuna.create_study(
        direction='minimize',
        study_name='wind_power_lstm_tuning',
        storage=f"sqlite:///optuna_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db",
        load_if_exists=False
    )

    # 运行优化
    study.optimize(objective, n_trials=30, timeout=1800)  # 30次试验或30分钟

    # 5. 输出最佳参数
    print("\n4. 调参完成！最佳参数如下：")
    print("=" * 50)

    best_params = study.best_params
    best_value = study.best_value

    for key, value in best_params.items():
        print(f"  {key}: {value}")

    print(f"\n  最佳验证损失: {best_value:.6f}")
    print("=" * 50)

    # 6. 保存调参结果
    print("\n5. 保存调参结果...")

    # 创建结果目录
    os.makedirs('tuning_results', exist_ok=True)

    # 保存最佳参数到文件
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    with open(f'tuning_results/best_params_{timestamp}.txt', 'w') as f:
        f.write("风电功率预测模型最佳超参数\n")
        f.write("=" * 50 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"最佳验证损失: {best_value:.6f}\n")
        f.write("=" * 50 + "\n")

        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")

    print(f"✓ 最佳参数已保存到: tuning_results/best_params_{timestamp}.txt")

    # 7. 可视化调参结果
    print("\n6. 生成调参可视化图表...")

    # 创建可视化图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 优化历史
    ax1 = axes[0, 0]
    optuna.visualization.matplotlib.plot_optimization_history(study, ax=ax1)
    ax1.set_title('优化历史')

    # 超参数重要性
    ax2 = axes[0, 1]
    optuna.visualization.matplotlib.plot_param_importances(study, ax=ax2)
    ax2.set_title('超参数重要性')

    # 平行坐标图
    ax3 = axes[1, 0]
    optuna.visualization.matplotlib.plot_parallel_coordinate(study, ax=ax3)
    ax3.set_title('平行坐标图')

    # 切片图
    ax4 = axes[1, 1]
    optuna.visualization.matplotlib.plot_slice(study, ax=ax4)
    ax4.set_title('超参数切片分析')

    plt.tight_layout()
    plt.savefig(f'tuning_results/tuning_visualization_{timestamp}.png', dpi=300, bbox_inches='tight')
    print(f"✓ 可视化图表已保存到: tuning_results/tuning_visualization_{timestamp}.png")

    # 8. 生成调参报告
    print("\n7. 生成详细调参报告...")

    report = f"""
风电功率预测模型超参数调优报告
{'=' * 80}

调优信息:
- 开始时间: {datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')}
- 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- 总耗时: {time.time() - start_time:.2f} 秒
- 试验次数: {len(study.trials)}
- 数据形状: {df.shape}
- 特征数量: {len(numeric_cols)}

最佳超参数:
"""

    for key, value in best_params.items():
        report += f"- {key}: {value}\n"

    report += f"\n最佳验证损失: {best_value:.6f}\n"

    # 添加试验统计
    report += f"\n试验统计:\n"
    report += f"- 成功试验数: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}\n"
    report += f"- 失败试验数: {len([t for t in study.trials if t.state == optuna.trial.TrialState.FAIL])}\n"

    # 保存报告
    with open(f'tuning_results/tuning_report_{timestamp}.txt', 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"✓ 详细报告已保存到: tuning_results/tuning_report_{timestamp}.txt")

    # 9. 使用最佳参数训练最终模型
    print("\n8. 使用最佳参数训练最终模型...")

    # 提取最佳参数
    seq_length = best_params['seq_length']
    hidden_size = best_params['hidden_size']
    num_layers = best_params['num_layers']
    dropout_rate = best_params['dropout_rate']
    learning_rate = best_params['learning_rate']
    batch_size = best_params['batch_size']

    # 创建序列数据
    X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length)

    # 划分数据集
    train_size = int(len(X_seq) * 0.7)
    val_size = int(len(X_seq) * 0.15)
    test_size = len(X_seq) - train_size - val_size

    X_train, y_train = X_seq[:train_size], y_seq[:train_size]
    X_val, y_val = X_seq[train_size:train_size + val_size], y_seq[train_size:train_size + val_size]
    X_test, y_test = X_seq[train_size + val_size:], y_seq[train_size + val_size:]

    print(f"最终模型数据划分:")
    print(f"  训练集: {X_train.shape}, {y_train.shape}")
    print(f"  验证集: {X_val.shape}, {y_val.shape}")
    print(f"  测试集: {X_test.shape}, {y_test.shape}")

    # 保存最终模型配置
    final_config = {
        'best_params': best_params,
        'data_info': {
            'original_shape': df.shape,
            'features': numeric_cols,
            'target': target_col,
            'seq_length': seq_length,
            'train_size': X_train.shape[0],
            'val_size': X_val.shape[0],
            'test_size': X_test.shape[0]
        },
        'scalers': {
            'scaler_X': scaler_X,
            'scaler_y': scaler_y
        }
    }

    # 保存配置
    import joblib
    joblib.dump(final_config, f'tuning_results/final_model_config_{timestamp}.pkl')

    print("\n" + "=" * 50)
    print("调参完成！总结：")
    print("=" * 50)
    print(f"1. 最佳超参数已找到并保存")
    print(f"2. 调参结果可视化图表已生成")
    print(f"3. 详细调参报告已生成")
    print(f"4. 最终模型配置已保存")
    print(f"5. 总耗时: {time.time() - start_time:.2f} 秒")
    print("=" * 50)

    # 显示下一步建议
    print("\n下一步建议：")
    print("1. 查看 tuning_results/ 目录中的调参结果")
    print("2. 使用最佳参数重新训练完整模型（增加训练轮数）")
    print("3. 可以尝试在最佳参数基础上进行微调")
    print("4. 考虑添加更多特征或改进模型架构")

    return best_params


# ============================
# 4. 主程序入口
# ============================
if __name__ == "__main__":
    try:
        best_params = hyperparameter_tuning()

        # 显示最佳参数
        print("\n最佳参数可以直接用于您的模型：")
        print("=" * 50)
        print("在你的LSTM模型中使用这些参数：")
        print(f"seq_length = {best_params.get('seq_length', 24)}")
        print(f"hidden_size = {best_params.get('hidden_size', 64)}")
        print(f"num_layers = {best_params.get('num_layers', 2)}")
        print(f"dropout_rate = {best_params.get('dropout_rate', 0.2)}")
        print(f"learning_rate = {best_params.get('learning_rate', 0.001)}")
        print(f"batch_size = {best_params.get('batch_size', 32)}")
        print("=" * 50)

    except Exception as e:
        print(f"\n调参过程中出现错误: {e}")
        print("\n故障排除建议：")
        print("1. 确保已安装所有依赖包")
        print("2. 检查数据文件路径和格式")
        print("3. 确保有足够的内存和计算资源")
        print("4. 可以尝试减少试验次数（n_trials）")
        print("\n手动安装命令：")
        print("pip install optuna matplotlib scikit-learn pandas numpy torch")

        # 提供简化调参选项
        print("\n如果问题持续，可以尝试手动调参：")
        print("""
# 手动设置超参数
MANUAL_PARAMS = {
    'seq_length': 24,      # 尝试 12, 24, 48, 72
    'hidden_size': 64,     # 尝试 32, 64, 128, 256
    'num_layers': 2,       # 尝试 1, 2, 3
    'dropout_rate': 0.2,   # 尝试 0.1, 0.2, 0.3, 0.4, 0.5
    'learning_rate': 0.001, # 尝试 0.1, 0.01, 0.001, 0.0001
    'batch_size': 32,      # 尝试 16, 32, 64
}
        """)