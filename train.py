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


warnings.filterwarnings('ignore')

# 设置随机种子以保证结果可复现
torch.manual_seed(42)
np.random.seed(42)

print("=" * 50)
print("风电功率预测模型")
print("=" * 50)

# 1. 读取数据
print("\n1. 读取数据...")
try:
    # 尝试不同的编码
    df = pd.read_csv('ETT1.csv', encoding='gbk')
    print("✓ 使用gbk编码成功读取文件")
except:
    try:
        df = pd.read_csv('ETT1.csv', encoding='latin1')
        print("✓ 使用latin1编码成功读取文件")
    except:
        try:
            df = pd.read_csv('ETT1.csv', encoding='ISO-8859-1')
            print("✓ 使用ISO-8859-1编码成功读取文件")
        except:
            df = pd.read_csv('ETT1.csv', encoding='utf-8', errors='ignore')
            print("✓ 使用utf-8编码（忽略错误）读取文件")

print(f"数据形状: {df.shape}")
print(f"数据列: {df.columns.tolist()}")
print(f"数据时间范围: {df['date'].iloc[0]} 到 {df['date'].iloc[-1]}")

# 2. 数据预处理
print("\n2. 数据预处理...")

# 处理日期列
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# 添加时间特征
df['hour'] = df['date'].dt.hour
df['day'] = df['date'].dt.day
df['dayofweek'] = df['date'].dt.dayofweek

# 选择特征和目标
# 使用所有数值特征（排除目标变量和日期）
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if 'power' in numeric_cols:
    numeric_cols.remove('power')

print(f"使用的特征: {numeric_cols}")

X = df[numeric_cols].values
y = df['power'].values.reshape(-1, 1)

# 数据标准化
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# 3. 创建时间序列数据集
print("\n3. 创建时间序列数据集...")


def create_sequences(features, target, seq_length=24):
    """创建时间序列数据集"""
    X_seq, y_seq = [], []
    for i in range(len(features) - seq_length):
        X_seq.append(features[i:i + seq_length])
        y_seq.append(target[i + seq_length])
    return np.array(X_seq), np.array(y_seq)


SEQ_LENGTH = 24
X_seq, y_seq = create_sequences(X_scaled, y_scaled, SEQ_LENGTH)
print(f"序列数据形状: X={X_seq.shape}, y={y_seq.shape}")

# 4. 划分数据集
print("\n4. 划分数据集...")
train_size = int(len(X_seq) * 0.7)
val_size = int(len(X_seq) * 0.15)

X_train, y_train = X_seq[:train_size], y_seq[:train_size]
X_val, y_val = X_seq[train_size:train_size + val_size], y_seq[train_size:train_size + val_size]
X_test, y_test = X_seq[train_size + val_size:], y_seq[train_size + val_size:]

print(f"训练集: {X_train.shape}, {y_train.shape}")
print(f"验证集: {X_val.shape}, {y_val.shape}")
print(f"测试集: {X_test.shape}, {y_test.shape}")

# 5. 转换为PyTorch张量
print("\n5. 准备PyTorch数据加载器...")

X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train)
X_val_tensor = torch.FloatTensor(X_val)
y_val_tensor = torch.FloatTensor(y_val)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test)

batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 6. 定义LSTM模型
print("\n6. 定义LSTM模型...")


class WindPowerLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=4, output_size=1):
        super(WindPowerLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.35
        )

        self.dropout = nn.Dropout(0.35)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out[:, -1, :]
        lstm_out = self.dropout(lstm_out)
        out = self.relu(self.fc1(lstm_out))
        out = self.fc2(out)
        return out


input_size = X_train.shape[2]
model = WindPowerLSTM(input_size=input_size, hidden_size=128, num_layers=4)
print(f"模型输入大小: {input_size}")
print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")

# 7. 训练设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n7. 使用设备: {device}")
model = model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5)

# 8. 训练模型
print("\n8. 开始训练模型...")

train_losses = []
val_losses = []
best_val_loss = float('inf')
patience_counter = 0
patience = 10
num_epochs = 30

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
    train_losses.append(train_loss)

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
    val_losses.append(val_loss)

    scheduler.step(val_loss)

    # 保存最佳模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), 'best_model.pth')
    else:
        patience_counter += 1

    if (epoch + 1) % 5 == 0:
        print(f'Epoch [{epoch + 1:3d}/{num_epochs}], Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')

    if patience_counter >= patience:
        print(f'✓ 早停触发，在第 {epoch + 1} 轮停止训练')
        break

print("✓ 训练完成")

# 9. 可视化训练过程
print("\n9. 生成训练过程可视化...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train Loss', linewidth=2)
plt.plot(val_losses, label='Val Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True, alpha=0.3)

# 10. 在测试集上评估
print("\n10. 在测试集上评估模型...")
model.load_state_dict(torch.load('best_model.pth', map_location=device))
model.eval()

predictions = []
actuals = []

with torch.no_grad():
    for batch_X, batch_y in test_loader:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        outputs = model(batch_X)

        predictions.extend(outputs.cpu().numpy())
        actuals.extend(batch_y.cpu().numpy())

predictions = np.array(predictions)
actuals = np.array(actuals)

predictions_original = scaler_y.inverse_transform(predictions)
actuals_original = scaler_y.inverse_transform(actuals)

# 11. 计算评估指标
print("\n11. 计算评估指标...")


def calculate_metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)

    # 避免除零错误
    epsilon = 1e-10
    mape = np.mean(np.abs((actual - predicted) / (np.abs(actual) + epsilon))) * 100

    return mse, rmse, mae, r2, mape


mse, rmse, mae, r2, mape = calculate_metrics(actuals_original, predictions_original)

print("=" * 50)
print("模型性能评估结果:")
print("=" * 50)
print(f"均方误差 (MSE):     {mse:.4f}")
print(f"均方根误差 (RMSE):   {rmse:.4f}")
print(f"平均绝对误差 (MAE):  {mae:.4f}")
print(f"决定系数 (R²):      {r2:.4f}")
print(f"平均绝对百分比误差: {mape:.2f}%")
print("=" * 50)

# 12. 可视化预测结果
plt.subplot(1, 2, 2)
sample_size = min(100, len(predictions_original))

# 确保我们有足够的数据点
if sample_size > 0:
    plt.plot(actuals_original[:sample_size], label='real', alpha=0.8, linewidth=2)
    plt.plot(predictions_original[:sample_size], label='evaluate', alpha=0.8, linestyle='--')
    plt.xlabel('时间步')
    plt.ylabel('功率')
    plt.title('real vs evaluate')
    plt.legend()
    plt.grid(True, alpha=0.3)
else:
    plt.text(0.5, 0.5, '无足够测试数据', ha='center', va='center')
    plt.title('数据不足')

plt.tight_layout()

# 保存图片
output_dir = 'output'
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'wind_power_prediction_results.png')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"✓ 可视化结果已保存到: {output_path}")

# 13. 保存模型和预处理参数
print("\n12. 保存模型和预处理参数...")
import joblib

# 保存模型
torch.save({
    'model_state_dict': model.state_dict(),
    'input_size': input_size,
    'scaler_X': scaler_X,
    'scaler_y': scaler_y,
    'feature_names': numeric_cols,
    'seq_length': SEQ_LENGTH
}, 'wind_power_model_complete.pth')

# 保存预处理参数
joblib.dump(scaler_X, 'scaler_X.pkl')
joblib.dump(scaler_y, 'scaler_y.pkl')

print("✓ 模型已保存为: wind_power_model_complete.pth")
print("✓ 预处理参数已保存")

# 14. 生成预测报告
print("\n13. 生成预测报告...")
report = f"""
风电功率预测模型报告
{'=' * 50}

数据集信息:
- 总样本数: {len(df)}
- 特征数量: {len(numeric_cols)}
- 时间序列长度: {SEQ_LENGTH} 个时间步

模型信息:
- 模型类型: LSTM神经网络
- LSTM层数: 2
- 隐藏层大小: 64
- 训练轮数: {len(train_losses)}
- 最佳验证损失: {best_val_loss:.6f}

评估结果:
- 均方根误差 (RMSE): {rmse:.4f}
- 平均绝对误差 (MAE): {mae:.4f}
- 决定系数 (R²): {r2:.4f}
- 平均绝对百分比误差: {mape:.2f}%

{'=' * 50}
预测模型训练完成!
"""

print(report)

# 将报告保存到文件
with open('model_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("✓ 报告已保存为: model_report.txt")
print("\n" + "=" * 50)
print("风电功率预测模型训练完成!")
print("=" * 50)