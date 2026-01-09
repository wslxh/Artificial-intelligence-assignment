import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings

warnings.filterwarnings('ignore')

# Set up for displaying Chinese characters
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)


# ===========================================
# 1. EMD Manual Implementation
# ===========================================

class EMD:
    """Empirical Mode Decomposition"""

    def __init__(self, max_imfs=10, max_iterations=1000, stopping_threshold=0.05):
        self.max_imfs = max_imfs
        self.max_iterations = max_iterations
        self.stopping_threshold = stopping_threshold

    def __call__(self, signal):
        return self.decompose(signal)

    def decompose(self, signal):
        signal = np.array(signal).flatten().astype(np.float64)
        imfs = []
        residual = signal.copy()

        for _ in range(self.max_imfs):
            imf = self._extract_imf(residual)

            if imf is None:
                break

            imfs.append(imf)
            residual = residual - imf

            if self._is_monotonic(residual):
                break

        if len(residual) > 0 and not np.allclose(residual, 0):
            imfs.append(residual)

        return np.array(imfs)

    def _extract_imf(self, signal):
        h = signal.copy()

        for _ in range(self.max_iterations):
            max_peaks, min_peaks = self._find_extrema(h)

            if len(max_peaks) < 2 or len(min_peaks) < 2:
                return None

            upper_env = self._interpolate_envelope(max_peaks, h[max_peaks], len(h))
            lower_env = self._interpolate_envelope(min_peaks, h[min_peaks], len(h))

            mean_env = (upper_env + lower_env) / 2
            h_new = h - mean_env

            if self._check_imf(h_new, upper_env, lower_env):
                return h_new

            h = h_new

        return h

    def _find_extrema(self, signal):
        max_peaks = argrelextrema(signal, np.greater)[0]
        min_peaks = argrelextrema(signal, np.less)[0]

        if len(max_peaks) > 0 and len(min_peaks) > 0:
            if signal[0] > signal[1]:
                max_peaks = np.concatenate([[0], max_peaks])
            else:
                min_peaks = np.concatenate([[0], min_peaks])

            if signal[-1] > signal[-2]:
                max_peaks = np.concatenate([max_peaks, [len(signal) - 1]])
            else:
                min_peaks = np.concatenate([min_peaks, [len(signal) - 1]])

        return max_peaks, min_peaks

    def _interpolate_envelope(self, x_points, y_points, length):
        if len(x_points) < 2:
            return np.zeros(length)

        sorted_idx = np.argsort(x_points)
        x_points = x_points[sorted_idx]
        y_points = y_points[sorted_idx]

        unique_mask = np.concatenate([[True], np.diff(x_points) > 0])
        x_points = x_points[unique_mask]
        y_points = y_points[unique_mask]

        if len(x_points) < 2:
            return np.full(length, y_points[0] if len(y_points) > 0 else 0)

        try:
            cs = CubicSpline(x_points, y_points, bc_type='natural')
            envelope = cs(np.arange(length))
        except Exception:
            envelope = np.interp(np.arange(length), x_points, y_points)

        return envelope

    def _check_imf(self, signal, upper_env, lower_env):
        mean_env = (upper_env + lower_env) / 2

        if np.std(signal) < 1e-10:
            return True

        sd = np.sum((mean_env ** 2)) / np.sum(signal ** 2 + 1e-10)
        return sd < self.stopping_threshold

    def _is_monotonic(self, signal):
        diff = np.diff(signal)
        return np.all(diff >= 0) or np.all(diff <= 0)


class EEMD:
    """Ensemble Empirical Mode Decomposition"""

    def __init__(self, n_ensembles=50, noise_width=0.05, max_imfs=10):
        self.n_ensembles = n_ensembles
        self.noise_width = noise_width
        self.max_imfs = max_imfs
        self.emd = EMD(max_imfs=max_imfs)

    def __call__(self, signal):
        return self.decompose(signal)

    def decompose(self, signal):
        signal = np.array(signal).flatten().astype(np.float64)
        signal_std = np.std(signal)

        all_imfs = []

        for i in range(self.n_ensembles):
            noise = np.random.randn(len(signal)) * self.noise_width * signal_std
            noisy_signal = signal + noise
            imfs = self.emd.decompose(noisy_signal)
            all_imfs.append(imfs)

        max_n_imfs = max(len(imfs) for imfs in all_imfs)

        averaged_imfs = []
        for i in range(max_n_imfs):
            imf_sum = np.zeros(len(signal))
            count = 0
            for imfs in all_imfs:
                if i < len(imfs):
                    imf_sum += imfs[i]
                    count += 1
            if count > 0:
                averaged_imfs.append(imf_sum / count)

        return np.array(averaged_imfs)


class CEEMDAN(EEMD):
    """CEEMDAN (Simplified Implementation)"""
    pass


# ===========================================
# 2. Echo State Network (ESN)
# ===========================================

class EchoStateNetwork:
    """Echo State Network"""

    def __init__(self, n_inputs, n_outputs, n_reservoir=300,
                 spectral_radius=0.9, sparsity=0.1, noise=0.001,
                 input_scaling=1.0, random_state=42):

        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        self.sparsity = sparsity
        self.noise = noise
        self.input_scaling = input_scaling

        np.random.seed(random_state)
        self._initialize_weights()

        self.W_out = None
        self.last_state = None

    def _initialize_weights(self):
        # Input weights
        self.W_in = (np.random.rand(self.n_reservoir, self.n_inputs + 1) - 0.5) * 2 * self.input_scaling

        # Reservoir weights
        W = np.random.rand(self.n_reservoir, self.n_reservoir) - 0.5
        mask = np.random.rand(self.n_reservoir, self.n_reservoir) < self.sparsity
        W = W * mask

        radius = np.max(np.abs(np.linalg.eigvals(W)))
        if radius > 0:
            self.W_res = W * (self.spectral_radius / radius)
        else:
            self.W_res = W

    def _update_state(self, state, input_pattern):
        input_with_bias = np.concatenate([[1], input_pattern])
        pre_activation = np.dot(self.W_in, input_with_bias) + np.dot(self.W_res, state)
        new_state = np.tanh(pre_activation)
        new_state += self.noise * (np.random.rand(self.n_reservoir) - 0.5)
        return new_state

    def fit(self, inputs, outputs, washout=100, regularization=1e-6):
        inputs = np.atleast_2d(inputs)
        outputs = np.atleast_2d(outputs)

        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)
        if outputs.ndim == 1:
            outputs = outputs.reshape(-1, 1)

        n_samples = len(inputs)
        states = np.zeros((n_samples, self.n_reservoir))
        state = np.zeros(self.n_reservoir)

        for t in range(n_samples):
            state = self._update_state(state, inputs[t])
            states[t] = state

        states_train = states[washout:]
        outputs_train = outputs[washout:]

        extended_states = np.hstack([states_train, inputs[washout:]])

        X = extended_states
        Y = outputs_train

        XTX = np.dot(X.T, X)
        XTY = np.dot(X.T, Y)
        reg_matrix = regularization * np.eye(XTX.shape[0])

        self.W_out = np.linalg.solve(XTX + reg_matrix, XTY)
        self.last_state = states[-1]

        train_pred = np.dot(extended_states, self.W_out)
        return mean_squared_error(outputs_train, train_pred)

    def predict(self, inputs, init_state=None):
        inputs = np.atleast_2d(inputs)
        if inputs.ndim == 1:
            inputs = inputs.reshape(-1, 1)

        n_samples = len(inputs)

        if init_state is None:
            state = self.last_state if self.last_state is not None else np.zeros(self.n_reservoir)
        else:
            state = init_state

        outputs = np.zeros((n_samples, self.n_outputs))

        for t in range(n_samples):
            state = self._update_state(state, inputs[t])
            extended_state = np.concatenate([state, inputs[t]])
            outputs[t] = np.dot(extended_state, self.W_out)

        self.last_state = state
        return outputs


# ===========================================
# 3. EMD-ESN Combined Model
# ===========================================

class EMD_ESN_Model:
    """EMD-ESN Combined Model"""

    def __init__(self, n_reservoir=300, spectral_radius=0.9, sparsity=0.1,
                 noise=0.001, input_scaling=1.0, regularization=1e-6,
                 emd_method='EMD'):

        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        self.sparsity = sparsity
        self.noise = noise
        self.input_scaling = input_scaling
        self.regularization = regularization
        self.emd_method = emd_method

        # Select decomposition method
        if emd_method == 'EMD':
            self.decomposer = EMD()
        elif emd_method == 'EEMD':
            self.decomposer = EEMD(n_ensembles=50)
        elif emd_method == 'CEEMDAN':
            self.decomposer = CEEMDAN(n_ensembles=50)

        self.models = {}
        self.scalers = {}
        self.imfs = None
        self.n_imfs = 0

    def _prepare_data(self, series, lag):
        X, y = [], []
        for i in range(lag, len(series)):
            X.append(series[i - lag:i])
            y.append(series[i])
        return np.array(X), np.array(y)

    def fit(self, signal, train_ratio=0.7, lag=24, washout=100, plot_imfs=True):
        print("\n" + "=" * 60)
        print(f"{self.emd_method}-ESN Model Training")
        print("=" * 60)

        signal = np.array(signal).flatten()

        # EMD decomposition
        print(f"\nStep 1: {self.emd_method} decomposition...")
        self.imfs = self.decomposer(signal)
        self.n_imfs = len(self.imfs)
        print(f"Decomposed into {self.n_imfs} IMF components")

        if plot_imfs:
            self._plot_imfs(signal)

        # Train each IMF's ESN
        print(f"\nStep 2: Training {self.n_imfs} ESN sub-models...")
        print("-" * 60)

        self.lag = lag
        self.test_predictions = {}
        self.test_actuals = {}

        for i in range(self.n_imfs):
            print(f"Training IMF {i + 1}/{self.n_imfs}...", end=" ")

            imf = self.imfs[i]

            # Standardize
            scaler = MinMaxScaler(feature_range=(-1, 1))
            imf_scaled = scaler.fit_transform(imf.reshape(-1, 1)).flatten()
            self.scalers[i] = scaler

            # Prepare data
            X, y = self._prepare_data(imf_scaled, lag)

            train_size = int(len(X) * train_ratio)
            X_train, y_train = X[:train_size], y[:train_size].reshape(-1, 1)
            X_test, y_test = X[train_size:], y[train_size:]

            # Train ESN
            esn = EchoStateNetwork(
                n_inputs=lag,
                n_outputs=1,
                n_reservoir=self.n_reservoir,
                spectral_radius=self.spectral_radius,
                sparsity=self.sparsity,
                noise=self.noise,
                input_scaling=self.input_scaling,
                random_state=42 + i
            )

            train_mse = esn.fit(X_train, y_train, washout=washout,
                                regularization=self.regularization)
            self.models[i] = esn

            # Predict
            pred_scaled = esn.predict(X_test, init_state=np.zeros(self.n_reservoir))
            pred = scaler.inverse_transform(pred_scaled).flatten()
            actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

            self.test_predictions[i] = pred
            self.test_actuals[i] = actual

            rmse = np.sqrt(mean_squared_error(actual, pred))
            print(f"RMSE: {rmse:.4f}")

        print("-" * 60)
        print("Training complete!")
        return self

    def _plot_imfs(self, signal):
        n_show = min(6, self.n_imfs)
        fig, axes = plt.subplots(n_show + 1, 1, figsize=(14, 2.5 * (n_show + 1)))

        axes[0].plot(signal[:1000], 'b', linewidth=0.8)
        axes[0].set_title('Original Signal', fontsize=12)
        axes[0].grid(True, alpha=0.3)

        for i in range(n_show):
            axes[i + 1].plot(self.imfs[i][:1000], 'g', linewidth=0.8)
            axes[i + 1].set_title(f'IMF {i + 1}', fontsize=12)
            axes[i + 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('imfs_plot.png', dpi=300)
        plt.show()

    def evaluate(self):
        min_len = min(len(self.test_predictions[i]) for i in range(self.n_imfs))

        y_pred = np.zeros(min_len)
        y_true = np.zeros(min_len)

        for i in range(self.n_imfs):
            y_pred += self.test_predictions[i][:min_len]
            y_true += self.test_actuals[i][:min_len]

        metrics = {
            'MSE': mean_squared_error(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)
        }

        mask = np.abs(y_true) > 1e-8
        if mask.sum() > 0:
            metrics['MAPE'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

        return y_true, y_pred, metrics

    def plot_results(self, y_true, y_pred, metrics):
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))

        n_plot = min(500, len(y_true))

        axes[0, 0].plot(y_true[:n_plot], label='true', alpha=0.7)
        axes[0, 0].plot(y_pred[:n_plot], label='predict', alpha=0.7)
        axes[0, 0].set_title(f'{self.emd_method}-ESN Prediction Results (RMSE={metrics["RMSE"]:.4f})')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].scatter(y_true, y_pred, alpha=0.5, s=10)
        axes[0, 1].plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        axes[0, 1].set_title(f'R² = {metrics["R2"]:.4f}')
        axes[0, 1].set_xlabel('true')
        axes[0, 1].set_ylabel('predict')
        axes[0, 1].grid(True, alpha=0.3)

        errors = y_true - y_pred
        axes[1, 0].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(x=0, color='r', linestyle='--')
        axes[1, 0].set_title(f'Error Distribution (MAE={metrics["MAE"]:.4f})')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(np.abs(errors[:n_plot]), alpha=0.7)
        axes[1, 1].axhline(y=metrics['MAE'], color='r', linestyle='--', label=f'MAE={metrics["MAE"]:.4f}')
        axes[1, 1].set_title('Absolute Error')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('emd_esn_results.png', dpi=300)
        plt.show()


# ===========================================
# 4. Main Program
# ===========================================

def main():
    # Configuration
    config = {
        'file_path': 'ETT1.csv',
        'n_reservoir': 300,
        'spectral_radius': 0.95,
        'sparsity': 0.1,
        'lag': 24,
        'emd_method': 'EMD'  # 'EMD', 'EEMD', 'CEEMDAN'
    }

    print("=" * 60)
    print("EMD-ESN Wind Power Prediction")
    print("=" * 60)

    # Load data
    df = pd.read_csv(config['file_path'], encoding='gbk')
    print(f"Data shape: {df.shape}")
    print(f"Column names: {df.columns.tolist()}")

    # Get target column
    target_col = df.columns[-1]  # Default to last column
    signal = df[target_col].values.astype(np.float64)
    signal = signal[~np.isnan(signal)]

    print(f"Target column: {target_col}")
    print(f"Signal length: {len(signal)}")

    # Train model
    model = EMD_ESN_Model(
        n_reservoir=config['n_reservoir'],
        spectral_radius=config['spectral_radius'],
        sparsity=config['sparsity'],
        emd_method=config['emd_method']
    )

    model.fit(signal, lag=config['lag'], plot_imfs=True)

    # Evaluate
    y_true, y_pred, metrics = model.evaluate()

    print("\n" + "=" * 60)
    print("Evaluation Results:")
    print("=" * 60)
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")

    # Plot
    model.plot_results(y_true, y_pred, metrics)

    print("\nProgram complete!")
    return model, metrics


if __name__ == "__main__":
    model, metrics = main()