% ESN手动参数调优工具
% 用于测试不同ESN参数组合，为主实验选择最佳基线参数
% 使用与主实验完全相同的数据处理和评估环境
% 文件名: manual_esn_tuning.m

clear; clc; close all;

fprintf('=== ESN手动参数调优工具 ===\n\n');

%% 1. 数据准备（与主实验完全相同）
tic;

% 设置随机种子基准（手动指定，便于并行窗口区分）
base_seed = 1003; % 不同窗口请设置不同数字，例如1001/1002/1003
rng(base_seed, 'twister');

% 噪声设置（鲁棒性实验）
add_noise = true;
snr_db = 20;
noise_seed = 42;
add_outliers = true;
outlier_rate = 0.05;
outlier_scale = 4;
use_clean_target_for_test = true;

% 加载MackeyGlass数据
fprintf('加载和预处理数据...\n');
data_file = 'MackeyGlass_t17.txt';
raw_data = load(data_file);
fprintf('数据长度: %d\n', length(raw_data));
fprintf('原始数据范围: [%.2f, %.2f]\n', min(raw_data), max(raw_data));

% 添加AWGN噪声（可复现）
data_used = raw_data;
if add_noise
    rng_state = rng;
    rng(noise_seed, 'twister');
    noise_method = 'manual';
    if exist('awgn', 'file') == 2
        try
            noisy_data = awgn(raw_data, snr_db, 'measured');
            noise_method = 'awgn';
        catch
            noisy_data = [];
        end
    else
        noisy_data = [];
    end
    if isempty(noisy_data)
        signal_power = mean(raw_data.^2);
        noise_power = signal_power / (10^(snr_db / 10));
        noise = sqrt(noise_power) * randn(size(raw_data));
        noisy_data = raw_data + noise;
        noise_method = 'manual';
    end
    % 添加离群点噪声（可选）
    if add_outliers
        noise_std = std(noisy_data);
        num_outliers = max(1, round(outlier_rate * numel(noisy_data)));
        outlier_idx = randperm(numel(noisy_data), num_outliers);
        outlier_noise = outlier_scale * noise_std * randn(num_outliers, 1);
        noisy_data(outlier_idx) = noisy_data(outlier_idx) + outlier_noise;
        fprintf('已添加离群点: 比例=%.2f%%, 倍数=%.1f\n', outlier_rate * 100, outlier_scale);
    end
    rng(rng_state);
    data_used = noisy_data;
    fprintf('已添加AWGN噪声: SNR=%.1f dB, seed=%d, 方法=%s\n', snr_db, noise_seed, noise_method);
end

% 构建单步预测的输入输出对
delay = 1;  % 时间延迟窗口大小
fprintf('构建输入输出对 (延迟窗口: %d)...\n', delay);

% 预分配内存提高性能
num_samples = length(data_used) - delay;
X = zeros(num_samples, delay);
y = zeros(num_samples, 1);
y_clean = raw_data(delay+1:end);
y_clean = y_clean(:);

for i = 1:num_samples
    X(i, :) = data_used(i:i+delay-1)';      % 输入：前delay个时间步
    y(i, 1) = data_used(i+delay);           % 输出：当前时间步
end

% 数据集划分：60%训练，20%验证，20%测试（与主实验相同）
total_samples = size(X, 1);
train_size = floor(0.6 * total_samples);
val_size = floor(0.2 * total_samples);

X_train = X(1:train_size, :);
y_train = y(1:train_size, :);
X_val = X(train_size+1:train_size+val_size, :);
y_val = y(train_size+1:train_size+val_size, :);
X_test = X(train_size+val_size+1:end, :);
y_test = y(train_size+val_size+1:end, :);
y_test_clean = y_clean(train_size+val_size+1:end, :);

if use_clean_target_for_test
    y_test_eval = y_test_clean;
    fprintf('评估目标: 干净序列 (clean)\n');
else
    y_test_eval = y_test;
    fprintf('评估目标: 含噪序列 (noisy)\n');
end

% 合并训练集和验证集用于最终训练（与主实验相同）
X_train_val = [X_train; X_val];
y_train_val = [y_train; y_val];

fprintf('数据集划分:\n');
fprintf('  训练集: %d 样本\n', size(X_train, 1));
fprintf('  验证集: %d 样本\n', size(X_val, 1));
fprintf('  测试集: %d 样本\n', size(X_test, 1));

%% 2. 参数设置区域 - 在这里修改你想测试的参数
fprintf('\n=== 参数设置区域 ===\n');

% 🔧 手动调整这些参数进行测试（与主实验保持一致）
N_res = 500;           % 储备池大小
spectral_radius = 0.95; % 谱半径
density = 0.05;         % 连接密度

% 固定参数（与主实验保持一致，调整为更保守的设置）
input_scaling = 0.5;   % 输入缩放（恢复标准值）
lambda = 1e-6;         % 正则化参数（减小正则化强度）
warmup = 100;          % 预热期
leaking_rate = 0.8;    % 泄漏率（使用带泄漏的ESN）

fprintf('当前测试参数:\n');
fprintf('  储备池大小 (N_res): %d\n', N_res);
fprintf('  谱半径 (spectral_radius): %.3f\n', spectral_radius);
fprintf('  连接密度 (density): %.3f\n', density);
fprintf('  输入缩放: %.2f\n', input_scaling);
fprintf('  泄漏率: %.2f\n', leaking_rate);
fprintf('  正则化参数: %.1e\n', lambda);

%% 3. 构建ESN参数结构（与主实验相同）
esn_params = struct();
esn_params.N_res = N_res;
esn_params.spectral_radius = spectral_radius;
esn_params.density = density;
esn_params.input_scaling = input_scaling;
esn_params.lambda = lambda;
esn_params.warmup = warmup;
esn_params.leaking_rate = leaking_rate;
esn_params.normalize_data = true;       % 启用数据归一化
esn_params.normalize_output = true;    % 输出不归一化
esn_params.activation_func = @tanh;     % 激活函数
esn_params.rng_seed = 42;               % 固定随机种子

%% 4. 训练和评估ESN
fprintf('\n--- 开始ESN训练和评估 ---\n');

% 使用训练+验证集训练，测试集评估（与主实验相同）
[model, test_pred, train_pred, mse_train, mse_test] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params);

% 直接使用原始数据计算指标（无需反变换）
fprintf('预测结果范围: [%.2f, %.2f]\n', min(test_pred), max(test_pred));
fprintf('真实值范围: [%.2f, %.2f]\n', min(y_test), max(y_test));

% 检查是否有负值预测
neg_count = sum(test_pred < 0);
fprintf('负值预测数量: %d/%d\n', neg_count, length(test_pred));

%% 5. 性能指标计算与结果显示
training_time = toc;

% 直接使用原始数据计算性能指标（与主实验保持一致）
metrics_result = calculate_metrics(y_test_eval, test_pred);

fprintf('\n=================== 性能指标结果 ===================\n');
fprintf('训练耗时: %.2f 秒\n', training_time);

fprintf('\n--- 主要结果 ---\n');
fprintf('  MSE:    %.6f    \n', metrics_result.mse);
fprintf('  RMSE:   %.6f    \n', metrics_result.rmse);
fprintf('  MAE:    %.6f    \n', metrics_result.mae);
fprintf('  MAPE:   %.4f%%  \n', metrics_result.mape);
fprintf('  NRMSE:  %.6f    \n', metrics_result.nrmse);
fprintf('  R²:     %.6f    \n', metrics_result.r2);
fprintf('  相关系数: %.6f   \n', metrics_result.correlation);





