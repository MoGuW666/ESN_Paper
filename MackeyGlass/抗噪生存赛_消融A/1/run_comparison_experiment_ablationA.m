% ESN抗噪鲁棒性对比实验主程序（消融A）
% 对比方法：EO-ESN(MSE) vs EO-ESN(ε-Insensitive)
% 消融A：将 ε 模型的 EO 适应度从 MAE 改为 NRMSE（两边fitness口径一致）
% 目的：验证“fitness不一致”是否影响结论归因
% 数据集：MackeyGlass时间序列单步预测

clear; clc; close all;
fprintf('=== ESN抗噪鲁棒性对比实验 ===\n\n');

%% 1. 实验设置与数据准备
tic;

% 设置随机种子基准（手动指定，便于并行窗口区分）
base_seed = 1001; % 不同窗口请设置不同数字，例如1001/1002/1003
rng(base_seed, 'twister');

% 噪声设置（鲁棒性实验）
add_noise = true;
snr_db = 20;
noise_seed = 42;
add_outliers = true;
outlier_rate = 0.05;
outlier_scale = 4;
use_clean_target_for_test = true;

% 加载Mackey-Glass数据（使用本地生成的 clean CSV）
fprintf('加载和预处理数据...\n');
data_file = 'mackey_glass_clean.csv';
raw_data = readmatrix(data_file);
raw_data = raw_data(:); % 确保为列向量
fprintf('数据长度: %d\n', length(raw_data));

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
num_samples = length(data_used) - delay;
X = zeros(num_samples, delay);
y = zeros(num_samples, 1);
y_clean = raw_data(delay+1:end);
y_clean = y_clean(:);

for i = 1:num_samples
    X(i, :) = data_used(i:i+delay-1)';      % 输入：前delay个时间步
    y(i, 1) = data_used(i+delay);           % 输出：当前时间步
end

% 数据集划分：60%训练，20%验证，20%测试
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

fprintf('数据集划分:\n');
fprintf('  训练集: %d 样本\n', size(X_train, 1));
fprintf('  验证集: %d 样本\n', size(X_val, 1));
fprintf('  测试集: %d 样本\n', size(X_test, 1));

% 合并训练集和验证集用于最终训练
X_train_val = [X_train; X_val];
y_train_val = [y_train; y_val];

%% 2. 优化算法参数设置
% 超参数搜索范围 [N_res, spectral_radius, density]
lb = [50,   0.01,  0.01];  % 下界
ub = [500,  1.0,  0.1];   % 上界
dim = 3;                  % 参数维度
% epsilon-Insensitive 额外参数范围（对数空间）
% [log10(C), log10(epsilon)]
lb_eps = [lb,  -2,  -4];
ub_eps = [ub,   6,  -1];
dim_eps = 5;

% 算法参数
population_size = 20;
max_iterations = 30;
num_runs = 1;  

fprintf('\n优化参数设置:\n');
fprintf('  搜索空间维度: %d\n', dim);
fprintf('  种群大小: %d\n', population_size);
fprintf('  最大迭代数: %d\n', max_iterations);
fprintf('  独立运行次数: %d\n', num_runs);

% 创建适应度函数句柄
fobj_mse = @(params) evaluate_esn_performance(params, X_train_val, y_train_val, 'mse');
fobj_eps = @(params) evaluate_esn_performance(params, X_train_val, y_train_val, 'epsilon', 'nrmse');

%% 3. 运行对比实验
results = struct();
% 预初始化结构体数组 - 只保留EO-ESN(MSE)和EO-ESN(ε-Insensitive)
results.eo_esn = struct('nrmse', cell(1, num_runs), 'mape', cell(1, num_runs), ...
                        'rmse', cell(1, num_runs), 'mae', cell(1, num_runs), ...
                        'mse', cell(1, num_runs), ...
                        'r2', cell(1, num_runs), 'params', cell(1, num_runs), ...
                        'fitness', cell(1, num_runs), 'convergence', cell(1, num_runs));
results.eo_esn_eps = struct('nrmse', cell(1, num_runs), 'mape', cell(1, num_runs), ...
                            'rmse', cell(1, num_runs), 'mae', cell(1, num_runs), ...
                            'mse', cell(1, num_runs), ...
                            'r2', cell(1, num_runs), 'params', cell(1, num_runs), ...
                            'fitness', cell(1, num_runs), 'convergence', cell(1, num_runs), ...
                            'params_log', cell(1, num_runs));

% 3.1 EO-ESN (MSE) - 作为基准（上一轮算法争霸赛的冠军）
fprintf('\n--- 运行EO-ESN (MSE) (%d次独立运行) ---\n', num_runs);
for run = 1:num_runs
    fprintf('EO-ESN 运行 %d/%d... ', run, num_runs);
    % EO优化
    [conv_curve, best_params_eo, best_fitness_eo, ~, ~] = EO_modified(population_size, max_iterations, lb, ub, dim, fobj_mse, 1);
    % 使用获得的最优参数
    esn_params_eo = struct();
    esn_params_eo.N_res = round(best_params_eo(1));
    esn_params_eo.spectral_radius = best_params_eo(2);
    esn_params_eo.density = best_params_eo(3);
    esn_params_eo.input_scaling = 0.5;  
    esn_params_eo.lambda = 1e-6;
    esn_params_eo.warmup = 100;
    esn_params_eo.leaking_rate = 0.8;   
    esn_params_eo.normalize_data = true;
    esn_params_eo.normalize_output = true;
    esn_params_eo.activation_func = @tanh;
    esn_params_eo.rng_seed = 42;
    esn_params_eo.readout_loss = 'mse';
    esn_params_eo.use_bias = false;
    esn_params_eo.fitrlinear_standardize = false;
    
    [~, eo_pred, ~, ~, ~] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params_eo);
    eo_metrics = calculate_metrics(y_test_eval, eo_pred);
    results.eo_esn(run).nrmse = eo_metrics.nrmse;
    results.eo_esn(run).mape = eo_metrics.mape;
    results.eo_esn(run).rmse = eo_metrics.rmse;
    results.eo_esn(run).mae = eo_metrics.mae;
    results.eo_esn(run).mse = eo_metrics.mse;
    results.eo_esn(run).r2 = eo_metrics.r2;
    results.eo_esn(run).params = best_params_eo;
    results.eo_esn(run).fitness = best_fitness_eo;
    results.eo_esn(run).convergence = conv_curve;
    
    % 输出每次运行的最优参数和评估结果
    fprintf('完成！\n');
    fprintf('    最优参数: [N_res=%.0f, spectral_radius=%.4f, density=%.4f]\n', ...
        results.eo_esn(run).params(1), results.eo_esn(run).params(2), results.eo_esn(run).params(3));
    fprintf('    评估结果: MSE=%.2e, MAE=%.2e, RMSE=%.2e, NRMSE=%.2e, MAPE=%.4f%%\n', ...
        results.eo_esn(run).mse, results.eo_esn(run).mae, results.eo_esn(run).rmse, ...
        results.eo_esn(run).nrmse, results.eo_esn(run).mape);
    fprintf('    优化适应度: %.6f\n', results.eo_esn(run).fitness);
end

fprintf('\nEO-ESN 所有运行完成！\n');
fprintf('=================================================\n');

% 3.2 EO-ESN (epsilon-Insensitive) - 鲁棒损失函数（主角）
fprintf('\n--- 运行EO-ESN (epsilon-Insensitive, %d次独立运行) ---\n', num_runs);
for run = 1:num_runs
    fprintf('EO-ESN(eps) 运行 %d/%d... ', run, num_runs);
    % EO优化
    [conv_curve_eps, best_params_eps, best_fitness_eps, ~, ~] = EO_modified(population_size, max_iterations, lb_eps, ub_eps, dim_eps, fobj_eps, 1);

    % 解析优化结果（对数空间还原）
    N_res_eps = round(best_params_eps(1));
    spectral_radius_eps = best_params_eps(2);
    density_eps = best_params_eps(3);
    svm_C = 10.^best_params_eps(4);
    svm_epsilon = 10.^best_params_eps(5);

    % 使用获得的最优参数
    esn_params_eps = struct();
    esn_params_eps.N_res = N_res_eps;
    esn_params_eps.spectral_radius = spectral_radius_eps;
    esn_params_eps.density = density_eps;
    esn_params_eps.input_scaling = 0.5;  
    esn_params_eps.lambda = 1e-6;
    esn_params_eps.warmup = 100;
    esn_params_eps.leaking_rate = 0.8;   
    esn_params_eps.normalize_data = true;
    esn_params_eps.normalize_output = true;
    esn_params_eps.activation_func = @tanh;
    esn_params_eps.rng_seed = 42;
    esn_params_eps.readout_loss = 'epsilon';
    esn_params_eps.use_bias = false;
    esn_params_eps.fitrlinear_standardize = false;
    esn_params_eps.svm_C = svm_C;
    esn_params_eps.svm_epsilon = svm_epsilon;
    
    [~, eps_pred, ~, ~, ~] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params_eps);
    eps_metrics = calculate_metrics(y_test_eval, eps_pred);
    results.eo_esn_eps(run).nrmse = eps_metrics.nrmse;
    results.eo_esn_eps(run).mape = eps_metrics.mape;
    results.eo_esn_eps(run).rmse = eps_metrics.rmse;
    results.eo_esn_eps(run).mae = eps_metrics.mae;
    results.eo_esn_eps(run).mse = eps_metrics.mse;
    results.eo_esn_eps(run).r2 = eps_metrics.r2;
    results.eo_esn_eps(run).params = [N_res_eps, spectral_radius_eps, density_eps, svm_C, svm_epsilon];
    results.eo_esn_eps(run).params_log = best_params_eps;
    results.eo_esn_eps(run).fitness = best_fitness_eps;
    results.eo_esn_eps(run).convergence = conv_curve_eps;

    % 输出每次运行的最优参数和评估结果
    fprintf('完成！\n');
    fprintf('    最优参数: [N_res=%d, spectral_radius=%.4f, density=%.4f, C=%.4g, epsilon=%.4g]\n', ...
        N_res_eps, spectral_radius_eps, density_eps, svm_C, svm_epsilon);
    fprintf('    评估结果: MSE=%.2e, MAE=%.2e, RMSE=%.2e, NRMSE=%.2e, MAPE=%.4f%%\n', ...
        results.eo_esn_eps(run).mse, results.eo_esn_eps(run).mae, results.eo_esn_eps(run).rmse, ...
        results.eo_esn_eps(run).nrmse, results.eo_esn_eps(run).mape);
    fprintf('    优化适应度: %.6f\n', results.eo_esn_eps(run).fitness);
end

fprintf('\nEO-ESN(epsilon) 所有运行完成！\n');
fprintf('=================================================\n');

%% 4. 结果分析与展示
total_time = toc;
fprintf('\n=== 抗噪鲁棒性实验结果汇总 ===\n');
fprintf('总耗时: %.2f 分钟\n', total_time/60);
fprintf('实验环境: SNR=%ddB + %.1f%%离群点\n', snr_db, outlier_rate*100);
fprintf('消融A设置: ε模型fitness=NRMSE（与MSE模型一致）\n');

% 计算统计量 - 只有EO-ESN(MSE)和EO-ESN(ε)
eo_rmse = [results.eo_esn.rmse];
eo_mae = [results.eo_esn.mae];
eo_mape = [results.eo_esn.mape];
eo_nrmse = [results.eo_esn.nrmse];
eo_mse = [results.eo_esn.mse];

eps_rmse = [results.eo_esn_eps.rmse];
eps_mae = [results.eo_esn_eps.mae];
eps_mape = [results.eo_esn_eps.mape];
eps_nrmse = [results.eo_esn_eps.nrmse];
eps_mse = [results.eo_esn_eps.mse];

% 提取R²统计量
eo_r2 = [results.eo_esn.r2];
eps_r2 = [results.eo_esn_eps.r2];

% 显示详细性能对比
fprintf('\n=================== 鲁棒性对比（MSE vs ε-Insensitive）===================\n');

fprintf('\n1. 均方误差 (MSE) - 基于干净真值评估:\n');
fprintf('  EO-ESN (MSE):           %.2e ± %.2e\n', mean(eo_mse), std(eo_mse));
fprintf('  EO-ESN (ε-Insensitive): %.2e ± %.2e\n', mean(eps_mse), std(eps_mse));

fprintf('\n2. 平均绝对误差 (MAE):\n');
fprintf('  EO-ESN (MSE):           %.2e ± %.2e\n', mean(eo_mae), std(eo_mae));
fprintf('  EO-ESN (ε-Insensitive): %.2e ± %.2e\n', mean(eps_mae), std(eps_mae));

fprintf('\n3. 平均绝对百分比误差 (MAPE %%):\n');
fprintf('  EO-ESN (MSE):           %.4f%% ± %.4f%%\n', mean(eo_mape), std(eo_mape));
fprintf('  EO-ESN (ε-Insensitive): %.4f%% ± %.4f%%\n', mean(eps_mape), std(eps_mape));

fprintf('\n4. 均方根误差 (RMSE):\n');
fprintf('  EO-ESN (MSE):           %.2e ± %.2e\n', mean(eo_rmse), std(eo_rmse));
fprintf('  EO-ESN (ε-Insensitive): %.2e ± %.2e\n', mean(eps_rmse), std(eps_rmse));

fprintf('\n5. 标准化均方根误差 (NRMSE):\n');
fprintf('  EO-ESN (MSE):           %.2e ± %.2e\n', mean(eo_nrmse), std(eo_nrmse));
fprintf('  EO-ESN (ε-Insensitive): %.2e ± %.2e\n', mean(eps_nrmse), std(eps_nrmse));

fprintf('\n6. 决定系数 (R²):\n');
fprintf('  EO-ESN (MSE):           %.6f ± %.6f\n', mean(eo_r2), std(eo_r2));
fprintf('  EO-ESN (ε-Insensitive): %.6f ± %.6f\n', mean(eps_r2), std(eps_r2));

fprintf('\n7. 鲁棒性改进分析:\n');
% 计算ε-Insensitive相对于MSE的改进
relative_improve_rmse = (mean(eo_rmse) - mean(eps_rmse)) / mean(eo_rmse) * 100;
relative_improve_nrmse = (mean(eo_nrmse) - mean(eps_nrmse)) / mean(eo_nrmse) * 100;
relative_improve_mape = (mean(eo_mape) - mean(eps_mape)) / mean(eo_mape) * 100;
fprintf('  ε-Insensitive vs MSE (RMSE改进):  %.2f%%\n', relative_improve_rmse);
fprintf('  ε-Insensitive vs MSE (NRMSE改进): %.2f%%\n', relative_improve_nrmse);
fprintf('  ε-Insensitive vs MSE (MAPE改进):  %.2f%%\n', relative_improve_mape);

fprintf('\n=================================================\n');


%% 5. 可视化

%% 图表1：鲁棒性对比条形图（MSE vs ε-Insensitive）
fprintf('\n正在生成图表1：鲁棒性对比条形图...\n');
fig1 = figure('Position', [100, 100, 800, 600], 'Name', '鲁棒性对比分析');

% 准备数据 - 只有两种方法
methods = {'EO-ESN (MSE)', 'EO-ESN (\epsilon-Insensitive)'};
nrmse_means = [mean(eo_nrmse), mean(eps_nrmse)];
nrmse_stds = [std(eo_nrmse), std(eps_nrmse)];

% 绘制条形图
bar_handles = bar(1:2, nrmse_means, 'FaceColor', 'flat');
bar_handles.CData(1,:) = [1.0 0.4 0.2];  % EO-ESN(MSE) - 橙红色
bar_handles.CData(2,:) = [0.2 0.8 0.4];  % EO-ESN(ε) - 绿色
hold on;

% 添加误差棒
errorbar(1:2, nrmse_means, nrmse_stds, ...
         'k', 'LineStyle', 'none', 'LineWidth', 1.5, 'CapSize', 8);

% 在条形图顶部添加数值标注
for i = 1:2
    text(i, nrmse_means(i) + nrmse_stds(i) + 0.001, ...
         sprintf('%.6f±%.6f', nrmse_means(i), nrmse_stds(i)), ...
         'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');
end

% 图表优化
set(gca, 'XTickLabel', methods, 'FontSize', 11);
ylabel('标准化均方根误差 (NRMSE)', 'FontSize', 12);
title(sprintf('抗噪鲁棒性对比 (SNR=%ddB + %.1f%%离群点)', snr_db, outlier_rate*100), ...
      'FontSize', 14, 'FontWeight', 'bold');
grid on; grid minor;
ylim([0, max(nrmse_means + nrmse_stds) * 1.3]);
hold off;

%% 图表2：参数对比分析（三个子图）
fprintf('正在生成图表2：参数对比分析...\n');
fig2 = figure('Position', [150, 150, 1000, 400], 'Name', '参数对比分析');

% 提取所有参数数据 - 只有两种方法
eo_params = reshape([results.eo_esn.params], 3, num_runs)';  % num_runs x 3矩阵
eps_params = reshape([results.eo_esn_eps.params], 5, num_runs)';  % num_runs x 5矩阵
% 对N_res参数取整
eo_params(:,1) = round(eo_params(:,1));
eps_params(:,1) = round(eps_params(:,1));
param_names = {'储备池大小 (N_{res})', '谱半径 (Spectral Radius)', '连接密度 (Density)'};

for param_idx = 1:3
    subplot(1, 3, param_idx);
    % 准备每个参数的数据
    eo_param_mean = mean(eo_params(:, param_idx));
    eps_param_mean = mean(eps_params(:, param_idx));
    eo_param_std = std(eo_params(:, param_idx));
    eps_param_std = std(eps_params(:, param_idx));
    param_means = [eo_param_mean, eps_param_mean];
    param_stds = [eo_param_std, eps_param_std];
    % 绘制条形图
    bar_h = bar(1:2, param_means, 'FaceColor', 'flat');
    bar_h.CData(1,:) = [1.0 0.4 0.2];  % EO-ESN(MSE) - 橙红色
    bar_h.CData(2,:) = [0.2 0.8 0.4];  % EO-ESN(ε) - 绿色
    hold on;
    % 添加误差棒
    errorbar(1:2, param_means, param_stds, ...
             'k', 'LineStyle', 'none', 'LineWidth', 1.2, 'CapSize', 6);
    % 添加数值标注
    for i = 1:2
        y_offset = max(param_means) * 0.08;
        text(i, param_means(i) + param_stds(i) + y_offset, ...
             sprintf('%.3f±%.3f', param_means(i), param_stds(i)), ...
             'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
    end
    % 图表优化
    set(gca, 'XTickLabel', methods, 'FontSize', 9);
    ylabel(param_names{param_idx}, 'FontSize', 11);
    title(param_names{param_idx}, 'FontSize', 12);
    grid on; grid minor;
    hold off;
end

% 添加整体标题
sgtitle('优化后的ESN参数对比', 'FontSize', 14, 'FontWeight', 'bold');

%% 图表3：两种方法的收敛曲线对比
fprintf('正在生成图表3：收敛曲线对比分析...\n');
fig3 = figure('Position', [200, 200, 800, 600], 'Name', '收敛曲线对比');

% 检查收敛曲线数据是否可用
has_eo_conv = isfield(results.eo_esn, 'convergence') && ~isempty(results.eo_esn(1).convergence);
has_eps_conv = isfield(results.eo_esn_eps, 'convergence') && ~isempty(results.eo_esn_eps(1).convergence);

if has_eo_conv && has_eps_conv
    % 计算EO-ESN(MSE)的平均收敛曲线
    max_iter_eo = length(results.eo_esn(1).convergence);
    convergence_eo = zeros(num_runs, max_iter_eo);
    for run = 1:num_runs
        if ~isempty(results.eo_esn(run).convergence)
            convergence_eo(run, :) = results.eo_esn(run).convergence;
        end
    end
    mean_conv_eo = mean(convergence_eo, 1);

    % 计算EO-ESN(ε)的平均收敛曲线
    max_iter_eps = length(results.eo_esn_eps(1).convergence);
    convergence_eps = zeros(num_runs, max_iter_eps);
    for run = 1:num_runs
        if ~isempty(results.eo_esn_eps(run).convergence)
            convergence_eps(run, :) = results.eo_esn_eps(run).convergence;
        end
    end
    mean_conv_eps = mean(convergence_eps, 1);

    % 绘制两条收敛曲线
    plot(1:max_iter_eo, mean_conv_eo, 'r-', 'LineWidth', 2.5, 'DisplayName', 'EO-ESN (MSE)');
    hold on;
    plot(1:max_iter_eps, mean_conv_eps, 'g-', 'LineWidth', 2.5, 'DisplayName', 'EO-ESN (\epsilon-Insensitive)');
    hold off;

    % 图表优化
    xlabel('迭代次数', 'FontSize', 12);
    ylabel('适应度值', 'FontSize', 12);
    title('EO算法收敛曲线对比', 'FontSize', 14, 'FontWeight', 'bold');
    legend('Location', 'northeast', 'FontSize', 11);
    grid on; grid minor;
else
    text(0.5, 0.5, '收敛曲线数据不可用', 'HorizontalAlignment', 'center', ...
         'FontSize', 14, 'Color', 'red');
    title('收敛曲线对比', 'FontSize', 14);
    set(gca, 'XLim', [0 1], 'YLim', [0 1]);
end

fprintf('所有图表生成完成！\n');

%% 保存图表
fprintf('\n正在保存图表...\n');
% 保存图表1：鲁棒性对比分析
figure(fig1);
print(fig1, '图表1_鲁棒性对比分析_ablationA', '-dpng', '-r300');
fprintf('  图表1已保存: 图表1_鲁棒性对比分析_ablationA.png\n');
% 保存图表2：参数对比分析
figure(fig2);
print(fig2, '图表2_参数对比分析_ablationA', '-dpng', '-r300');
fprintf('  图表2已保存: 图表2_参数对比分析_ablationA.png\n');
% 保存图表3：收敛曲线对比
figure(fig3);
print(fig3, '图表3_收敛曲线对比_ablationA', '-dpng', '-r300');
fprintf('  图表3已保存: 图表3_收敛曲线对比_ablationA.png\n');

fprintf('所有图表保存完成！\n');
% 保存结果
save('esn_robustness_results_ablationA.mat', 'results', 'X_test', 'y_test', 'y_test_clean', 'y_test_eval', ...
     'lb', 'ub', 'lb_eps', 'ub_eps', 'population_size', 'max_iterations', 'num_runs', ...
     'snr_db', 'outlier_rate', 'outlier_scale');
fprintf('\n抗噪鲁棒性实验完成！\n');
fprintf('  数据结果已保存到: esn_robustness_results_ablationA.mat\n');
fprintf('  图表文件已保存到当前目录\n');
