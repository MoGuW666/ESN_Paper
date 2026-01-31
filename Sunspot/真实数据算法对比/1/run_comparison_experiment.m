% ESN超参数优化对比实验主程序
% 对比方法：标准ESN vs ESN-GA vs EO-ESN
% 数据集：Monthly Sunspot单步预测

clear; clc; close all;
fprintf('=== ESN超参数优化对比实验 ===\n\n');

% 设置随机种子基准（手动指定，便于并行窗口区分）
base_seed = 1001; % 不同窗口请设置不同数字，例如1001/1002/1003
rng(base_seed);

%% 1. 实验设置与数据准备
tic;

% 加载Monthly Sunspot数据
fprintf('加载和预处理数据...\n');
data_file = 'Monthly_Sunspot.txt';
% 读取CSV格式数据，提取数值列
fid = fopen(data_file, 'r');
data_cell = textscan(fid, '%q%f', 'Delimiter', ',');
fclose(fid);
raw_data = data_cell{2};  % 提取数值列
fprintf('数据长度: %d\n', length(raw_data));

% 构建单步预测的输入输出对
delay = 1;  % 时间延迟窗口大小
fprintf('构建输入输出对 (延迟窗口: %d)...\n', delay);
num_samples = length(raw_data) - delay;
X = zeros(num_samples, delay);
y = zeros(num_samples, 1);

for i = 1:num_samples
    X(i, :) = raw_data(i:i+delay-1)';      % 输入：前delay个时间步
    y(i, 1) = raw_data(i+delay);           % 输出：当前时间步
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

fprintf('数据集划分:\n');
fprintf('  训练集: %d 样本\n', size(X_train, 1));
fprintf('  验证集: %d 样本\n', size(X_val, 1));
fprintf('  测试集: %d 样本\n', size(X_test, 1));

% 合并训练集和验证集用于最终训练
X_train_val = [X_train; X_val];
y_train_val = [y_train; y_val];

% 定义归一化参数（与文献保持一致的[0,1]尺度）
data_min = 0;      % 太阳黑子数据最小值
data_max = 253.8;  % 太阳黑子数据最大值

%% 2. 优化算法参数设置
% 超参数搜索范围 [N_res, spectral_radius, density]
lb = [50,   0.01,  0.01];  % 下界
ub = [500,  1.0,  0.1];   % 上界
dim = 3;                  % 参数维度

% 算法参数0
population_size = 80;
max_iterations = 50;
num_runs = 1;  

% 每个run对应一个ESN随机种子（用于方案B的run级随机性）
run_seeds = base_seed + (0:num_runs-1);

fprintf('\n优化参数设置:\n');
fprintf('  搜索空间维度: %d\n', dim);
fprintf('  种群大小: %d\n', population_size);
fprintf('  最大迭代数: %d\n', max_iterations);
fprintf('  独立运行次数: %d\n', num_runs);

% 创建适应度函数句柄（与最终评估一致的[0,1]归一化尺度）
fobj = @(params, esn_seed) evaluate_esn_performance(params, X_train_val, y_train_val, data_min, data_max, esn_seed);

%% 3. 运行对比实验
results = struct();
% 预初始化结构体数组
results.standard_esn = struct('nrmse', cell(1, num_runs), 'mape', cell(1, num_runs), ...
                              'rmse', cell(1, num_runs), 'mae', cell(1, num_runs), ...
                              'mse', cell(1, num_runs), ...
                              'r2', cell(1, num_runs), 'params', cell(1, num_runs));
results.esn_ga = struct('nrmse', cell(1, num_runs), 'mape', cell(1, num_runs), ...
                        'rmse', cell(1, num_runs), 'mae', cell(1, num_runs), ...
                        'mse', cell(1, num_runs), ...
                        'r2', cell(1, num_runs), 'params', cell(1, num_runs), ...
                        'fitness', cell(1, num_runs));
results.eo_esn = struct('nrmse', cell(1, num_runs), 'mape', cell(1, num_runs), ...
                        'rmse', cell(1, num_runs), 'mae', cell(1, num_runs), ...
                        'mse', cell(1, num_runs), ...
                        'r2', cell(1, num_runs), 'params', cell(1, num_runs), ...
                        'fitness', cell(1, num_runs), 'convergence', cell(1, num_runs));

% 3.1 标准ESN（手动调参）
fprintf('\n--- 运行标准ESN ---\n');
manual_params = [450, 0.4, 0.05];  
esn_params.N_res = manual_params(1);
esn_params.spectral_radius = manual_params(2);
esn_params.density = manual_params(3);
esn_params.input_scaling = 0.5;  
esn_params.lambda = 1e-6;
esn_params.warmup = 100;
esn_params.leaking_rate = 0.8;    
esn_params.normalize_data = true;
esn_params.normalize_output = true;
esn_params.activation_func = @tanh;

% 在归一化尺度[0,1]上计算指标（与文献一致）
y_test_norm = (y_test - data_min) / (data_max - data_min);

for run = 1:num_runs
    current_seed = run_seeds(run);
    esn_params.rng_seed = current_seed;
    [~, std_pred, ~, ~, ~] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params);
    std_pred_norm = (std_pred - data_min) / (data_max - data_min);
    std_metrics = calculate_metrics(y_test_norm, std_pred_norm);
    results.standard_esn(run).nrmse = std_metrics.nrmse;
    results.standard_esn(run).mape = std_metrics.mape;
    results.standard_esn(run).rmse = std_metrics.rmse;
    results.standard_esn(run).mae = std_metrics.mae;
    results.standard_esn(run).mse = std_metrics.mse;
    results.standard_esn(run).r2 = std_metrics.r2;
    results.standard_esn(run).params = manual_params;
end

std_rmse = [results.standard_esn.rmse];
std_mae = [results.standard_esn.mae];
std_mape = [results.standard_esn.mape];
std_nrmse = [results.standard_esn.nrmse];
std_mse = [results.standard_esn.mse];
std_r2 = [results.standard_esn.r2];

fprintf('标准ESN结果（归一化尺度）:\n');
fprintf('  MSE: %.4f ± %.2e, MAE: %.4f ± %.2e, RMSE: %.4f ± %.2e\n', ...
    mean(std_mse), std(std_mse), mean(std_mae), std(std_mae), mean(std_rmse), std(std_rmse));
fprintf('  NRMSE: %.6f ± %.2e, MAPE: %.4f%% ± %.4f, R2: %.6f ± %.2e\n', ...
    mean(std_nrmse), std(std_nrmse), mean(std_mape), std(std_mape), mean(std_r2), std(std_r2));

% 3.2 ESN-GA
fprintf('\n--- 运行ESN-GA (%d次独立运行) ---\n', num_runs);
ga_options = optimoptions(@ga, 'PopulationSize', population_size, ...
                          'MaxGenerations', max_iterations, ...
                          'Display', 'off', ...
                          'UseParallel', false, ...
                          'PlotFcn', @gaplotbestf); 

for run = 1:num_runs
    current_seed = run_seeds(run);
    rng(base_seed + run - 1);
    fprintf('ESN-GA 运行 %d/%d... ', run, num_runs);
    % GA优化
    fobj_run = @(params) fobj(params, current_seed);
    [best_params_ga, best_fitness_ga] = ga(fobj_run, dim, [], [], [], [], lb, ub, [], ga_options);
    % 在测试集上最终评估
    esn_params_ga = struct();
    esn_params_ga.N_res = round(best_params_ga(1));
    esn_params_ga.spectral_radius = best_params_ga(2);
    esn_params_ga.density = best_params_ga(3);
    esn_params_ga.input_scaling = 0.5; 
    esn_params_ga.lambda = 1e-6;
    esn_params_ga.warmup = 100;
    esn_params_ga.leaking_rate = 0.8;   
    esn_params_ga.normalize_data = true;
    esn_params_ga.normalize_output = true;
    esn_params_ga.activation_func = @tanh;
    esn_params_ga.rng_seed = current_seed;
    
    [~, ga_pred, ~, ~, ~] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params_ga);
    % 在归一化尺度[0,1]上计算指标（与文献一致）
    ga_pred_norm = (ga_pred - data_min) / (data_max - data_min);
    ga_metrics = calculate_metrics(y_test_norm, ga_pred_norm);
    results.esn_ga(run).nrmse = ga_metrics.nrmse;
    results.esn_ga(run).mape = ga_metrics.mape;
    results.esn_ga(run).rmse = ga_metrics.rmse;
    results.esn_ga(run).mae = ga_metrics.mae;
    results.esn_ga(run).mse = ga_metrics.mse;
    results.esn_ga(run).r2 = ga_metrics.r2;
    results.esn_ga(run).params = best_params_ga;
    results.esn_ga(run).fitness = best_fitness_ga;
    
    % 输出每次运行的最优参数和评估结果
    fprintf('完成！\n');
    fprintf('    最优参数: [N_res=%.0f, spectral_radius=%.4f, density=%.4f]\n', ...
        results.esn_ga(run).params(1), results.esn_ga(run).params(2), results.esn_ga(run).params(3));
    fprintf('    归一化尺度评估: MSE=%.4f, MAE=%.4f, RMSE=%.4f, NRMSE=%.6f, MAPE=%.4f%%, R2=%.6f\n', ...
        results.esn_ga(run).mse, results.esn_ga(run).mae, results.esn_ga(run).rmse, ...
        results.esn_ga(run).nrmse, results.esn_ga(run).mape, results.esn_ga(run).r2);
    fprintf('    优化适应度: %.6f\n', results.esn_ga(run).fitness);
end

fprintf('\nESN-GA 所有运行完成！\n');
fprintf('=================================================\n');

% 3.3 EO-ESN  
fprintf('\n--- 运行EO-ESN (%d次独立运行) ---\n', num_runs);
for run = 1:num_runs
    current_seed = run_seeds(run);
    rng(base_seed + run - 1);
    fprintf('EO-ESN 运行 %d/%d... ', run, num_runs);
    % EO优化
    fobj_run = @(params) fobj(params, current_seed);
    [conv_curve, best_params_eo, best_fitness_eo, ~, ~] = EO_modified(population_size, max_iterations, lb, ub, dim, fobj_run, 1);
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
    esn_params_eo.rng_seed = current_seed;
    
    [~, eo_pred, ~, ~, ~] = original_ESN(X_train_val, y_train_val, X_test, y_test, esn_params_eo);
    % 在归一化尺度[0,1]上计算指标（与文献一致）
    eo_pred_norm = (eo_pred - data_min) / (data_max - data_min);
    eo_metrics = calculate_metrics(y_test_norm, eo_pred_norm);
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
    fprintf('    归一化尺度评估: MSE=%.4f, MAE=%.4f, RMSE=%.4f, NRMSE=%.6f, MAPE=%.4f%%, R2=%.6f\n', ...
        results.eo_esn(run).mse, results.eo_esn(run).mae, results.eo_esn(run).rmse, ...
        results.eo_esn(run).nrmse, results.eo_esn(run).mape, results.eo_esn(run).r2);
    fprintf('    优化适应度: %.6f\n', results.eo_esn(run).fitness);
end

fprintf('\nEO-ESN 所有运行完成！\n');
fprintf('=================================================\n');

%% 4. 结果分析与展示
total_time = toc;
fprintf('\n=== 实验结果汇总 ===\n');
fprintf('总耗时: %.2f 分钟\n', total_time/60);

% 计算统计量
std_rmse = [results.standard_esn.rmse];
std_mae = [results.standard_esn.mae];
std_mape = [results.standard_esn.mape];
std_nrmse = [results.standard_esn.nrmse];
std_mse = [results.standard_esn.mse];
std_r2 = [results.standard_esn.r2];

ga_rmse = [results.esn_ga.rmse];
ga_mae = [results.esn_ga.mae];
ga_mape = [results.esn_ga.mape];
ga_nrmse = [results.esn_ga.nrmse];
ga_mse = [results.esn_ga.mse];
ga_r2 = [results.esn_ga.r2];

eo_rmse = [results.eo_esn.rmse];
eo_mae = [results.eo_esn.mae];
eo_mape = [results.eo_esn.mape];
eo_nrmse = [results.eo_esn.nrmse];
eo_mse = [results.eo_esn.mse];
eo_r2 = [results.eo_esn.r2];

% 显示详细性能对比（归一化尺度[0,1]，与文献一致）
fprintf('\n=================== 详细性能对比（归一化尺度）===================\n');

fprintf('\n1. 均方误差 (MSE):\n');
fprintf('  标准ESN:    %.4f ± %.2e \n', mean(std_mse), std(std_mse));
fprintf('  ESN-GA:     %.4f ± %.2e \n', mean(ga_mse), std(ga_mse));
fprintf('  EO-ESN:     %.4f ± %.2e \n', mean(eo_mse), std(eo_mse));

fprintf('\n2. 平均绝对误差 (MAE):\n');
fprintf('  标准ESN:    %.4f ± %.2e (平均 ± 标准差)\n', mean(std_mae), std(std_mae));
fprintf('  ESN-GA:     %.4f ± %.2e (平均 ± 标准差)\n', mean(ga_mae), std(ga_mae));
fprintf('  EO-ESN:     %.4f ± %.2e (平均 ± 标准差)\n', mean(eo_mae), std(eo_mae));

fprintf('\n3. 平均绝对百分比误差 (MAPE %%):\n');
fprintf('  标准ESN:    %.4f ± %.4f (平均 ± 标准差)\n', mean(std_mape), std(std_mape));
fprintf('  ESN-GA:     %.4f ± %.4f (平均 ± 标准差)\n', mean(ga_mape), std(ga_mape));
fprintf('  EO-ESN:     %.4f ± %.4f (平均 ± 标准差)\n', mean(eo_mape), std(eo_mape));

fprintf('\n4. 标准化均方根误差 (NRMSE):\n');
fprintf('  标准ESN:    %.6f ± %.2e (平均 ± 标准差)\n', mean(std_nrmse), std(std_nrmse));
fprintf('  ESN-GA:     %.6f ± %.2e (平均 ± 标准差)\n', mean(ga_nrmse), std(ga_nrmse));
fprintf('  EO-ESN:     %.6f ± %.2e (平均 ± 标准差)\n', mean(eo_nrmse), std(eo_nrmse));

fprintf('\n5. 决定系数 (R²):\n');
fprintf('  标准ESN:    %.6f ± %.2e (平均 ± 标准差)\n', mean(std_r2), std(std_r2));
fprintf('  ESN-GA:     %.6f ± %.2e (平均 ± 标准差)\n', mean(ga_r2), std(ga_r2));
fprintf('  EO-ESN:     %.6f ± %.2e (平均 ± 标准差)\n', mean(eo_r2), std(eo_r2));

%% 5. 可视化

%% 图表1：性能对比条形图（带误差棒）
fprintf('\n正在生成图表1：性能对比条形图...\n');
fig1 = figure('Position', [100, 100, 800, 600], 'Name', '性能对比分析');

% 准备数据
methods = {'标准ESN', 'ESN-GA', 'EO-ESN'};
nrmse_means = [mean(std_nrmse), mean(ga_nrmse), mean(eo_nrmse)];
nrmse_stds = [std(std_nrmse), std(ga_nrmse), std(eo_nrmse)]; 

% 绘制条形图
bar_handles = bar(1:3, nrmse_means, 'FaceColor', 'flat');
bar_handles.CData(1,:) = [0.8 0.8 0.8];  % 标准ESN - 灰色
bar_handles.CData(2,:) = [0.2 0.6 1.0];  % ESN-GA - 蓝色
bar_handles.CData(3,:) = [1.0 0.4 0.2];  % EO-ESN - 橙红色
hold on;

% 为所有方法添加误差棒
errorbar([1, 2, 3], nrmse_means, nrmse_stds, ...
         'k', 'LineStyle', 'none', 'LineWidth', 1.5, 'CapSize', 8);

% 在条形图顶部添加数值标注
for i = 1:3
    if nrmse_stds(i) > 0
        text(i, nrmse_means(i) + nrmse_stds(i) + 0.0002, ...
             sprintf('%.6f±%.6f', nrmse_means(i), nrmse_stds(i)), ...
             'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    else
        text(i, nrmse_means(i) + 0.0002, sprintf('%.6f', nrmse_means(i)), ...
             'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
    end
end

% 图表优化
set(gca, 'XTickLabel', methods);
ylabel('标准化均方根误差 (NRMSE)', 'FontSize', 12);
title('ESN方法性能对比分析', 'FontSize', 14, 'FontWeight', 'bold');
grid on; grid minor;
ylim([0, max(nrmse_means + nrmse_stds) * 1.2]);
hold off;

%% 图表2：参数对比分析（三个子图）
fprintf('正在生成图表2：参数对比分析...\n');
fig2 = figure('Position', [150, 150, 1200, 400], 'Name', '参数对比分析');

% 提取所有参数数据
ga_params = reshape([results.esn_ga.params], 3, num_runs)';  % 5x3矩阵
eo_params = reshape([results.eo_esn.params], 3, num_runs)';  % 5x3矩阵
param_names = {'储备池大小 (N_{res})', '谱半径 (Spectral Radius)', '连接密度 (Density)'};
param_units = {'', '', ''};

for param_idx = 1:3
    subplot(1, 3, param_idx);    
    % 准备每个参数的数据
    std_param = results.standard_esn(1).params(param_idx);
    ga_param_mean = mean(ga_params(:, param_idx));
    eo_param_mean = mean(eo_params(:, param_idx));
    ga_param_std = std(ga_params(:, param_idx));
    eo_param_std = std(eo_params(:, param_idx));
    param_means = [std_param, ga_param_mean, eo_param_mean];
    param_stds = [0, ga_param_std, eo_param_std];
    % 绘制条形图
    bar_h = bar(1:3, param_means, 'FaceColor', 'flat');
    bar_h.CData(1,:) = [0.8 0.8 0.8];  % 标准ESN - 灰色
    bar_h.CData(2,:) = [0.2 0.6 1.0];  % ESN-GA - 蓝色  
    bar_h.CData(3,:) = [1.0 0.4 0.2];  % EO-ESN - 橙红色
    hold on;
    % 添加误差棒
    errorbar([2, 3], [param_means(2), param_means(3)], [param_stds(2), param_stds(3)], ...
             'k', 'LineStyle', 'none', 'LineWidth', 1.2, 'CapSize', 6);
    % 添加数值标注
    for i = 1:3
        y_offset = max(param_means) * 0.05;
        if i == 1
            text(i, param_means(i) + y_offset, sprintf('%.3f', param_means(i)), ...
                 'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
        else
            text(i, param_means(i) + param_stds(i) + y_offset, ...
                 sprintf('%.3f±%.3f', param_means(i), param_stds(i)), ...
                 'HorizontalAlignment', 'center', 'FontSize', 9, 'FontWeight', 'bold');
        end
    end
    % 图表优化
    set(gca, 'XTickLabel', methods);
    ylabel(param_names{param_idx}, 'FontSize', 11);
    title(sprintf('参数%d: %s', param_idx, param_names{param_idx}), 'FontSize', 12);
    grid on; grid minor;
    ylim([0, max(param_means + param_stds) * 1.15]);
    hold off;
end

% 添加整体标题
sgtitle('优化后的各参数对比分析', 'FontSize', 16, 'FontWeight', 'bold');

%% 图表3：EO算法平均收敛曲线
fprintf('正在生成图表3：EO算法收敛曲线分析...\n');
fig3 = figure('Position', [200, 200, 800, 600], 'Name', 'EO算法收敛分析');

% 检查收敛曲线数据是否可用
if isfield(results.eo_esn, 'convergence') && ~isempty(results.eo_esn(1).convergence)
    % 计算所有运行的平均收敛曲线
    max_iterations = length(results.eo_esn(1).convergence);
    convergence_matrix = zeros(num_runs, max_iterations);
    % 收集所有运行的收敛数据
    for run = 1:num_runs
        if ~isempty(results.eo_esn(run).convergence)
            convergence_matrix(run, :) = results.eo_esn(run).convergence;
        end
    end
    % 计算平均收敛曲线
    mean_convergence = mean(convergence_matrix, 1);
    % 绘制平均收敛曲线
    iterations = 1:max_iterations;
    plot(iterations, mean_convergence, 'b-', 'LineWidth', 2.5);
    % 图表优化
    xlabel('迭代次数', 'FontSize', 12);
    ylabel('适应度值 (NRMSE)', 'FontSize', 12);
    title(sprintf('EO算法平均收敛曲线 (%d次独立运行)', num_runs), 'FontSize', 14, 'FontWeight', 'bold');
    grid on; grid minor;
else
    % 收敛曲线数据不可用的情况
    text(0.5, 0.5, '收敛曲线数据不可用', 'HorizontalAlignment', 'center', ...
         'FontSize', 14, 'Color', 'red');
    title('EO-ESN收敛曲线', 'FontSize', 14);
    set(gca, 'XLim', [0 1], 'YLim', [0 1]);
end

fprintf('所有图表生成完成！\n');

%% 保存图表
fprintf('\n正在保存图表...\n');
% 保存图表1：性能对比分析
figure(fig1);
print(fig1, '图表1_性能对比分析', '-dpng', '-r300');
fprintf('  图表1已保存: 图表1_性能对比分析.png\n');
% 保存图表2：参数对比分析
figure(fig2);
print(fig2, '图表2_参数对比分析', '-dpng', '-r300');
fprintf('  图表2已保存: 图表2_参数对比分析.png\n');
% 保存图表3：EO算法收敛分析
figure(fig3);
print(fig3, '图表3_EO算法收敛分析', '-dpng', '-r300');
fprintf('  图表3已保存: 图表3_EO算法收敛分析.png\n');

fprintf('所有图表保存完成！\n');
% 保存结果
save('esn_comparison_results.mat', 'results', 'X_test', 'y_test', ...
     'lb', 'ub', 'population_size', 'max_iterations', 'num_runs');
fprintf('\n实验完成！\n');
fprintf('  数据结果已保存到: esn_comparison_results.mat\n');
fprintf('  图表文件已保存到当前目录\n');
