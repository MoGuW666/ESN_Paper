% 提取 GA/EO 最优参数与 fitness，并可选评估手动参数的CV fitness
clear; clc;

% ===== 1) 读取结果文件 =====
results_file = 'esn_comparison_results.mat';
if ~exist(results_file, 'file')
    error('找不到结果文件: %s', results_file);
end
S = load(results_file);

if ~isfield(S, 'results')
    error('结果文件中没有 results 变量');
end

R = S.results;

fprintf('=== 从 %s 读取结果 ===\n', results_file);

% ===== 2) GA/EO 最优参数与 fitness =====
if isfield(R, 'esn_ga') && ~isempty(R.esn_ga)
    fprintf('\n[GA]\n');
    disp('Best params:');
    disp(R.esn_ga(1).params);
    if isfield(R.esn_ga(1), 'fitness')
        fprintf('Fitness: %.8f\n', R.esn_ga(1).fitness);
    end
else
    fprintf('\n[GA] 无结果\n');
end

if isfield(R, 'eo_esn') && ~isempty(R.eo_esn)
    fprintf('\n[EO]\n');
    disp('Best params:');
    disp(R.eo_esn(1).params);
    if isfield(R.eo_esn(1), 'fitness')
        fprintf('Fitness: %.8f\n', R.eo_esn(1).fitness);
    end
else
    fprintf('\n[EO] 无结果\n');
end

% ===== 3) 可选：计算手动参数的CV fitness =====
do_manual_cv = true; % 改成 false 就跳过
if do_manual_cv
    fprintf('\n[Manual CV Fitness]\n');
    data_file = 'mackey_glass_clean.csv';
    if ~exist(data_file, 'file')
        error('找不到数据文件: %s', data_file);
    end

    raw_data = readmatrix(data_file);
    raw_data = raw_data(:);

    delay = 1;
    num_samples = length(raw_data) - delay;
    X = zeros(num_samples, delay);
    y = zeros(num_samples, 1);
    for i = 1:num_samples
        X(i, :) = raw_data(i:i+delay-1)';
        y(i, 1) = raw_data(i+delay);
    end

    total_samples = size(X, 1);
    train_size = floor(0.8 * total_samples);
    val_size = floor(0.1 * total_samples);

    X_train = X(1:train_size, :);
    y_train = y(1:train_size, :);
    X_val = X(train_size+1:train_size+val_size, :);
    y_val = y(train_size+1:train_size+val_size, :);
    X_train_val = [X_train; X_val];
    y_train_val = [y_train; y_val];

    manual_params = [500, 0.95, 0.05];
    esn_seed = 42;
    fitness_manual = evaluate_esn_performance(manual_params, X_train_val, y_train_val, esn_seed);
    fprintf('Manual params: [500, 0.95, 0.05]\n');
    fprintf('Manual CV fitness: %.8f\n', fitness_manual);
end
