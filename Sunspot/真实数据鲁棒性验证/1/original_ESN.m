function [model, y_pred, y_train_pred, mse_train, mse_test] = original_ESN(X_train, y_train, X_test, y_test, params)
% 带泄漏率的ESN实现 (Leaky Echo State Network)
% 输入:
%   X_train, y_train: 训练数据和目标值
%   X_test, y_test: 测试数据和目标值
%   params: 参数结构体
%     - N_res: 储备池大小
%     - spectral_radius: 谱半径
%     - density: 储备池连接密度
%     - input_scaling: 输入缩放
%     - lambda: 正则化参数
%     - warmup: 预热期长度
%     - leaking_rate: 泄漏率 (默认1.0, 范围[0,1])
%     - normalize_data: 是否进行数据归一化 (默认false)
%     - normalize_output: 是否进行输出归一化 (默认false)
%     - activation_func: 激活函数 (默认@tanh)
%     - rng_seed: 随机种子 (可选)
% 输出:
%   model: 训练好的模型
%   y_pred: 测试集预测结果
%   y_train_pred: 训练集预测结果
%   mse_train, mse_test: 训练和测试MSE

    % 设置随机种子
    if isfield(params, 'rng_seed')
        rng(params.rng_seed);
    end
    
    % 提取参数
    N_res = params.N_res;           % 储备池大小
    spectral_radius = params.spectral_radius;  % 谱半径
    density = params.density;       % 储备池内部连接密度
    input_scaling = params.input_scaling;     % 输入缩放
    lambda = params.lambda;         % 正则化参数
    warmup = params.warmup;         % 预热期长度
    
    % 设置泄漏率（可选参数）
    if isfield(params, 'leaking_rate')
        leaking_rate = params.leaking_rate;
    else
        leaking_rate = 1.0;  % 默认值1.0表示无泄漏（原始ESN行为）
    end
    
    % 设置激活函数
    if isfield(params, 'activation_func')
        activation_func = params.activation_func;
    else
        activation_func = @tanh;
    end
    
    % 设置数据归一化选项
    if isfield(params, 'normalize_data')
        normalize_data = params.normalize_data;
    else
        normalize_data = false;
    end
    if isfield(params, 'normalize_output')
        normalize_output = params.normalize_output;
    else
        normalize_output = false;
    end

    % 读出层损失函数与训练选项
    if isfield(params, 'readout_loss')
        readout_loss = lower(params.readout_loss);
    else
        readout_loss = 'mse';
    end
    if isfield(params, 'use_bias')
        use_bias = params.use_bias;
    else
        use_bias = false;
    end
    if isfield(params, 'fitrlinear_standardize')
        fitrlinear_standardize = params.fitrlinear_standardize;
    else
        fitrlinear_standardize = false;
    end
    % SVM/Huber 相关参数（用于非MSE损失）
    if isfield(params, 'svm_C')
        svm_C = params.svm_C;
    else
        svm_C = 1;
    end
    if isfield(params, 'svm_epsilon')
        svm_epsilon = params.svm_epsilon;
    else
        svm_epsilon = 0.1;
    end
    if isfield(params, 'huber_delta')
        huber_delta = params.huber_delta;
    else
        huber_delta = 0.1;
    end
    
    % 参数验证
    assert(~isempty(X_train), 'ESN错误: 训练数据X_train不能为空');
    assert(~isempty(y_train), 'ESN错误: 训练目标值y_train不能为空');
    assert(~isempty(X_test), 'ESN错误: 测试数据X_test不能为空');
    assert(~isempty(y_test), 'ESN错误: 测试目标值y_test不能为空');
    assert(size(X_train, 1) == size(y_train, 1), 'ESN错误: 训练数据和目标值长度不匹配 (%d vs %d)', size(X_train, 1), size(y_train, 1));
    assert(size(X_test, 1) == size(y_test, 1), 'ESN错误: 测试数据和目标值长度不匹配 (%d vs %d)', size(X_test, 1), size(y_test, 1));
    assert(size(X_train, 2) == size(X_test, 2), 'ESN错误: 训练和测试数据维度不匹配 (%d vs %d)', size(X_train, 2), size(X_test, 2));
    assert(size(y_train, 2) == size(y_test, 2), 'ESN错误: 训练和测试目标值维度不匹配 (%d vs %d)', size(y_train, 2), size(y_test, 2));
    assert(warmup < size(X_train, 1), 'ESN错误: 预热期长度(%d)必须小于训练数据长度(%d)', warmup, size(X_train, 1));
    assert(warmup >= 0, 'ESN错误: 预热期长度必须非负，当前值: %d', warmup);
    assert(leaking_rate >= 0 && leaking_rate <= 1, 'ESN错误: 泄漏率必须在[0,1]范围内，当前值: %.3f', leaking_rate);
    assert(spectral_radius > 0, 'ESN错误: 谱半径必须为正数，当前值: %.3f', spectral_radius);
    assert(density > 0 && density <= 1, 'ESN错误: 密度必须在(0,1]范围内，当前值: %.3f', density);
    assert(lambda >= 0, 'ESN错误: 正则化参数必须非负，当前值: %.6f', lambda);
    
    % 数据范围检查和警告
    X_range = [min(X_train(:)), max(X_train(:))];
    if (abs(X_range(1)) > 10 || abs(X_range(2)) > 10) && ~normalize_data
        warning('输入数据范围较大 [%.2f, %.2f]，可能导致激活函数饱和。建议设置 params.normalize_data = true', X_range(1), X_range(2));
    end
    [T_train, n_input] = size(X_train);
    [T_test, ~] = size(X_test);
    n_output = size(y_train, 2);
    
    % 数据归一化处理
    mu_X = []; sigma_X = []; mu_y = []; sigma_y = [];
    if normalize_data
        % 输入数据归一化
        [X_train, mu_X, sigma_X] = zscore(X_train);
        % 处理标准差为0的情况（常数特征）
        if any(sigma_X == 0)
            const_features = find(sigma_X == 0);
            warning('ESN警告: 发现%d个常数输入特征(列%s)，已跳过归一化', length(const_features), mat2str(const_features));
            sigma_X(sigma_X == 0) = 1;
        end
        % 使用训练集的参数归一化测试集
        X_test = (X_test - mu_X) ./ sigma_X;
    end
    
    if normalize_output
        % 输出数据归一化
        y_train_orig = y_train;  % 保存原始数据
        y_test_orig = y_test;
        [y_train, mu_y, sigma_y] = zscore(y_train);
        if any(sigma_y == 0)
            const_outputs = find(sigma_y == 0);
            warning('ESN警告: 发现%d个常数输出特征(列%s)，已跳过归一化', length(const_outputs), mat2str(const_outputs));
            sigma_y(sigma_y == 0) = 1;
        end
        % 使用训练集的参数归一化测试集
        y_test = (y_test - mu_y) ./ sigma_y;
    end
    
    % 初始化权重矩阵
    % 输入权重 W_in
    W_in = (rand(N_res, n_input) - 0.5) * 2 * input_scaling;
    % 储备池内部权重 W_res
    W_res = sprandn(N_res, N_res, density);
    % 计算谱半径并检查数值稳定性
    max_eigenvalue = NaN;
    try
        max_eigenvalue = max(abs(eigs(W_res, 1, 'largestabs')));
    catch
        % 忽略并转入兜底估计
    end
    if ~isfinite(max_eigenvalue) || max_eigenvalue <= 0
        try
            max_eigenvalue = normest(W_res);
        catch
            max_eigenvalue = NaN;
        end
    end
    if ~isfinite(max_eigenvalue) || max_eigenvalue <= 1e-10
        warning('ESN警告: 储备池矩阵谱半径估计异常(%.2e)，将使用最小值避免数值崩溃', max_eigenvalue);
        max_eigenvalue = 1e-10;  % 设置最小值避免除零
    end
    W_res = W_res / max_eigenvalue * spectral_radius;
    % 训练阶段 - 收集状态
    R_all = zeros(T_train, N_res);  % 储备池状态矩阵
    r = zeros(N_res, 1);            % 初始状态
    for t = 1:T_train
        % 带泄漏率的储备池状态更新: r = (1-α)r + α*f(Win*u + Wres*r)
        r_new = activation_func(W_in * X_train(t, :)' + W_res * r);
        r = (1 - leaking_rate) * r + leaking_rate * r_new;
        R_all(t, :) = r';
    end
    
    % 保存训练的最终状态
    r_final = r;  % 保存训练结束时的储备池状态
    
    % 去除预热期
    R_train = R_all(warmup+1:end, :);
    y_train_effective = y_train(warmup+1:end, :);
    T_effective = size(R_train, 1);
    H_train = R_train;
    if any(~isfinite(H_train(:)))
        error('ESN错误: 储备池状态包含NaN或Inf，可能由于谱半径归一化失败');
    end
    if use_bias
        % 手动加入偏置列，保持与MSE闭式解一致
        H_train = [H_train, ones(T_effective, 1)];
    end

    % 读出层训练（根据损失函数切换）
    readout_model = [];
    y_train_pred_scaled = zeros(T_effective, n_output);
    switch readout_loss
        case 'mse'
            if size(H_train, 1) >= size(H_train, 2)
                % 当数据点多于特征维度时，使用标准形式求解
                W_out = (H_train' * H_train + lambda * eye(size(H_train, 2))) \ (H_train' * y_train_effective);
            else
                % 当特征维度多于数据点时，使用对偶形式求解以提高效率
                W_out = H_train' * ((H_train * H_train' + lambda * eye(size(H_train, 1))) \ y_train_effective);
            end
            readout_model = W_out;
            y_train_pred_scaled = H_train * W_out;
        case 'epsilon'
            % epsilon-Insensitive (线性SVR)
            svm_lambda = 1 / max(svm_C * T_effective, 1e-12);
            readout_model = cell(1, n_output);
            for out_idx = 1:n_output
                readout_model{out_idx} = fitrlinear( ...
                    H_train, y_train_effective(:, out_idx), ...
                    'Learner', 'svm', ...
                    'Epsilon', svm_epsilon, ...
                    'Lambda', svm_lambda, ...
                    'Regularization', 'ridge', ...
                    'FitBias', false);
                y_train_pred_scaled(:, out_idx) = predict(readout_model{out_idx}, H_train);
            end
        case 'huber'
            % Huber 损失
            readout_model = cell(1, n_output);
            for out_idx = 1:n_output
                readout_model{out_idx} = fitrlinear( ...
                    H_train, y_train_effective(:, out_idx), ...
                    'Learner', 'leastsquares', ...
                    'Loss', 'huber', ...
                    'Epsilon', huber_delta, ...
                    'Lambda', lambda, ...
                    'Regularization', 'ridge', ...
                    'FitBias', false);
                y_train_pred_scaled(:, out_idx) = predict(readout_model{out_idx}, H_train);
            end
        otherwise
            error('ESN错误: 未知读出层损失函数类型: %s', readout_loss);
    end

    % 使用训练的最终状态作为预测初始状态（无需重建状态）
    r = r_final;  % 直接使用训练结束时的储备池状态
    R_test = zeros(T_test, N_res);

    % 实际预测
    for t = 1:T_test
        % 带泄漏率的储备池状态更新: r = (1-α)r + α*f(Win*u + Wres*r)
        r_new = activation_func(W_in * X_test(t, :)' + W_res * r);
        r = (1 - leaking_rate) * r + leaking_rate * r_new;
        R_test(t, :) = r';
    end
    H_test = R_test;
    if use_bias
        H_test = [H_test, ones(T_test, 1)];
    end
    switch readout_loss
        case 'mse'
            y_pred_scaled = H_test * readout_model;
        case 'epsilon'
            y_pred_scaled = zeros(T_test, n_output);
            for out_idx = 1:n_output
                y_pred_scaled(:, out_idx) = predict(readout_model{out_idx}, H_test);
            end
        case 'huber'
            y_pred_scaled = zeros(T_test, n_output);
            for out_idx = 1:n_output
                y_pred_scaled(:, out_idx) = predict(readout_model{out_idx}, H_test);
            end
    end

    % 由于直接使用训练最终状态，测试预测无需预热期，使用完整的测试预测结果
    % 统一处理预测结果和MSE计算
    if normalize_output
        % 反归一化到原始尺度
        y_train_pred = y_train_pred_scaled .* sigma_y + mu_y;
        y_pred = y_pred_scaled .* sigma_y + mu_y;  % 使用完整的测试预测
        mse_train = mean(mean((y_train_pred - y_train_orig(warmup+1:end, :)).^2));
        mse_test = mean(mean((y_pred - y_test_orig).^2));
    else
        % 直接使用（已经是原始尺度）
        y_train_pred = y_train_pred_scaled;
        y_pred = y_pred_scaled;  % 使用完整的测试预测
        mse_train = mean(mean((y_train_pred - y_train_effective).^2));
        mse_test = mean(mean((y_pred - y_test).^2));
    end

    % 保存模型
    model.W_in = W_in;
    model.W_res = W_res;
    if strcmp(readout_loss, 'mse')
        model.W_out = readout_model;
    else
        model.W_out = [];
        model.readout_model = readout_model;
    end
    % 保存完整的实际使用参数
    model.params = params;  % 保存用户原始参数
    % 保存所有实际使用的参数值（包括默认值）
    model.N_res = N_res;
    model.spectral_radius = spectral_radius;
    model.density = density;
    model.input_scaling = input_scaling;
    model.lambda = lambda;
    model.warmup = warmup;
    model.leaking_rate = leaking_rate;
    model.activation_func = activation_func;
    model.normalize_data = normalize_data;
    model.normalize_output = normalize_output;
    model.readout_loss = readout_loss;
    model.use_bias = use_bias;
    model.fitrlinear_standardize = fitrlinear_standardize;
    model.svm_C = svm_C;
    model.svm_epsilon = svm_epsilon;
    model.huber_delta = huber_delta;
    % 保存模型元信息
    model.model_info.version = '1.0';
    model.model_info.creation_date = datestr(now);
    model.model_info.training_samples = T_train;
    model.model_info.input_dim = n_input;
    model.model_info.output_dim = n_output;
    % 保存归一化参数
    if normalize_data
        model.mu_X = mu_X;
        model.sigma_X = sigma_X;
    end
    if normalize_output
        model.mu_y = mu_y;
        model.sigma_y = sigma_y;
    end
end
