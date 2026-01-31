function fitness = evaluate_esn_performance(params_vector, X_cv_pool, y_cv_pool, loss_type, data_min, data_max)
% 功能: 基于时间序列交叉验证的ESN超参数优化适应度函数
% 输入:
%   params_vector: 优化器传入的参数向量 [N_res, spectral_radius, density]
%   X_cv_pool: 交叉验证数据池输入 (原训练集+验证集合并)
%   y_cv_pool: 交叉验证数据池输出
%   loss_type: 读出层损失类型 ('mse' 或 'epsilon')
%   data_min, data_max: min-max归一化范围（与最终评估一致）
% 输出:
%   fitness: 多折交叉验证的平均NRMSE值

    try
        if nargin < 4 || isempty(loss_type)
            loss_type = 'mse';
        end
        loss_type = lower(loss_type);
        if nargin < 5 || isempty(data_min)
            data_min = min(y_cv_pool(:));
        end
        if nargin < 6 || isempty(data_max)
            data_max = max(y_cv_pool(:));
        end

        %% 1. 参数解码和边界处理
        % 储备池大小 (50-500)
        N_res = max(50, min(500, round(params_vector(1))));
        % 谱半径 (0.01-1.0)  
        spectral_radius = max(0.01, min(1.0, params_vector(2)));
        % 连接密度 (0.01-0.1)
        density = max(0.01, min(0.1, params_vector(3)));
        % 仅在epsilon-Insensitive时使用的超参数（对数空间）
        if strcmp(loss_type, 'epsilon')
            logC = params_vector(4);
            logEps = params_vector(5);
            % 约束到搜索范围，避免超参越界
            logC = min(max(logC, -2), 6);
            logEps = min(max(logEps, -4), -1);
            svm_C = 10.^logC;
            svm_epsilon = 10.^logEps;
        else
            svm_C = 1;
            svm_epsilon = 0.1;
        end
        % 固定参数
        input_scaling = 0.5;    
        leaking_rate = 0.8;    

        %% 2. 构建ESN参数结构
        esn_params.N_res = N_res;
        esn_params.spectral_radius = spectral_radius;
        esn_params.density = density;
        esn_params.input_scaling = input_scaling;
        esn_params.lambda = 1e-6;             
        esn_params.warmup = 100;              
        esn_params.leaking_rate = leaking_rate;
        esn_params.normalize_data = true;      
        esn_params.normalize_output = true;   
        esn_params.activation_func = @tanh;    
        esn_params.rng_seed = 42;              
        esn_params.readout_loss = loss_type;
        esn_params.use_bias = false;
        esn_params.fitrlinear_standardize = false;
        esn_params.svm_C = svm_C;
        esn_params.svm_epsilon = svm_epsilon;
        
        %% 3. 前向链式时间序列交叉验证
        K = 3; % 交叉验证折数
        fold_nrmse_scores = zeros(K, 1);
        total_samples = size(X_cv_pool, 1);
        
        % 交叉验证参数
        initial_train_ratio = 0.4; % 第一折用40%数据训练
        validation_ratio = 0.2;    % 每折用20%数据验证
        
        for k = 1:K
            % 计算当前折的数据划分
            train_end_index = floor((initial_train_ratio + (k-1) * validation_ratio) * total_samples);
            validation_end_index = floor((initial_train_ratio + k * validation_ratio) * total_samples);
            
            % 确保索引有效
            train_end_index = max(1, min(train_end_index, total_samples-1));
            validation_end_index = max(train_end_index+1, min(validation_end_index, total_samples));
            
            % 创建当前折的训练和验证数据
            X_train_fold = X_cv_pool(1:train_end_index, :);
            y_train_fold = y_cv_pool(1:train_end_index, :);
            X_val_fold = X_cv_pool(train_end_index+1:validation_end_index, :);
            y_val_fold = y_cv_pool(train_end_index+1:validation_end_index, :);
            
            % 检查数据有效性
            if size(X_val_fold, 1) < 50 % 验证集太小
                fold_nrmse_scores(k) = 1000;
                continue;
            end
            
            try
                % 训练ESN并在当前折验证集上评估
                rng_state = rng;
                rng_cleanup = onCleanup(@() rng(rng_state));
                [~, y_pred_fold, ~, ~, ~] = original_ESN(X_train_fold, y_train_fold, X_val_fold, y_val_fold, esn_params);
                clear rng_cleanup;
                
                % 在固定min-max尺度上计算NRMSE（与最终评估一致）
                denom = data_max - data_min;
                if denom <= 0
                    y_val_norm = y_val_fold;
                    y_pred_norm = y_pred_fold;
                else
                    y_val_norm = (y_val_fold - data_min) ./ denom;
                    y_pred_norm = (y_pred_fold - data_min) ./ denom;
                end
                rmse_val_fold = sqrt(mean((y_pred_norm - y_val_norm).^2));
                y_val_fold_std = std(y_val_norm);
                
                if y_val_fold_std > 1e-10
                    nrmse_fold = rmse_val_fold / y_val_fold_std;
                else
                    nrmse_fold = rmse_val_fold;
                end
                
                % 数值稳定性检查
                if isnan(nrmse_fold) || isinf(nrmse_fold) || nrmse_fold < 0
                    fold_nrmse_scores(k) = 1000;
                else
                    fold_nrmse_scores(k) = nrmse_fold;
                end
                
            catch ME_fold
                % 当前折训练失败
                if exist('rng_cleanup', 'var')
                    clear rng_cleanup;
                end
                warning('ESNOptimization:FoldError', '第%d折ESN训练失败: %s', k, ME_fold.message);
                fold_nrmse_scores(k) = 1000;
            end
        end
        
        %% 4. 计算最终适应度
        % 平均NRMSE (排除失败的折)
        valid_scores = fold_nrmse_scores(fold_nrmse_scores < 999);
        if ~isempty(valid_scores)
            average_nrmse = mean(valid_scores);
        else
            average_nrmse = 1000; % 所有折都失败
        end
        
        % 参数复杂度惩罚项
        penalty = 0.0001 * (N_res / 500);
        
        % 最终适应度
        fitness = average_nrmse + penalty;
        
        %% 5. 最终数值稳定性检查
        if isnan(fitness) || isinf(fitness) || fitness < 0
            fitness = 1000;
        end
            
    catch ME
        % 异常处理：返回大惩罚值
        warning('ESNOptimization:EvaluationError', 'ESN评估出错: %s', ME.message);
        fitness = 1000;
    end
end
