function metrics = calculate_metrics(y_true, y_pred)
% 计算多种预测性能指标
% 输入:
%   y_true: 真实值
%   y_pred: 预测值
% 输出:
%   metrics: 包含各种指标的结构体

    % 确保输入为列向量
    y_true = y_true(:);
    y_pred = y_pred(:);
    
    % 输入验证
    if length(y_true) ~= length(y_pred)
        error('真实值和预测值的长度必须相同');
    end
    
    % 基本误差计算
    prediction_error = y_true - y_pred;
    abs_error = abs(prediction_error);
    
    % 1. 均方误差 (MSE)
    metrics.mse = mean(prediction_error.^2);
    
    % 2. 均方根误差 (RMSE) 
    metrics.rmse = sqrt(metrics.mse);
    
    % 3. 平均绝对误差 (MAE)
    metrics.mae = mean(abs_error);
    
    % 4. 平均绝对百分比误差 (MAPE)
    % 避免真实值为0的情况
    nonzero_idx = abs(y_true) > 1e-10;
    if sum(nonzero_idx) > 0
        metrics.mape = mean(abs_error(nonzero_idx) ./ abs(y_true(nonzero_idx))) * 100;
    else
        metrics.mape = inf;
    end
    
    % 5. 标准化均方根误差 (NRMSE)
    y_std = std(y_true);
    if y_std > 1e-10
        metrics.nrmse = metrics.rmse / y_std;
    else
        metrics.nrmse = metrics.rmse;
    end
    
    % 6. 决定系数 (R²)
    ss_res = sum(prediction_error.^2);
    ss_tot = sum((y_true - mean(y_true)).^2);
    if ss_tot > 1e-10
        metrics.r2 = 1 - (ss_res / ss_tot);
    else
        metrics.r2 = 0;
    end
    
    % 7. 相关系数
    if std(y_true) > 1e-10 && std(y_pred) > 1e-10
        corr_matrix = corrcoef(y_true, y_pred);
        if ~isnan(corr_matrix(1,2)) && ~isinf(corr_matrix(1,2))
            metrics.correlation = corr_matrix(1,2);
        else
            metrics.correlation = 0;
        end
    else
        metrics.correlation = 0;
    end
    
end