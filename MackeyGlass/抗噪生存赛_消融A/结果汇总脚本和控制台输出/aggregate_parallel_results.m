% 并行多窗口结果整合脚本
% 说明：
% 1) 默认递归搜索所有 esn_robustness_results*.mat
% 2) 若不想递归搜索，可设置 use_recursive_search=false 并手动填写 custom_files

clear; clc;

%% 1. 结果文件获取
use_recursive_search = true;
custom_files = { ...
    % '路径/到/某次运行/esn_robustness_results.mat'
};

if use_recursive_search
    files = dir(fullfile(pwd, '**', 'esn_robustness_results*.mat'));
    file_paths = fullfile({files.folder}, {files.name});
else
    file_paths = custom_files;
end

if isempty(file_paths)
    error('未找到结果文件。请确认文件名或路径是否正确。');
end

fprintf('找到 %d 个结果文件。\n', numel(file_paths));

%% 2. 汇总容器
eo_rmse_all = [];
eo_mae_all = [];
eo_mape_all = [];
eo_nrmse_all = [];
eo_r2_all = [];
eo_mse_all = [];

eps_rmse_all = [];
eps_mae_all = [];
eps_mape_all = [];
eps_nrmse_all = [];
eps_r2_all = [];
eps_mse_all = [];

meta_info = struct('file', {}, 'snr_db', {}, 'outlier_rate', {}, 'outlier_scale', {}, 'num_runs', {});

%% 3. 逐文件读取
for i = 1:numel(file_paths)
    f = file_paths{i};
    S = load(f);
    if ~isfield(S, 'results')
        fprintf('跳过：%s（无 results 变量）\n', f);
        continue;
    end
    R = S.results;

    if isfield(R, 'eo_esn')
        for k = 1:numel(R.eo_esn)
            if isfield(R.eo_esn(k), 'rmse'), eo_rmse_all(end+1) = R.eo_esn(k).rmse; end
            if isfield(R.eo_esn(k), 'mae'),  eo_mae_all(end+1) = R.eo_esn(k).mae;  end
            if isfield(R.eo_esn(k), 'mse'),  eo_mse_all(end+1) = R.eo_esn(k).mse;  end
            if isfield(R.eo_esn(k), 'mape'), eo_mape_all(end+1) = R.eo_esn(k).mape; end
            if isfield(R.eo_esn(k), 'nrmse'),eo_nrmse_all(end+1) = R.eo_esn(k).nrmse; end
            if isfield(R.eo_esn(k), 'r2'),   eo_r2_all(end+1) = R.eo_esn(k).r2;   end
        end
    end

    if isfield(R, 'eo_esn_eps')
        for k = 1:numel(R.eo_esn_eps)
            if isfield(R.eo_esn_eps(k), 'rmse'), eps_rmse_all(end+1) = R.eo_esn_eps(k).rmse; end
            if isfield(R.eo_esn_eps(k), 'mae'),  eps_mae_all(end+1) = R.eo_esn_eps(k).mae;  end
            if isfield(R.eo_esn_eps(k), 'mse'),  eps_mse_all(end+1) = R.eo_esn_eps(k).mse;  end
            if isfield(R.eo_esn_eps(k), 'mape'), eps_mape_all(end+1) = R.eo_esn_eps(k).mape; end
            if isfield(R.eo_esn_eps(k), 'nrmse'),eps_nrmse_all(end+1) = R.eo_esn_eps(k).nrmse; end
            if isfield(R.eo_esn_eps(k), 'r2'),   eps_r2_all(end+1) = R.eo_esn_eps(k).r2;   end
        end
    end

    meta_info(end+1).file = f;
    meta_info(end).snr_db = getfield_or_default(S, 'snr_db', NaN);
    meta_info(end).outlier_rate = getfield_or_default(S, 'outlier_rate', NaN);
    meta_info(end).outlier_scale = getfield_or_default(S, 'outlier_scale', NaN);
    meta_info(end).num_runs = numel(R.eo_esn);
end

%% 4. 结果汇总
fprintf('\n=== 多窗口结果整合汇总 ===\n');
fprintf('有效样本数：EO-ESN=%d, EO-ESN(eps)=%d\n', numel(eo_rmse_all), numel(eps_rmse_all));

print_summary('EO-ESN (MSE)', eo_rmse_all, eo_mae_all, eo_mape_all, eo_nrmse_all, eo_r2_all, eo_mse_all);
print_summary('EO-ESN (epsilon)', eps_rmse_all, eps_mae_all, eps_mape_all, eps_nrmse_all, eps_r2_all, eps_mse_all);

if ~isempty(eo_rmse_all) && ~isempty(eps_rmse_all)
    rel_improve_rmse = (mean(eo_rmse_all) - mean(eps_rmse_all)) / mean(eo_rmse_all) * 100;
    rel_improve_nrmse = (mean(eo_nrmse_all) - mean(eps_nrmse_all)) / mean(eo_nrmse_all) * 100;
    rel_improve_mape = (mean(eo_mape_all) - mean(eps_mape_all)) / mean(eo_mape_all) * 100;
    fprintf('\n鲁棒改进（基于平均值）:\n');
    fprintf('  RMSE 改进:  %.2f%%\n', rel_improve_rmse);
    fprintf('  NRMSE 改进: %.2f%%\n', rel_improve_nrmse);
    fprintf('  MAPE 改进:  %.2f%%\n', rel_improve_mape);
end

%% 5. 保存整合结果
aggregate = struct();
aggregate.eo_rmse_all = eo_rmse_all;
aggregate.eo_mae_all = eo_mae_all;
aggregate.eo_mape_all = eo_mape_all;
aggregate.eo_nrmse_all = eo_nrmse_all;
aggregate.eo_r2_all = eo_r2_all;
aggregate.eo_mse_all = eo_mse_all;
aggregate.eps_rmse_all = eps_rmse_all;
aggregate.eps_mae_all = eps_mae_all;
aggregate.eps_mape_all = eps_mape_all;
aggregate.eps_nrmse_all = eps_nrmse_all;
aggregate.eps_r2_all = eps_r2_all;
aggregate.eps_mse_all = eps_mse_all;
aggregate.meta_info = meta_info;

save('aggregate_robustness_results.mat', 'aggregate');
fprintf('\n整合结果已保存: aggregate_robustness_results.mat\n');

%% --------- 本地函数 ---------
function v = getfield_or_default(S, name, default_val)
    if isfield(S, name)
        v = S.(name);
    else
        v = default_val;
    end
end

function print_summary(title_str, rmse, mae, mape, nrmse, r2, mse)
    fprintf('\n[%s]\n', title_str);
    if isempty(rmse)
        fprintf('  无可用结果\n');
        return;
    end
    fprintf('  MSE:   %.2e ± %.2e\n', mean(mse), std(mse));
    fprintf('  MAE:   %.2e ± %.2e\n', mean(mae), std(mae));
    fprintf('  RMSE:  %.2e ± %.2e\n', mean(rmse), std(rmse));
    fprintf('  NRMSE: %.2e ± %.2e\n', mean(nrmse), std(nrmse));
    fprintf('  MAPE:  %.4f%% ± %.4f%%\n', mean(mape), std(mape));
    fprintf('  R²:    %.6f ± %.6f\n', mean(r2), std(r2));
end
