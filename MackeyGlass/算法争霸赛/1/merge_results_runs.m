% 汇总多个独立运行结果（每个结果文件通常 num_runs=1）
% 使用方式：把多个结果文件放在同一目录，命名如 esn_comparison_results_run1.mat 等
% 然后运行本脚本即可统计总体均值与标准差

clear; clc;

results_dir = '.';                     % 结果文件所在目录
pattern = 'esn_comparison_results*.mat'; % 文件名模式

files = dir(fullfile(results_dir, pattern));
if isempty(files)
    error('未找到结果文件: %s', fullfile(results_dir, pattern));
end

% 预分配存储容器
std_mse = []; std_rmse = []; std_mae = []; std_mape = []; std_nrmse = []; std_r2 = [];

ga_mse = [];  ga_rmse = [];  ga_mae  = []; ga_mape  = []; ga_nrmse  = []; ga_r2  = [];

eo_mse = [];  eo_rmse = [];  eo_mae  = []; eo_mape  = []; eo_nrmse  = []; eo_r2  = [];

fprintf('找到 %d 个结果文件，开始汇总...\n', numel(files));

for k = 1:numel(files)
    file_path = fullfile(results_dir, files(k).name);
    S = load(file_path, 'results');
    if ~isfield(S, 'results')
        warning('文件 %s 中不存在变量 results，已跳过。', files(k).name);
        continue;
    end
    res = S.results;

    % 标准ESN
    if isfield(res, 'standard_esn')
        if numel(res.standard_esn) > 1
            std_m = mean_metrics(res.standard_esn);
            std_mse(end+1)  = std_m.mse; %#ok<AGROW>
            std_rmse(end+1) = std_m.rmse; %#ok<AGROW>
            std_mae(end+1)  = std_m.mae;
            std_mape(end+1) = std_m.mape;
            std_nrmse(end+1)= std_m.nrmse;
            std_r2(end+1)   = std_m.r2;
        else
            std_mse(end+1)  = res.standard_esn.mse; %#ok<AGROW>
            std_rmse(end+1) = res.standard_esn.rmse; %#ok<AGROW>
            std_mae(end+1)  = res.standard_esn.mae;
            std_mape(end+1) = res.standard_esn.mape;
            std_nrmse(end+1)= res.standard_esn.nrmse;
            std_r2(end+1)   = res.standard_esn.r2;
        end
    end

    % GA：对该文件内的多次运行取均值（若只有一次，则等价）
    if isfield(res, 'esn_ga') && ~isempty(res.esn_ga)
        ga_m = mean_metrics(res.esn_ga);
        ga_mse(end+1)  = ga_m.mse;
        ga_rmse(end+1) = ga_m.rmse;
        ga_mae(end+1)  = ga_m.mae;
        ga_mape(end+1) = ga_m.mape;
        ga_nrmse(end+1)= ga_m.nrmse;
        ga_r2(end+1)   = ga_m.r2;
    end

    % EO：对该文件内的多次运行取均值（若只有一次，则等价）
    if isfield(res, 'eo_esn') && ~isempty(res.eo_esn)
        eo_m = mean_metrics(res.eo_esn);
        eo_mse(end+1)  = eo_m.mse;
        eo_rmse(end+1) = eo_m.rmse;
        eo_mae(end+1)  = eo_m.mae;
        eo_mape(end+1) = eo_m.mape;
        eo_nrmse(end+1)= eo_m.nrmse;
        eo_r2(end+1)   = eo_m.r2;
    end
end

% 汇总统计
fprintf('\n=================== 汇总性能对比 ===================\n');

print_stats('标准ESN', std_mse, std_rmse, std_mae, std_mape, std_nrmse, std_r2);
print_stats('ESN-GA',  ga_mse,  ga_rmse,  ga_mae,  ga_mape,  ga_nrmse,  ga_r2);
print_stats('EO-ESN',  eo_mse,  eo_rmse,  eo_mae,  eo_mape,  eo_nrmse,  eo_r2);

% 统计显著性检验（NRMSE）
if numel(ga_nrmse) >= 2 && numel(eo_nrmse) >= 2
    try
        [~, p_nrmse] = ttest2(eo_nrmse, ga_nrmse);
        fprintf('\n统计显著性 (NRMSE): EO-ESN vs ESN-GA, p-value = %.4f\n', p_nrmse);
    catch
        p_nrmse = ranksum(eo_nrmse, ga_nrmse);
        fprintf('\n统计显著性 (NRMSE): EO-ESN vs ESN-GA, p-value = %.4f (ranksum)\n', p_nrmse);
    end
else
    fprintf('\n统计显著性 (NRMSE): 样本数不足（至少各2次）\n');
end

% 相对改进
if ~isempty(ga_nrmse) && ~isempty(eo_nrmse)
    relative_improve = (mean(ga_nrmse) - mean(eo_nrmse)) / mean(ga_nrmse) * 100;
    fprintf('相对改进 (NRMSE): %.2f%%\n', relative_improve);
end

% 保存汇总结果
merged.standard = pack_metrics(std_mse, std_rmse, std_mae, std_mape, std_nrmse, std_r2);
merged.ga = pack_metrics(ga_mse, ga_rmse, ga_mae, ga_mape, ga_nrmse, ga_r2);
merged.eo = pack_metrics(eo_mse, eo_rmse, eo_mae, eo_mape, eo_nrmse, eo_r2);
merged.file_list = {files.name};

save('esn_comparison_results_merged.mat', 'merged');
fprintf('\n汇总结果已保存: esn_comparison_results_merged.mat\n');

%% ====== 本地函数 ======
function m = mean_metrics(runs)
    mse  = [runs.mse];
    rmse = [runs.rmse];
    mae  = [runs.mae];
    mape = [runs.mape];
    nrmse= [runs.nrmse];
    r2   = [runs.r2];

    m.mse  = mean(mse);
    m.rmse = mean(rmse);
    m.mae  = mean(mae);
    m.mape = mean(mape);
    m.nrmse= mean(nrmse);
    m.r2   = mean(r2);
end

function print_stats(name, mse, rmse, mae, mape, nrmse, r2)
    if isempty(rmse)
        fprintf('\n%s: 无可用数据\n', name);
        return;
    end
    fprintf('\n%s:\n', name);
    fprintf('  MSE:   %.2e ± %.2e\n', mean(mse),  std(mse));
    fprintf('  RMSE:  %.2e ± %.2e\n', mean(rmse), std(rmse));
    fprintf('  MAE:   %.2e ± %.2e\n', mean(mae),  std(mae));
    fprintf('  MAPE:  %.6f ± %.2e\n', mean(mape), std(mape));
    fprintf('  NRMSE: %.2e ± %.2e\n', mean(nrmse), std(nrmse));
    fprintf('  R²:    %.6f ± %.2e\n', mean(r2),   std(r2));
end

function out = pack_metrics(mse, rmse, mae, mape, nrmse, r2)
    out.mse = mse; out.rmse = rmse;  out.mae = mae;  out.mape = mape;  out.nrmse = nrmse;  out.r2 = r2;
    out.mse_mean  = mean(mse);  out.mse_std  = std(mse);
    out.rmse_mean = mean(rmse); out.rmse_std = std(rmse);
    out.mae_mean  = mean(mae);  out.mae_std  = std(mae);
    out.mape_mean = mean(mape); out.mape_std = std(mape);
    out.nrmse_mean= mean(nrmse);out.nrmse_std= std(nrmse);
    out.r2_mean   = mean(r2);   out.r2_std   = std(r2);
end
