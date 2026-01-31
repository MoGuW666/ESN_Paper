% Aggregate results from multiple esn_comparison_results*.mat files
% Place this script in the folder containing the result files and run it.

clear; clc;

pattern = 'esn_comparison_results*.mat';
files = dir(pattern);

if isempty(files)
    error('No result files found for pattern: %s', pattern);
end

fprintf('Found %d result files:\n', numel(files));
for i = 1:numel(files)
    fprintf('  %s\n', files(i).name);
end

std_mse = []; std_rmse = []; std_mae = []; std_mape = []; std_nrmse = []; std_r2 = [];
ga_mse = []; ga_rmse = []; ga_mae = []; ga_mape = []; ga_nrmse = []; ga_r2 = [];
eo_mse = []; eo_rmse = []; eo_mae = []; eo_mape = []; eo_nrmse = []; eo_r2 = [];

ga_params_all = [];
eo_params_all = [];

skipped = 0;

for i = 1:numel(files)
    data = load(files(i).name);
    if ~isfield(data, 'results')
        warning('Skipping %s (missing results)', files(i).name);
        skipped = skipped + 1;
        continue;
    end

    results = data.results;

    if isfield(results, 'standard_esn') && ~isempty(results.standard_esn)
        std_mse_vals = [results.standard_esn.mse];
        std_rmse_vals = [results.standard_esn.rmse];
        std_mae_vals = [results.standard_esn.mae];
        std_mape_vals = [results.standard_esn.mape];
        std_nrmse_vals = [results.standard_esn.nrmse];
        std_r2_vals = [results.standard_esn.r2];
        std_mse(end+1,1) = mean(std_mse_vals);
        std_rmse(end+1,1) = mean(std_rmse_vals);
        std_mae(end+1,1) = mean(std_mae_vals);
        std_mape(end+1,1) = mean(std_mape_vals);
        std_nrmse(end+1,1) = mean(std_nrmse_vals);
        std_r2(end+1,1) = mean(std_r2_vals);
    end

    if isfield(results, 'esn_ga') && ~isempty(results.esn_ga)
        ga_mse(end+1,1) = mean([results.esn_ga.mse]);
        ga_rmse(end+1,1) = mean([results.esn_ga.rmse]);
        ga_mae(end+1,1) = mean([results.esn_ga.mae]);
        ga_mape(end+1,1) = mean([results.esn_ga.mape]);
        ga_nrmse(end+1,1) = mean([results.esn_ga.nrmse]);
        ga_r2(end+1,1) = mean([results.esn_ga.r2]);

        ga_params = reshape([results.esn_ga.params], 3, [])';
        ga_params_all = [ga_params_all; ga_params];
    end

    if isfield(results, 'eo_esn') && ~isempty(results.eo_esn)
        eo_mse(end+1,1) = mean([results.eo_esn.mse]);
        eo_rmse(end+1,1) = mean([results.eo_esn.rmse]);
        eo_mae(end+1,1) = mean([results.eo_esn.mae]);
        eo_mape(end+1,1) = mean([results.eo_esn.mape]);
        eo_nrmse(end+1,1) = mean([results.eo_esn.nrmse]);
        eo_r2(end+1,1) = mean([results.eo_esn.r2]);

        eo_params = reshape([results.eo_esn.params], 3, [])';
        eo_params_all = [eo_params_all; eo_params];
    end
end

fprintf('\nSummary across %d files (skipped %d):\n', numel(files), skipped);

fprintf('\n=== Standard ESN (normalized [0,1]) ===\n');
if ~isempty(std_rmse)
    fprintf('MSE   : %.4f ± %.2e\n', mean(std_mse), std(std_mse));
    fprintf('MAE   : %.4f ± %.2e\n', mean(std_mae), std(std_mae));
    fprintf('RMSE  : %.4f ± %.2e\n', mean(std_rmse), std(std_rmse));
    fprintf('NRMSE : %.6f ± %.2e\n', mean(std_nrmse), std(std_nrmse));
    fprintf('MAPE  : %.4f ± %.4f\n', mean(std_mape), std(std_mape));
    fprintf('R2    : %.6f ± %.2e\n', mean(std_r2), std(std_r2));
else
    fprintf('No standard ESN results found.\n');
end

fprintf('\n=== ESN-GA (normalized [0,1]) ===\n');
if ~isempty(ga_rmse)
    fprintf('MSE   : %.4f ± %.2e\n', mean(ga_mse), std(ga_mse));
    fprintf('MAE   : %.4f ± %.2e\n', mean(ga_mae), std(ga_mae));
    fprintf('RMSE  : %.4f ± %.2e\n', mean(ga_rmse), std(ga_rmse));
    fprintf('NRMSE : %.6f ± %.2e\n', mean(ga_nrmse), std(ga_nrmse));
    fprintf('MAPE  : %.4f ± %.4f\n', mean(ga_mape), std(ga_mape));
    fprintf('R2    : %.6f ± %.2e\n', mean(ga_r2), std(ga_r2));
else
    fprintf('No GA results found.\n');
end

fprintf('\n=== EO-ESN (normalized [0,1]) ===\n');
if ~isempty(eo_rmse)
    fprintf('MSE   : %.4f ± %.2e\n', mean(eo_mse), std(eo_mse));
    fprintf('MAE   : %.4f ± %.2e\n', mean(eo_mae), std(eo_mae));
    fprintf('RMSE  : %.4f ± %.2e\n', mean(eo_rmse), std(eo_rmse));
    fprintf('NRMSE : %.6f ± %.2e\n', mean(eo_nrmse), std(eo_nrmse));
    fprintf('MAPE  : %.4f ± %.4f\n', mean(eo_mape), std(eo_mape));
    fprintf('R2    : %.6f ± %.2e\n', mean(eo_r2), std(eo_r2));
else
    fprintf('No EO results found.\n');
end

if ~isempty(ga_params_all)
    fprintf('\nGA params (mean ± std):\n');
    fprintf('  N_res          : %.2f ± %.2f\n', mean(ga_params_all(:,1)), std(ga_params_all(:,1)));
    fprintf('  spectral_radius: %.4f ± %.4f\n', mean(ga_params_all(:,2)), std(ga_params_all(:,2)));
    fprintf('  density        : %.4f ± %.4f\n', mean(ga_params_all(:,3)), std(ga_params_all(:,3)));
end

if ~isempty(eo_params_all)
    fprintf('\nEO params (mean ± std):\n');
    fprintf('  N_res          : %.2f ± %.2f\n', mean(eo_params_all(:,1)), std(eo_params_all(:,1)));
    fprintf('  spectral_radius: %.4f ± %.4f\n', mean(eo_params_all(:,2)), std(eo_params_all(:,2)));
    fprintf('  density        : %.4f ± %.4f\n', mean(eo_params_all(:,3)), std(eo_params_all(:,3)));
end

aggregated.standard.mse = std_mse;
aggregated.standard.rmse = std_rmse;
aggregated.standard.mae = std_mae;
aggregated.standard.mape = std_mape;
aggregated.standard.nrmse = std_nrmse;
aggregated.standard.r2 = std_r2;

aggregated.ga.mse = ga_mse;
aggregated.ga.rmse = ga_rmse;
aggregated.ga.mae = ga_mae;
aggregated.ga.mape = ga_mape;
aggregated.ga.nrmse = ga_nrmse;
aggregated.ga.r2 = ga_r2;
aggregated.ga.params = ga_params_all;

aggregated.eo.mse = eo_mse;
aggregated.eo.rmse = eo_rmse;
aggregated.eo.mae = eo_mae;
aggregated.eo.mape = eo_mape;
aggregated.eo.nrmse = eo_nrmse;
aggregated.eo.r2 = eo_r2;
aggregated.eo.params = eo_params_all;

save('aggregated_results.mat', 'aggregated');
fprintf('\nSaved aggregated_results.mat\n');
