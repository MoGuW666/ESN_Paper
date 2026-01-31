% Aggregate results from multiple esn_robustness_results*.mat files
% Place this script in the folder containing the result files and run it.

clear; clc;

pattern = 'esn_robustness_results*.mat';
files = dir(pattern);

if isempty(files)
    error('No result files found for pattern: %s', pattern);
end

fprintf('Found %d result files:\n', numel(files));
for i = 1:numel(files)
    fprintf('  %s\n', files(i).name);
end

eo_mse = []; eo_rmse = []; eo_mae = []; eo_mape = []; eo_nrmse = []; eo_r2 = [];
eps_mse = []; eps_rmse = []; eps_mae = []; eps_mape = []; eps_nrmse = []; eps_r2 = [];

eo_params_all = [];
eps_params_all = [];

skipped = 0;

for i = 1:numel(files)
    data = load(files(i).name);
    if ~isfield(data, 'results')
        warning('Skipping %s (missing results)', files(i).name);
        skipped = skipped + 1;
        continue;
    end

    results = data.results;

    if isfield(results, 'eo_esn') && ~isempty(results.eo_esn)
        if isfield(results.eo_esn, 'mse')
            eo_mse = [eo_mse; [results.eo_esn.mse]'];
        end
        eo_rmse = [eo_rmse; [results.eo_esn.rmse]'];
        eo_mae = [eo_mae; [results.eo_esn.mae]'];
        eo_mape = [eo_mape; [results.eo_esn.mape]'];
        eo_nrmse = [eo_nrmse; [results.eo_esn.nrmse]'];
        eo_r2 = [eo_r2; [results.eo_esn.r2]'];

        if isfield(results.eo_esn, 'params') && ~isempty(results.eo_esn(1).params)
            param_dim = numel(results.eo_esn(1).params);
            eo_params = reshape([results.eo_esn.params], param_dim, [])';
            eo_params_all = [eo_params_all; eo_params];
        end
    end

    if isfield(results, 'eo_esn_eps') && ~isempty(results.eo_esn_eps)
        if isfield(results.eo_esn_eps, 'mse')
            eps_mse = [eps_mse; [results.eo_esn_eps.mse]'];
        end
        eps_rmse = [eps_rmse; [results.eo_esn_eps.rmse]'];
        eps_mae = [eps_mae; [results.eo_esn_eps.mae]'];
        eps_mape = [eps_mape; [results.eo_esn_eps.mape]'];
        eps_nrmse = [eps_nrmse; [results.eo_esn_eps.nrmse]'];
        eps_r2 = [eps_r2; [results.eo_esn_eps.r2]'];

        if isfield(results.eo_esn_eps, 'params') && ~isempty(results.eo_esn_eps(1).params)
            param_dim = numel(results.eo_esn_eps(1).params);
            eps_params = reshape([results.eo_esn_eps.params], param_dim, [])';
            eps_params_all = [eps_params_all; eps_params];
        end
    end
end

fprintf('\nSummary across %d files (skipped %d):\n', numel(files), skipped);
fprintf('Total runs collected: EO-ESN(MSE)=%d, EO-ESN(ε)=%d\n', numel(eo_rmse), numel(eps_rmse));

fprintf('\n=== EO-ESN (MSE) (normalized [0,1]) ===\n');
if ~isempty(eo_rmse)
    if ~isempty(eo_mse)
        fprintf('MSE   : %.6f ± %.6f\n', mean(eo_mse), std(eo_mse));
    end
    fprintf('RMSE  : %.6f ± %.6f\n', mean(eo_rmse), std(eo_rmse));
    fprintf('MAE   : %.6f ± %.6f\n', mean(eo_mae), std(eo_mae));
    fprintf('MAPE  : %.2f ± %.2f\n', mean(eo_mape), std(eo_mape));
    fprintf('NRMSE : %.6f ± %.6f\n', mean(eo_nrmse), std(eo_nrmse));
    fprintf('R2    : %.4f ± %.4f\n', mean(eo_r2), std(eo_r2));
else
    fprintf('No EO-ESN (MSE) results found.\n');
end

fprintf('\n=== EO-ESN (ε-Insensitive) (normalized [0,1]) ===\n');
if ~isempty(eps_rmse)
    if ~isempty(eps_mse)
        fprintf('MSE   : %.6f ± %.6f\n', mean(eps_mse), std(eps_mse));
    end
    fprintf('RMSE  : %.6f ± %.6f\n', mean(eps_rmse), std(eps_rmse));
    fprintf('MAE   : %.6f ± %.6f\n', mean(eps_mae), std(eps_mae));
    fprintf('MAPE  : %.2f ± %.2f\n', mean(eps_mape), std(eps_mape));
    fprintf('NRMSE : %.6f ± %.6f\n', mean(eps_nrmse), std(eps_nrmse));
    fprintf('R2    : %.4f ± %.4f\n', mean(eps_r2), std(eps_r2));
else
    fprintf('No EO-ESN (ε) results found.\n');
end

if ~isempty(eo_rmse) && ~isempty(eps_rmse)
    fprintf('\n=== Relative Improvement (ε vs MSE) ===\n');
    if ~isempty(eo_mse) && ~isempty(eps_mse)
        fprintf('MSE   : %.2f%%\n', (mean(eo_mse) - mean(eps_mse)) / mean(eo_mse) * 100);
    end
    fprintf('RMSE  : %.2f%%\n', (mean(eo_rmse) - mean(eps_rmse)) / mean(eo_rmse) * 100);
    fprintf('MAE   : %.2f%%\n', (mean(eo_mae) - mean(eps_mae)) / mean(eo_mae) * 100);
    fprintf('MAPE  : %.2f%%\n', (mean(eo_mape) - mean(eps_mape)) / mean(eo_mape) * 100);
    fprintf('NRMSE : %.2f%%\n', (mean(eo_nrmse) - mean(eps_nrmse)) / mean(eo_nrmse) * 100);
end

if ~isempty(eo_params_all)
    fprintf('\nEO-ESN (MSE) params (mean ± std):\n');
    fprintf('  N_res          : %.2f ± %.2f\n', mean(eo_params_all(:,1)), std(eo_params_all(:,1)));
    fprintf('  spectral_radius: %.4f ± %.4f\n', mean(eo_params_all(:,2)), std(eo_params_all(:,2)));
    fprintf('  density        : %.4f ± %.4f\n', mean(eo_params_all(:,3)), std(eo_params_all(:,3)));
end

if ~isempty(eps_params_all)
    fprintf('\nEO-ESN (ε) params (mean ± std):\n');
    fprintf('  N_res          : %.2f ± %.2f\n', mean(eps_params_all(:,1)), std(eps_params_all(:,1)));
    fprintf('  spectral_radius: %.4f ± %.4f\n', mean(eps_params_all(:,2)), std(eps_params_all(:,2)));
    fprintf('  density        : %.4f ± %.4f\n', mean(eps_params_all(:,3)), std(eps_params_all(:,3)));
    fprintf('  C              : %.4g ± %.4g\n', mean(eps_params_all(:,4)), std(eps_params_all(:,4)));
    fprintf('  epsilon        : %.4g ± %.4g\n', mean(eps_params_all(:,5)), std(eps_params_all(:,5)));
end

aggregated.eo.mse = eo_mse;
aggregated.eo.rmse = eo_rmse;
aggregated.eo.mae = eo_mae;
aggregated.eo.mape = eo_mape;
aggregated.eo.nrmse = eo_nrmse;
aggregated.eo.r2 = eo_r2;
aggregated.eo.params = eo_params_all;

aggregated.eps.mse = eps_mse;
aggregated.eps.rmse = eps_rmse;
aggregated.eps.mae = eps_mae;
aggregated.eps.mape = eps_mape;
aggregated.eps.nrmse = eps_nrmse;
aggregated.eps.r2 = eps_r2;
aggregated.eps.params = eps_params_all;

aggregated.meta.files = {files.name}';
aggregated.meta.skipped = skipped;

save('aggregated_robustness_results.mat', 'aggregated');
fprintf('\nSaved aggregated_robustness_results.mat\n');
