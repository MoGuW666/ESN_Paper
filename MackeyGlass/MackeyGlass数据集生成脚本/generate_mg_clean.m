clear; clc;

% --- 1. 参数设置 ---
tau = 17;               % 延迟参数
dt = 0.1;               % 积分步长
beta = 0.2;             % 增益
gamma = 0.1;            % 衰减
n = 10;                 % 非线性幂次

% 样本规划
washout = 1000;         % 丢弃前1000个瞬态点
train_len = 7000;       % 训练长度
test_len = 3000;        % 测试长度
total_steps = washout + train_len + test_len;

% --- 2. 初始化 ---
x = zeros(total_steps, 1);
val_lag = round(tau / dt);
x(1 : val_lag) = 1.2;   % 初始历史状态

% --- 3. RK4 核心生成 ---
for t = val_lag : total_steps - 1
    x_t = x(t);
    x_tau = x(t - val_lag + 1); % MATLAB 索引修正
    
    % MG 方程
    mg_eq = @(xt, xtau) (beta * xtau) / (1 + xtau^n) - gamma * xt;
    
    k1 = dt * mg_eq(x_t, x_tau);
    k2 = dt * mg_eq(x_t + 0.5*k1, x_tau);
    k3 = dt * mg_eq(x_t + 0.5*k2, x_tau);
    k4 = dt * mg_eq(x_t + k3, x_tau);
    
    x(t+1) = x(t) + (k1 + 2*k2 + 2*k3 + k4) / 6;
end

% --- 4. 后处理与高精度保存 ---
data = x(washout + 1 : end); % 提取稳定数据
filename = 'mackey_glass_clean.csv';

% 使用高精度写入
% 如果是新版 MATLAB (R2019a+)
if exist('writematrix', 'file')
    writematrix(data, filename); 
else
    % 如果是旧版，强制保留 12 位有效数字，避免精度损失
    dlmwrite(filename, data, 'precision', '%.12f');
end

% --- 5. 验证输出 ---
fprintf('========================================\n');
fprintf('数据集生成成功！\n');
fprintf('文件名: %s\n', filename);
fprintf('数据行数: %d\n', length(data));
fprintf('数据范围: [%.4f, %.4f]\n', min(data), max(data));
fprintf('提示: 已启用高精度保存，保留了微小混沌特征。\n');
fprintf('========================================\n');
