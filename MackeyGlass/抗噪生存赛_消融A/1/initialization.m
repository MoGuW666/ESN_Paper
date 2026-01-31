function X = initialization(N, dim, ub, lb)
% 初始化粒子群位置矩阵
% 输入:
%   N: 粒子数量
%   dim: 问题维度
%   ub: 上界向量
%   lb: 下界向量
% 输出:
%   X: N×dim的初始化位置矩阵

    % 确保上下界是行向量
    if iscolumn(lb), lb = lb'; end
    if iscolumn(ub), ub = ub'; end
    
    X = lb + (ub - lb) .* rand(N, dim);
end