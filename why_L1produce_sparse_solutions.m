%% L1正则化稀疏化效果演示
% 演示为什么L1正则化可以让无关参数变为0，只保留有用参数

clear; clc; close all;

%% 1. 生成模拟数据
rng(42); % 设置随机种子，确保结果可重现

% 数据参数
n_samples = 100;    % 样本数量
n_features = 20;    % 特征数量
n_relevant = 5;     % 真正有用的特征数量

% 生成输入特征矩阵X (标准正态分布)
X = randn(n_samples, n_features);

% 生成真实权重向量 (只有前5个特征有用，其余为0)
w_true = zeros(n_features, 1);
w_true(1:n_relevant) = [3, -2, 1.5, -4, 2.5]; % 有用特征的真实权重

% 生成目标值y (加入少量噪声)
noise = 0.1 * randn(n_samples, 1);
y = X * w_true + noise;

% 标准化特征矩阵
X = (X - mean(X)) ./ std(X);

fprintf('数据生成完成:\n');
fprintf('- 样本数: %d\n', n_samples);
fprintf('- 特征数: %d (其中有用特征: %d)\n', n_features, n_relevant);
fprintf('- 真实权重向量前5个元素: [%.1f, %.1f, %.1f, %.1f, %.1f]\n', w_true(1:5));

%% 2. 定义损失函数和梯度
% L1正则化的损失函数: Loss = 0.5*||Xw - y||^2 + lambda*||w||_1
% 其中 ||w||_1 = sum(|w_i|) 是L1范数

% 计算损失函数
compute_loss = @(X, y, w, lambda) 0.5 * norm(X*w - y)^2 + lambda * norm(w, 1);

% 计算梯度 (L1正则化的梯度在w=0处使用次梯度)
compute_gradient = @(X, y, w, lambda) X' * (X*w - y) + lambda * sign(w);

%% 3. 梯度下降优化 (使用软阈值函数处理L1正则化)
function w_new = soft_threshold(w, threshold)
    % 软阈值函数：L1正则化的关键
    % w_new = sign(w) * max(|w| - threshold, 0)
    w_new = sign(w) .* max(abs(w) - threshold, 0);
end

% 优化参数
learning_rate = 0.01;
max_iterations = 1000;
lambda_values = [0, 0.1, 0.5, 1.0]; % 不同的正则化强度

% 存储结果
results = cell(length(lambda_values), 1);

%% 4. 对不同的lambda值进行优化
for idx = 1:length(lambda_values)
    lambda = lambda_values(idx);
    
    % 初始化权重
    w = randn(n_features, 1) * 0.1;
    
    % 存储训练过程
    loss_history = zeros(max_iterations, 1);
    weight_history = zeros(n_features, max_iterations);
    sparsity_history = zeros(max_iterations, 1);
    
    fprintf('\n开始训练 (lambda = %.1f):\n', lambda);
    
    % 梯度下降迭代
    for iter = 1:max_iterations
        % 计算梯度
        gradient = X' * (X*w - y);
        
        % 更新权重 (使用软阈值函数处理L1正则化)
        w = w - learning_rate * gradient;
        w = soft_threshold(w, learning_rate * lambda);
        
        % 记录训练过程
        loss_history(iter) = compute_loss(X, y, w, lambda);
        weight_history(:, iter) = w;
        sparsity_history(iter) = sum(abs(w) < 1e-3) / n_features * 100; % 稀疏度百分比
        
        % 每100次迭代显示进度
        if mod(iter, 200) == 0
            fprintf('  迭代 %d: 损失 = %.4f, 稀疏度 = %.1f%%\n', ...
                iter, loss_history(iter), sparsity_history(iter));
        end
    end
    
    % 保存结果
    results{idx} = struct(...
        'lambda', lambda, ...
        'final_weights', w, ...
        'loss_history', loss_history, ...
        'weight_history', weight_history, ...
        'sparsity_history', sparsity_history ...
    );
    
    fprintf('  最终权重中为0的参数数量: %d/%d\n', sum(abs(w) < 1e-3), n_features);
end

%% 5. 可视化结果
figure('Position', [100, 100, 1200, 800]);

% 子图1：权重变化过程
subplot(2, 3, 1);
hold on;
colors = ['b', 'g', 'r', 'm'];
for idx = 1:length(lambda_values)
    lambda = lambda_values(idx);
    w_final = results{idx}.final_weights;
    
    bar((idx-1)*n_features + (1:n_features), w_final, colors(idx));
end
title('不同λ值下的最终权重');
xlabel('特征索引');
ylabel('权重值');
legend(cellstr(num2str(lambda_values', 'λ=%.1f')), 'Location', 'best');
grid on;

% 子图2：权重演化过程 (λ=1.0的情况)
subplot(2, 3, 2);
weight_evolution = results{4}.weight_history; % λ=1.0
imagesc(weight_evolution);
colorbar;
title('权重演化过程 (λ=1.0)');
xlabel('迭代次数');
ylabel('特征索引');
% 使用自定义红蓝配色方案
red_blue_map = [linspace(0, 1, 128)', linspace(0, 1, 128)', ones(128, 1); ...
                ones(128, 1), linspace(1, 0, 128)', linspace(1, 0, 128)'];
colormap(gca, red_blue_map);

% 子图3：损失函数下降
subplot(2, 3, 3);
hold on;
for idx = 1:length(lambda_values)
    plot(results{idx}.loss_history, colors(idx), 'LineWidth', 2);
end
title('损失函数收敛过程');
xlabel('迭代次数');
ylabel('损失值');
legend(cellstr(num2str(lambda_values', 'λ=%.1f')), 'Location', 'best');
grid on;

% 子图4：稀疏度变化
subplot(2, 3, 4);
hold on;
for idx = 2:length(lambda_values) % 跳过λ=0的情况
    plot(results{idx}.sparsity_history, colors(idx), 'LineWidth', 2);
end
title('稀疏度变化过程');
xlabel('迭代次数');
ylabel('稀疏度 (%)');
legend(cellstr(num2str(lambda_values(2:end)', 'λ=%.1f')), 'Location', 'best');
grid on;

% 子图5：权重大小随迭代变化 (前10个特征)
subplot(2, 3, 5);
weight_norms = sqrt(sum(results{4}.weight_history(1:10, :).^2, 1));
plot(weight_norms, 'LineWidth', 2);
title('前10个特征权重L2范数变化 (λ=1.0)');
xlabel('迭代次数');
ylabel('权重L2范数');
grid on;

% 子图6：真实权重 vs 学习权重对比
subplot(2, 3, 6);
x_pos = 1:n_features;
bar(x_pos - 0.2, w_true, 0.4, 'b', 'DisplayName', '真实权重');
hold on;
bar(x_pos + 0.2, results{3}.final_weights, 0.4, 'r', 'DisplayName', 'L1学习权重(λ=0.5)');
title('真实权重 vs L1正则化学习权重');
xlabel('特征索引');
ylabel('权重值');
legend('Location', 'best');
grid on;

sgtitle('L1正则化稀疏化效果演示', 'FontSize', 16, 'FontWeight', 'bold');

%% 6. 分析结果并输出总结
fprintf('\n=== 实验结果分析 ===\n');
fprintf('真实模型中有用特征数量: %d\n\n', n_relevant);

for idx = 1:length(lambda_values)
    lambda = lambda_values(idx);
    w_final = results{idx}.final_weights;
    
    % 计算稀疏度
    sparsity = sum(abs(w_final) < 1e-3) / n_features * 100;
    
    % 计算与真实权重的误差
    error = norm(w_final - w_true);
    
    % 检查特征选择准确性
    selected_features = find(abs(w_final) >= 1e-3);
    true_features = find(abs(w_true) >= 1e-3);
    correct_selection = length(intersect(selected_features, true_features));
    
    fprintf('λ = %.1f:\n', lambda);
    fprintf('  - 最终稀疏度: %.1f%%\n', sparsity);
    fprintf('  - 选择的特征数量: %d\n', length(selected_features));
    fprintf('  - 正确选择的有用特征: %d/%d\n', correct_selection, n_relevant);
    fprintf('  - 权重误差: %.4f\n', error);
    fprintf('  - 非零权重: %s\n', mat2str(selected_features, 2));
    fprintf('\n');
end

%% 7. 演示L1 vs L2正则化的区别
fprintf('=== L1 vs L2 正则化对比 ===\n');

% L2正则化 (岭回归)
lambda_l2 = 0.5;
w_l2 = (X'*X + lambda_l2*eye(n_features)) \ (X'*y);

% L1正则化结果 (已经计算过)
w_l1 = results{3}.final_weights; % λ=0.5

fprintf('L2正则化 (λ=0.5):\n');
fprintf('  - 权重全部非零: %d/%d\n', sum(abs(w_l2) >= 1e-3), n_features);
fprintf('  - 最大权重幅值: %.4f\n', max(abs(w_l2)));
fprintf('  - 权重L2范数: %.4f\n', norm(w_l2));

fprintf('\nL1正则化 (λ=0.5):\n');
fprintf('  - 权重非零数量: %d/%d\n', sum(abs(w_l1) >= 1e-3), n_features);
fprintf('  - 稀疏度: %.1f%%\n', sum(abs(w_l1) < 1e-3)/n_features*100);
fprintf('  - 权重L1范数: %.4f\n', norm(w_l1, 1));

% 对比图
figure('Position', [150, 150, 800, 400]);
subplot(1, 2, 1);
bar(1:n_features, w_l2, 'b');
title('L2正则化权重 (λ=0.5)');
xlabel('特征索引');
ylabel('权重值');
grid on;

subplot(1, 2, 2);
bar(1:n_features, w_l1, 'r');
title('L1正则化权重 (λ=0.5)');
xlabel('特征索引');
ylabel('权重值');
grid on;

sgtitle('L1 vs L2 正则化效果对比', 'FontSize', 14, 'FontWeight', 'bold');

fprintf('\n=== 关键洞察 ===\n');
fprintf('1. L1正则化通过软阈值函数将小权重直接置零\n');
fprintf('2. λ值越大，稀疏度越高，但可能过度剪枝\n');
fprintf('3. L1正则化能自动进行特征选择，L2正则化不能\n');
fprintf('4. 合适的λ值能准确识别真正有用的特征\n');