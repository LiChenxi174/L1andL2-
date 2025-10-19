%% L1和L2正则化特征选择差异的数学解释和可视化
% 作者说明：这个代码通过多个角度展示L1和L2正则化的数学差异

clear; clc; close all;

%% 1. 几何直观：约束区域的形状差异
figure('Position', [100, 100, 1200, 400]);

% L1约束区域 (菱形)
subplot(1,3,1);
theta = linspace(0, 2*pi, 1000);
% L1约束: |w1| + |w2| <= C
C = 1;
w1_l1 = [];
w2_l1 = [];
for t = theta
    if t >= 0 && t < pi/2
        w1 = C * cos(t);
        w2 = C - abs(w1);
    elseif t >= pi/2 && t < pi
        w1 = -C * cos(t-pi/2);
        w2 = C - abs(w1);
    elseif t >= pi && t < 3*pi/2
        w1 = -C * cos(t-pi);
        w2 = -(C - abs(w1));
    else
        w1 = C * cos(t-3*pi/2);
        w2 = -(C - abs(w1));
    end
    w1_l1 = [w1_l1, w1];
    w2_l1 = [w2_l1, w2];
end

fill(w1_l1, w2_l1, [0.7, 0.9, 1], 'EdgeColor', 'blue', 'LineWidth', 2);
hold on;
plot([0 0], [-1.5 1.5], 'k--', 'LineWidth', 1);
plot([-1.5 1.5], [0 0], 'k--', 'LineWidth', 1);
plot([1 0 -1 0 1], [0 1 0 -1 0], 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'red');
title('L1约束区域 (|w_1| + |w_2| ≤ C)');
xlabel('w_1'); ylabel('w_2');
grid on; axis equal; axis([-1.5 1.5 -1.5 1.5]);
text(0.1, 1.1, '尖锐顶点', 'FontSize', 12, 'Color', 'red');

% L2约束区域 (圆形)
subplot(1,3,2);
theta_circle = linspace(0, 2*pi, 100);
w1_l2 = cos(theta_circle);
w2_l2 = sin(theta_circle);

fill(w1_l2, w2_l2, [0.7, 1, 0.7], 'EdgeColor', 'green', 'LineWidth', 2);
hold on;
plot([0 0], [-1.5 1.5], 'k--', 'LineWidth', 1);
plot([-1.5 1.5], [0 0], 'k--', 'LineWidth', 1);
title('L2约束区域 (w_1^2 + w_2^2 ≤ C^2)');
xlabel('w_1'); ylabel('w_2');
grid on; axis equal; axis([-1.5 1.5 -1.5 1.5]);
text(0.1, 1.1, '平滑圆形', 'FontSize', 12, 'Color', 'green');

% 对比图：等高线与约束区域的交点
subplot(1,3,3);
% 绘制损失函数的等高线（椭圆形）
[W1, W2] = meshgrid(-2:0.1:2, -2:0.1:2);
% 假设损失函数为二次形式：L = (w1-1.5)^2 + 0.5*(w2-1)^2
Loss = (W1-1.5).^2 + 0.5*(W2-1).^2;
contour(W1, W2, Loss, [0.5:0.5:3], 'k-', 'LineWidth', 1);
hold on;

% L1约束
fill(w1_l1, w2_l1, [0.7, 0.9, 1], 'FaceAlpha', 0.3, 'EdgeColor', 'blue', 'LineWidth', 2);
% L2约束
fill(w1_l2, w2_l2, [0.7, 1, 0.7], 'FaceAlpha', 0.3, 'EdgeColor', 'green', 'LineWidth', 2);

% 标记最优解
plot(0, 1, 'ro', 'MarkerSize', 10, 'MarkerFaceColor', 'red');  % L1最优解（在坐标轴上）
plot(0.8, 0.6, 'go', 'MarkerSize', 10, 'MarkerFaceColor', 'green');  % L2最优解（不在坐标轴上）

title('等高线与约束区域的交点');
xlabel('w_1'); ylabel('w_2');
legend('损失函数等高线', 'L1约束', 'L2约束', 'L1最优解', 'L2最优解', 'Location', 'best');
grid on; axis equal; axis([-2 2 -2 2]);

sgtitle('L1和L2正则化约束区域的几何差异', 'FontSize', 16);

%% 2. 数学原理：导数和梯度的差异
figure('Position', [100, 600, 1200, 400]);

% L1正则化项及其"导数"
subplot(1,3,1);
w = -2:0.01:2;
l1_penalty = abs(w);
plot(w, l1_penalty, 'b-', 'LineWidth', 3);
hold on;
plot([0 0], [0 2.5], 'r--', 'LineWidth', 2);
xlabel('权重 w'); ylabel('L1惩罚项 |w|');
title('L1正则化项：|w|');
grid on;
text(0.1, 1, '在w=0处不可导', 'FontSize', 12, 'Color', 'red');
text(0.5, 1.5, '斜率 = +1', 'FontSize', 12);
text(-0.5, 1.5, '斜率 = -1', 'FontSize', 12);

% L1的"次梯度"
subplot(1,3,2);
w_grad = -2:0.1:2;
l1_subgrad = sign(w_grad);
l1_subgrad(w_grad == 0) = NaN;  % 在0处不定义
plot(w_grad, l1_subgrad, 'bo-', 'LineWidth', 2, 'MarkerSize', 6);
hold on;
plot([0 0], [-2 2], 'r--', 'LineWidth', 2);
plot([-0.1 0.1], [-1 1], 'ro-', 'LineWidth', 3, 'MarkerSize', 8);
xlabel('权重 w'); ylabel('∂|w|/∂w (次梯度)');
title('L1的次梯度');
ylim([-1.5 1.5]); grid on;
text(0.1, 0.5, '在w=0处可以是[-1,1]', 'FontSize', 12, 'Color', 'red');

% L2正则化项及其导数
subplot(1,3,3);
l2_penalty = w.^2;
l2_grad = 2*w;
yyaxis left;
plot(w, l2_penalty, 'g-', 'LineWidth', 3);
ylabel('L2惩罚项 w²', 'Color', 'g');
yyaxis right;
plot(w, l2_grad, 'm-', 'LineWidth', 3);
ylabel('导数 2w', 'Color', 'm');
xlabel('权重 w');
title('L2正则化项：w² 及其导数');
grid on;
text(0.1, 0.5, '在w=0处导数=0', 'FontSize', 12, 'Color', 'red');

sgtitle('L1和L2正则化的数学性质差异', 'FontSize', 16);

%% 3. 优化过程仿真：展示权重收敛过程
figure('Position', [100, 1100, 1200, 400]);

% 生成简单的回归数据
rng(42);  % 设置随机种子
n_samples = 100;
n_features = 5;
X = randn(n_samples, n_features);
% 只有前2个特征有用，后3个是噪声
true_weights = [2; -1.5; 0; 0; 0];
y = X * true_weights + 0.1 * randn(n_samples, 1);

% 标准化数据
X = (X - mean(X)) ./ std(X);
y = y - mean(y);

% 参数设置
lambda = 0.1;
learning_rate = 0.01;
n_iterations = 1000;

% L1正则化优化（使用软阈值算子）
weights_l1 = zeros(n_features, n_iterations);
w_l1 = randn(n_features, 1) * 0.1;  % 初始权重

for iter = 1:n_iterations
    % 计算梯度
    pred = X * w_l1;
    grad = X' * (pred - y) / n_samples;
    
    % 梯度下降更新
    w_l1 = w_l1 - learning_rate * grad;
    
    % L1软阈值算子（实现稀疏性）
    threshold = learning_rate * lambda;
    w_l1 = sign(w_l1) .* max(abs(w_l1) - threshold, 0);
    
    weights_l1(:, iter) = w_l1;
end

% L2正则化优化
weights_l2 = zeros(n_features, n_iterations);
w_l2 = randn(n_features, 1) * 0.1;  % 初始权重

for iter = 1:n_iterations
    % 计算梯度
    pred = X * w_l2;
    grad = X' * (pred - y) / n_samples + lambda * w_l2;  % 加上L2梯度
    
    % 梯度下降更新
    w_l2 = w_l2 - learning_rate * grad;
    
    weights_l2(:, iter) = w_l2;
end

% 绘制权重演化过程
subplot(1,2,1);
colors = {'r-', 'b-', 'g-', 'm-', 'c-'};
for i = 1:n_features
    plot(1:n_iterations, weights_l1(i, :), colors{i}, 'LineWidth', 2);
    hold on;
end
xlabel('迭代次数'); ylabel('权重值');
title('L1正则化：权重演化过程');
legend({'特征1(重要)', '特征2(重要)', '特征3(噪声)', '特征4(噪声)', '特征5(噪声)'}, 'Location', 'best');
grid on;

subplot(1,2,2);
for i = 1:n_features
    plot(1:n_iterations, weights_l2(i, :), colors{i}, 'LineWidth', 2);
    hold on;
end
xlabel('迭代次数'); ylabel('权重值');
title('L2正则化：权重演化过程');
legend({'特征1(重要)', '特征2(重要)', '特征3(噪声)', '特征4(噪声)', '特征5(噪声)'}, 'Location', 'best');
grid on;

sgtitle('L1和L2正则化的特征选择效果对比', 'FontSize', 16);

%% 4. 数值结果对比
fprintf('\n=== L1和L2正则化结果对比 ===\n');
fprintf('真实权重: [%.1f, %.1f, %.1f, %.1f, %.1f]\n', true_weights);
fprintf('L1最终权重: [%.3f, %.3f, %.3f, %.3f, %.3f]\n', weights_l1(:, end));
fprintf('L2最终权重: [%.3f, %.3f, %.3f, %.3f, %.3f]\n', weights_l2(:, end));

% 计算稀疏性（权重接近0的个数）
threshold_sparse = 1e-3;
l1_sparse_count = sum(abs(weights_l1(:, end)) < threshold_sparse);
l2_sparse_count = sum(abs(weights_l2(:, end)) < threshold_sparse);

fprintf('\nL1正则化筛选掉的特征数: %d\n', l1_sparse_count);
fprintf('L2正则化筛选掉的特征数: %d\n', l2_sparse_count);

%% 5. 理论解释图
figure('Position', [100, 1600, 800, 600]);

% 软阈值函数可视化
w_input = -3:0.01:3;
lambda_vals = [0.5, 1.0, 1.5];
colors_thresh = {'r-', 'g-', 'b-'};

subplot(2,2,1);
for i = 1:length(lambda_vals)
    lam = lambda_vals(i);
    soft_thresh = sign(w_input) .* max(abs(w_input) - lam, 0);
    plot(w_input, soft_thresh, colors_thresh{i}, 'LineWidth', 2);
    hold on;
end
plot(w_input, w_input, 'k--', 'LineWidth', 1);
xlabel('输入权重'); ylabel('软阈值输出');
title('L1软阈值算子');
legend('λ=0.5', 'λ=1.0', 'λ=1.5', '恒等线', 'Location', 'best');
grid on;

% L2收缩效果
subplot(2,2,2);
for i = 1:length(lambda_vals)
    lam = lambda_vals(i);
    l2_shrink = w_input ./ (1 + lam);
    plot(w_input, l2_shrink, colors_thresh{i}, 'LineWidth', 2);
    hold on;
end
plot(w_input, w_input, 'k--', 'LineWidth', 1);
xlabel('输入权重'); ylabel('L2收缩输出');
title('L2权重收缩');
legend('λ=0.5', 'λ=1.0', 'λ=1.5', '恒等线', 'Location', 'best');
grid on;

% 正则化路径
subplot(2,1,2);
lambda_path = logspace(-3, 1, 50);
w1_path_l1 = zeros(size(lambda_path));
w2_path_l1 = zeros(size(lambda_path));
w1_path_l2 = zeros(size(lambda_path));
w2_path_l2 = zeros(size(lambda_path));

% 简化的二维情况
X_simple = randn(50, 2);
w_true_simple = [1.5; 0.8];
y_simple = X_simple * w_true_simple + 0.1 * randn(50, 1);

for i = 1:length(lambda_path)
    lam = lambda_path(i);
    
    % L1解（解析解的近似）
    XtX = X_simple' * X_simple / size(X_simple, 1);
    Xty = X_simple' * y_simple / size(X_simple, 1);
    
    % 使用坐标下降求解L1
    w_l1_temp = [0; 0];
    for coord_iter = 1:100
        for j = 1:2
            % 计算其他权重固定时的最优解
            residual = Xty(j) - XtX(j, :) * w_l1_temp + XtX(j, j) * w_l1_temp(j);
            w_l1_temp(j) = sign(residual) * max(abs(residual) - lam, 0) / XtX(j, j);
        end
    end
    w1_path_l1(i) = w_l1_temp(1);
    w2_path_l1(i) = w_l1_temp(2);
    
    % L2解（解析解）
    w_l2_temp = (XtX + lam * eye(2)) \ Xty;
    w1_path_l2(i) = w_l2_temp(1);
    w2_path_l2(i) = w_l2_temp(2);
end

semilogx(lambda_path, w1_path_l1, 'r-', 'LineWidth', 2);
hold on;
semilogx(lambda_path, w2_path_l1, 'r--', 'LineWidth', 2);
semilogx(lambda_path, w1_path_l2, 'b-', 'LineWidth', 2);
semilogx(lambda_path, w2_path_l2, 'b--', 'LineWidth', 2);
xlabel('正则化参数 λ'); ylabel('权重值');
title('正则化路径对比');
legend('L1: w_1', 'L1: w_2', 'L2: w_1', 'L2: w_2', 'Location', 'best');
grid on;

sgtitle('L1和L2正则化的数学机制对比', 'FontSize', 16);

%% 总结
fprintf('\n=== 数学原理总结 ===\n');
fprintf('1. 几何角度：\n');
fprintf('   - L1约束区域是菱形，在坐标轴上有尖锐顶点\n');
fprintf('   - L2约束区域是圆形，处处平滑\n');
fprintf('   - 等高线与L1约束区域的交点容易出现在坐标轴上（某个权重为0）\n\n');

fprintf('2. 导数角度：\n');
fprintf('   - L1在w=0处不可导，次梯度可以取[-1,1]内任意值\n');
fprintf('   - L2在w=0处导数为0，梯度连续\n');
fprintf('   - L1的不可导性使得权重容易"卡"在0处\n\n');

fprintf('3. 优化角度：\n');
fprintf('   - L1使用软阈值算子，直接将小权重置零\n');
fprintf('   - L2只是按比例收缩权重，不会产生精确的零\n');
fprintf('   - L1的稀疏解是其数学性质的直接结果\n');