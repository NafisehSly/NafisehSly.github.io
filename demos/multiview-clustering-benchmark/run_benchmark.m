% Reproducible synthetic multi-view clustering baseline demonstration.
% Requires Statistics and Machine Learning Toolbox for kmeans.
clear; clc;

cfg.seed = 20261202;
cfg.nPerCluster = 60;
cfg.nClusters = 3;
cfg.featuresPerView = 4;
cfg.noiseStd = 0.65;
cfg.replicates = 10;

rng(cfg.seed, 'twister');
allRows = zeros(cfg.replicates * 2, 6);
row = 0;

for rep = 1:cfg.replicates
    [views, truth] = makeSyntheticViews(cfg, cfg.seed + rep - 1);

    % Baseline 1: ordinary k-means on feature concatenation.
    fused = [zscore(views{1}), zscore(views{2})];
    pred = kmeans(fused, cfg.nClusters, 'Replicates', 5, 'MaxIter', 300);
    row = row + 1;
    allRows(row,:) = [rep, 1, cfg.seed + rep - 1, cfg.nClusters, ...
        cfg.noiseStd, adjustedRandIndex(truth, pred)];

    % Baseline 2: average per-view co-association, then spectral clustering.
    C = zeros(numel(truth));
    for v = 1:numel(views)
        X = zscore(views{v});
        labels = kmeans(X, cfg.nClusters, 'Replicates', 5, 'MaxIter', 300);
        C = C + double(labels(:) == labels(:)');
    end
    C = C / numel(views);
    pred = spectralFromAffinity(C, cfg.nClusters);
    row = row + 1;
    allRows(row,:) = [rep, 2, cfg.seed + rep - 1, cfg.nClusters, ...
        cfg.noiseStd, adjustedRandIndex(truth, pred)];
end

T = array2table(allRows, 'VariableNames', ...
    {'replicate','method_id','seed','n_clusters','noise_std','ari'});
T.method = categorical(T.method_id, [1 2], ...
    {'kmeans_concatenated','mean_coclustering_spectral'});
T = movevars(T, 'method', 'After', 'method_id');
outDir = fullfile(pwd, 'results');
if ~exist(outDir, 'dir'), mkdir(outDir); end
writetable(T, fullfile(outDir, 'metrics.csv'));
fprintf('Saved %d synthetic evaluation rows to %s\n', height(T), ...
    fullfile(outDir, 'metrics.csv'));
disp(cfg);

function [views, y] = makeSyntheticViews(cfg, seed)
    rng(seed, 'twister');
    k = cfg.nClusters;
    n = cfg.nPerCluster;
    d = cfg.featuresPerView;
    y = repelem((1:k)', n);
    % Independent view-specific cluster centers with a shared sample partition.
    centers1 = 2.5 * randn(k, d);
    centers2 = 2.5 * randn(k, d);
    views = {centers1(y,:) + cfg.noiseStd * randn(k*n,d), ...
             centers2(y,:) + cfg.noiseStd * randn(k*n,d)};
end

function labels = spectralFromAffinity(A, k)
    A = (A + A') / 2;
    A(1:size(A,1)+1:end) = 0;
    degree = sum(A, 2);
    invSqrt = 1 ./ sqrt(max(degree, eps));
    L = eye(size(A)) - (invSqrt .* A) .* invSqrt';
    L = (L + L') / 2;
    [V, D] = eig(L, 'vector');
    [~, ix] = sort(real(D), 'ascend');
    embedding = real(V(:, ix(1:k)));
    norms = max(vecnorm(embedding, 2, 2), eps);
    embedding = embedding ./ norms;
    labels = kmeans(embedding, k, 'Replicates', 5, 'MaxIter', 300);
end

function ari = adjustedRandIndex(a, b)
    [~, ~, a] = unique(a(:));
    [~, ~, b] = unique(b(:));
    n = numel(a);
    contingency = accumarray([a(:), b(:)], 1);
    choose2 = @(x) x .* (x - 1) / 2;
    sumCells = sum(choose2(contingency(:)));
    sumRows = sum(choose2(sum(contingency, 2)));
    sumCols = sum(choose2(sum(contingency, 1)));
    total = choose2(n);
    expected = sumRows * sumCols / total;
    maximum = (sumRows + sumCols) / 2;
    if maximum == expected
        ari = 1;
    else
        ari = (sumCells - expected) / (maximum - expected);
    end
end

