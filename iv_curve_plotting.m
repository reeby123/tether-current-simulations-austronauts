%% Overlay I-V curves (I_endpoint vs V_bias) from every orbit point
% Reads the per-point voltage-sweep CSVs written by tether_voltage_sweep.py
% (one file per orbit point, columns: V_bias, I_endpoint, I_avg, I_min, V_float)
% and plots I_endpoint vs V_bias for each orbit point on the same axes,
% colored by orbit index so you can see how the I-V curve shifts around
% the orbit (e.g. as V_emf swings sign, per the earlier discussion).

data_dir = 'data_handling_tether';   % <-- set this to a full path, e.g. 'C:\Users\areeb\OneDrive\Desktop\data_handling_tether'
max_curves_to_plot = 25;   % cap so the plot stays readable; increase if you want more
exclude_fraction = 0.15;   % fraction of sampled curves (by peak |I_endpoint|) treated as outliers and excluded

if ~isfolder(data_dir)
    fprintf('Could not find "%s" relative to the current folder:\n  %s\n', data_dir, pwd);
    data_dir = uigetdir(pwd, 'Select the data_handling_tether folder');
    if isequal(data_dir, 0)
        error('No folder selected. Aborting.');
    end
end

files = dir(fullfile(data_dir, 'voltage_sweep_point_*.csv'));
if isempty(files)
    error('No files matching voltage_sweep_point_*.csv found in "%s".', data_dir);
end
[~, sort_idx] = sort({files.name});   % filenames are zero-padded -> lexicographic = numeric order
files = files(sort_idx);

n_files = numel(files);
stride = max(1, floor(n_files / max_curves_to_plot));
plot_idx = 1:stride:n_files;

cmap = parula(n_files);

% Pass 1: read every sampled file once and record its peak |I_endpoint|,
% so the y-axis range can be set from the actual data instead of a guess.
V_cache = cell(numel(plot_idx), 1);
I_cache = cell(numel(plot_idx), 1);
peak_I  = zeros(numel(plot_idx), 1);
for k = 1:numel(plot_idx)
    f = files(plot_idx(k));
    T = readtable(fullfile(f.folder, f.name));
    V_cache{k} = T.V_bias(6:end);
    I_cache{k} = T.I_endpoint(6:end);
    peak_I(k)  = max(abs(I_cache{k}));
end

% Cutoff = the peak magnitude at the (1 - exclude_fraction) point, i.e. the
% top exclude_fraction of curves (by their own peak) are treated as outliers.
sorted_peaks = sort(peak_I);
cut_idx = ceil((1 - exclude_fraction) * numel(sorted_peaks));
cut_idx = max(1, min(numel(sorted_peaks), cut_idx));
y_axis_limit = sorted_peaks(cut_idx) * 1.1;   % 10% padding above the cluster

% Pass 2: plot only the curves within the cluster
figure; hold on;
n_plotted = 0;
n_excluded = 0;
for k = 1:numel(plot_idx)
    idxk = plot_idx(k);
    if peak_I(k) > y_axis_limit
        n_excluded = n_excluded + 1;
        continue;
    end
    plot(V_cache{k}, I_cache{k}, '-', 'Color', cmap(idxk,:), 'LineWidth', 1.2);
    n_plotted = n_plotted + 1;
end
ylim([-y_axis_limit, y_axis_limit]);

yline(0, 'k:', 'LineWidth', 0.75);   % I = 0 reference
xline(0, 'k:', 'LineWidth', 0.75);   % V_bias = 0 reference

xlabel('Bias Voltage, V_{bias} (V)');
ylabel('Endpoint Current, I_{endpoint} (A)');
title(sprintf('Tether I-V Curves Across Orbit (%d plotted, %d excluded of %d sampled; |I|\\leq%.2g A)', n_plotted, n_excluded, numel(plot_idx), y_axis_limit));
grid on;

colormap(cmap);
clim([1 n_files]);
cb = colorbar;
cb.Label.String = 'Orbit point index';

hold off;