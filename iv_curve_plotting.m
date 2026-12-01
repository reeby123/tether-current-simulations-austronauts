%% Overlay I-V curves using the I_measure column from the CSV files
% Reads the per-point voltage-sweep CSVs (columns: V_bias, I_endpoint,
% V_measure, I_measure) written by Tether_Data_Sim.py and plots I_measure
% vs V_bias for each orbit point, colored by orbit index. I_measure is the
% current already derived from the GPIO-measured voltage:
%       I_measure = (V_measure - V_offset) / R_gain
% so it saturates at the GPIO limits (0 to 3.3 V), shown as red dashed lines.

data_dir = 'voltage_sweep_points';   % <-- set this to a full path if needed
max_curves_to_plot = 30;   % cap so the plot stays readable
exclude_fraction = 0.00;    % fraction of curves (by peak |I|) treated as outliers and excluded

% Transfer function parameters (must match Tether_Data_Sim.py); used only for the
% measurable-range limit lines: V = R_gain*I + V_offset
R_gain   = 300;   % V/A
V_offset = 1.5;    % V

V_gpio_min = 0;
V_gpio_max = 3.3;

I_meas_max = (V_gpio_max - V_offset) / R_gain;   % A, at V_measure = 3.3 V
I_meas_min = (V_gpio_min - V_offset) / R_gain;   % A, at V_measure = 0 V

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
[~, sort_idx] = sort({files.name});   % zero-padded names -> lexicographic = numeric order
files = files(sort_idx);

n_files = numel(files);
stride = max(1, floor(n_files / max_curves_to_plot));
plot_idx = 1:stride:n_files;

cmap = parula(n_files);

% Pass 1: read each sampled file, take I_measure straight from the CSV, record peak |I|
V_cache = cell(numel(plot_idx), 1);
I_cache = cell(numel(plot_idx), 1);
peak_I  = zeros(numel(plot_idx), 1);
for k = 1:numel(plot_idx)
    f = files(plot_idx(k));
    T = readtable(fullfile(f.folder, f.name));
    V_cache{k} = T.V_bias;
    I_cache{k} = T.I_measure;   % measured current from CSV (A)
    peak_I(k)  = max(abs(I_cache{k}));
end

% Cutoff: peak magnitude at the (1 - exclude_fraction) point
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
y_plot_limit = max([y_axis_limit, abs(I_meas_max), abs(I_meas_min)]) * 1.1;
ylim([-y_plot_limit, y_plot_limit]);

yline(0, 'k:', 'LineWidth', 0.75);   % I = 0 reference
xline(0, 'k:', 'LineWidth', 0.75);   % V_bias = 0 reference

xlabel('Bias Voltage, V_{bias} (V)');
ylabel('Measured Current, I_{measure} (A)');
title(sprintf('Tether I-V Curves (I_{measure}) (%d plotted, %d excluded of %d sampled; |I|\\leq%.2g A)', ...
    n_plotted, n_excluded, numel(plot_idx), y_axis_limit));
grid on;
yline(I_meas_max, 'r--', sprintf('Max measurable: %.3g A (3.3 V)', I_meas_max), 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'left');
yline(I_meas_min, 'r--', sprintf('Min measurable: %.3g A (0 V)', I_meas_min), 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'left');
colormap(cmap);
clim([1 n_files]);
cb = colorbar;
cb.Label.String = 'Orbit point index';

hold off;