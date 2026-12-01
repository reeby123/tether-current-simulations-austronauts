tether_length = 100;

% Load data
T = readtable('Simulated_Current_Telemetry.csv');

% Robustly match "Current P#" columns regardless of how readtable renamed them
varNames = T.Properties.VariableNames;
currentCols = ~cellfun('isempty', regexp(varNames, '^Current_?P\d+$', 'once'));

if ~any(currentCols)
    error('No Current P# columns found. Check T.Properties.VariableNames to see actual column names.')
end

I_data = T{:, currentCols};   % rows = time steps, columns = position points P1..P9

nPoints = size(I_data, 2);
s_data = linspace(0, tether_length, nPoints);
s = linspace(0, tether_length, 1000);

rowsToPlot = 2:20:size(I_data, 1);   % skip row 1, then every 200th row after

figure
hold on
legendLabels = strings(length(rowsToPlot), 1);
for idx = 1:length(rowsToPlot)
    k = rowsToPlot(idx);
    I = I_data(k, :);
    I_interp = interp1(s_data, I, s, 'linear');
    plot(s, I_interp, 'LineWidth', 1.2)
    legendLabels(idx) = string(T.Time(k));
end
hold off

xlabel('Position along tether, s (m)')
ylabel('Current (A)')
grid on
legend(legendLabels, 'Location', 'bestoutside', 'FontSize', 8)