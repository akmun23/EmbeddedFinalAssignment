function [summary, inputs] = plotImuPipeline(outputDir)
% Plot the normalized SNN inputs for idle and one trial per gesture.
% Run from PCFiles/matlab with plotImuPipeline, or add PCFiles/matlab to the MATLAB path.
% PNGs are saved to AnalysisResults/imu_pipeline unless outputDir is supplied.
% The second output contains the signed Q12 samples and the plotted window rows.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin == 0
    outputDir = fullfile(root, 'AnalysisResults', 'imu_pipeline');
end
if ~isfolder(outputDir)
    mkdir(outputDir);
end

dataDir = fullfile(root, 'Data');
hlsDir = fullfile(root, 'VitisFiles', 'hls');
cal = readCalibration(hlsDir);
nn = readNnSettings(fullfile(root, 'VivadoFiles'));
inputs.settings = nn;
fir = readHlsConstant(fileread(fullfile(hlsDir, 'FIR_coefficients.h')), 'B');
iirSource = fileread(fullfile(hlsDir, 'IIR_coefficients.h'));
iir.num = reshape(readHlsConstant(iirSource, 'NUM'), 3, []).';
iir.den = reshape(readHlsConstant(iirSource, 'DEN'), 3, []).';
assert(isequal(fir, fliplr(fir)) && mod(numel(fir), 2) == 1, ...
    'The HLS FIR expects an odd number of symmetric taps.');
assert(isequal(size(iir.num), [7 3], size(iir.den)), ...
    'The HLS IIR expects three biquads and four gain rows.');

captures = guidedCaptures(dataDir, "idle");
assert(~isempty(captures), 'No accepted guided captures in Data/idle.');
stages = ["FIR", "IIR"];
stageColors = [0.86 0.30 0.15; 0.02 0.53 0.43];
deviation = zeros(numel(captures), 6, numel(stages));
for k = 1:numel(captures)
    [raw, rows, fs] = readCapture(captures(k), nn.factor);
    compensated = compensate(raw, cal);
    firSeries = nnSeries(replayFir(compensated, fir), rows, fs, cal.INIT_SAMPLES, nn);
    iirSeries = nnSeries(replayIir(compensated, iir), rows, fs, cal.INIT_SAMPLES, nn);
    deviation(k,:,1) = std(double(firSeries.counts), 0, 1) / 4096;
    deviation(k,:,2) = std(double(iirSeries.counts), 0, 1) / 4096;
end
% The loop is in filename order, so the trace shows the latest guided idle run.
inputs.idle = firSeries;
inputs.idle.csv = captures(end).csv;
savePlot(plotIdleTrace(firSeries, captures(end).csv, stageColors(1,:)), ...
    outputDir, 'idle_pipeline');
typical = reshape(median(deviation, 1), 6, []);
savePlot(plotIdleVariation(typical, numel(captures), stages, stageColors), ...
    outputDir, 'idle_variation');
summary = array2table(typical, 'VariableNames', cellstr(stages), ...
    'RowNames', cellstr(nn.channels(:)));
fprintf('Median per-trial standard deviation in Q12 units over %d guided idle captures.\n', numel(captures));
disp(summary);

for className = ["square", "triangle", "circle", "stroke"]
    candidates = guidedCaptures(dataDir, className);
    if isempty(candidates)
        % Use recorded pre-roll from a calibration gesture recording if needed.
        candidates = continuousCaptures(dataDir, className);
    end
    assert(~isempty(candidates), 'No recorded trial found for %s.', className);
    capture = candidates(end);
    [raw, rows, fs] = readCapture(capture, nn.factor);
    filtered = replayFir(compensate(raw, cal), fir);
    series = nnSeries(filtered, rows, fs, cal.INIT_SAMPLES, nn);
    series.csv = capture.csv;
    inputs.(className) = series;
    savePlot(plotGesture(className, capture, series, nn.channels), ...
        outputDir, char(className));
    fprintf('%s  %s (%s), %d clipped of %d NN channel values\n', ...
        className, capture.csv, capture.label, series.numClipped, numel(series.counts));
end
fprintf('Saved figures in %s\n', outputDir);
end

function captures = guidedCaptures(dataDir, className)
files = orderedJson(fullfile(dataDir, className, '*.json'));
captures = struct('csv', {}, 'path', {}, 'phase', {}, 'fs', {}, 'label', {});
for k = 1:numel(files)
    meta = jsondecode(fileread(fullfile(files(k).folder, files(k).name)));
    if strcmp(meta.status, 'accepted') && strcmp(meta.source, 'guided_real')
        captures(end+1) = captureEntry(files(k), meta, "gesture", ...
            meta.sample_rate_hz, "Guided recording"); %#ok<AGROW>
    end
end
end

function captures = continuousCaptures(dataDir, className)
files = orderedJson(fullfile(dataDir, 'calibration', 'session_*', 'gesture', ...
    strcat('filter_', className, '_*'), '*.json'));
captures = struct('csv', {}, 'path', {}, 'phase', {}, 'fs', {}, 'label', {});
for k = 1:numel(files)
    meta = jsondecode(fileread(fullfile(files(k).folder, files(k).name)));
    if strcmp(meta.status, 'accepted') && meta.quality.sequence_verified
        phase = strcat(className, '_1');
        captures(end+1) = captureEntry(files(k), meta, phase, ...
            meta.quality.host_rate_hz, "Calibration recording, first movement"); %#ok<AGROW>
    end
end
end

function files = orderedJson(pattern)
files = dir(pattern);
[~, order] = sort({files.name});
files = files(order);
end

function entry = captureEntry(file, meta, phaseName, fs, label)
phase = meta.phases(strcmp({meta.phases.label}, phaseName));
assert(isscalar(phase) && isfinite(fs) && fs > 0, ...
    'Invalid phase or sample rate in %s.', file.name);
entry = struct('csv', meta.csv, 'path', fullfile(file.folder, meta.csv), ...
    'phase', phase, 'fs', fs, 'label', label);
end

function [raw, rows, fs] = readCapture(capture, decimationFactor)
recording = readtable(capture.path);
raw = double(recording{:, {'ax','ay','az','gx','gy','gz'}});
% Sidecar indices are zero-based, with an exclusive end.
first = capture.phase.first_row + 1;
last = capture.phase.end_row_exclusive;
assert(first >= 1 && last <= size(raw, 1) && first < last, ...
    'Invalid phase bounds in %s.', capture.csv);
rows = first:last;
% Retain one decimation interval of recorded post-roll for the fixed window.
raw = raw(1:min(last+decimationFactor, size(raw, 1)),:);
assert(all(isfinite(raw) & raw == fix(raw) & raw >= -32768 & raw <= 32767, 'all'), ...
    'Expected raw signed 16-bit IMU counts in %s.', capture.csv);
fs = capture.fs;
end

function cal = readCalibration(hlsDir)
source = fileread(fullfile(hlsDir, 'imu_compensate', 'imu_compensate.cpp'));
names = ["WINDOW", "INIT_SAMPLES", "DWELL", "ACCEL_SCALE", "ACCEL_OFFSET", ...
    "GYRO_NOMINAL", "GYRO_BIAS_START", "GYRO_STEP", "PULL_GAIN", "MOTION_PULL_GAIN", "BIAS_GAIN", ...
    "ACCEL_MS2", "GRAVITY_MS2", "GYRO_DPS", "ACCEL_UNIT", "INIT_UNIT", ...
    "LIMIT_GYRO", "LIMIT_VARIATION", "LIMIT_NORM_LO", "LIMIT_NORM_HI", ...
    "CONF_LIMIT", "CONF_SHIFT", "CONF_SCALE", "MEAN_N2", "SAMPLE_N2", ...
    "QUIET_W", "QUIET_V", "QUIET_LO", "QUIET_HI", "RECOVERY_SAMPLES"];
for name = names
    cal.(name) = readHlsConstant(source, name);
end
end

function values = readHlsConstant(source, name)
pattern = ['\<' char(name) '\>\s*(?:\[[^\]]+\]\s*)*=\s*([^;]+);'];
declaration = regexp(source, pattern, 'tokens', 'once');
assert(~isempty(declaration), 'Could not read HLS constant %s.', name);
number = '[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?';
values = str2double(regexp(declaration{1}, number, 'match'));
end

function nn = readNnSettings(vivadoDir)
decimator = fileread(fullfile(vivadoDir, 'DataHandler', 'Decimation.vhd'));
normalizer = fileread(fullfile(vivadoDir, 'DataHandler', 'Normalization.vhd'));
nn.factor = readVhdlSetting(decimator, 'FACTOR');
nn.windowSize = readVhdlSetting(fileread(fullfile(vivadoDir, 'Inference', 'network_runner.vhd')), 'WINDOW_SIZE');
nn.channels = ["AX","AY","AZ","GX","GY","GZ"];
nn.offset = zeros(1, numel(nn.channels));
nn.gain = zeros(1, numel(nn.channels));
for i = 1:numel(nn.channels)
    nn.offset(i) = readVhdlSetting(normalizer, "MU_" + nn.channels(i));
    nn.gain(i) = readVhdlSetting(normalizer, "K_" + nn.channels(i));
end
end

function series = nnSeries(filtered, rows, fs, initSamples, nn)
% The hardware keeps the first valid result and then every FACTOR-th result.
% Center the fixed-size window on the labelled phase using contiguous samples.
indices = 1:nn.factor:size(filtered, 1);
captureRows = initSamples + indices;
lastStart = numel(indices) - nn.windowSize + 1;
assert(lastStart >= 1, 'The recording has fewer than %d valid decimated samples.', nn.windowSize);
targetStart = (rows(1) + rows(end) - (nn.windowSize-1)*nn.factor)/2;
first = min(lastStart, max(1, round((targetStart-captureRows(1))/nn.factor)+1));
selected = indices(first:first+nn.windowSize-1);
[counts, series.numClipped] = normalizeNn(filtered(selected,:), nn);
series.counts = int16(counts);
series.rate = fs / nn.factor;
series.time = (0:nn.windowSize-1).' / series.rate;
series.windowRows = 1:nn.windowSize;
end

function value = readVhdlSetting(source, name)
pattern = ['\<' char(name) '\>\s*:\s*(?:integer|positive)\s*:=\s*(-?\d[\d_]*)'];
declaration = regexpi(source, pattern, 'tokens', 'once');
assert(~isempty(declaration), 'Could not read VHDL setting %s.', name);
value = str2double(erase(declaration{1}, '_'));
end

function [counts, numClipped] = normalizeNn(samples, nn)
% Normalization.vhd subtracts in signed 17 bits. It then rounds the signed
% Q26 product to Q12, with ties away from zero, and saturates to int16.
difference = mod(samples - nn.offset + 2^16, 2^17) - 2^16;
product = difference .* nn.gain;
rounded = floor((product + 8192 - double(product < 0)) / 2^14);
numClipped = nnz(rounded < -32768 | rounded > 32767);
counts = max(-32768, min(32767, rounded));
end

function [output, stationary] = compensate(raw, cal)
% Mirror the HLS fixed-point shifts with floor. Intermediate integers are
% exactly representable in double. The first INIT_SAMPLES outputs are invalid.
numSamples = size(raw, 1);
n0 = cal.INIT_SAMPLES;
assert(numSamples > n0, 'Capture ends before gravity initialization completes.');
accel = floor((raw(:,1:3) .* cal.ACCEL_SCALE + cal.ACCEL_OFFSET) / 2^23);
gyro = raw(:,4:6);
coarseAccel = floor((accel + 4) / 8);
coarseGyro = floor((gyro - cal.GYRO_NOMINAL) / 4);
accelEnergy = sum(coarseAccel.^2, 2);
trailing = [cal.WINDOW-1, 0];
accelSum = movsum(coarseAccel, trailing, 1);
normSquared = sum(accelSum.^2, 2);
variation = cal.WINDOW * movsum(accelEnergy, trailing) - normSquared;
gyroEnergy = movsum(sum(coarseGyro.^2, 2), trailing);
fits = all(accelSum >= -2^18 & accelSum < 2^18, 2);
full = (1:numSamples).' > cal.WINDOW;
stationary = false(numSamples, 2);
for gate = 1:2
    inside = full & fits & gyroEnergy <= cal.LIMIT_GYRO(gate) ...
        & variation <= cal.LIMIT_VARIATION(gate) ...
        & normSquared >= cal.LIMIT_NORM_LO(gate) & normSquared <= cal.LIMIT_NORM_HI(gate);
    stationary(:,gate) = movsum(double(inside), [cal.DWELL(gate)-1, 0]) == cal.DWELL(gate);
end

instant = abs(accelEnergy - cal.SAMPLE_N2);
canCorrect = fits & instant < cal.CONF_LIMIT(4);
confidence = confidenceFactor(gyroEnergy, cal, 1, false);
confidence = q15Multiply(confidence, confidenceFactor(max(0, variation), cal, 2, false));
confidence = q15Multiply(confidence, confidenceFactor(abs(normSquared-cal.MEAN_N2), cal, 3, true));
confidence = q15Multiply(confidence, confidenceFactor(instant, cal, 4, true));
quiet = stationary(:,1) & gyroEnergy < cal.QUIET_W & variation < cal.QUIET_V ...
    & normSquared > cal.QUIET_LO & normSquared < cal.QUIET_HI;
adapt = canCorrect & (confidence > 0 | quiet);

bias = cal.GYRO_BIAS_START;
gravity = initialGravity(coarseAccel(1:n0,:), gyro(1:n0,:), bias, cal);
output = zeros(numSamples - n0, 6);
for i = n0+1:numSamples
    bias4 = floor(bias / 2^12);
    rate4 = gyro(i,:)*16 - bias4;
    midpoint4 = (gyro(i,:) + gyro(i-1,:))*8 - bias4;
    if stationary(i,2)
        bias = bias + floor((rate4*cal.BIAS_GAIN + 2^17) / 2^18);
    end
    omega = floor((midpoint4*cal.GYRO_STEP + 2^17) / 2^18);
    predicted = unitGravity(rotateGravity(gravity, omega));
    if adapt(i)
        measured = unitGravity(unitGravity(floor((accel(i,:)*cal.ACCEL_UNIT + 32) / 64)));
        delta = floor((measured-predicted) / 128);
        correction = 0;
        if all(abs(delta) < 8192)
            correction = q15Multiply(confidence(i), confidenceFactor(sum(delta.^2), cal, 5, false));
        end
        pullGain = cal.MOTION_PULL_GAIN;
        if quiet(i)
            pullGain = cal.PULL_GAIN;
            quietFloor = 1638;
            if i-1 < cal.RECOVERY_SAMPLES
                quietFloor = 32768;
            end
            correction = max(correction, quietFloor);
        end
        gain = q15Multiply(pullGain, correction);
        predicted = predicted + floor((floor((measured-predicted)/2)*gain + 2^22) / 2^23);
    end
    gravity = unitGravity(predicted);
    linear = accel(i,:)*cal.ACCEL_MS2 - floor(gravity*cal.GRAVITY_MS2 / 2^10);
    output(i-n0,1:3) = floor((linear + 2^19) / 2^20);
    output(i-n0,4:6) = floor((rate4*cal.GYRO_DPS + 2^20) / 2^21);
end
stationary = stationary(n0+1:end,:);
end

function gravity = initialGravity(coarseAccel, gyro, bias, cal)
% Accumulate each startup sample in the most recent body frame.
midpoint4 = (gyro(2:end,:) + gyro(1:end-1,:))*8 - floor(bias/2^12);
omega = floor((midpoint4*cal.GYRO_STEP + 2^17) / 2^18);
aligned = coarseAccel(1,:);
for i = 2:size(coarseAccel, 1)
    aligned = rotateGravity(aligned, omega(i-1,:)) + coarseAccel(i,:);
end
% The HLS block prescales the accumulator before its Newton steps.
peak = max(abs(aligned));
while peak > 2^20
    aligned = floor(aligned / 2);
    peak = floor(peak / 2);
end
while peak > 0 && peak < 2^19
    aligned = aligned * 2;
    peak = peak * 2;
end
gravity = floor((aligned*cal.INIT_UNIT + 2^12) / 2^13);
for step = 1:12
    gravity = unitGravity(gravity);
end
end

function rotated = rotateGravity(vector, omega)
j = [2 3 1];
k = [3 1 2];
turn = omega(j).*vector(k) - omega(k).*vector(j);
rotated = vector - floor((turn + 2^23) / 2^24);
end

function factor = confidenceFactor(value, cal, index, squared)
ratio = q15Multiply(floor(value ./ 2^cal.CONF_SHIFT(index)), cal.CONF_SCALE(index));
ratio = min(ratio, 32768);
ratio(value >= cal.CONF_LIMIT(index)) = 32768;
if squared
    ratio = q15Multiply(ratio, ratio);
end
factor = 32768 - ratio;
end

function value = q15Multiply(a, b)
value = floor((a .* b + 16384) / 32768);
end

function v = unitGravity(v)
top = floor(v / 128);
correction = floor((sum(top.^2) - 2^32 + 2^12) / 2^13);
correction = max(-2^17, min(2^17-1, correction));
v = v - floor((v*correction + 2^19) / 2^20);
end

function firOutput = replayFir(samples, fir)
% Start with zero history and accumulate symmetric pairs in HLS order.
order = numel(fir) - 1;
padded = [zeros(order, 6); samples];
heads = order + (1:size(samples, 1));
firOutput = zeros(size(samples));
for tap = 0:order/2-1
    firOutput = firOutput + fir(tap+1) * (padded(heads-tap,:) + padded(heads-order+tap,:));
end
firOutput = quantize(firOutput + fir(order/2+1)*padded(heads-order/2,:));
end

function iirOutput = replayIir(samples, iir)
% Start the IIR states at zero when compensation first goes valid.
iirOutput = samples;
for row = 2:2:size(iir.num, 1)-1
    scaled = iir.num(row-1,1) * iirOutput;
    iirOutput = filter(iir.num(row,:), iir.den(row,:), scaled, [], 1);
end
iirOutput = quantize(iirOutput * iir.num(end,1));
end

function counts = quantize(values)
% Match the HLS conversion, including half-count ties and signed saturation.
whole = fix(values);
fraction = values - whole;
counts = max(-32768, min(32767, whole + sign(fraction).*(abs(fraction) >= 0.5)));
end

function fig = plotIdleTrace(series, filename, color)
fig = newFigure('Idle FIR traces');
layout = tiledlayout(fig, 2, 3, 'TileSpacing','compact', 'Padding','compact');
title(layout, 'Idle SNN inputs from the FIR path');
subtitle(layout, sprintf('%s  |  %.1f samples/s', filename, series.rate), 'Interpreter','none');
samples = double(series.counts)/4096;
t = series.time;
labels = ["X", "Y", "Z"];
for channel = 1:6
    ax = nexttile(layout);
    plot(ax, t, samples(:,channel), 'Color',color, 'LineWidth',1.2);
    xlim(ax, [0 t(end)]);
    grid(ax, 'on');
    if channel <= 3
        title(ax, 'Acceleration ' + labels(channel));
    else
        title(ax, 'Angular rate ' + labels(channel-3));
        xlabel(ax, 'Time in idle window (s)');
    end
    ylabel(ax, 'Q12 value');
end
end

function fig = plotIdleVariation(deviation, count, stages, colors)
fig = newFigure('Idle variation');
layout = tiledlayout(fig, 1, 2, 'TileSpacing','compact', 'Padding','compact');
title(layout, sprintf('SNN input variation across %d guided idle recordings', count));
subtitle(layout, 'Median of the standard deviation measured within each trial');
titles = ["Accelerometer", "Gyroscope"];
for sensor = 1:2
    ax = nexttile(layout);
    channels = (1:3) + 3*(sensor-1);
    bars = bar(ax, deviation(channels,:), 'grouped', 'EdgeColor','none');
    for mode = 1:numel(stages)
        bars(mode).FaceColor = colors(mode,:);
    end
    set(ax, 'XTickLabel', {'X','Y','Z'});
    ylabel(ax, 'Standard deviation (Q12 values)');
    title(ax, titles(sensor));
    grid(ax, 'on');
    if sensor == 1
        key = legend(ax, bars, stages, 'Orientation','horizontal');
        key.Layout.Tile = 'north';
    end
end
end

function fig = plotGesture(className, capture, series, channels)
name = upper(extractBefore(className, 2)) + extractAfter(className, 1);
fig = newFigure(name);
layout = tiledlayout(fig, 2, 2, 'TileSpacing','compact', 'Padding','compact');
title(layout, name + " SNN inputs");
subtitle(layout, string(capture.csv) + "  |  " + capture.label, 'Interpreter','none');
features = double(series.counts)/4096;
t = series.time;
colors = [0.16 0.41 0.74; 0.85 0.32 0.17; 0.08 0.58 0.43];
accel = nexttile(layout, 1);
gyro = nexttile(layout, 3);
timeTrace(accel, t, features(:,1:3), colors, 'NN acceleration channels');
timeTrace(gyro, t, features(:,4:6), colors, 'NN gyro channels');
subtitle(accel, sprintf('Decimated FIR at %.1f samples/s  |  %d of %d values saturated', ...
    series.rate, series.numClipped, numel(features)));
xlabel(gyro, 'Time in movement window (s)');
linkaxes([accel gyro], 'x');
key = legend(accel, {'X','Y','Z'}, 'Orientation','horizontal', 'Location','northeast');
key.Box = 'off';

window = nexttile(layout, 2, [2 1]);
imagesc(window, t, 1:numel(channels), features(series.windowRows,:).', [-8 8]);
colormap(window, interp1([-1 0 1], [0.12 0.36 0.69; 0.97 0.97 0.97; 0.76 0.16 0.12], ...
    linspace(-1, 1, 257)));
window.YTick = 1:numel(channels);
window.YTickLabel = cellstr(channels);
title(window, sprintf('%d-sample SNN input window (%.2f s)', numel(series.windowRows), ...
    numel(series.windowRows)/series.rate));
xlabel(window, 'Time in window (s)');
scale = colorbar(window);
scale.Label.String = 'Q12 value';
end

function timeTrace(ax, t, samples, colors, heading)
traces = plot(ax, t, samples, '.-', 'LineWidth',1.05, 'MarkerSize',8);
for channel = 1:3
    traces(channel).Color = colors(channel,:);
end
xlim(ax, [0 t(end)]);
grid(ax, 'on');
title(ax, heading);
ylabel(ax, 'Q12 value (counts / 4096)');
end

function fig = newFigure(name)
fig = figure('Name',name, 'NumberTitle','off', 'Color','w', ...
    'Position',[80 80 1250 675]);
end

function savePlot(fig, outputDir, name)
exportgraphics(fig, fullfile(outputDir, [name '.png']), 'Resolution',160);
end
