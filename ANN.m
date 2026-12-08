function ANN_SHADI_v2
% BEK4083 Intelligent Systems - Individual MATLAB Practice
% Character recognition (S, H, A, D, I) using an MLP on 4x4 matrices.
% Case Study B (alphabet).  Run:  >> ANN_SHADI_v2
%
% Network : 16 inputs -> 10 tansig -> 5 tansig -> 1 tansig (trainlm)
% Targets : S=-1, H=-0.5, A=0, D=0.5, I=1
% Decoding: thresholds -0.75 / -0.25 / 0.25 / 0.75 (hard-limiter style)
% Extra   : recognised letter -> own sound + web page.

chars = 'SHADI';

% ---------- 4x4 character patterns (1 = black pixel) ----------
P.S = [0 1 1 1; 1 0 0 0; 0 0 0 1; 1 1 1 0];
P.H = [1 0 0 1; 1 1 1 1; 1 0 0 1; 1 0 0 1];
P.A = [0 1 1 0; 1 0 0 1; 1 1 1 1; 1 0 0 1];
P.D = [1 1 1 0; 1 0 0 1; 1 0 0 1; 1 1 1 0];
P.I = [1 1 1 1; 0 1 1 0; 0 1 1 0; 1 1 1 1];
target = [-1 -0.5 0 0.5 1];

% ---------- build Datainput.txt and Datatarget.txt ----------
data = zeros(16, 5);
for i = 1:5
    data(:, i) = reshape(P.(chars(i))', 16, 1);
end
fid = fopen('Datainput.txt', 'wt');  fprintf(fid, '%g\n', data(:));  fclose(fid);
fid = fopen('Datatarget.txt', 'wt'); fprintf(fid, '%g\n', target);   fclose(fid);

% ---------- interactive action per character ----------
urls = struct('S', 'https://www.linkedin.com/in/shadi-dawle-238500350/', ...
              'H', 'https://github.com/Xenonnoff/ANN-system-using-a-MLP-to-recognise-and-classify-characters-represented-by-a-4-x-4-matrix', ...
              'A', 'https://en.wikipedia.org/wiki/Apple', ...
              'D', 'https://en.wikipedia.org/wiki/Dolphin', ...
              'I', 'https://en.wikipedia.org/wiki/Internet');
words = struct('S', 'LinkedIn profile', 'H', 'GitHub repository', 'A', 'Apple', ...
               'D', 'Dolphin', 'I', 'Internet');
sounds = struct('S', 'gong', 'H', 'handel', 'A', 'chirp', ...
                'D', 'train', 'I', 'laughter');

net = [];   % network object (training only)
W   = [];   % plain weights (testing)
sel = 1;    % selected character index

% ---------- colours ----------
cBg     = [0.09 0.10 0.13];
cCard   = [0.14 0.16 0.20];
cOff    = [0.19 0.21 0.27];
cAccent = [0.16 0.78 0.67];
cText   = [0.93 0.94 0.96];
cMuted  = [0.60 0.63 0.70];

% ============================ GUI ============================
fig = figure('Name', 'SHADI - MLP character recognition', 'NumberTitle', 'off', ...
             'MenuBar', 'none', 'ToolBar', 'none', 'Color', cBg, ...
             'Position', [250 150 880 520], 'Resize', 'off');

mkText(fig, 'SHADI Character Recognition', [30 478 600 32], 20, cText, 'bold');
mkText(fig, 'Multilayer Perceptron  |  16 - 10 - 5 - 1  |  tansig  |  trainlm', ...
       [30 456 600 20], 10, cMuted, 'normal');

% 4x4 matrix display (rounded cells)
ax = axes('Parent', fig, 'Units', 'pixels', 'Position', [30 170 280 270], ...
          'Color', [0.55 0.55 0.55], 'XLim', [0 4], 'YLim', [0 4], 'YDir', 'reverse', ...
          'XTick', [], 'YTick', [], 'XColor', [0.55 0.55 0.55], 'YColor', [0.55 0.55 0.55], 'Box', 'on');
hold(ax, 'on');
cellR = gobjects(4, 4);
for r = 1:4
    for c = 1:4
        cellR(r, c) = rectangle('Parent', ax, 'Position', [c-0.97 r-0.97 0.94 0.94], ...
                       'FaceColor', [1 1 1], 'EdgeColor', 'none');
    end
end
hold(ax, 'off');

mkText(fig, 'SELECT CHARACTER', [30 138 200 18], 9, cMuted, 'bold');
letterBtn = gobjects(1, 5);
for i = 1:5
    letterBtn(i) = uicontrol(fig, 'Style', 'pushbutton', 'String', chars(i), ...
        'Position', [30+(i-1)*58 90 52 42], 'FontSize', 15, 'FontWeight', 'bold', ...
        'Callback', @(~,~) setSelected(i));
end

% result card
mkText(fig, 'RECOGNISED', [350 440 200 18], 9, cMuted, 'bold');
resLetter = mkText(fig, '?', [350 350 110 86], 54, cAccent, 'bold');
resInfo   = mkText(fig, 'Output: -', [470 380 380 30], 13, cText, 'normal');
resSub    = mkText(fig, 'Train the network, then press Test', [470 352 380 22], 10, cMuted, 'normal');

% buttons
mkBtn('Train',          [350 280 150 44], [0.20 0.45 0.90], @onTrain);
mkBtn('Test',           [515 280 150 44], [0.16 0.62 0.45], @onTest);
mkBtn('Noise analysis', [680 280 150 44], [0.38 0.40 0.50], @onNoise);
mkBtn('Close',          [680 230 150 36], [0.75 0.28 0.30], @(~,~) close(fig));

% status card
status = uicontrol(fig, 'Style', 'text', 'Position', [350 30 480 190], ...
    'BackgroundColor', cCard, 'ForegroundColor', cText, 'FontName', 'Consolas', ...
    'FontSize', 10, 'HorizontalAlignment', 'left', 'String', 'Press Train first.');

setSelected(1);

% ======================== callbacks ==========================
    function onTrain(~, ~)
        rng(1);
        fid = fopen('Datainput.txt', 'rt');
        X = fscanf(fid, '%f', [16 Inf]);  fclose(fid);
        fid = fopen('Datatarget.txt', 'rt');
        T = fscanf(fid, '%f', [1 Inf]);   fclose(fid);

        net = feedforwardnet([10 5], 'trainlm');
        net.layers{1}.transferFcn = 'tansig';
        net.layers{2}.transferFcn = 'tansig';
        net.layers{3}.transferFcn = 'tansig';
        net.divideFcn = 'dividetrain';
        net.trainParam.epochs = 500;
        net.trainParam.goal = 1e-6;
        net.inputs{1}.processFcns = {};
        net.outputs{3}.processFcns = {};
        net = configure(net, X, T);

        Y0 = net(X);
        figure(2); clf;
        plot(1:5, T, '*', 1:5, Y0, 'o'); grid on;
        set(gca, 'XTick', 1:5, 'XTickLabel', cellstr(chars'));
        legend('target', 'output'); title('Before training');

        net = train(net, X, T);
        Y = net(X);
        figure(3); clf;
        plot(1:5, T, '*', 1:5, Y, 'o'); grid on;
        set(gca, 'XTick', 1:5, 'XTickLabel', cellstr(chars'));
        legend('target', 'output'); title('After training');

        W = struct('W1', net.IW{1,1}, 'b1', net.b{1}, ...
                   'W2', net.LW{2,1}, 'b2', net.b{2}, ...
                   'W3', net.LW{3,2}, 'b3', net.b{3});
        save('weights.mat', 'W');

        out = sprintf('Training done.   MSE = %.2e\n\n', mean((T - Y).^2));
        for i = 1:5
            out = [out sprintf('  %s   target %5.2f   output %7.3f   ->  %s\n', ...
                   chars(i), T(i), Y(i), decode(Y(i)))]; %#ok<AGROW>
        end
        set(status, 'String', out);
        disp(out);
        set(resSub, 'String', 'Network trained. Choose a character and press Test');
    end

    function onTest(~, ~)
        if ~loadNet(), return; end
        c = chars(sel);
        y = predict(reshape(P.(c)', 16, 1));
        r = decode(y);
        set(resLetter, 'String', r);
        set(resInfo, 'String', sprintf('Output: %.3f', y));
        if r == c
            set(resLetter, 'ForegroundColor', cAccent);
            set(resSub, 'String', ['Correct  -  opening ' words.(r)]);
            set(status, 'String', sprintf('This is alphabet %s\nOutput = %.3f\nOpening: %s', r, y, words.(r)));
            disp(['This is alphabet ' r]);
            runAction(r);
        else
            set(resLetter, 'ForegroundColor', [0.9 0.3 0.3]);
            set(resSub, 'String', ['Wrong  -  expected ' c]);
            set(status, 'String', sprintf('Wrong: expected %s, got %s (%.3f)', c, r, y));
        end
    end

    function onNoise(~, ~)
        if ~loadNet(), return; end
        ok = 0; total = 0; perChar = zeros(1, 5);
        for i = 1:5
            base = reshape(P.(chars(i))', 16, 1);
            for p = 1:16
                x = base;  x(p) = 1 - x(p);
                if decode(predict(x)) == chars(i)
                    ok = ok + 1;  perChar(i) = perChar(i) + 1;
                end
                total = total + 1;
            end
        end
        out = sprintf('1-pixel noise test: %d / %d correct (%.1f%%)\n\n', ok, total, 100*ok/total);
        for i = 1:5
            out = [out sprintf('  %s :  %2d / 16\n', chars(i), perChar(i))]; %#ok<AGROW>
        end
        set(status, 'String', out);
        disp(out);
    end

% ======================= helper functions ====================
    function setSelected(i)
        sel = i;
        for b = 1:5
            if b == i
                set(letterBtn(b), 'BackgroundColor', cAccent, 'ForegroundColor', cBg);
            else
                set(letterBtn(b), 'BackgroundColor', cOff, 'ForegroundColor', cText);
            end
        end
        M = P.(chars(i));
        for r = 1:4
            for c = 1:4
                if M(r, c) == 1
                    set(cellR(r, c), 'FaceColor', [0 0 0]);
                else
                    set(cellR(r, c), 'FaceColor', [1 1 1]);
                end
            end
        end
        set(resLetter, 'String', '?', 'ForegroundColor', cAccent);
        set(resInfo, 'String', 'Output: -');
    end

    function h = mkText(parent, str, pos, fs, col, weight)
        h = uicontrol(parent, 'Style', 'text', 'String', str, 'Position', pos, ...
            'BackgroundColor', cBg, 'ForegroundColor', col, 'FontSize', fs, ...
            'FontWeight', weight, 'HorizontalAlignment', 'left');
    end

    function mkBtn(str, pos, col, cb)
        uicontrol(fig, 'Style', 'pushbutton', 'String', str, 'Position', pos, ...
            'BackgroundColor', col, 'ForegroundColor', [1 1 1], ...
            'FontSize', 12, 'FontWeight', 'bold', 'Callback', cb);
    end

    function ok = loadNet()
        ok = true;
        if isempty(W)
            if exist('weights.mat', 'file')
                s = load('weights.mat');  W = s.W;
            else
                set(status, 'String', 'No trained network. Press Train first.');
                ok = false;
            end
        end
    end

    function y = predict(x)
        a1 = tanh(W.W1 * x  + W.b1);
        a2 = tanh(W.W2 * a1 + W.b2);
        y  = tanh(W.W3 * a2 + W.b3);
    end

    function r = decode(y)
        if y < -0.75
            r = 'S';
        elseif y < -0.25
            r = 'H';
        elseif y <= 0.25
            r = 'A';
        elseif y <= 0.75
            r = 'D';
        else
            r = 'I';
        end
    end

    function runAction(r)
        snd = load(sounds.(r));
        n = min(numel(snd.y), round(2*snd.Fs));
        sound(snd.y(1:n), snd.Fs);
        web(urls.(r), '-browser');
    end
end
