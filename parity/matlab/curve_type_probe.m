function curve_type_probe()
%CURVE_TYPE_PROBE  Dump digitizer_detect_curve_type and digitizer_dominant_color
%   for every project fixture, so the Python port can be checked against them
%   without MATLAB.
%
%   Per fixture: the Type read off the figure, the blob count behind it, and
%   the per-component geometry the decision is made of, for every candidate
%   color. Plus the color read out of a rectangle around each of the first
%   markers of the marker fixture, which is what the marker example does.
%
%   Run from this repo's parity/matlab folder:
%       matlab -batch curve_type_probe

    here = fileparts(mfilename('fullpath'));
    sibling = fullfile(here, '..', '..', '..', 'mag-analyst');
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool), tool = fullfile(sibling, 'tools', 'plot_digitizer'); end
    addpath(tool);

    fixdir = fullfile(here, '..', 'fixtures');
    files = dir(fullfile(fixdir, '*.mat'));
    out = struct();
    names = cell(numel(files), 1);
    for i = 1:numel(files)
        fx = load(fullfile(fixdir, files(i).name));
        [~, stem] = fileparts(files(i).name);
        names{i} = stem;

        [mode, n] = digitizer_detect_curve_type(fx.img, fx.roi_px);
        out.(['mode_' stem]) = mode;
        out.(['n_' stem]) = n;

        % The geometry every candidate color's mask comes down to, in the
        % order find_curve_colors ranks them: [k extent fill elongation cx cy].
        roi = double(fx.roi_px(:))';
        [H, W, ~] = size(fx.img);
        bounds = [max(1, ceil(roi(1))), min(W, floor(roi(2))), ...
                  max(1, ceil(roi(3))), min(H, floor(roi(4)))];
        cap = 0.25 * min(roi(2) - roi(1), roi(4) - roi(3));
        [colors, ~, tols] = digitizer_find_curve_colors(fx.img, fx.roi_px, 4, 'markers');
        rows = zeros(0, 6);
        for k = 1:size(colors, 1)
            mask = digitizer_color_mask(fx.img, colors(k, :), tols(k), fx.roi_px);
            [~, stats] = digitizer_marker_like_count(mask, cap, bounds);
            rows = [rows; [repmat(k, size(stats, 1), 1), stats]]; %#ok<AGROW>
        end
        out.(['stats_' stem]) = rows;

        % A rectangle around each of the first few extracted points, the size a
        % user drags around one marker.
        if isfield(fx, 'xy_px')
            xy = double(fx.xy_px);          % a traced curve's points
        else
            xy = double(fx.marker_centers_px);   % a marker fixture's centers
        end
        boxes = zeros(0, 4);
        colors = zeros(0, 3);
        dtols = zeros(0, 1);
        for j = 1:min(5, size(xy, 1))
            box = [xy(j, 1) - 12, xy(j, 1) + 12, xy(j, 2) - 12, xy(j, 2) + 12];
            [c, t] = digitizer_dominant_color(fx.img, box);
            if isempty(c), c = [-1 -1 -1]; t = -1; end
            boxes = [boxes; box]; %#ok<AGROW>
            colors = [colors; c]; %#ok<AGROW>
            dtols = [dtols; t]; %#ok<AGROW>
        end
        out.(['dc_boxes_' stem]) = boxes;
        out.(['dc_colors_' stem]) = colors;
        out.(['dc_tols_' stem]) = dtols;
    end
    out.names = names;

    outdir = fullfile(fixdir, 'support');
    if ~exist(outdir, 'dir'), mkdir(outdir); end
    save(fullfile(outdir, 'curve_type_probe.mat'), '-struct', 'out');
    disp('wrote curve_type_probe.mat');
end
