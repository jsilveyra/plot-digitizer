function trace_dump()
%TRACE_DUMP  Refresh the end-to-end traces in the parity fixtures.
%   Runs digitizer_trace_curve on the image, calibration and settings each line
%   fixture already stores, and rewrites the fields that hold its result:
%   path_px_oriented, xy_data, branch_split_px, stroke_width_split,
%   tips_extended and tip_extend_px. Every other field is kept, so the dumps of
%   the stages on their own stay what they were.
%
%   The inputs come from the fixtures, so nothing outside the two checkouts is
%   read. Run from this repo's parity/matlab folder:
%       matlab -batch trace_dump

    here = fileparts(mfilename('fullpath'));
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool)
        tool = fullfile(here, '..', '..', '..', 'mag-analyst', 'tools', 'plot_digitizer');
    end
    if ~exist(fullfile(tool, 'digitizer_trace_curve.m'), 'file')
        error('trace_dump:noTool', ...
            'MATLAB Plot Digitizer not found at "%s". Set PDIG_TOOL_DIR.', tool);
    end
    addpath(tool);

    files = dir(fullfile(here, '..', 'fixtures', '*.mat'));
    for k = 1:numel(files)
        path = fullfile(files(k).folder, files(k).name);
        fx = load(path);
        if ~startsWith(fx.mode, 'Line')
            continue;
        end
        calibration = struct('px', fx.calib_px, 'data', fx.calib_data, ...
            'log_x', logical(fx.calib_log_x), 'log_y', logical(fx.calib_log_y));
        opts = struct('target_color', fx.target_color, 'tolerance', fx.opts_tolerance, ...
            'curve_mode', fx.curve_mode, 'number_points', fx.n_points);
        [xy, info] = digitizer_trace_curve(fx.img, calibration, opts);
        fx.path_px_oriented = info.path_px;
        fx.xy_data = xy;
        fx.branch_split_px = info.branch_split_px;
        fx.stroke_width_split = info.stroke_width_px;
        fx.tips_extended = info.tips_extended;
        fx.tip_extend_px = info.tip_extend_px;
        save(path, '-struct', 'fx', '-v7');
        fprintf('%s: %d path pixels, %d points\n', files(k).name, ...
            size(info.path_px, 1), size(xy, 1));
    end
end
