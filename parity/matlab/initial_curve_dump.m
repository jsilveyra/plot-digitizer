function initial_curve_dump()
%INITIAL_CURVE_DUMP  Capture the MATLAB trace of a loop drawn with its initial curve.
%   Writes ../fixtures/support/loop_initial.mat, which
%   tests/test_initial_curve_parity.py compares against what the Python port
%   makes of the same figure. 'closed_initial' is the newest of the curve
%   modes and the only one that traces the figure twice, so it is the one most
%   worth holding the two editions together on.
%
%   The figure is read from ../fixtures/support/loop_initial.png rather than
%   drawn here. Both editions can draw it, but only identical pixels make the
%   comparison mean anything, so one file is the input to both.
%
%   Run from this repo's parity/matlab folder:
%       matlab -batch initial_curve_dump

    here = fileparts(mfilename('fullpath'));
    web_repo = fullfile(here, '..', '..');
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool)
        tool = fullfile(web_repo, '..', 'mag-analyst', 'tools', 'plot_digitizer');
    end
    if ~exist(fullfile(tool, 'digitizer_trace_curve.m'), 'file')
        error('initial_curve_dump:noTool', ...
            'MATLAB Plot Digitizer not found at "%s". Set PDIG_TOOL_DIR.', tool);
    end
    addpath(tool);

    support = fullfile(here, '..', 'fixtures', 'support');
    img = imread(fullfile(support, 'loop_initial.png'));

    % The axes and the settings come from the file the Python side reads too,
    % so neither can be retyped slightly differently here.
    spec = jsondecode(fileread(fullfile(support, 'loop_initial.json')));
    calibration = struct('px', spec.calibration.px, 'data', spec.calibration.data, ...
        'log_x', logical(spec.calibration.log_x), 'log_y', logical(spec.calibration.log_y));
    opts = struct('target_color', spec.opts.target_color(:)', ...
        'tolerance', spec.opts.tolerance, 'number_points', spec.opts.number_points, ...
        'curve_mode', spec.opts.curve_mode, 'first_point', spec.opts.first_point);

    [xy, info] = digitizer_trace_curve(img, calibration, opts);

    path_px = info.path_px;
    closed = info.closed;
    initial_branch_px = info.initial_branch_px;
    stroke_width_px = info.stroke_width_px;
    tolerance_used = info.tolerance_used;

    out = fullfile(here, '..', 'fixtures', 'support', 'loop_initial.mat');
    save(out, 'xy', 'path_px', 'closed', 'initial_branch_px', ...
        'stroke_width_px', 'tolerance_used', '-v7');
    fprintf('Wrote %s (%d points, %d path pixels, %d on the initial curve)\n', ...
        out, size(xy, 1), size(path_px, 1), initial_branch_px);
end
