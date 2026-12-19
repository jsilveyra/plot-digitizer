function roi_axes_dump()
%ROI_AXES_DUMP  Capture the MATLAB plot region of figures with different axes.
%   Writes ../fixtures/support/roi_axes.mat, which
%   tests/test_plot_roi_parity.py compares against what the Python port finds
%   for the same figures: a closed frame and L-shaped axes, each with inward
%   and outward ticks, axes crossing at the origin, and no axes at all, each
%   calibrated from inner and from wide reference points.
%
%   The figures are read from ../fixtures/support/roi_axes_<frame>_<ticks>.png,
%   and the list of them and the reference points from roi_axes.json, the
%   files the Python side reads too.
%
%   Run from this repo's parity/matlab folder:
%       matlab -batch roi_axes_dump

    here = fileparts(mfilename('fullpath'));
    web_repo = fullfile(here, '..', '..');
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool)
        tool = fullfile(web_repo, '..', 'mag-analyst', 'tools', 'plot_digitizer');
    end
    if ~exist(fullfile(tool, 'digitizer_plot_roi.m'), 'file')
        error('roi_axes_dump:noTool', ...
            'MATLAB Plot Digitizer not found at "%s". Set PDIG_TOOL_DIR.', tool);
    end
    addpath(tool);

    support = fullfile(here, '..', 'fixtures', 'support');
    spec = jsondecode(fileread(fullfile(support, 'roi_axes.json')));
    cal_names = fieldnames(spec.calibrations);

    % One row per figure and calibration, in the order the Python side
    % iterates: figures outer, calibrations inner. Char, not string, so a
    % MAT-file reader outside MATLAB can unpack the labels.
    labels = {};
    roi = zeros(0, 4);
    for i = 1:numel(spec.figures)
        figure_name = sprintf('%s_%s', spec.figures{i}{1}, spec.figures{i}{2});
        img = imread(fullfile(support, sprintf('roi_axes_%s.png', figure_name)));
        for j = 1:numel(cal_names)
            c = spec.calibrations.(cal_names{j});
            calibration = struct('px', c.px, 'data', c.data, ...
                'log_x', false, 'log_y', false);
            roi(end + 1, :) = digitizer_plot_roi(img, calibration, 0.08); %#ok<AGROW>
            labels{end + 1, 1} = sprintf('%s/%s', figure_name, cal_names{j}); %#ok<AGROW>
        end
    end

    out = fullfile(support, 'roi_axes.mat');
    save(out, 'labels', 'roi', '-v7');
    fprintf('Wrote %s (%d regions)\n', out, size(roi, 1));
end
