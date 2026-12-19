function dc_probe()
%DC_PROBE  Dump digitizer_detect_circles internals for the marker fixture, so a
%   1-pixel disagreement in a marker center can be traced to the stage that
%   causes it (accumulator vs peak picking) instead of guessed at.
    here = fileparts(mfilename('fullpath'));
    sibling = fullfile(here, '..', '..', '..', 'mag-analyst');
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool), tool = fullfile(sibling, 'tools', 'plot_digitizer'); end
    addpath(tool); addpath(here);

    fx = [];
    files = dir(fullfile(here, '..', 'fixtures', '*.mat'));
    for i = 1:numel(files)
        s = load(fullfile(files(i).folder, files(i).name));
        if isfield(s, 'marker_mask'), fx = s; break; end
    end
    if isempty(fx), error('dc_probe:noMarkerFixture', 'No marker-mode fixture found.'); end
    [c, sup, R, DBG] = dc_dump(fx.marker_mask ~= 0, fx.roi_px, []);
    out = struct('acc', DBG.acc, 'acc_pre', DBG.acc_pre, 'outline', DBG.outline, ...
        'R0', DBG.R0, 'cand_raw', DBG.cand_raw, 'centers', c, 'support', sup, 'radius', R);
    outdir = fullfile(here, '..', 'fixtures', 'support');
    if ~exist(outdir, 'dir'), mkdir(outdir); end
    save(fullfile(outdir, 'dc_probe.mat'), '-struct', 'out');
    disp('wrote dc_probe.mat');
end
