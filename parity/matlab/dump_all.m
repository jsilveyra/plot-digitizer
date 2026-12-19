function dump_all()
%DUMP_ALL  Generate parity ground-truth .mat files from the MATLAB oracle.
%   Runs the real digitizer pipeline on every .pdig project in PDIG_PROJ_DIR
%   and writes
%   one <name>.mat per fixture into ../fixtures/ with every intermediate the
%   Python port must reproduce. Also dumps find_curve_colors and isolated
%   core inputs (mask -> labels, chosen -> skel).
%
%   Run from this repo's parity/matlab folder:
%       matlab -batch dump_all
%
%   This repo is standalone, so the MATLAB tool and the source .pdig projects
%   live outside it. Both locations are resolved in this order:
%     1. the environment variables PDIG_TOOL_DIR / PDIG_PROJ_DIR, if set;
%     2. the default layout below: a sibling `mag-analyst` checkout.
%   Set the env vars if your checkouts sit somewhere else; nothing here is
%   hardcoded to one machine.

    here = fileparts(mfilename('fullpath'));
    web_repo = fullfile(here, '..', '..');               % plot-digitizer
    sibling = fullfile(web_repo, '..', 'mag-analyst');   % default: a sibling checkout

    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool)
        tool = fullfile(sibling, 'tools', 'plot_digitizer');
    end
    proj_dir = getenv('PDIG_PROJ_DIR');
    if isempty(proj_dir)
        proj_dir = fullfile(sibling, 'to_organize', 'data_pending_publication', ...
            'figures_to_digitize');
    end

    if ~exist(fullfile(tool, 'digitizer_trace_curve.m'), 'file')
        error('dump_all:noTool', ...
            'MATLAB Plot Digitizer not found at "%s". Set PDIG_TOOL_DIR.', tool);
    end
    if ~exist(proj_dir, 'dir')
        error('dump_all:noProjects', ...
            'Source .pdig projects not found at "%s". Set PDIG_PROJ_DIR.', proj_dir);
    end

    addpath(tool);
    addpath(here);                                       % dtc_dump

    % dtc_dump calls interparc directly, but it lives here, not inside the
    % tool's folder, so the tool's private/interparc.m is invisible to it,
    % and MATLAB refuses to put a `private` directory on the path anyway
    % ("Private directories not allowed in MATLAB path"). So a NON-private copy
    % is required; PDIG_INTERPARC_DIR overrides where to look for one.
    interparc_dir = getenv('PDIG_INTERPARC_DIR');
    if isempty(interparc_dir)
        cands = {fullfile(sibling, 'src', 'lib', 'interparc'), ...
                 fullfile(sibling, 'src', 'lib')};
        for c = 1:numel(cands)
            if exist(fullfile(cands{c}, 'interparc.m'), 'file')
                interparc_dir = cands{c};
                break;
            end
        end
    end
    if isempty(interparc_dir) || ~exist(fullfile(interparc_dir, 'interparc.m'), 'file')
        error('dump_all:noInterparc', ['A non-private copy of interparc.m is ' ...
            'required (the tool''s private/ copy cannot go on the path). ' ...
            'Set PDIG_INTERPARC_DIR to a folder containing it.']);
    end
    addpath(interparc_dir);

    outdir = fullfile(here, '..', 'fixtures');
    if ~exist(outdir, 'dir'), mkdir(outdir); end

    disp(['tool     : ' tool]);
    disp(['projects : ' proj_dir]);
    disp(['output   : ' outdir]);
    listing = dir(fullfile(proj_dir, '*.pdig'));
    pdigs = sort({listing.name});

    for i = 1:numel(pdigs)
        pf = fullfile(proj_dir, pdigs{i});
        if ~exist(pf, 'file')
            fprintf('SKIP (missing): %s\n', pdigs{i});
            continue;
        end
        s = load(pf, '-mat');
        [~, base] = fileparts(pdigs{i});
        fprintf('=== %s ===\n', base);

        rgb = s.img;
        calibration = s.calibration;
        if ~isfield(calibration, 'log_x'), calibration.log_x = false; end
        if ~isfield(calibration, 'log_y'), calibration.log_y = false; end

        curve_mode = local_curve_mode_key(local_get(s, 'curve_mode', 'Closed loop'));
        mode = local_get(s, 'mode', 'Line (curve)');
        target_color = local_get(s, 'target_color', [0 0 0]);
        tolerance = local_get(s, 'tolerance', 0.25);
        n_points = local_get(s, 'n_points', 100);
        is_line = startsWith(mode, 'Line');

        out = struct();
        out.name = base;
        out.img = rgb;
        out.calib_px = calibration.px;
        out.calib_data = calibration.data;
        out.calib_log_x = double(calibration.log_x);
        out.calib_log_y = double(calibration.log_y);
        out.target_color = target_color;
        out.tolerance = tolerance;
        out.curve_mode = curve_mode;
        out.mode = mode;
        out.n_points = n_points;

        % --- find_curve_colors parity (auto color detection) ---
        roi_fc = digitizer_plot_roi(rgb, calibration);
        out.roi_fc = roi_fc;
        cmode = 'line'; if ~is_line, cmode = 'markers'; end
        [fc_colors, fc_counts, fc_tol] = digitizer_find_curve_colors(rgb, roi_fc, 6, cmode);
        out.fc_colors = fc_colors;
        out.fc_counts = fc_counts;
        out.fc_suggested_tol = fc_tol;

        % --- isolated color_mask parity at several tolerances ---
        out.cm_tols = [0.15 0.20 0.25 0.32];
        cm_masks = cell(1, numel(out.cm_tols));
        for t = 1:numel(out.cm_tols)
            cm_masks{t} = digitizer_color_mask(rgb, target_color, out.cm_tols(t), roi_fc);
        end
        out.cm_masks = cm_masks;

        if is_line
            % explicit opts (deterministic single-tolerance ladder)
            opts = struct('target_color', target_color, 'tolerance', tolerance, ...
                'curve_mode', curve_mode, 'number_points', n_points);
            [xy_ref, info_ref] = digitizer_trace_curve(rgb, calibration, opts);
            [xy_dump, ~, D] = dtc_dump(rgb, calibration, opts);
            assert(isequal(size(xy_ref), size(xy_dump)) && max(abs(xy_ref(:) - xy_dump(:))) < 1e-9, ...
                'dtc_dump drifted from digitizer_trace_curve for %s', base);
            out.opts_tolerance = tolerance;
            out.roi_px = D.roi_px;
            out.mask = D.mask;                       % color mask at tolerance_used
            out.chosen = D.chosen;                   % skeleton input
            out.pass = D.pass;
            out.tolerance_used = D.tolerance_used;
            out.dash_bridges = D.dash_bridges;
            out.bridged = D.bridged;
            out.stroke_width = D.stroke_width;
            out.skel = D.skel;
            out.trace_spur_min_px = D.trace_opts.spur_min_px;
            out.trace_attach_tol_px = D.trace_opts.attach_tol_px;
            out.trace_expect_closed = double(D.trace_opts.expect_closed);
            out.trace_allow_revisits = double(D.trace_opts.allow_revisits);
            out.trace_node_merge_px = D.trace_opts.node_merge_px;
            out.path_px_raw = D.path_px_raw;
            out.closed = double(D.closed);
            % merged-branch splitting: the doubled mask read off the raw path,
            % and the path straight after the split (before dedupe/orient)
            out.doubled = double(D.doubled);
            out.path_px_split = D.path_px_split;
            out.branch_split_px = D.branch_split_px;
            out.stroke_width_split = D.stroke_width_split;
            out.tip_idx = D.tip_idx;
            out.tip_dirs = D.tip_dirs;
            out.path_px_tips = D.path_px_tips;
            out.tips_extended = D.tips_extended;
            out.tip_extend_px = D.tip_extend_px;
            out.path_px_smoothed = D.path_px_smoothed;
            out.path_px_oriented = D.path_px_oriented;
            out.is_tip = double(D.is_tip);
            out.xy_px = D.xy_px;
            out.xy_data = D.xy_data;
            out.info_tolerance_used = info_ref.tolerance_used;
            % isolated cc parity: labels on the color mask
            [lab, labsz] = digitizer_connected_components(D.mask);
            out.mask_labels = lab;
            out.mask_label_sizes = labsz;
        else
            % marker mode
            opts = struct('target_color', target_color, 'tolerance', tolerance, ...
                'curve_mode', curve_mode);
            [xy_m, info_m] = digitizer_detect_markers(rgb, calibration, opts);
            out.roi_px = info_m.roi_px;
            out.marker_method = info_m.method;
            out.marker_xy = xy_m;
            if isfield(info_m, 'centers_px'), out.marker_centers_px = info_m.centers_px; end
            if isfield(info_m, 'support'), out.marker_support = info_m.support; end
            if isfield(info_m, 'radius_px'), out.marker_radius_px = info_m.radius_px; end
            if isfield(info_m, 'centroids_px'), out.marker_centroids_px = info_m.centroids_px; end
            % isolated detect_circles dump on the marker mask
            mask_m = digitizer_color_mask(rgb, target_color, tolerance, info_m.roi_px);
            out.marker_mask = mask_m;
            [cpx, csup, crad] = digitizer_detect_circles(mask_m, info_m.roi_px, []);
            out.circles_centers_px = cpx;
            out.circles_support = csup;
            out.circles_radius = crad;
        end

        save(fullfile(outdir, [base '.mat']), '-struct', 'out', '-v7');
        fprintf('   wrote %s.mat\n', base);
    end
    fprintf('DONE.\n');
end

function key = local_curve_mode_key(v)
    switch v
        case 'Closed loop', key = 'closed';
        case 'Monovalued curve', key = 'monovalued';
        otherwise, key = 'multivalued';
    end
end

function v = local_get(s, f, d)
    if isfield(s, f) && ~isempty(s.(f)), v = s.(f); else, v = d; end
end
