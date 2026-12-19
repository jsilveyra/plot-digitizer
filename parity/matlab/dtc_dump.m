function [xy_data, info, D] = dtc_dump(rgb, calibration, opts)
%DTC_DUMP  Instrumented copy of digitizer_trace_curve for parity dumping.
%   Byte-for-byte the same algorithm as digitizer_trace_curve.m; the only
%   additions are assignments into the struct D capturing each intermediate
%   stage (roi_px, mask, chosen, stroke_width, skel, trace_opts, path_px at
%   each transform, xy_px, xy_data). The driver asserts this function's
%   xy_data equals digitizer_trace_curve's, so any drift from the real code
%   is caught.  KEEP IN SYNC with digitizer_trace_curve.m.

    if nargin < 3, opts = struct(); end
    opts = local_defaults(opts);
    local_check_dependencies();

    [map_x, map_y] = digitizer_calibration_maps(calibration);

    roi_px = digitizer_plot_roi(rgb, calibration, max(0.08, opts.roi_margin_frac));
    D.roi_px = roi_px;

    if isempty(opts.tolerance) || any(isnan(opts.tolerance))
        ladder = [0.15, 0.20, 0.25, 0.32, 0.40, 0.45];
    else
        ladder = opts.tolerance;
    end
    D.ladder = ladder;
    bridged_dump = struct();
    global DTC_LEAF_LOG DTC_COMP_LOG; %#ok<TLEV>
    roi_diag = hypot(roi_px(2) - roi_px(1), roi_px(4) - roi_px(3));
    best = struct('score', -inf, 'chosen', [], 'mask', [], 'pass', 1, 'tol', ladder(1), 'bridges', 0);
    acc = struct('tol', {}, 'chosen', {}, 'mask', {}, 'pass', {}, 'diag', {}, 'bridges', {});
    for tol = ladder
        mask = digitizer_color_mask(rgb, opts.target_color, tol, roi_px, opts.exclude_px);
        if nnz(mask) < 30
            continue;
        end
        [labels, sizes] = digitizer_connected_components(mask);
        floor_sz = max(20, 0.02 * max(sizes));
        mask2 = ismember(labels, find(sizes >= floor_sz));
        [mask2_pre] = mask2;
        DTC_LEAF_LOG = zeros(0, 4); DTC_COMP_LOG = zeros(0, 4);
        [mask2, n_bridges] = local_bridge_dashes(mask2, roi_diag, opts.dash_gap_factor, strcmp(opts.curve_mode, 'closed'));
        bridged_dump.(sprintf('t%d', round(tol*100))) = struct('pre', mask2_pre, 'post', mask2, 'n', n_bridges, 'leaf_log', DTC_LEAF_LOG, 'comp_log', DTC_COMP_LOG);
        % Dilate to heal anti-aliasing hairlines, but only as far as it buys
        % anything. Keeping going until one component holds 85% of the mask is
        % unreachable on any figure whose curve color is also the color of the
        % frame, the tick labels or a legend: the fraction can even FALL as
        % everything grows together, so such a loop runs to its ceiling every
        % time and fattens the stroke for nothing. That can double the ink and
        % close the gap between a loop's two branches fifty pixels before they
        % really meet, which leaves a sliver of background
        % stranded inside the merged ink; the skeleton wraps the sliver in a
        % little loop, the tracer walks it, and the extracted curve gets an
        % excursion through white paper.
        %
        % So all the passes are computed and the least dilated one that has
        % gathered essentially as much of the ORIGINAL ink into its component as
        % any is the one kept. Gathering more ink is what dilation is FOR:
        % rejoining a stroke it has to cross a gap to find, and a pass that
        % gathers no more of it is a pass that only made the stroke fatter.
        % Measured against the undilated mask, so a pass cannot look productive
        % merely by inflating what it already had.
        base = mask2;
        tries = struct('pass', {}, 'frac', {}, 'chosen', {}, 'mask', {}, 'ink', {});
        for pass = 1:3
            mask2 = local_dilate(mask2);
            [labels2, sizes2] = digitizer_connected_components(mask2);
            [big2, imax2] = max(sizes2);
            frac = big2 / nnz(mask2);
            ch = labels2 == imax2;
            tries(end + 1) = struct('pass', pass, 'frac', frac, 'chosen', ch, ...
                'mask', mask2, 'ink', nnz(ch & base)); %#ok<AGROW>
            if frac >= 0.85
                break;
            end
        end
        best_ink = max([tries.ink]);
        k = find([tries.ink] >= 0.99 * best_ink, 1);
        pass = tries(k).pass;
        frac = tries(k).frac;
        chosen_try = tries(k).chosen;
        mask2 = tries(k).mask;
        [rows2, cols2] = find(chosen_try);
        diag_frac = hypot(max(cols2) - min(cols2), max(rows2) - min(rows2)) / max(roi_diag, 1);

        score = frac * min(1, 1.5 * diag_frac);
        if score > best.score
            best = struct('score', score, 'chosen', chosen_try, 'mask', mask, ...
                'pass', pass, 'tol', tol, 'bridges', n_bridges);
        end
        if frac >= 0.85 && diag_frac >= 0.5
            acc(end + 1) = struct('tol', tol, 'chosen', chosen_try, 'mask', mask, ...
                'pass', pass, 'diag', diag_frac, 'bridges', n_bridges); %#ok<AGROW>
        end
    end
    if ~isempty(acc)
        base_px = nnz(acc(1).chosen);
        elig = arrayfun(@(a) nnz(a.chosen) <= 1.8 * base_px, acc);
        diags = [acc.diag];
        diags(~elig) = -inf;
        k = find(diags >= max(diags) - 0.015, 1);
        chosen = acc(k).chosen;
        mask = acc(k).mask;
        pass = acc(k).pass;
        tolerance_used = acc(k).tol;
        dash_bridges = acc(k).bridges;
    elseif ~isempty(best.chosen)
        chosen = best.chosen;
        mask = best.mask;
        pass = best.pass;
        tolerance_used = best.tol;
        dash_bridges = best.bridges;
    else
        error('digitizer:emptyMask', 'No pixels matched.');
    end
    D.mask = mask;
    D.chosen = chosen;
    D.pass = pass;
    D.tolerance_used = tolerance_used;
    D.dash_bridges = dash_bridges;
    D.bridged = bridged_dump;

    core = chosen & mask;
    stroke_width = local_stroke_width(core);
    D.stroke_width = stroke_width;

    skel = digitizer_skeletonize(chosen);
    D.skel = skel;
    trace_opts = struct( ...
        'spur_min_px', max(8, round(2 * stroke_width) + 2 * pass), ...
        'attach_tol_px', max(6, round(1.5 * stroke_width) + 2 * pass), ...
        'expect_closed', strcmp(opts.curve_mode, 'closed'), ...
        'allow_revisits', any(strcmp(opts.curve_mode, {'closed', 'multivalued'})), ...
        ... % Where the curve crosses itself at a shallow angle, thinning
        ... % splits the crossing into two 3-valent nodes a stub apart instead
        ... % of the one 4-valent node it is, and the straight-through pairing
        ... % cannot see through the stub. The two nodes sit inside the fused
        ... % ink, so the stub is bounded by how far the strokes run together:
        ... % one stroke width at a square crossing, growing as 1/sin as the
        ... % angle closes. Two widths covers crossings down to about 30
        ... % degrees, past which a crossing is barely distinguishable from two
        ... % branches running side by side.
        'node_merge_px', 2 * stroke_width);
    D.trace_opts = trace_opts;
    [path_px, closed, graph_info] = digitizer_trace_skeleton_path(skel, trace_opts);
    D.path_px_raw = path_px;
    D.closed = closed;
    D.graph_info = graph_info;
    if size(path_px, 1) < 4
        error('digitizer:traceFailed', 'Too few points.');
    end

    if opts.split_merged
        doubled = local_doubled_mask(path_px, closed);
    else
        doubled = false(size(path_px, 1), 1);
    end
    D.doubled = doubled;

    is_tip = false(size(path_px, 1), 1);
    tip_idx = zeros(0, 1);
    tip_dirs = zeros(0, 2);
    if opts.extend_tips
        [tip_idx, tip_dirs] = local_turnaround_indices(path_px, closed, 1.5 * stroke_width);
        is_tip(tip_idx) = true;
    end
    D.tip_idx = tip_idx;
    D.tip_dirs = tip_dirs;

    path_px = local_smooth(path_px, opts.smoothing_window, closed);

    branch_split_px = 0;
    if any(doubled)
        [path_px, branch_split_px, stroke_width] = local_split_merged_branches( ...
            path_px, chosen, core, closed, doubled, stroke_width);
    end
    D.path_px_split = path_px;
    D.branch_split_px = branch_split_px;
    D.stroke_width_split = stroke_width;

    tip_extend_px = 0;
    n_tips = 0;
    if opts.extend_tips
        if ~closed
            is_tip(1) = true;
            is_tip(end) = true;
        end
        [path_px, n_tips, tip_extend_px] = local_extend_tips( ...
            path_px, tip_idx, tip_dirs, core, stroke_width, closed, ...
            trace_opts.spur_min_px + 2 * stroke_width);
    end
    D.path_px_tips = path_px;
    D.tips_extended = n_tips;
    D.tip_extend_px = tip_extend_px;

    keep = local_dedupe_keep(path_px);
    path_px = path_px(keep, :);
    is_tip = is_tip(keep);
    D.path_px_smoothed = path_px;

    is_closed_mode = strcmp(opts.curve_mode, 'closed') && closed;
    if is_closed_mode
        path_data = [map_x(path_px(:, 1)), map_y(path_px(:, 2))];
        idx = local_orient_ccw_tip_first(path_data);
        path_px = path_px(idx, :);
        is_tip = is_tip(idx);
        anchor = find(is_tip);
        if ~isempty(anchor)
            n_path = size(path_px, 1);
            [~, k] = min(min(anchor - 1, n_path - (anchor - 1)));
            shift = anchor(k) - 1;
            path_px = circshift(path_px, -shift, 1);
            is_tip = circshift(is_tip, -shift);
        end
    elseif strcmp(opts.curve_mode, 'multivalued')
        path_data = [map_x(path_px(:, 1)), map_y(path_px(:, 2))];
        idx = local_orient_ccw_sw_first(path_data);
        path_px = path_px(idx, :);
        is_tip = is_tip(idx);
    else
        if map_x(path_px(end, 1)) < map_x(path_px(1, 1))
            path_px = flipud(path_px);
            is_tip = flipud(is_tip);
        end
    end
    D.path_px_oriented = path_px;
    D.is_tip = is_tip;

    N = opts.number_points;
    xy_px = local_resample(path_px, N, is_closed_mode, find(is_tip), ...
                           local_axis_scales(calibration));
    xy_data = [map_x(xy_px(:, 1)), map_y(xy_px(:, 2))];
    D.xy_px = xy_px;
    D.xy_data = xy_data;

    info = struct('path_px', path_px, 'closed', closed, ...
        'stroke_width_px', stroke_width, 'mask_pixels', nnz(mask), ...
        'roi_px', roi_px, 'graph', graph_info, ...
        'tolerance_used', tolerance_used, 'branch_split_px', branch_split_px, ...
        'tips_extended', n_tips, 'tip_extend_px', tip_extend_px);
end

% ===== helpers copied verbatim from digitizer_trace_curve.m =====
function opts = local_defaults(opts)
    def = struct('target_color', [0 0 0], 'tolerance', {[]}, ...
        'number_points', 100, 'curve_mode', 'closed', ...
        'roi_margin_frac', 0.02, 'smoothing_window', 3, ...
        'exclude_px', zeros(0, 4), 'dash_gap_factor', 3, 'split_merged', true, ...
        'extend_tips', true);
    fields = fieldnames(def);
    for i = 1:numel(fields)
        if ~isfield(opts, fields{i}) || isempty(opts.(fields{i}))
            opts.(fields{i}) = def.(fields{i});
        end
    end
    opts.split_merged = logical(opts.split_merged);
    opts.extend_tips = logical(opts.extend_tips);
end

function local_check_dependencies()
    if exist('interparc', 'file') ~= 2
        error('digitizer:missingInterparc', 'interparc not found.');
    end
end

function w = local_stroke_width(mask)
    [h, ww] = size(mask);
    inner = mask;
    inner(2:h, :) = inner(2:h, :) & mask(1:h - 1, :);
    inner(1:h - 1, :) = inner(1:h - 1, :) & mask(2:h, :);
    inner(:, 2:ww) = inner(:, 2:ww) & mask(:, 1:ww - 1);
    inner(:, 1:ww - 1) = inner(:, 1:ww - 1) & mask(:, 2:ww);
    inner(1, :) = false;
    inner(h, :) = false;
    inner(:, 1) = false;
    inner(:, ww) = false;
    perimeter = nnz(mask & ~inner);
    w = max(2, 2 * nnz(mask) / max(perimeter, 1));
end

function out = local_dilate(m)
    [h, w] = size(m);
    out = m;
    out(2:h, :) = out(2:h, :) | m(1:h - 1, :);
    out(1:h - 1, :) = out(1:h - 1, :) | m(2:h, :);
    out(:, 2:w) = out(:, 2:w) | out(:, 1:w - 1);
    out(:, 1:w - 1) = out(:, 1:w - 1) | out(:, 2:w);
end

function path = local_smooth(path, win, closed)
    if win <= 1 || size(path, 1) < 2 * win
        return;
    end
    win = 2 * floor(win / 2) + 1;
    half = (win - 1) / 2;
    if closed
        ext = [path(end - half + 1:end, :); path; path(1:half, :)];
        sm = movmean(ext, win, 1);
        path = sm(half + 1:end - half, :);
    else
        path = movmean(path, win, 1);
    end
end

function idx = local_orient_ccw_tip_first(path)
    n = size(path, 1);
    idx = (1:n)';
    x = path(:, 1);
    y = path(:, 2);
    area2 = sum(x .* circshift(y, -1) - circshift(x, -1) .* y);
    if area2 < 0
        idx = flipud(idx);
        x = x(idx);
        y = y(idx);
    end
    xn = x / max(abs(x));
    yn = y / max(abs(y));
    score = xn.^2 + yn.^2;
    in_quadrant = xn > 0 & yn > 0;
    if ~any(in_quadrant)
        in_quadrant = yn > 0;
    end
    if ~any(in_quadrant)
        in_quadrant = true(size(score));
    end
    score(~in_quadrant) = -inf;
    [~, tip] = max(score);
    idx = circshift(idx, -(tip - 1), 1);
end

function idx = local_orient_ccw_sw_first(path)
    n = size(path, 1);
    idx = (1:n)';
    x = path(:, 1);
    y = path(:, 2);
    area2 = sum(x .* circshift(y, -1) - circshift(x, -1) .* y);
    if area2 < 0
        idx = flipud(idx);
        x = x(idx);
        y = y(idx);
    end
    xr = max(x) - min(x); if xr < eps, xr = 1; end
    yr = max(y) - min(y); if yr < eps, yr = 1; end
    xn = (x - min(x)) / xr;
    yn = (y - min(y)) / yr;
    score = (1 - xn) .^ 2 + (1 - yn) .^ 2;
    [~, tip] = max(score);
    idx = circshift(idx, -(tip - 1), 1);
end

function keep = local_dedupe_keep(path)
% Mask of the points to keep: drop each repeat of the point before it.
    keep = [true; any(abs(diff(path, 1, 1)) > 1e-12, 2)];
end

function scales = local_axis_scales(calibration)
% Mirror of digitizer_trace_curve's local_axis_scales: per-axis pixel-to-
% normalized factors, so arc length is measured in the normalized plot.
    px = double(calibration.px);
    dx = abs(px(2, 1) - px(1, 1));
    dy = abs(px(2, 2) - px(1, 2));
    if dx > 0, sx = 1 / dx; else, sx = 1; end
    if dy > 0, sy = 1 / dy; else, sy = 1; end
    scales = [sx, sy];
end

function xy = local_resample(path, n_points, closed, anchors, scales)
% Equal-arc-length resampling that still lands a sample on each anchor.
%
% Uniform spacing alone almost never puts a sample on a tip: the odds of a
% sample falling on any one point of the path are one in n_points, and at a tip
% the path turns through 180 degrees, so the two samples that straddle it cut
% the corner off entirely and the exported curve stops visibly short of ink it
% traced correctly. Each anchor therefore claims the nearest sample and pulls it
% exactly onto itself, which moves that sample by at most half a step and leaves
% every other one where uniform spacing put it.
    if nargin < 5 || isempty(scales), scales = [1 1]; end
    sx = scales(1); sy = scales(2);
    path = [path(:, 1) * sx, path(:, 2) * sy];
    if closed
        poly = [path; path(1, :)];
        t = linspace(0, 1, n_points + 1);
    else
        poly = path;
        t = linspace(0, 1, n_points);
    end
    if ~isempty(anchors)
        seg = hypot(diff(poly(:, 1)), diff(poly(:, 2)));
        total = sum(seg);
        if total > 0
            cum = [0; cumsum(seg)] / total;
            taken = false(size(t));
            for a = reshape(anchors, 1, [])
                if a <= 1 || a >= size(poly, 1)
                    continue;   % an end of the sequence: already sampled exactly
                end
                ta = cum(a);
                [~, order] = sort(abs(t - ta));
                for k = order
                    if taken(k) || k == 1 || k == numel(t)
                        continue;   % the two ends are pinned: t must span [0, 1]
                    end
                    % Only if the sample stays between its neighbors: a snap
                    % that reordered them would fold the exported sequence.
                    if t(k - 1) < ta && ta < t(k + 1)
                        t(k) = ta;
                        taken(k) = true;
                    end
                    break;
                end
            end
        end
    end
    xy = interparc(t, poly(:, 1), poly(:, 2), 'linear');
    xy = [xy(:, 1) / sx, xy(:, 2) / sy];
    if closed
        xy = xy(1:n_points, :);
    end
end

% ---- Tips: pushing the trace out to the real end of its ink --------------
%
% Thinning retracts an endpoint. Where a stroke ends (the apex a hysteresis
% loop turns around at, or either end of an open curve) the skeleton stops
% roughly half a stroke width short of the ink, because the last skeleton pixel
% is the center of the largest disc that still fits inside the stroke and that
% disc cannot reach past the end cap. Worse at a MERGED tip, where the two
% branches fuse into a wedge: the short stem the skeleton grows into that wedge
% is often shorter than the spur-pruning length, so it is dropped outright and
% the trace simply cuts the corner. Either way the traced curve falls short of
% ink that is sitting right there in the mask, by more the thicker the line is
% drawn, and no color or tolerance setting recovers it: the pixels are in the
% mask, the centerline just does not go there.
%
% The ink says where the curve really ends. Marching outward from the tip gives
% the far edge of the stroke; half a stroke back from that edge is the vertex
% the renderer drew the cap around, whether it capped the end square, round or
% projecting (all three extend the ink by half a width past the vertex).
%
% The ink is also what keeps this safe. A turn is only a CANDIDATE; the shift it
% gets is whatever the ink supports and no more, so a sharp bend with no ink
% beyond it is left exactly where it was.

function [idx, dirs] = local_turnaround_indices(path, closed, window)
% Tips of the traced path, with the outward direction of each.
%
% A tip is read off the geometry, not off repeated pixels. The trace reaches a
% merged tip by three different routes depending on what the skeleton looks like
% there: an out-and-back excursion down a spliced tail, a trunk segment
% duplicated between two junctions, or (when the stem into the merged wedge is
% shorter than the spur-pruning length) no excursion at all, just a corner.
% Comparing the direction of travel `window` points before and after each point
% finds all three, because every one of them turns sharply.
%
% Returns one index per turn (the point furthest out along the turn's own
% bisector, which is the tip itself and not one of its neighbors) and the
% unit outward bisector there, which is the way the curve would have kept going
% had the skeleton reached that far.
    idx = zeros(0, 1);
    dirs = zeros(0, 2);
    n = size(path, 1);
    w = max(3, round(window));
    if n < 4 * w
        return;
    end
    j = (1:n)';
    if closed
        a = mod(j - w - 1, n) + 1;
        b = mod(j + w - 1, n) + 1;
    else
        a = min(max(j - w, 1), n);
        b = min(max(j + w, 1), n);
    end
    v1 = path(j, :) - path(a, :);
    v2 = path(b, :) - path(j, :);
    n1 = hypot(v1(:, 1), v1(:, 2));
    n2 = hypot(v2(:, 1), v2(:, 2));
    ok = n1 > 1e-9 & n2 > 1e-9;
    if ~closed
        ok = ok & j > w & j <= n - w;
    end
    if ~any(ok)
        return;
    end
    u1 = zeros(n, 2);
    u2 = zeros(n, 2);
    u1(ok, :) = v1(ok, :) ./ n1(ok);
    u2(ok, :) = v2(ok, :) ./ n2(ok);
    cosang = ones(n, 1);
    cosang(ok) = sum(u1(ok, :) .* u2(ok, :), 2);
    % Outward bisector of the turn: the way in, less the way out. At a full
    % reversal that is the way in; at a right-angled corner it points diagonally
    % out of the corner, which is where the ink of the cap actually sits.
    bis = u1 - u2;
    % Anything turning by more than a right angle within a stroke width or two
    % is an end, a corner or an apex, never the smooth bend of a data curve.
    % Permissive on purpose: a candidate with no ink beyond it does not move.
    cand = ok & cosang < 0 & hypot(bis(:, 1), bis(:, 2)) > 1e-9;
    if ~any(cand)
        return;
    end
    runs = local_index_runs(cand, closed);
    for r = 1:numel(runs)
        run = runs{r};
        d = mean(bis(run, :), 1);
        nd = hypot(d(1), d(2));
        if nd < 1e-9
            continue;
        end
        d = d / nd;
        % Furthest out along the mean bisector. Picking the sharpest angle
        % instead would land on a neighbor wherever several points of a turn
        % share the same perfect reversal.
        [~, k] = max(path(run, :) * d');
        idx(end + 1, 1) = run(k); %#ok<AGROW>
        dirs(end + 1, :) = d;     %#ok<AGROW>
    end
    [idx, order] = sort(idx);
    dirs = dirs(order, :);
end

function tf = local_on_ink(p, mask)
    [h, w] = size(mask);
    ix = round(p(1));
    iy = round(p(2));
    tf = ix >= 1 && ix <= w && iy >= 1 && iy <= h && mask(iy, ix);
end

function len = local_ink_run(p, d, mask, span)
% Length of the ink run through `p` measured across `d`; 0 when off ink.
    len = 0;
    if ~local_on_ink(p, mask)
        return;
    end
    nrm = [-d(2), d(1)];
    step = 0.25;
    for side = [1, -1]
        t = 0;
        while t < span
            if ~local_on_ink(p + side * (t + step) * nrm, mask)
                break;
            end
            t = t + step;
            len = len + step;
        end
    end
end

function reach = local_ink_reach(p0, d, mask, stroke, narrow0, limit)
% How far the ink runs from `p0` along `d`, up to `limit` pixels.
%
% Stops at the first of: ink running out, the ink getting much fatter than the
% narrowest it has been so far along this ray (a frame, an axis or another curve
% the stroke runs into, measured against the running minimum, because a merged
% tip starts out INSIDE a wedge several strokes thick and narrows as the ray
% goes out), or a ceiling on how far a tip can possibly be.
    step = 0.25;
    span = 3 * stroke;
    narrowest = narrow0;
    reach = 0;
    t = 0;
    check = 1;
    while t < limit
        t = t + step;
        p = p0 + t * d;
        if ~local_on_ink(p, mask)
            break;
        end
        if t >= check
            % Once a pixel, not every sample: this only has to catch the ink
            % getting suddenly fatter, and the run costs a scan of its own.
            width = local_ink_run(p, d, mask, span);
            if width > 1.8 * narrowest
                break;
            end
            narrowest = min(narrowest, max(width, stroke));
            check = check + 1;
        end
        reach = t;
    end
end

function [shift, dir_out] = local_tip_offset(p0, d0, mask, stroke, limit)
% How far the traced tip `p0` is from where the ink says the tip really is.
%
% Returns (distance, direction) rather than one vector: the distance is then
% exactly reach - stroke/2, a difference of two numbers both of them already
% exact, instead of the length of a scaled unit vector, which is the same
% number only to within a rounding, and not to the same rounding in every
% language. The Python port has to agree bit for bit.
%
% The direction is searched over a cone about `d0` rather than taken from it,
% because `d0` is only the bisector of the turn and the ink that carries the tip
% need not lie along it. At a merged tip the two branches fuse into a wedge
% whose axis runs off at an angle to the bisector and whose apex is several
% pixels away; the ray that reaches furthest is the one down that axis, and
% searching for it finds the apex where a fixed direction would walk out through
% the side of the wedge.
%
% The cone is wide enough for that (75 degrees each way) and still nowhere near
% the curve's own branches: the shallowest turn treated as a tip is a right
% angle, whose branches leave at 135 degrees from the bisector. So a ray can
% reach along the tip's ink and never back down the curve it came in on.
    % The cone, as rise over run against the direction it starts from: 30 steps
    % of 1/8 each way reaches atan(30/8) = 75 degrees, in steps of about 7
    % degrees near the middle.
    %
    % Rational rather than angular on purpose. Rotating by cos and sin would be
    % the obvious way to sweep a cone, but cos and sin are not required to be
    % correctly rounded and MATLAB's do not always return the same last bit as
    % numpy's, which put a 7e-15 px difference into a tip and cost the Python
    % port its bit-exactness. Scaling by a small integer and dividing by a
    % square root are both exact IEEE operations, so this sweeps the same cone
    % identically everywhere.
    cone_run = 8;
    cone_n = 30;
    narrow0 = max(local_ink_run(p0, d0, mask, 3 * stroke), stroke);
    nrm = [-d0(2), d0(1)];
    best_reach = 0;
    best_dir = d0;
    % Straight out first, then alternating either side, so the starting
    % direction wins any tie and the answer does not depend on which way the
    % cone is swept.
    ks = [0, reshape([-(1:cone_n); (1:cone_n)], 1, [])];
    for k = ks
        if k == 0
            d = d0;
        else
            v = cone_run * d0 + k * nrm;
            d = v / sqrt(v(1) * v(1) + v(2) * v(2));
        end
        r = local_ink_reach(p0, d, mask, stroke, narrow0, limit);
        if r > best_reach
            best_reach = r;
            best_dir = d;
        end
    end
    shift = best_reach - stroke / 2;
    dir_out = best_dir;
end

function d = local_end_direction(path, j, step, span)
% Unit outward direction at the end of an open path.
    n = size(path, 1);
    k = max(2, round(span));
    i = min(max(j - step * k, 1), n);
    v = path(j, :) - path(i, :);
    nv = hypot(v(1), v(2));
    if nv < 1e-9
        d = [];
    else
        d = v / nv;
    end
end

function path = local_taper(path, ref, j, direction, shift, span, closed, sides)
% Slide `path` outward by `shift` at index `j`, easing off over `span`.
%
% Walks the polyline inward from the tip along `sides` (both ways from a
% turnaround, the one available way from the end of an open path, since there is
% no path on the far side of it) accumulating arc length, and moves each point
% it passes by a fraction of the full shift. Moving the tip on its own would
% graft a spike onto a path whose neighbors still stop short. Arc length is
% measured on `ref`, the geometry as it stood before any tip was moved, so a
% second tip cannot be reached through a stretch the first one has pulled.
    n = size(path, 1);
    path(j, :) = path(j, :) + shift * direction;
    for sgn = sides
        s = 0;
        i = j;
        while true
            nxt = i + sgn;
            if ~closed && (nxt < 1 || nxt > n)
                break;
            end
            nxt = mod(nxt - 1, n) + 1;
            if nxt == j
                break;
            end
            s = s + hypot(ref(nxt, 1) - ref(i, 1), ref(nxt, 2) - ref(i, 2));
            if s >= span
                break;
            end
            path(nxt, :) = path(nxt, :) + shift * (1 - s / span) * direction;
            i = nxt;
        end
    end
end

function [path, n_extended, total] = local_extend_tips( ...
        path, tips, tip_dirs, core, stroke, closed, max_reach)
% Stretch every tip of `path` out to the end of the ink it was traced from.
%
% `core` is the undilated ink of the chosen component: the ink as drawn, not
% the dilated blob the skeleton came from, which would over-read every edge by
% the dilation. `max_reach` caps how far a tip may travel, in pixels: a tip can
% only be as far out as the tracer can have lost, which is a pruned stem plus
% an end cap.
    ref = path;
    n = size(path, 1);
    stroke = max(1, stroke);
    span = max(2 * stroke, 5);
    look = max(2, 1.5 * stroke);
    n_extended = 0;
    total = 0;
    % {index, outward direction, which ways to walk when tapering}. A tip has
    % path on both sides of it; the end of an open path has path on one side.
    jobs = cell(0, 1);
    if ~closed && n > 4
        d = local_end_direction(ref, 1, -1, look);
        if ~isempty(d)
            jobs{end + 1} = {1, d, 1};
        end
        d = local_end_direction(ref, n, 1, look);
        if ~isempty(d)
            jobs{end + 1} = {n, d, -1};
        end
    end
    for i = 1:numel(tips)
        jobs{end + 1} = {tips(i), tip_dirs(i, :), [-1, 1]}; %#ok<AGROW>
    end
    for i = 1:numel(jobs)
        j = jobs{i}{1};
        d0 = jobs{i}{2};
        sides = jobs{i}{3};
        if j < 1 || j > n
            continue;
        end
        p0 = ref(j, :);
        if ~local_on_ink(p0, core)
            continue;   % a bridged gap, not ink: nothing to measure against
        end
        [shift, d] = local_tip_offset(p0, d0, core, stroke, max_reach);
        if shift < 0.25 || dot(d, d0) <= 0
            continue;
        end
        path = local_taper(path, ref, j, d, shift, span, closed, sides);
        n_extended = n_extended + 1;
        total = total + shift;
    end
end

% ==== merged-branch splitting, copied VERBATIM from digitizer_trace_curve.m ====

function flag = local_doubled_mask(path, closed)
% Mark path points the trace visits more than once. Call on the RAW path:
% the repeated stretches are literally the same skeleton pixels re-listed,
% so they compare exactly, and smoothing would blur that away.
    min_run = 4;    % shorter = a self-crossing X, not a merged tip
    max_gap = 2;    % single-visit points bridged back into a branch
    n = size(path, 1);
    flag = false(n, 1);
    partner = zeros(n, 1);

    [~, ~, grp] = unique(path, 'rows', 'stable');
    counts = accumarray(grp, 1);
    flag(counts(grp) > 1) = true;
    for k = find(counts == 2)'
        idx = find(grp == k);
        partner(idx(1)) = idx(2);
        partner(idx(2)) = idx(1);
    end
    if ~any(flag)
        return;
    end

    % Where a traversal turns around, the two points flanking the turn are
    % each other's repeat. That single point is all that separates the two
    % passes and they must stay separate stretches: differencing a
    % direction of travel across a turn gives no direction at all.
    j = (2:n - 1)';
    cusp = false(n, 1);
    cusp(j) = ~flag(j) & flag(j - 1) & flag(j + 1) & (partner(j - 1) == j + 1);

    % A tail is spliced onto the cycle at a point of its own plus the cycle
    % point nearest it, and those land just outside the repeated stretch.
    % Close such gaps so the whole traversal counts as one branch and the
    % last point or two are not left behind on the shared centerline.
    gaps = local_index_runs(~flag, closed);
    for g = 1:numel(gaps)
        gap = gaps{g};
        if numel(gap) > max_gap || numel(gap) == n || any(cusp(gap))
            continue;
        end
        if ~closed && (gap(1) == 1 || gap(end) == n)
            continue;
        end
        before = mod(gap(1) - 2, n) + 1;
        after = mod(gap(end), n) + 1;
        if flag(before) && flag(after)
            flag(gap) = true;
        end
    end

    runs = local_index_runs(flag, closed);
    for r = 1:numel(runs)
        if numel(runs{r}) < min_run
            flag(runs{r}) = false;
        end
    end
end

function runs = local_index_runs(flag, closed)
% Maximal runs of true in `flag`, each an ordered column of indices. A run
% that wraps the ends of a closed path is returned as one run.
    n = numel(flag);
    runs = {};
    if ~any(flag)
        return;
    end
    idx = find(flag(:));
    brk = find(diff(idx) > 1);
    starts = [1; brk + 1];
    ends = [brk; numel(idx)];
    runs = arrayfun(@(a, b) idx(a:b), starts, ends, 'UniformOutput', false);
    if closed && numel(runs) > 1 && flag(1) && flag(n)
        runs{1} = [runs{end}; runs{1}];
        runs(end) = [];
    end
end

function segs = local_flag_segments(flag, closed)
% Split the index range wherever `flag` changes value. Tangents are
% differenced inside a segment and never across a boundary: the boundary
% between a doubled stretch and a single one is exactly the tip a traversal
% turns around at.
    n = numel(flag);
    change = find(flag(2:n) ~= flag(1:n - 1)) + 1;
    starts = [1; change(:)];
    ends = [change(:) - 1; n];
    segs = arrayfun(@(a, b) (a:b)', starts, ends, 'UniformOutput', false);
    if closed && numel(segs) > 1 && flag(1) == flag(n)
        segs{1} = [segs{end}; segs{1}];
        segs(end) = [];
    end
end

function [path_out, n_moved, stroke] = local_split_merged_branches( ...
        path, chosen, core, closed, doubled, width_hint)
% Move doubled path points off the shared centerline onto their own branch.
    ray_step = 0.25;    % sampling step along the normal, px
    ray_span = 6.0;     % how far to look, in nominal stroke widths
    min_run = 4;
    path_out = path;
    n_moved = 0;
    stroke = width_hint;
    n = size(path, 1);

    % --- Direction of travel, differenced within a segment only ----------
    half_window = max(2, round(width_hint));
    T = zeros(n, 2);
    ok = false(n, 1);
    segs = local_flag_segments(doubled, closed);
    for s = 1:numel(segs)
        seg = segs{s};
        m = numel(seg);
        if m < 2
            continue;
        end
        j = (1:m)';
        lo = max(1, j - half_window);
        hi = min(m, j + half_window);
        v = path(seg(hi), :) - path(seg(lo), :);
        nv = hypot(v(:, 1), v(:, 2));
        good = nv > 1e-9;
        T(seg(good), :) = v(good, :) ./ nv(good);
        ok(seg(good)) = true;
    end

    % --- Outward normals. The two traversals of a fused stretch run in
    % opposite directions, so one consistent handedness sends them to
    % opposite sides, and it is the outward side, because the pinched-shut
    % interior of the loop is what the shared centerline sits on. Signed area
    % and handedness flip together between a y-up and a y-down frame, so
    % taking the sign from the path's own shoelace area makes this
    % independent of the image's row direction.
    area2 = sum(path(:, 1) .* circshift(path(:, 2), -1) ...
              - circshift(path(:, 1), -1) .* path(:, 2));
    sgn = 1; if area2 < 0, sgn = -1; end
    N = [sgn * T(:, 2), -sgn * T(:, 1)];

    % --- Cross-section of the mask along each normal ---------------------
    span = max(6.0, ray_span * width_hint);
    % A whole number of steps each way, so the grid does not gain or lose a
    % sample depending on whether the span divides by the step.
    k = ceil(span / ray_step);
    u = ((-k:k) * ray_step)';
    i0 = k + 1;
    S = numel(u);
    [H, W] = size(chosen);
    ix = round(path(:, 1) + N(:, 1) * u');
    iy = round(path(:, 2) + N(:, 2) * u');
    inb = ix >= 1 & ix <= W & iy >= 1 & iy <= H;
    lin = sub2ind([H, W], min(max(iy, 1), H), min(max(ix, 1), W));
    Cch = chosen(lin) & inb;    % dilated component: bounds the search
    Cco = core(lin) & inb;      % undilated ink: what the edges are read off

    % Blob: the run of `chosen` containing the path point itself.
    [hi_i, has_r] = local_first_true(~Cch(:, i0:S));
    hi = i0 + hi_i - 2;
    hi(~has_r) = S;
    [lo_i, has_l] = local_first_true(fliplr(~Cch(:, 1:i0)));
    lo = i0 - lo_i + 2;
    lo(~has_l) = 1;
    valid = Cch(:, i0) & ok;

    col = 1:S;
    inside = col >= lo & col <= hi;
    Cw = Cco & inside;

    % Outermost ink edge inside the blob. With no undilated ink in reach (a
    % bridged dash gap, say) fall back to the blob's own edge.
    any_core = any(Cw, 2);
    [last_i, ~] = local_first_true(fliplr(Cw));
    edge_idx = S - last_i + 1;
    edge_idx(~any_core) = hi(~any_core);

    % Thickness of the ink run the point itself sits in; NaN when it is not
    % on undilated ink, so it cannot drag the nominal-width estimate down.
    on_core = Cco(:, i0) & any_core;
    [thi_i, thas_r] = local_first_true(~Cw(:, i0:S));
    thi = i0 + thi_i - 2;
    thi(~thas_r) = S;
    [tlo_i, thas_l] = local_first_true(fliplr(~Cw(:, 1:i0)));
    tlo = i0 - tlo_i + 2;
    tlo(~thas_l) = 1;
    thickness = nan(n, 1);
    thickness(on_core) = (thi(on_core) - tlo(on_core)) * ray_step;

    % --- Nominal single-stroke width, measured the same way the edges are
    % so the two are directly comparable: the median over points NOT on a
    % merged stretch. 2*area/perimeter is only the fallback.
    single = valid & ~doubled & isfinite(thickness);
    if nnz(single) >= 8
        stroke = median(thickness(single));
    end
    stroke = max(1, stroke);

    % Half a stroke in from the outer edge is where that branch's centerline
    % runs. On an unmerged stroke that is the centerline the path already
    % has, so the offset is ~0 and only genuinely fused ink moves.
    offset = u(edge_idx) - stroke / 2;
    offset = min(max(offset, 0), max(u(hi), 0));

    runs = local_index_runs(doubled, closed);
    for r = 1:numel(runs)
        run = runs{r};
        good = valid(run);
        if nnz(good) < min_run
            continue;
        end
        off = offset(run);
        off(~good) = 0;
        % The edge is read off a pixel grid, so consecutive offsets jitter by
        % a sample or two; smooth along the run (not across it) first.
        off = movmean(off, 5);
        off(~good) = 0;
        move = off > 0;
        if ~any(move)
            continue;
        end
        sel = run(move);
        path_out(sel, :) = path(sel, :) + off(move) .* N(sel, :);
        n_moved = n_moved + nnz(move);
    end
end

function [first, has] = local_first_true(A)
% Column index of the first true in each row of A, and whether it had one.
% (max returns index 1 for an all-false row, hence the separate flag.)
    [v, first] = max(A, [], 2);
    has = v > 0;
end

% =========================================================================
% Copied VERBATIM from digitizer_trace_curve.m so this instrumented clone
% stays in step with the real tracer. dump_all asserts the two agree; if
% that assert fires, re-copy these from the tracer rather than editing them.
% =========================================================================

function [mask_out, n_bridges] = local_bridge_dashes(mask_in, roi_diag, gap_factor, expect_closed)
% Reconnect a DASHED stroke's segments before the isotropic-dilation pass
% below, which only closes hairline (~1px) anti-aliasing gaps and cannot
% span a real dash gap (several px). A dashed stroke survives the caller's
% size floor as one connected component PER DASH; a solid stroke survives
% as a single component and this function is then a no-op (n=1 short-
% circuits below).
%
% Stage 1 (local_bridge_dashes_pass, per-COMPONENT): runs REPEATEDLY in
% STRICT mode (require each bridge roughly collinear with both components'
% own long axis, the right rule for reconnecting two dashes of the SAME
% straight-ish stretch) until a pass makes no new bridges. For a DASHED
% CLOSED LOOP that alone is not enough: the two branches converge at each
% tip through a genuine SHARP TURN, not a straight continuation, so strict
% collinearity also, unhelpfully, refuses to close the tip itself, so once
% strict mode stalls AND the caller expects a closed loop (expect_closed),
% RELAXED passes follow: same mutual-nearest-neighbor/max-gap/obstruction
% checks, no collinearity requirement.
%
% Stage 2 (local_bridge_leaves_pass, per-SKELETON-LEAF, expect_closed only):
% stage 1 pairs components by nearest DIFFERENT-component distance, so once
% two components merge, it can never revisit a loose end that turns out to
% still be dangling: that loose end is now transitively "connected" to
% everything else via a long detour around the rest of the shape, even
% though it is nowhere near closed in image space. On a dashed closed loop
% this is exactly what stage 1 leaves behind: each branch gets bridged into
% one component internally, and both tips stay dangling, because the two
% ends that still need joining now belong to components already counted as
% connected. Stage 2 reasons from the CURRENT mask's
% skeleton leaves instead (any pixel with <=1 neighbor in the skeleton's own
% adjacency graph; see local_skeleton_leaves) and allows pairing two
% leaves on the SAME component, which is what finally closing a dangling
% tail requires. It is deliberately NOT the primary mechanism: run against
% a raw, unbridged dash count of many dozens of components it under-bridges
% badly, because a per-dash blob typically skeletonizes into a short forked
% pair of leaves at its rounded cap, and greedy matching pairs those with
% each other before the real neighboring dash gets a chance. So it runs
% only here, capped at a
% few passes, after stage 1 has already assembled the (few, large)
% components it operates on. A pass that changes no mask pixels stops the
% loop immediately, since with no new pixels the next pass would just
% rediscover the identical leaves and loop forever.
    mask_out = mask_in;
    n_bridges = 0;
    require_collinear = true;
    for pass_guard = 1:12   % components only ever decrease, so this converges fast; cap is a hard safety stop
        [labels, sizes] = digitizer_connected_components(mask_out);
        if numel(sizes) < 2
            break;
        end
        [mask_out, nb] = local_bridge_dashes_pass(mask_out, labels, sizes, roi_diag, gap_factor, require_collinear);
        n_bridges = n_bridges + nb;
        if nb > 0
            continue;   % keep retrying strict mode while it's still making progress
        end
        if ~require_collinear || ~expect_closed
            break;      % relaxed mode also stalled, or this curve should never be force-closed
        end
        require_collinear = false;   % strict mode stalled: try relaxed tip-closing passes
    end
    if expect_closed
        for pass_guard = 1:4
            prev_nnz = nnz(mask_out);
            [mask_out, nb] = local_bridge_leaves_pass(mask_out, roi_diag, gap_factor);
            % Counted BEFORE the stop test; see digitizer_trace_curve.
            n_bridges = n_bridges + nb;
            if nnz(mask_out) == prev_nnz
                break;   % no pixels actually changed: stop rather than rediscover the same leaves forever
            end
        end
    end
end

function [mask_out, n_bridges] = local_bridge_dashes_pass(mask_in, labels, sizes, roi_diag, gap_factor, require_collinear)
% One greedy bridging pass over the CURRENT components (see caller). For
% each component, approximate its two long-axis endpoints with a double
% GEODESIC (graph-distance, i.e. shortest-path-in-pixels, via
% local_geodesic_farthest_pair) farthest-point walk, the standard
% tree/graph "diameter" trick, which (unlike a Euclidean farthest-pixel
% pair) stays correct once components merge into bent shapes. Pair up
% endpoints across DIFFERENT components that are (a) mutual nearest
% neighbors, (b) within an auto-estimated max gap (gap_factor times the
% typical nearest-neighbor gap among all dash ends, so it scales with the
% actual dash pattern instead of a fixed pixel count: gap_factor is the
% user-facing dash-gap tuning knob, analogous to the color-tolerance
% spinner: raise it for a dash pattern with wider/more irregular gaps than
% the auto estimate, lower it to avoid bridging across to an unrelated
% nearby stroke), and, when require_collinear is true (the caller drops this
% for its later relaxed tip-closing passes; see local_bridge_dashes), (c)
% roughly collinear with both components' own long axis (guards against
% bridging across to an unrelated nearby stroke, e.g. a second curve or a
% legend swatch, rather than continuing the same dash line), and (d)
% unobstructed: no THIRD component's pixels lie along the straight bridge
% (see local_bridge_obstructed): this is what stops a bridge from cutting
% across the loop's OTHER branch where it converges nearby (e.g. near a
% hysteresis loop's tip, where ascending/descending dashes can be mutual
% nearest neighbors and near-collinear with each other despite belonging to
% different branches), then rasterizes a thin straight segment across the
% gap directly into the mask.
    n = numel(sizes);
    n_bridges = 0;
    mask_out = mask_in;
    if n < 2
        return;
    end

    ends = zeros(n, 2, 2);   % ends(k,:,e) = [row col] of endpoint e of component k
    dirs = zeros(n, 2);      % unit vector, endpoint 1 -> endpoint 2
    seglen = zeros(n, 1);    % long-axis length of each component (px)
    for k = 1:n
        [pa, pb] = local_geodesic_farthest_pair(labels, k);
        ends(k, :, 1) = pa;
        ends(k, :, 2) = pb;
        v = pb - pa;
        nv = norm(v);
        seglen(k) = nv;
        if nv > 0
            dirs(k, :) = v / nv;
        end
    end
    % Typical dash half-width, from median (pixel area)/(long-axis length)
    % across components, used below as the obstruction-check tolerance.
    stroke_width_est = median(sizes(:) ./ max(seglen, 1));
    obstruct_tol_px = max(1.5, min(6, 0.75 * stroke_width_est));

    % 2*n candidate endpoints, each tagged with its component and the
    % OUTWARD direction a bridge from here should continue in.
    m = 2 * n;
    pts = zeros(m, 2);
    comp_id = zeros(m, 1);
    out_dir = zeros(m, 2);
    for k = 1:n
        pts(2 * k - 1, :) = ends(k, :, 1);
        pts(2 * k, :) = ends(k, :, 2);
        comp_id(2 * k - 1) = k;
        comp_id(2 * k) = k;
        out_dir(2 * k - 1, :) = -dirs(k, :);
        out_dir(2 * k, :) = dirs(k, :);
    end

    % Pairwise distances between endpoints of DIFFERENT components only
    % (m is at most a few hundred for a realistic dash count, so the plain
    % O(m^2) loop is cheap and needs no Statistics-Toolbox pdist).
    D = inf(m, m);
    for i = 1:m
        for j = i + 1:m
            if comp_id(i) == comp_id(j)
                continue;
            end
            d = hypot(pts(i, 1) - pts(j, 1), pts(i, 2) - pts(j, 2));
            D(i, j) = d;
            D(j, i) = d;
        end
    end
    [nn_dist, nn_idx] = min(D, [], 2);
    finite_nn = nn_dist(isfinite(nn_dist));
    if isempty(finite_nn)
        return;
    end
    % Typical dash gap ~ median nearest-neighbor distance; bridge up to
    % gap_factor times that, floored/capped so a handful of dashes (noisy
    % median) or a very large figure don't produce a degenerate threshold.
    % The cap scales with gap_factor too (relative to its default of 3) so
    % raising the knob for a wide-gapped dash pattern isn't defeated by a
    % cap sized for the default.
    med_gap = median(finite_nn);
    max_bridge = min(max(gap_factor * med_gap, 6), max(0.06 * roi_diag, 20) * (gap_factor / 3));

    used = false(m, 1);
    for i = 1:m
        j = nn_idx(i);
        if ~isfinite(D(i, j)) || D(i, j) > max_bridge
            continue;
        end
        if nn_idx(j) ~= i
            continue;   % require mutual nearest neighbor
        end
        if used(i) || used(j)
            continue;
        end
        bridge_v = pts(j, :) - pts(i, :);
        bn = norm(bridge_v);
        if bn < eps
            continue;
        end
        bridge_u = bridge_v / bn;
        if require_collinear
            cos_i = dot(bridge_u, out_dir(i, :));
            cos_j = dot(-bridge_u, out_dir(j, :));
            if cos_i < 0.5 || cos_j < 0.5
                continue;   % not a plausible continuation of either dash's own axis
            end
        end
        if local_bridge_obstructed(labels, pts(i, :), pts(j, :), comp_id(i), comp_id(j), obstruct_tol_px)
            continue;   % a third component's pixels lie along this bridge, likely the loop's other branch
        end
        mask_out = local_draw_segment(mask_out, pts(i, :), pts(j, :));
        used(i) = true;
        used(j) = true;
        n_bridges = n_bridges + 1;
        global DTC_COMP_LOG; %#ok<TLEV>
        DTC_COMP_LOG(end + 1, :) = [pts(i, :), pts(j, :)];
    end
end

function [pa, pb] = local_geodesic_farthest_pair(labels, k)
% Approximate the two "loose ends" of component k by a double GEODESIC
% (graph-distance) farthest-point walk: BFS from an arbitrary pixel to find
% the farthest pixel pa, then BFS from pa to find the farthest pixel pb.
    mask = (labels == k);
    idx = find(mask);
    [H, W] = size(mask);
    [rr, cc] = ind2sub([H, W], idx);
    n = numel(idx);
    if n == 1
        pa = [rr(1), cc(1)];
        pb = pa;
        return;
    end
    id = zeros(H, W);
    id(idx) = 1:n;
    d1 = local_bfs_dist(mask, id, rr, cc, H, W, 1);
    [~, ia] = max(d1);
    d2 = local_bfs_dist(mask, id, rr, cc, H, W, ia);
    [~, ib] = max(d2);
    pa = [rr(ia), cc(ia)];
    pb = [rr(ib), cc(ib)];
end

function d = local_bfs_dist(mask, id, rr, cc, H, W, start_idx)
% Unweighted 8-connected BFS distance (in pixel hops) from start_idx to
% every other pixel of the same component. mask/id/rr/cc as built by the
% caller (id(r,c) = 1-based index into rr/cc for pixels in this component,
% 0 elsewhere).
    n = numel(rr);
    d = inf(n, 1);
    d(start_idx) = 0;
    queue = zeros(n, 1);
    queue(1) = start_idx;
    qh = 1; qt = 1;
    offs = [-1 -1; -1 0; -1 1; 0 -1; 0 1; 1 -1; 1 0; 1 1];
    while qh <= qt
        u = queue(qh);
        qh = qh + 1;
        ru = rr(u); cu = cc(u);
        for t = 1:8
            r2 = ru + offs(t, 1);
            c2 = cu + offs(t, 2);
            if r2 >= 1 && r2 <= H && c2 >= 1 && c2 <= W && mask(r2, c2)
                v = id(r2, c2);
                if d(v) > d(u) + 1
                    d(v) = d(u) + 1;
                    qt = qt + 1;
                    queue(qt) = v;
                end
            end
        end
    end
end

function [mask_out, n_bridges] = local_bridge_leaves_pass(mask_in, roi_diag, gap_factor)
% Stage-2 relaxed pass; see local_bridge_dashes. Skeletonizes the CURRENT
% mask and pairs up its leaf pixels (local_skeleton_leaves; any two leaves,
% including two on the same mask component, which is what lets this close a
% dangling tail that stage 1 could no longer see), by GLOBAL greedy
% shortest-distance-first matching (max-gap and local_bridge_obstructed
% still apply; no collinearity requirement, since a real tip closes through
% a sharp turn, not a straight continuation). Deliberately NOT
% mutual-nearest-neighbor (stage 1's rule): with 3+ leaves clustered near
% one tip (e.g. the two true branch ends plus an ordinary dash that
% happens to land nearby) mutual-NN can deadlock (the stray dash prefers
% branch A, so branch B's end never finds a mutual partner and is left
% dangling even though it is clearly the correct, closest still-available
% match once the stray is spoken for). Sorting every candidate pair by
% distance and greedily claiming the shortest ones first has no such
% deadlock: whichever leaf a claimed leaf would have "preferred" simply
% moves on to its own next-closest still-open option.
    mask_out = mask_in;
    n_bridges = 0;
    labels = digitizer_connected_components(mask_in);
    skel = digitizer_skeletonize(mask_in);
    [pts, comp_id] = local_skeleton_leaves(skel, labels);
    m = size(pts, 1);
    if m < 2
        return;
    end
    stroke_width_est = nnz(mask_in) / max(nnz(skel), 1);
    obstruct_tol_px = max(1.5, min(6, 0.75 * stroke_width_est));

    npairs = m * (m - 1) / 2;
    pi_list = zeros(npairs, 1);
    pj_list = zeros(npairs, 1);
    pd_list = zeros(npairs, 1);
    D = inf(m, m);
    c = 0;
    for i = 1:m
        for j = i + 1:m
            c = c + 1;
            d = hypot(pts(i, 1) - pts(j, 1), pts(i, 2) - pts(j, 2));
            pi_list(c) = i;
            pj_list(c) = j;
            pd_list(c) = d;
            D(i, j) = d;
            D(j, i) = d;
        end
    end
    if isempty(pd_list)
        return;
    end
    % Typical gap ~ median NEAREST-neighbor distance per leaf (not median of
    % ALL pairwise distances, which would be dominated by far-apart pairs
    % and give a wildly oversized threshold).
    nn_dist = min(D, [], 2);
    finite_nn = nn_dist(isfinite(nn_dist));
    if isempty(finite_nn)
        return;
    end
    med_gap = median(finite_nn);
    max_bridge = min(max(gap_factor * med_gap, 6), max(0.06 * roi_diag, 20) * (gap_factor / 3));

    [~, order] = sort(pd_list);
    used = false(m, 1);
    for t = order'
        if pd_list(t) > max_bridge
            break;   % sorted ascending, nothing further can qualify either
        end
        i = pi_list(t); j = pj_list(t);
        if used(i) || used(j)
            continue;
        end
        if local_bridge_obstructed(labels, pts(i, :), pts(j, :), comp_id(i), comp_id(j), obstruct_tol_px)
            continue;   % a third component's pixels lie along this bridge, likely the loop's other branch
        end
        mask_out = local_draw_segment(mask_out, pts(i, :), pts(j, :));
        used(i) = true;
        used(j) = true;
        n_bridges = n_bridges + 1;
        global DTC_LEAF_LOG; %#ok<TLEV>
        DTC_LEAF_LOG(end + 1, :) = [pts(i, :), pts(j, :)];
    end
end

function [pts, comp_id] = local_skeleton_leaves(skel, labels)
% Leaf pixels of a 1-px skeleton: those with <= 1 neighbor in its own
% 8-connected adjacency graph (0 neighbors = an isolated stray pixel,
% counted as its own leaf so it can still bridge). comp_id is each leaf's
% ORIGINAL mask component (from labels, indexed by pixel position, a
% coarser grouping than skeleton branches, used only to exclude "this
% leaf's own stroke" from the local_bridge_obstructed check).
    [H, W] = size(skel);
    idx = find(skel);
    if isempty(idx)
        pts = zeros(0, 2); comp_id = zeros(0, 1);
        return;
    end
    [rr, cc] = ind2sub([H, W], idx);
    n = numel(idx);
    id = zeros(H, W);
    id(idx) = 1:n;
    offs = [-1 -1; -1 0; -1 1; 0 -1; 0 1; 1 -1; 1 0; 1 1];
    nbr = zeros(n, 8);
    for k = 1:8
        r2 = rr + offs(k, 1);
        c2 = cc + offs(k, 2);
        ok = r2 >= 1 & r2 <= H & c2 >= 1 & c2 <= W;
        tmp = zeros(n, 1);
        tmp(ok) = id(sub2ind([H, W], r2(ok), c2(ok)));
        nbr(:, k) = tmp;
    end
    deg = sum(nbr > 0, 2);
    leaf = find(deg <= 1);
    m = numel(leaf);
    pts = [rr(leaf), cc(leaf)];
    comp_id = zeros(m, 1);
    for t = 1:m
        comp_id(t) = labels(rr(leaf(t)), cc(leaf(t)));
    end
end

function blocked = local_bridge_obstructed(labels, p1, p2, comp_i, comp_j, tol_px)
% True if any pixel belonging to a component OTHER than comp_i/comp_j lies
% within tol_px of the straight segment p1->p2 (both [row col]). Restricted
% to the segment's own bounding box (+tol_px margin) for speed. Catches the
% case where the nearest-neighbor/collinearity tests above are satisfied by
% two dashes that are mutual nearest neighbors and roughly axis-aligned, yet
% belong to two DIFFERENT curve branches converging nearby (typically near a
% hysteresis loop's tip) with a third dash of one of those branches
% physically in the way: a real dash-gap bridge never has another dash
% sitting on top of it.
    blocked = false;
    [H, W] = size(labels);
    r0 = max(1, floor(min(p1(1), p2(1)) - tol_px));
    r1 = min(H, ceil(max(p1(1), p2(1)) + tol_px));
    c0 = max(1, floor(min(p1(2), p2(2)) - tol_px));
    c1 = min(W, ceil(max(p1(2), p2(2)) + tol_px));
    if r0 > r1 || c0 > c1
        return;
    end
    sub = labels(r0:r1, c0:c1);
    [rr, cc] = find(sub > 0 & sub ~= comp_i & sub ~= comp_j);
    if isempty(rr)
        return;
    end
    rr = rr + r0 - 1;
    cc = cc + c0 - 1;
    v = p2 - p1;
    L = norm(v);
    if L < eps
        return;
    end
    u = v / L;
    dr = rr - p1(1);
    dc = cc - p1(2);
    proj = dr * u(1) + dc * u(2);
    perp = abs(dr * u(2) - dc * u(1));
    blocked = any(proj >= 0 & proj <= L & perp <= tol_px);
end

function mask = local_draw_segment(mask, p1, p2)
% Rasterize a thin straight line between two [row col] pixel points into
% mask (OR'd in). One-pixel-wide; the caller's subsequent dilation passes
% thicken it to match the stroke, same as any other mask pixel.
    n_steps = max(2, round(hypot(p2(1) - p1(1), p2(2) - p1(2))) + 1);
    rr = round(linspace(p1(1), p2(1), n_steps));
    cc = round(linspace(p1(2), p2(2), n_steps));
    [h, w] = size(mask);
    rr = min(max(rr, 1), h);
    cc = min(max(cc, 1), w);
    idx = sub2ind([h, w], rr, cc);
    mask(idx) = true;
end
