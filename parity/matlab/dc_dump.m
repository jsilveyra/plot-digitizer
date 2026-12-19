function [centers_px, support, radius, DBG] = dc_dump(mask, roi_px, radius, opts)
%DIGITIZER_DETECT_CIRCLES  Circular-marker centers by Hough vote + contour support.
%   [centers_px, support, radius] = digitizer_detect_circles(mask, roi_px, radius, opts)
%
%   Finds the centers of circular markers (filled OR hollow) in a binary
%   mask, robust to markers that overlap or are partially occluded: every
%   pixel on a marker's outline votes for a center one radius away, so the
%   whole visible arc agrees on the true center even when part of the ring is
%   hidden. Each candidate is then verified by measuring what FRACTION of the
%   circle at `radius` is actually covered by the mask (its "contour
%   support"), which both rejects spurious peaks and lets a marker be placed
%   from only a fraction of its outline.
%
%   mask     - HxW logical, the color mask of the marker series.
%   roi_px   - [xmin xmax ymin ymax] plot region (candidates hugging the
%              border, e.g. tick marks, are dropped).
%   radius   - marker radius in px. Pass [] to auto-estimate from the mask's
%              compact connected components.
%   opts (optional):
%     .vote_frac    peak threshold as a fraction of a full ring's votes (0.38)
%     .min_support  minimum contour-support to accept a center (0.40)
%     .sep_frac     min center separation as a multiple of radius (1.5)
%     .edge_excl_px border exclusion in px (14)
%
%   centers_px - Kx2 [x y] marker centers (px).
%   support    - Kx1 contour-support fraction of each accepted center.
%   radius     - the radius used (echoes the estimate when [] was passed).
%
%   Algorithm: circular Hough transform (Duda & Hart's generalization of
%   Hough's line-detection method to circles [1], Sec. 5): each outline
%   pixel votes for every point one radius away, so votes accumulate where
%   circle centers actually are. Duda & Hart's circle parameterization is
%   3-D, (a, b, c) with c the unknown radius, requiring a 3-D accumulator;
%   this implementation follows their own stated principle that "it is
%   much more important to have a small number of parameters" (Sec. 5) by
%   fixing/estimating the radius first (local_estimate_radius, or the
%   caller-supplied `radius`) and voting only over a narrow band around it,
%   collapsing the accumulator to 2-D (a, b). Peak-finding uses simple
%   non-maximum suppression (not in the original paper). The final
%   "contour support" verification step (accepting a center only if a
%   sufficient fraction of its fitted circle is actually covered by the
%   mask) is this implementation's own addition, not part of [1]; it is
%   what lets a center be recovered from a partially occluded or
%   overlapping marker, which plain vote-count peaks cannot distinguish
%   from a spurious peak of the same height. A newer, asymptotically
%   cheaper alternative for large point sets is the randomized Hough
%   transform [2], which fits a circle from randomly sampled point triples
%   instead of voting from every outline pixel at every offset; not used
%   here because the marker outlines in a digitized plot are small
%   (tens to low hundreds of pixels), where the two approaches cost about
%   the same and the exhaustive vote is simpler to reason about.
%
%   [1] Duda, R. O., & Hart, P. E. (1972). Use of the Hough transformation
%       to detect lines and curves in pictures. Communications of the ACM,
%       15(1), 11-15. https://doi.org/10.1145/361237.361242
%   [2] Xu, L., Oja, E., & Kultanen, P. (1990). A new curve detection
%       method: Randomized Hough transform (RHT). Pattern Recognition
%       Letters, 11(5), 331-338. https://doi.org/10.1016/0167-8655(90)90042-Z

    if nargin < 4, opts = struct(); end
    def = struct('vote_frac', 0.38, 'min_support', 0.40, 'sep_frac', 1.5, ...
        'edge_excl_px', 14);
    f = fieldnames(def);
    for i = 1:numel(f)
        if ~isfield(opts, f{i}) || isempty(opts.(f{i}))
            opts.(f{i}) = def.(f{i});
        end
    end

    [H, W] = size(mask);
    if isempty(radius)
        radius = local_estimate_radius(mask);
    end
    if ~isfinite(radius) || radius < 2
        centers_px = zeros(0, 2); support = zeros(0, 1);
        return;
    end
    R0 = radius;

    % --- outline pixels to vote from -------------------------------------
    % For a FILLED marker use the boundary (one ring at radius R); for a thin
    % HOLLOW ring the ring itself IS the outline, and eroding it would leave a
    % double rim that inflates the vote, so vote from the whole mask there.
    er = local_erode(mask);
    if nnz(er) > 0.35 * nnz(mask)
        outline = mask & ~er;      % substantial interior => filled markers
    else
        outline = mask;            % thin rings => use as-is
    end
    [ey, ex] = find(outline);
    if numel(ex) < 8
        centers_px = zeros(0, 2); support = zeros(0, 1);
        return;
    end

    % --- Hough accumulator over a small radius band ------------------------
    acc = zeros(H, W);
    for R = round(R0) + (-2:2)
        if R < 2, continue; end
        th = linspace(0, 2 * pi, max(24, round(2 * pi * R)));
        off = unique(round([R * cos(th)', R * sin(th)']), 'rows');
        for k = 1:size(off, 1)
            cx = ex + off(k, 1);
            cy = ey + off(k, 2);
            ok = cx >= 1 & cx <= W & cy >= 1 & cy <= H;
            idx = sub2ind([H, W], cy(ok), cx(ok));
            acc(idx) = acc(idx) + 1;
        end
    end
    DBG.acc_pre = acc;
    acc = conv2(acc, ones(3) / 9, 'same');
    DBG.acc = acc;
    DBG.outline = outline;
    DBG.R0 = R0;

    % --- candidate peaks by non-max suppression ----------------------------
    thresh = opts.vote_frac * (2 * pi * R0);
    min_sep = opts.sep_frac * R0;
    A = acc;
    A(A < thresh) = 0;
    cand = zeros(0, 2);
    while true
        [mx, ind] = max(A(:));
        if mx <= 0, break; end
        [py, px] = ind2sub([H, W], ind);
        cand(end + 1, :) = [px, py]; %#ok<AGROW>
        y0 = max(1, round(py - min_sep)):min(H, round(py + min_sep));
        x0 = max(1, round(px - min_sep)):min(W, round(px + min_sep));
        A(y0, x0) = 0;
    end
    if isempty(cand)
        centers_px = zeros(0, 2); support = zeros(0, 1);
        return;
    end

    DBG.cand_raw = cand;
    % --- drop candidates hugging the plot border ---------------------------
    e = opts.edge_excl_px;
    inb = cand(:, 1) > roi_px(1) + e & cand(:, 1) < roi_px(2) - e & ...
          cand(:, 2) > roi_px(3) + e & cand(:, 2) < roi_px(4) - e;
    cand = cand(inb, :);

    % --- contour support: fraction of the circle at R0 covered by mask -----
    maskd = local_dilate(mask);
    nth = 48;
    ang = linspace(0, 2 * pi, nth + 1);
    ang(end) = [];
    sup = zeros(size(cand, 1), 1);
    for i = 1:size(cand, 1)
        cxr = round(cand(i, 1) + R0 * cos(ang));
        cyr = round(cand(i, 2) + R0 * sin(ang));
        ok = cxr >= 1 & cxr <= W & cyr >= 1 & cyr <= H;
        hit = false(1, nth);
        idx = sub2ind([H, W], cyr(ok), cxr(ok));
        hit(ok) = maskd(idx);
        sup(i) = mean(hit);
    end
    keep = sup >= opts.min_support;
    cand = cand(keep, :);
    sup = sup(keep);

    % --- support-ranked greedy merge (removes duplicate peaks on one ring)
    [~, ord] = sort(sup, 'descend');
    centers_px = zeros(0, 2);
    support = zeros(0, 1);
    for j = ord'
        if isempty(centers_px) || all(sum((centers_px - cand(j, :)).^2, 2) > min_sep^2)
            centers_px(end + 1, :) = cand(j, :); %#ok<AGROW>
            support(end + 1, 1) = sup(j); %#ok<AGROW>
        end
    end
end

% =========================================================================
function R = local_estimate_radius(mask)
% Median radius of the mask's compact connected components.
    [labels, sizes] = digitizer_connected_components(mask);
    ids = find(sizes(:)' >= 20 & sizes(:)' <= 4000);
    if isempty(ids)
        R = NaN;
        return;
    end
    [rows, cols] = find(labels > 0);
    lab = labels(labels > 0);
    bw = accumarray(lab, cols, [], @max) - accumarray(lab, cols, [], @min) + 1;
    bh = accumarray(lab, rows, [], @max) - accumarray(lab, rows, [], @min) + 1;
    % compact components only (rings/disks, not axis-line fragments)
    thick = min(bw(ids), bh(ids));
    elong = max(bw(ids), bh(ids)) ./ max(thick, 1);
    good = ids(elong <= 2.2);
    if isempty(good)
        good = ids;
    end
    R = median(0.25 * (bw(good) + bh(good)));
end

function out = local_erode(m)
    [h, w] = size(m);
    out = m;
    out(2:h, :)     = out(2:h, :)     & m(1:h - 1, :);
    out(1:h - 1, :) = out(1:h - 1, :) & m(2:h, :);
    out(:, 2:w)     = out(:, 2:w)     & m(:, 1:w - 1);
    out(:, 1:w - 1) = out(:, 1:w - 1) & m(:, 2:w);
end

function out = local_dilate(m)
    [h, w] = size(m);
    out = m;
    out(2:h, :)     = out(2:h, :)     | m(1:h - 1, :);
    out(1:h - 1, :) = out(1:h - 1, :) | m(2:h, :);
    out(:, 2:w)     = out(:, 2:w)     | out(:, 1:w - 1);
    out(:, 1:w - 1) = out(:, 1:w - 1) | out(:, 2:w);
end
