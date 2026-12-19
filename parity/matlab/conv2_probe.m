function conv2_probe()
%CONV2_PROBE  Capture MATLAB conv2's exact arithmetic for the 3x3 box blur.
%   digitizer_detect_circles smooths its Hough accumulator with
%   conv2(acc, ones(3)/9, 'same'). The accumulator holds exact small integers,
%   so any two implementations agree mathematically, but they round
%   differently, and the peak picker's column-major argmax turns a 1-ulp
%   difference into a 1-pixel difference in a marker center. This dumps
%   input/output pairs so the Python port can be checked bit-for-bit.
    rng(12345);
    out = struct();
    A1 = double(randi([0 40], 37, 53));
    A2 = double(randi([0 7], 64, 64));
    A3 = double(randi([0 300], 23, 19));
    out.A1 = A1; out.B1 = conv2(A1, ones(3) / 9, 'same');
    out.A2 = A2; out.B2 = conv2(A2, ones(3) / 9, 'same');
    out.A3 = A3; out.B3 = conv2(A3, ones(3) / 9, 'same');
    here = fileparts(mfilename('fullpath'));
    outdir = fullfile(here, '..', 'fixtures', 'support');
    if ~exist(outdir, 'dir'), mkdir(outdir); end
    save(fullfile(outdir, 'conv2_probe.mat'), '-struct', 'out');
    disp('wrote conv2_probe.mat');
end
