function conv2_probe2()
%CONV2_PROBE2  Same as conv2_probe but at the size of a real accumulator, to
%   test whether MATLAB's conv2 changes accumulation strategy with array size.
    rng(999);
    out = struct();
    A = double(randi([0 60], 919, 1152));   % a real figure's shape
    out.A = A;
    out.B = conv2(A, ones(3) / 9, 'same');
    here = fileparts(mfilename('fullpath'));
    outdir = fullfile(here, '..', 'fixtures', 'support');
    if ~exist(outdir, 'dir'), mkdir(outdir); end
    save(fullfile(outdir, 'conv2_probe2.mat'), '-struct', 'out');
    disp('wrote conv2_probe2.mat');
end
