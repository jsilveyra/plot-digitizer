function number_text_dump()
%NUMBER_TEXT_DUMP  Capture what the MATLAB edition writes for a set of numbers.
%   Writes ../fixtures/support/number_text.mat, which
%   tests/test_number_text_parity.py compares against what web/js/project.js
%   writes for the same values. The two editions have to produce the same file
%   for the same points, down to the character.
%
%   Run from this repo's parity/matlab folder:
%       matlab -batch number_text_dump
%
%   The MATLAB tool lives outside this repo; PDIG_TOOL_DIR overrides the
%   default sibling-checkout location, as in dump_all.

    here = fileparts(mfilename('fullpath'));
    web_repo = fullfile(here, '..', '..');
    tool = getenv('PDIG_TOOL_DIR');
    if isempty(tool)
        tool = fullfile(web_repo, '..', 'mag-analyst', 'tools', 'plot_digitizer');
    end
    if ~exist(fullfile(tool, 'digitizer_number_text.m'), 'file')
        error('number_text_dump:noTool', ...
            'MATLAB Plot Digitizer not found at "%s". Set PDIG_TOOL_DIR.', tool);
    end
    addpath(tool);

    values = local_values();
    precisions = {1, 2, 3, 6, 10, 17, 'full'};
    % Char, not string: a MATLAB string array is an object a MAT-file reader
    % outside MATLAB cannot unpack.
    labels = cellfun(@(p) char(string(p)), precisions, 'UniformOutput', false);

    written = cell(numel(precisions) * numel(values), 1);
    at = 0;
    for i = 1:numel(precisions)
        for k = 1:numel(values)
            at = at + 1;
            written{at} = digitizer_number_text(values(k), precisions{i});
        end
    end

    % One newline-separated char array rather than a cell of them. A value that
    % cannot be written comes out as an empty string, and an empty char inside
    % a cell is the one thing MAT-file readers disagree about; joining sidesteps
    % that without losing the case, which is one of the ones worth checking.
    text = strjoin(written, newline);
    labels = strjoin(labels, newline);

    out = fullfile(here, '..', 'fixtures', 'support', 'number_text.mat');
    save(out, 'values', 'labels', 'text', '-v7');
    fprintf('Wrote %s (%d values x %d precisions)\n', out, numel(values), numel(precisions));
end


function values = local_values()
%LOCAL_VALUES  Numbers chosen for where the two editions could disagree.
%   Exact binary ties, which is where C rounds to the even digit and
%   JavaScript away from zero; values either side of where the notation turns
%   exponential; the ends of the range; and ordinary digitized coordinates.
    ties = [];
    for m = 1:11
        for k = 1:2:19
            ties(end+1) = k / 2^m; %#ok<AGROW>
            ties(end+1) = -k / 2^m; %#ok<AGROW>
        end
    end

    decimals = [(1:60) * 0.5, (1:60) * 0.25];

    notation = [1e-8, 1e-7, 1e-6, 1e-5, 0.1, 1, 1e20, 1e21, 1e22, ...
                9.9999999e20, 1.0000001e21, 7.610608312948451e20];

    extremes = [0, realmin, realmax, -realmax, 5e-324];

    rng(20260908);
    ordinary = [randn(1, 120) * 5e4, randn(1, 120) * 2, ...
                rand(1, 120) .* 10 .^ randi([-9, 24], 1, 120)];

    values = [ties, decimals, notation, extremes, ordinary];
end
