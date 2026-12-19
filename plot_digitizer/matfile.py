"""Read a MATLAB MAT-file (v5, including the compressed v7 form) with numpy only.

A legacy project of the MATLAB edition, ``.pdig``, is a MAT-file with a custom
extension. The obvious reader is ``scipy.io.loadmat``, but scipy is a 14 MB
wheel in the browser build, more than the rest of the app put together, to open
one file format. The subset of the format those projects use is small (numeric
arrays, char, logicals, structs and cells, zlib-compressed), so it is read here
instead.

The format is Mathworks' own published one, "MAT-File Format", chapter 1: a
128-byte header followed by data elements, each an 8-byte tag (type, byte count)
and its payload padded to an 8-byte boundary. Arrays are stored column-major.

:func:`loadmat` returns what ``scipy.io.loadmat(..., squeeze_me=True)`` returns
for these types: singleton dimensions dropped, a 1x1 array as a plain Python
scalar, char arrays as ``str``, and structs as dicts (scipy's
``struct_as_record=False`` gives attribute access instead; dicts read better and
the two call sites here want a mapping anyway).

MAT-file v7.3 is a different format entirely (HDF5) and is rejected with a
message saying so rather than misread.
"""

import struct
import zlib

import numpy as np

__all__ = ["loadmat", "MatFileError"]


class MatFileError(Exception):
    """The file is not a MAT-file this reader can handle."""


# Element data types (Table 1-1 of the format document).
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MI_UTF8 = 16
_MI_UTF16 = 17
_MI_UTF32 = 18

_MI_DTYPE = {
    1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4",
    7: "f4", 9: "f8", 12: "i8", 13: "u8",
    _MI_UTF8: "u1", _MI_UTF16: "u2", _MI_UTF32: "u4",
}

# Array classes (Table 1-3).
_MX_CELL = 1
_MX_STRUCT = 2
_MX_OBJECT = 3
_MX_CHAR = 4
_MX_SPARSE = 5
# double, single and the eight integer widths: everything that is simply a block
# of numbers (a logical array is one of these carrying the logical flag). Which
# numbers is decided by the element they are stored in rather than by the class,
# so only membership matters here.
_MX_NUMERIC = frozenset(range(6, 16))

_FLAG_COMPLEX = 0x0800


class _Reader:
    """A cursor over one MAT-file byte string."""

    def __init__(self, data, little_endian):
        self.data = data
        self.pos = 0
        self.end = len(data)
        self.byte_order = "<" if little_endian else ">"

    # primitives -------------------------------------------------------------

    def _take(self, n):
        if self.pos + n > self.end:
            raise MatFileError("MAT-file ends in the middle of an element.")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def read_tag(self):
        """Return ``(data_type, byte_count, inline_payload_or_None)``.

        An element of four bytes or fewer uses the "small data element" layout:
        the byte count moves into the high half of the first word and the data
        itself into the second, so the payload comes back with the tag. Reading
        the whole word in the file's byte order is what makes that test work
        either way round.
        """
        raw = self._take(8)
        first, second = struct.unpack(self.byte_order + "II", raw)
        if first >> 16:
            return first & 0xFFFF, first >> 16, raw[4:4 + (first >> 16)]
        return first, second, None

    def read_element(self):
        """Read one whole element, returning ``(data_type, payload bytes)``."""
        dtype_code, nbytes, inline = self.read_tag()
        if inline is not None:
            return dtype_code, inline
        payload = self._take(nbytes)
        padding = (-nbytes) % 8   # elements are padded to an 8-byte boundary
        if padding:
            self._take(padding)   # taken, not skipped, so a truncated file says so
        return dtype_code, payload

    def read_numeric(self, as_dtype=None):
        """Read an element known to hold numbers, as a writable 1-D array.

        The result is in native byte order and owns its memory, so callers are
        free to modify it. MATLAB stores a numeric array in the *narrowest*
        type its values fit (a double array of small integers goes to disk as
        int16), and that stored type is what comes back, which is also what
        ``scipy.io.loadmat`` hands over for the same file.
        """
        dtype_code, payload = self.read_element()
        fmt = _MI_DTYPE.get(dtype_code)
        if fmt is None:
            raise MatFileError(f"Unsupported MAT-file data type {dtype_code}.")
        values = np.frombuffer(payload, dtype=np.dtype(self.byte_order + fmt))
        return values.astype(as_dtype or fmt)

    # arrays -----------------------------------------------------------------

    def read_matrix(self):
        """Read one miMATRIX element and return ``(name, value)``.

        A whole matrix is a self-contained run of bytes, so it is handed to its
        own reader: anything inside it this reader chooses not to decode can then
        simply be left unread, without desynchronizing the caller's cursor.
        Unlike the subelements inside one, top-level elements are not padded.
        """
        dtype_code, nbytes, _ = self.read_tag()
        if dtype_code == _MI_COMPRESSED:
            try:
                decompressed = zlib.decompress(self._take(nbytes))
            except zlib.error:
                raise MatFileError(
                    "The MAT-file contains invalid compressed data.") from None
            inner = _Reader(decompressed, self.byte_order == "<")
            return inner.read_matrix()
        if dtype_code != _MI_MATRIX:
            raise MatFileError(f"Expected a matrix element, found type {dtype_code}.")
        body = _Reader(self._take(nbytes), self.byte_order == "<")
        return body._read_matrix_body()

    def _read_matrix_body(self):
        # Array flags: the class in the low byte, the logical/complex bits above.
        flags = int(self.read_numeric("u4")[0])
        mx_class = flags & 0xFF
        dims = tuple(int(d) for d in self.read_numeric("i8"))
        name = bytes(self.read_numeric("u1")).decode("ascii", "replace")

        if mx_class == _MX_STRUCT:
            return name, self._read_struct(dims)
        if mx_class == _MX_CELL:
            return name, self._read_cell(dims)
        if mx_class == _MX_CHAR:
            return name, self._read_char(dims)
        if mx_class not in _MX_NUMERIC:
            # Sparse, objects, function handles: none of them appear in a
            # .pdig, and leaving one unread is better than letting a single
            # exotic variable make the whole project unopenable.
            return name, None

        values = self.read_numeric()
        if flags & _FLAG_COMPLEX:
            values = values.astype("f8") + 1j * self.read_numeric().astype("f8")
        return name, _reshape(values, dims)

    def _read_struct(self, dims):
        field_len = int(self.read_numeric("i8")[0])
        raw = bytes(self.read_numeric("u1"))
        names = [raw[i:i + field_len].split(b"\x00")[0].decode("ascii", "replace")
                 for i in range(0, len(raw), field_len)]

        count = int(np.prod(dims)) if dims else 1
        records = []
        for _ in range(count):
            records.append({n: self.read_matrix()[1] for n in names})
        return records[0] if count == 1 else _reshape_objects(records, dims)

    def _read_cell(self, dims):
        count = int(np.prod(dims)) if dims else 0
        return _reshape_objects([self.read_matrix()[1] for _ in range(count)], dims)

    def _read_char(self, dims):
        dtype_code, payload = self.read_element()
        if dtype_code == _MI_UTF8:
            text = payload.decode("utf-8", "replace")
        elif dtype_code in (_MI_UTF16, _MI_UTF32):
            width = 2 if dtype_code == _MI_UTF16 else 4
            encoding = f"utf-{8 * width}-{'le' if self.byte_order == '<' else 'be'}"
            text = payload.decode(encoding, "replace")
        else:
            fmt = _MI_DTYPE.get(dtype_code, "u2")
            codes = np.frombuffer(payload, dtype=np.dtype(self.byte_order + fmt))
            text = "".join(chr(int(c)) for c in codes)

        # A char matrix is one string per row, stored column-major like any
        # other array; a plain string is a single row and the common case.
        if len(dims) == 2 and dims[0] > 1:
            grid = np.array(list(text), dtype="<U1").reshape(dims, order="F")
            return ["".join(row).rstrip() for row in grid]
        return text


def _reshape(values, dims):
    """Column-major reshape, matching how MATLAB laid the values down."""
    if not dims:
        return values
    return values.reshape(dims, order="F")


def _reshape_objects(items, dims):
    """Same, for a list of Python objects (cell contents, struct-array records)."""
    out = np.empty(len(items), dtype=object)
    for i, item in enumerate(items):
        out[i] = item
    return out.reshape(dims, order="F") if dims else out


def _squeeze(value):
    """Drop singleton dimensions, and unwrap a 1x1 array to a scalar."""
    if isinstance(value, dict):
        return {k: _squeeze(v) for k, v in value.items()}
    if not isinstance(value, np.ndarray):
        return value
    if value.size == 0:
        # An empty MATLAB array keeps its 0x4-style shape, which says nothing
        # useful; flattening it makes every "is there anything here" test the
        # same test regardless of which dimension happened to be zero.
        return np.array([], dtype=value.dtype)
    value = value.squeeze()
    if value.dtype == object:
        flat = value.ravel()
        for i in range(flat.size):
            flat[i] = _squeeze(flat[i])
        return flat[0] if value.ndim == 0 else value
    return value.item() if value.ndim == 0 else value


def loadmat(source):
    """Read a MAT-file into ``{variable name: value}``.

    ``source`` may be a path, ``bytes``, or an open binary file object.
    """
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    elif hasattr(source, "read"):
        data = source.read()
    else:
        with open(source, "rb") as fh:
            data = fh.read()

    if len(data) < 128:
        raise MatFileError("File is too short to be a MAT-file.")
    description = data[:116].decode("latin-1", "replace")
    if "MATLAB 7.3" in description:
        raise MatFileError(
            "This project was saved as a MAT-file v7.3 (an HDF5 file), which "
            "this reader does not support. Re-save it from MATLAB with "
            "save(..., '-v7')."
        )
    if not description.startswith("MATLAB"):
        raise MatFileError("Not a MAT-file (its header does not say so).")

    # MATLAB writes the characters 'M' and 'I' as one 16-bit integer, so the
    # bytes read back as "IM" from a little-endian file and "MI" from a
    # big-endian one. That is the only statement of byte order the file makes.
    little_endian = data[126:128] == b"IM"
    if not little_endian and data[126:128] != b"MI":
        raise MatFileError("MAT-file header has no valid endian indicator.")

    reader = _Reader(data, little_endian)
    reader.pos = 128
    out = {}
    while reader.pos + 8 <= reader.end:
        name, value = reader.read_matrix()
        if name:
            out[name] = _squeeze(value)
    return out
