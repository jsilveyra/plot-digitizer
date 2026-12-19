"""Download the Pyodide runtime into web/vendor/pyodide/ and switch to it.

Why you would want this:

* **Private / offline deployment.** With the runtime vendored, the app makes no
  third-party requests at all, so it runs on an air-gapped machine and leaks
  nothing about who is using it to a CDN.
* **Longevity.** A tool cited by a paper should still work in ten years. A
  pinned local copy cannot be moved, renamed, or retired out from under it.

Usage:
    python tools/vendor_pyodide.py            # core runtime + numpy
    python tools/vendor_pyodide.py --revert   # go back to the CDN

The download is about 16 MB. numpy is the only wheel the app needs: everything
else, MAT-file reading and image decoding included, is done by the standard
library or by the browser.
"""

import argparse
import json
import pathlib
import re
import shutil
import sys
import urllib.error
import urllib.request
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
CONFIG = ROOT / "web" / "js" / "config.js"
DEST = ROOT / "web" / "vendor" / "pyodide"
LICENSES = DEST / "THIRD-PARTY-LICENSES.txt"

# Files loadPyodide() always needs from indexURL.
CORE = [
    "pyodide.mjs",
    "pyodide.asm.wasm",
    "python_stdlib.zip",
    "pyodide-lock.json",
]

# The Emscripten loader is "pyodide.asm.mjs" from Pyodide 314 on and
# "pyodide.asm.js" before that. Exactly one exists for a given version, so both
# are attempted and at least one must land.
ASM_LOADERS = ["pyodide.asm.mjs", "pyodide.asm.js"]


def read_version():
    text = CONFIG.read_text(encoding="utf-8")
    m = re.search(r'PYODIDE_VERSION\s*=\s*"([^"]+)"', text)
    if not m:
        sys.exit("Could not read PYODIDE_VERSION from web/js/config.js")
    return m.group(1)


def set_vendored(flag):
    text = CONFIG.read_text(encoding="utf-8")
    new = re.sub(
        r"(const USE_VENDORED\s*=\s*)(true|false)(\s*;)",
        lambda m: m.group(1) + ("true" if flag else "false") + m.group(3),
        text,
        count=1,
    )
    if new == text and (("= true" in text) != bool(flag)):
        sys.exit("Could not toggle USE_VENDORED in web/js/config.js")
    CONFIG.write_text(new, encoding="utf-8")


def fetch(url, path, optional=False):
    """Download `url` to `path`. Returns True on success.

    With optional=True a 404 is reported and tolerated instead of aborting.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print(f"  have  {path.name}")
        return True
    print(f"  get   {path.name} …", end="", flush=True)
    try:
        with urllib.request.urlopen(url, timeout=300) as r, open(path, "wb") as fh:
            shutil.copyfileobj(r, fh)
    except urllib.error.HTTPError as exc:
        path.unlink(missing_ok=True)
        if optional and exc.code == 404:
            print(" not in this release, skipping")
            return False
        raise
    print(f" {path.stat().st_size / 1e6:.1f} MB")
    return True


def resolve(lock, names):
    """Package file names for `names` plus their transitive dependencies."""
    packages = lock["packages"]
    seen, queue, out = set(), list(names), []
    while queue:
        name = queue.pop()
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        entry = packages.get(key) or packages.get(name)
        if entry is None:
            sys.exit(f"Package {name!r} is not in the Pyodide lock file.")
        out.append(entry["file_name"])
        queue.extend(entry.get("depends", []))
    return out


def _wheel_license(path):
    """The license text a wheel carries, or None.

    Wheels put it under ``*.dist-info/`` (directly, or in a ``licenses/``
    subfolder since PEP 639). Reading it out of the wheel that is actually
    being shipped keeps the notice matched to the exact version bundled.
    """
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist()
                 if re.search(r"\.dist-info/(licenses/)?LICENSE(\.txt)?$", n)]
        if not names:
            return None
        return z.read(sorted(names, key=len)[0]).decode("utf-8", "replace")


def write_license_notice(version):
    """Collect the bundled runtime's own licenses next to it.

    Vendoring turns Pyodide and NumPy from things the browser fetched into
    things this package redistributes, and redistributing them means carrying
    their licenses. Pyodide's MPL-2.0 in particular asks that recipients be
    told where the source is.
    """
    blocks = [
        "Licenses of the runtime bundled in this folder\n"
        "==============================================\n\n"
        "Plot Digitizer's own license is in LICENSE.txt, two levels up.\n"
        "The components below are third-party, redistributed here\n"
        "unmodified so the app runs without a network, and each keeps its own\n"
        "license.\n"
    ]

    tag_urls = [
        f"https://raw.githubusercontent.com/pyodide/pyodide/{version}/LICENSE",
        "https://raw.githubusercontent.com/pyodide/pyodide/main/LICENSE",
    ]
    mpl = None
    for url in tag_urls:
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                mpl = r.read().decode("utf-8", "replace")
            break
        except urllib.error.HTTPError:
            continue
    header = (
        f"\n\n{'-' * 78}\n"
        f"Pyodide {version} (CPython compiled to WebAssembly)\n"
        f"{'-' * 78}\n"
        "Files: pyodide.mjs, pyodide.asm.mjs, pyodide.asm.wasm, python_stdlib.zip,\n"
        "       pyodide-lock.json\n"
        "Home:  https://pyodide.org\n"
        f"Source: https://github.com/pyodide/pyodide/tree/{version}\n"
        "License: Mozilla Public License 2.0, reproduced below.\n\n"
    )
    blocks.append(header + (mpl or
                            "The full text is at https://mozilla.org/MPL/2.0/ "
                            "(it could not be fetched when this file was written).\n"))

    for whl in sorted(DEST.glob("*.whl")):
        name = whl.name.split("-")[0]
        text = _wheel_license(whl)
        blocks.append(
            f"\n\n{'-' * 78}\n{name} ({whl.name})\n{'-' * 78}\n"
            f"Source: https://pypi.org/project/{name}/\n\n"
            + (text or "See the project's own distribution for its license text.\n")
        )

    LICENSES.write_text("".join(blocks), encoding="utf-8")
    print(f"  wrote {LICENSES.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revert", action="store_true", help="switch back to the CDN")
    args = ap.parse_args()

    if args.revert:
        set_vendored(False)
        print("config.js now points at the CDN. web/vendor/ was left in place; "
              "delete it by hand if you want the space back.")
        return

    version = read_version()
    base = f"https://cdn.jsdelivr.net/pyodide/v{version}/full/"
    print(f"Vendoring Pyodide v{version} into {DEST.relative_to(ROOT)}")

    for name in CORE:
        fetch(base + name, DEST / name)

    if not any(fetch(base + n, DEST / n, optional=True) for n in ASM_LOADERS):
        sys.exit(f"None of {ASM_LOADERS} exist for Pyodide v{version}; "
                 "the runtime layout has changed and this script needs updating.")

    lock = json.loads((DEST / "pyodide-lock.json").read_text(encoding="utf-8"))
    # numpy alone. Vendoring is all-or-nothing, Pyodide resolving packages
    # against indexURL only, so a wheel that is missing here cannot fall back to
    # the CDN, which is why the cores are written against numpy and the
    # standard library and nothing else.
    print("Packages: numpy")
    for file_name in resolve(lock, ["numpy"]):
        fetch(base + file_name, DEST / file_name)

    write_license_notice(version)

    set_vendored(True)
    total = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file())
    print(f"\nDone. {total / 1e6:.0f} MB fetched; config.js now loads Pyodide "
          "from web/vendor/pyodide/.")


if __name__ == "__main__":
    main()
