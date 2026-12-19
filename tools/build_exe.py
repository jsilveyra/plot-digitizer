"""Compile PlotDigitizer.exe from tools/launcher.cs.

    python tools/build_exe.py

The compiler is ``csc.exe``, which ships with the .NET Framework on every
Windows since 4.0, so nothing has to be installed to build this and nothing at
all is needed to *run* the result. The executable is committed for the same
reason ``web/py/plot_digitizer.zip`` is: a copy of the folder has to work for
someone who cannot rebuild it.

Windows only. The .exe is a convenience for the icon, not a requirement:
``PlotDigitizer.cmd`` does the same job on any Windows machine, and macOS and
Linux use ``python3 tools/serve.py``.
"""

import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tools" / "launcher.cs"
ICON = ROOT / "PlotDigitizer.ico"
OUT = ROOT / "PlotDigitizer.exe"


def find_csc():
    """The newest .NET Framework C# compiler on this machine, or None."""
    if os.name != "nt":
        return None
    roots = [pathlib.Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET" / arch
             for arch in ("Framework64", "Framework")]
    found = []
    for root in roots:
        if root.is_dir():
            found += [p for p in root.glob("v*/csc.exe") if p.is_file()]
    # v4.0.30319 sorts after v2.0/v3.5, and is also the one to use.
    return sorted(found)[-1] if found else None


def build():
    if not SOURCE.is_file():
        sys.exit(f"Missing {SOURCE.relative_to(ROOT)}")

    csc = find_csc()
    if csc is None:
        print("No C# compiler found (needs Windows with the .NET Framework).")
        print("Skipping: PlotDigitizer.cmd works without this.")
        return None

    # -target:winexe is what makes the launcher window-less: a console-subsystem
    # binary has a console allocated for it before Main even runs, and that
    # black window is the thing this exists to avoid. System.Windows.Forms is
    # referenced for the one message box, shown when there is no console to
    # print a problem to.
    cmd = [str(csc), "-nologo", "-target:winexe", "-optimize+",
           "-r:System.Windows.Forms.dll", f"-out:{OUT}"]
    if ICON.is_file():
        cmd.append(f"-win32icon:{ICON}")
    else:
        print(f"  (no {ICON.name}; building without an embedded icon)")
    cmd.append(str(SOURCE))

    result = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"csc failed:\n{result.stdout}\n{result.stderr}")

    print(f"Wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} kB)"
          f"{' with icon' if ICON.is_file() else ''}")
    return OUT


def is_stale():
    """True when the .exe is missing or older than what it is built from."""
    if not OUT.is_file():
        return True
    built = OUT.stat().st_mtime
    return any(p.is_file() and p.stat().st_mtime > built for p in (SOURCE, ICON))


if __name__ == "__main__":
    build()
