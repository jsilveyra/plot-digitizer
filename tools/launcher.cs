// Source of PlotDigitizer.exe, built by tools/build_exe.py.
//
// It exists for two reasons. Windows gives every .cmd file the same generic
// icon and offers no way to override it per file, so a launcher that carries
// the app's own icon has to be a real executable; and, compiled for the Windows
// subsystem rather than the console one, it starts the server with no window at
// all, where a .cmd always flashes one. It does nothing else the .cmd does not.
//
// A shortcut (.lnk) would also carry the icon, but it stores an absolute target
// path, so one made on one machine is broken on the next. Everything here is
// derived from the executable's own location instead, which is what lets the
// folder live on a synced drive that mounts at a different path on each
// machine, on a network share, or on a USB stick.

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Windows.Forms;

static class Launcher
{
    [DllImport("kernel32.dll")]
    static extern IntPtr GetConsoleWindow();

    // Nothing here has a window of its own, so a problem has to be shown in a
    // box, unless someone is watching a console or capturing the output, in
    // which case the text is all they want and a modal box would only block.
    static void Complain(string[] lines)
    {
        string text = string.Join(Environment.NewLine, lines);
        Console.Error.WriteLine();
        Console.Error.WriteLine(text);
        Console.Error.WriteLine();
        if (Console.IsErrorRedirected || GetConsoleWindow() != IntPtr.Zero) return;
        MessageBox.Show(text, "Plot Digitizer",
                        MessageBoxButtons.OK, MessageBoxIcon.Error);
    }

    static int Main(string[] args)
    {
        string here = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        string script = Path.Combine(Path.Combine(here, "tools"), "serve.ps1");

        if (!File.Exists(script))
        {
            Complain(new string[] {
                "Cannot find tools\\serve.ps1 next to this program.",
                "",
                "Unpack the whole folder and keep it together: the app is",
                "the folder, not a single file."
            });
            return 1;
        }

        // The PowerShell that ships with Windows, by full path. Falling back to
        // the bare name covers an unusual install; -ExecutionPolicy Bypass
        // applies to this one invocation and changes no machine or user policy.
        string ps = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System),
                                 Path.Combine("WindowsPowerShell", Path.Combine("v1.0", "powershell.exe")));
        if (!File.Exists(ps)) ps = "powershell.exe";

        string arguments = "-NoProfile -ExecutionPolicy Bypass -File \"" + script + "\"";
        foreach (string a in args) arguments += " " + a;

        var psi = new ProcessStartInfo(ps, arguments);
        psi.UseShellExecute = false;
        psi.CreateNoWindow = true;               // no console for the server either
        psi.WindowStyle = ProcessWindowStyle.Hidden;
        psi.WorkingDirectory = here;

        try
        {
            using (var child = Process.Start(psi))
            {
                // Waiting costs nothing when there is no window, and buys two
                // things: this process stays the server's parent for as long as
                // it runs, so a tree kill (taskkill /T, what the tests use)
                // reaches both; and the exit code reported is the server's own.
                // When the server stops, so does this.
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        catch (Exception ex)
        {
            Complain(new string[] {
                "Windows PowerShell could not be started, so the app's local",
                "server did not come up.",
                "",
                ex.Message
            });
            return 1;
        }
    }
}
