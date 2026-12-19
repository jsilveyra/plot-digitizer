"""Add a GoatCounter visit counter to the published copy of the web app.

Run only by the GitHub Pages workflow, on the files it is about to publish:

    python tools/add_visit_counter.py <goatcounter-code>

Each page view sends one request to https://<code>.goatcounter.com/count with
the page path, title, referrer and screen size. No script is loaded from
elsewhere and no cookie is set. The About box of the published copy says so.
The repository, the release archive and a local copy carry no counter.
"""

import re
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"
PAGES = ("index.html", "help.html")

SNIPPET = """<script>
(function () {
  if (location.protocol !== "https:") return;
  var q = new URLSearchParams({
    p: location.pathname,
    t: document.title,
    r: document.referrer,
    s: screen.width + "," + screen.height + "," + (window.devicePixelRatio || 1),
    rnd: Math.random().toString(36).slice(2)
  });
  new Image().src = "https://CODE.goatcounter.com/count?" + q.toString();
})();
</script>
"""

PRIVACY_OLD = "<dd>Runs entirely in this browser. Your figure is never uploaded.</dd>"
PRIVACY_NEW = ("<dd>Runs entirely in this browser. Your figure is never uploaded. "
               "This online copy counts page visits with GoatCounter, "
               "without cookies or stored personal data.</dd>")


def main(code):
    if not re.fullmatch(r"[a-z0-9-]+", code):
        sys.exit("The GoatCounter code may hold only lowercase letters, digits and hyphens.")
    for name in PAGES:
        path = WEB / name
        text = path.read_text(encoding="utf-8")
        if text.count("</body>") != 1:
            sys.exit(f"{name}: expected one </body>.")
        text = text.replace("</body>", SNIPPET.replace("CODE", code) + "</body>")
        if name == "index.html":
            if text.count(PRIVACY_OLD) != 1:
                sys.exit("index.html: the Privacy line of the About box was not found.")
            text = text.replace(PRIVACY_OLD, PRIVACY_NEW)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"counter added to {name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1].strip())
