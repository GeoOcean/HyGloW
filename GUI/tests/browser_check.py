"""Click through the GUI in a headless Chromium, like a user, and report every error.

Every case (Browse modal and world map) and every dropdown option (snapshots
included), every tab, the drawer, Final Plots and buoy modals, a rapid burst of
tab/case switches, back-and-forth to the world map, and the sandbox controls.
Flags page errors, console errors, HTTP >= 400, Dash callback errors, tabs that
show an alert instead of a chart, stale tab content, a map camera off the
figure's centre and a map canvas narrower than the figure.

Setup once: ``tests/setup_browser.sh``. Run from ``GUI/``::

    tests/.browser/venv/bin/python tests/browser_check.py [--url http://127.0.0.1:8050/] [--shots]

Without ``--url`` it starts the app itself (debug on, port 8077, the
``bluemath-312`` Python or ``$HYGLOW_PYTHON``) and stops it at the end.
Exit status 1 when anything was flagged.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GUI = HERE.parent
BROWSER = HERE / ".browser"
os.environ["LD_LIBRARY_PATH"] = f"{BROWSER / 'libs'}:{os.environ.get('LD_LIBRARY_PATH', '')}"
os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(BROWSER / "browsers")

from playwright.sync_api import Page, sync_playwright  # noqa: E402

TABS = ["Metamodel Validation", "Buoy Validation", "Goals Validation", "Depth Cap", "Final Plots"]
WORLD_REVISION = "hywaves-sandbox-v1"
#: Alerts that are right, not failures (a snapshot older than a layer).
EXPECTED_ALERTS = ("snapshot was published before",)
CHROMIUM_ARGS = ["--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"]

problems: list[tuple[str, str]] = []
shots: Path | None = None


def bad(kind: str, msg: str) -> None:
    problems.append((kind, msg))
    print(f"  !! [{kind}] {msg[:300]}", flush=True)


def settle(page: Page, ms: int = 300) -> None:
    page.wait_for_timeout(ms)
    page.wait_for_function("() => !document.querySelector('._dash-loading-callback')", timeout=60000)
    page.wait_for_timeout(ms)


def shot(page: Page, name: str) -> None:
    if shots:
        page.screenshot(path=str(shots / f"{name}.png"))


# --- Map -------------------------------------------------------------------

def click_trace_point(page: Page, trace: str, i: int = 0, wait: int = 2500) -> bool:
    """Real mouse click on point *i* of *trace*, on a world copy no panel covers.

    A synthetic ``plotly_click`` does not reach ``clickData`` in Dash 4, so the
    point is projected with MapLibre and clicked with the mouse.
    """
    xy = page.evaluate("""([name, i]) => {
        const gd = document.querySelector('#domain-map .js-plotly-plot');
        const m = gd._fullLayout.map._subplot.map; const t = gd._fullData.find(t => t.name === name);
        if (!t) return null;
        const r = gd.getBoundingClientRect(); const pt = m.project([t.lon[i], t.lat[i]]);
        const world = 512 * Math.pow(2, m.getZoom());
        for (const k of [0, 1, -1, 2, -2]) {
            const x = r.left + pt.x + k * world, y = r.top + pt.y;
            if (x < r.left || x > r.right || y < r.top || y > r.bottom) continue;
            const el = document.elementFromPoint(x, y);
            if (el && el.closest('#domain-map') && !el.closest('.modebar')) return [x, y];
        }
        const e = document.elementFromPoint(r.left + pt.x, r.top + pt.y);
        return 'covered by ' + (e ? e.tagName + '.' + e.className : 'nothing'); }""", [trace, i])
    if not isinstance(xy, list):
        print(f"    ({trace}[{i}] not clickable: {xy})")
        return False
    page.mouse.move(*xy)
    page.wait_for_timeout(400)
    page.mouse.click(*xy)
    page.wait_for_timeout(wait)
    return True


def trace_length(page: Page, trace: str) -> int:
    return page.evaluate("""(name) => { const t = document.querySelector('#domain-map .js-plotly-plot')
        ._fullData.find(t => t.name === name); return t ? t.lon.length : 0; }""", trace)


def check_camera(page: Page, tag: str) -> None:
    page.wait_for_timeout(2800)
    lay, gl, cw, gw = page.evaluate("""() => { const gd = document.querySelector('#domain-map .js-plotly-plot');
        const m = gd._fullLayout.map._subplot.map;
        return [gd.layout.map.center.lat, m.getCenter().lat, m.getContainer().clientWidth, gd.clientWidth]; }""")
    if abs(lay - gl) > 0.01:
        bad("camera", f"{tag}: figure lat {lay:.2f} but the map shows {gl:.2f}")
    if cw != gw:
        bad("layout", f"{tag}: map canvas {cw}px narrower than the figure {gw}px")


# --- Panels ----------------------------------------------------------------

def close_modals(page: Page) -> None:
    for _ in range(3):
        if page.query_selector(".modal.show"):
            page.keyboard.press("Escape")
            page.wait_for_timeout(500)


def back_to_world(page: Page) -> None:
    page.click("#back-to-landing-btn")
    page.wait_for_function(f"() => document.querySelector('#domain-map .js-plotly-plot').layout.uirevision === '{WORLD_REVISION}'",
                           timeout=30000)
    settle(page, 300)


def open_from_browse(page: Page, continent: int, k: int) -> str | None:
    close_modals(page)
    page.click("#browse-cases-btn")
    settle(page)
    page.click(f".landing-continent-card >> nth={continent}")
    settle(page)
    cards = page.query_selector_all(".landing-case-card")
    if k >= len(cards):
        close_modals(page)
        return None
    cards[k].click()
    settle(page, 600)
    if page.query_selector(".landing-modal.show"):
        bad("ui", "the Browse modal stayed open after picking a case")
    return page.inner_text(".panel-title")


def drawer_open(page: Page, want: bool) -> None:
    if ("collapsed" not in page.get_attribute("#results-drawer", "class")) != want:
        page.click("#drawer-collapse-btn")
        settle(page)


def visit_tabs(page: Page, tag: str, deep: bool = True) -> None:
    drawer_open(page, True)
    for tab in TABS:
        page.click(f".drawer-tabs .nav-link:has-text('{tab}')")
        settle(page)
        alerts = [a.inner_text() for a in page.query_selector_all("#tab-content .alert")]
        graphs = len(page.query_selector_all("#tab-content .js-plotly-plot"))
        thumbs = len(page.query_selector_all("#tab-content .final-plot-thumb-btn"))
        print(f"    {tab}: graphs={graphs} thumbs={thumbs} alerts={[a[:60] for a in alerts]}")
        if tab != "Final Plots":
            if not graphs and not any(e in a for a in alerts for e in EXPECTED_ALERTS):
                bad("tab", f"{tag} {tab}: no chart ({alerts})")
            if thumbs:
                bad("tab", f"{tag} {tab}: stale Final Plots content")
        if deep:
            shot(page, f"{tag}_{tab.split()[0]}")
            for k in range(thumbs):
                page.click(f".final-plot-thumb-btn >> nth={k}")
                settle(page)
                if not page.is_visible("#final-plot-modal"):
                    bad("ui", f"{tag}: Final Plots figure {k} did not open")
                close_modals(page)
    drawer_open(page, False)


def click_buoys(page: Page, tag: str, n: int = 3) -> None:
    for k in range(min(n, trace_length(page, "Observations"))):
        click_trace_point(page, "Observations", k, 1500)
        settle(page)
        if not page.is_visible("#buoy-modal"):
            bad("ui", f"{tag}: buoy {k} did not open its modal")
        close_modals(page)
    click_trace_point(page, "Goals", 0, 800)
    settle(page)
    if page.query_selector(".modal.show"):
        bad("ui", f"{tag}: clicking a goal opened a modal")


def dropdown_options(page: Page) -> list[str]:
    page.click("#case-select")
    page.wait_for_timeout(400)
    options = [o.inner_text() for o in page.query_selector_all(".dash-dropdown-option")]
    page.keyboard.press("Escape")
    page.wait_for_timeout(300)
    return options


def pick_option(page: Page, k: int) -> None:
    page.click("#case-select")
    page.wait_for_timeout(300)
    page.click(f".dash-dropdown-option >> nth={k}")


# --- Run -------------------------------------------------------------------

def run(url: str) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(args=CHROMIUM_ARGS)
        page = browser.new_page(viewport={"width": 1500, "height": 900})
        page.on("pageerror", lambda e: bad("pageerror", str(e)))
        page.on("console", lambda m: m.type == "error" and "dash-version.plotly.com" not in m.text
                and "ERR_FAILED" not in m.text and bad("console", m.text))
        page.on("response", lambda r: r.status >= 400 and bad("http", f"{r.status} {r.url}"))
        page.goto(url)
        settle(page, 1500)
        page.click("#start-discovering-btn")
        settle(page)

        print("1. every case from the Browse modal")
        page.click("#browse-cases-btn")
        settle(page)
        n_continents = len(page.query_selector_all(".landing-continent-card"))
        close_modals(page)
        for c in range(n_continents):
            for k in range(50):
                title = open_from_browse(page, c, k)
                if title is None:
                    break
                tag = title.replace(" ", "_")
                print("CASE", title)
                check_camera(page, tag)
                shot(page, f"{tag}_map")
                visit_tabs(page, tag)
                click_buoys(page, tag)
                back_to_world(page)
                check_camera(page, f"back from {tag}")

        print("2. every case from the world map, every dropdown option")
        for i in range(trace_length(page, "Use cases")):
            click_trace_point(page, "Use cases", i, 1000)
            settle(page, 600)
            title = page.inner_text(".panel-title")
            print("MAP CASE", title)
            check_camera(page, f"map click {title}")
            for k in range(len(dropdown_options(page))):
                pick_option(page, k)
                settle(page, 600)
                label = page.inner_text(".panel-heading").replace("\n", " ")[:70]
                print("  OPTION", label)
                check_camera(page, f"option {label}")
                visit_tabs(page, f"{title}_option{k}", deep=False)
            back_to_world(page)

        print("3. rapid switching")
        click_trace_point(page, "Use cases", 0, 1000)
        settle(page)
        drawer_open(page, True)
        n_options = len(dropdown_options(page))
        for r in range(4):
            for tab in TABS:
                page.click(f".drawer-tabs .nav-link:has-text('{tab}')")
                page.wait_for_timeout(40)
            pick_option(page, r % n_options)
            page.wait_for_timeout(40)
            page.click("#drawer-collapse-btn")
            page.click("#drawer-collapse-btn")
        settle(page, 2500)
        active = page.inner_text(".drawer-tabs .nav-link.active")
        if active == "Final Plots" and page.query_selector("#tab-content .js-plotly-plot"):
            bad("tab", "rapid switching left a chart under Final Plots")
        n_cases = trace_length(page, "Use cases") or 1
        for k in range(6):
            back_to_world(page)
            click_trace_point(page, "Use cases", k % n_cases, 0)
            page.wait_for_selector("#back-to-landing-btn", state="visible", timeout=30000)
        settle(page, 2500)
        check_camera(page, "rapid back and forth")

        print("4. sandbox")
        close_modals(page)
        if page.is_visible("#back-to-landing-btn"):
            back_to_world(page)
        for box in page.query_selector_all("#sandbox-layers input"):
            box.click()
            page.wait_for_timeout(150)
            box.click()
            page.wait_for_timeout(150)
        page.click("#export-aoi-btn")
        settle(page)
        for label in ["Satellite", "Map"]:
            page.click(f".updatemenu-button:has-text('{label}')")
            page.wait_for_timeout(600)
        page.click("#browse-cases-btn")
        settle(page)
        page.click(".landing-continent-card >> nth=0")
        settle(page)
        page.click("#landing-modal .landing-back-btn")
        settle(page)
        close_modals(page)
        settle(page)
        shot(page, "final")
        errors = page.query_selector(".test-devtools-error-count")
        if errors and int(errors.inner_text() or 0):
            bad("dash", f"{errors.inner_text()} callback error(s) in the Dash debug menu")
        browser.close()


def start_app(port: int) -> subprocess.Popen:
    python = os.environ.get("HYGLOW_PYTHON", str(Path.home() / "miniforge3/envs/bluemath-312/bin/python"))
    code = f"from app import app; app.run(debug=True, use_reloader=False, host='127.0.0.1', port={port})"
    proc = subprocess.Popen([python, "-c", code], cwd=GUI, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2)
            return proc
        except OSError:
            if proc.poll() is not None:
                raise SystemExit(f"the app exited with {proc.returncode}")
            time.sleep(1)
    proc.terminate()
    raise SystemExit("the app did not answer within 2 minutes")


def main() -> int:
    global shots
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", help="a running app (default: start one on --port)")
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--shots", action="store_true", help="screenshots in tests/shots/")
    args = parser.parse_args()
    if args.shots:
        shots = HERE / "shots"
        shots.mkdir(exist_ok=True)
    app = None if args.url else start_app(args.port)
    try:
        run(args.url or f"http://127.0.0.1:{args.port}/")
    finally:
        if app:
            app.terminate()
            app.wait()
    print(f"\n{len(problems)} problem(s)")
    for kind, msg in problems:
        print(f"  [{kind}] {msg[:250]}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
