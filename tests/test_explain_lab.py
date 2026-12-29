"""Explain every field, in HeatMind Lab: walk through the whole app and find for each visible label and control what it is.

The walk needs a browser (pip install playwright, playwright install chromium) and the HeatMind pages (python -m
bench.get_dashboard); the check of the table itself needs only node."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGES = Path(os.environ.get("MOPRECONT_DASHBOARD") or ROOT / "bench" / "web" / "heatmind-dashboard.js")
TABLE = """const rows=[],lent=[];globalThis.window={HM_HELP:{add:(p,l)=>l.forEach(r=>rows.push([p,...r])),borrow:(a,b)=>lent.push([a,b])}};
require(process.argv[1]);process.stdout.write(JSON.stringify({rows,lent}));"""


def table():
    out = subprocess.run(["node", "-e", TABLE, str(ROOT / "bench" / "help.js")], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_every_explanation_is_complete_in_both_languages():
    data = table()
    assert len(data["rows"]) > 300 and data["lent"]
    for where, match, title, text, *more in data["rows"]:
        assert match and len(title) == len(text) == 2 and all(title) and all(text), match
        assert "undefined" not in match and where["pages"], match
        assert max(map(len, text)) <= 330, f"too long to read in one go: {title[1]}"
        assert all(t.rstrip()[-1] in ".:?" for t in text), title
        for option in (more[0].get("o", []) if more else []):
            assert len(option) == 4 and all(option), option


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_every_control_of_research_has_an_explanation():
    """Without a browser: each id of a field, button or chart on the Research page is in the table."""
    known = " ".join(row[1] for row in table()["rows"] if "lab-research" in row[0]["pages"])
    page = (ROOT / "bench" / "replay_live.html").read_text(encoding="utf-8")
    ids = set(re.findall(r'<(?:input|select|button|canvas)[^>]*\bid="([\w-]+)"', page))
    assert len(ids) > 120
    inside = {"mb-eco", "mb-comfort", "mb-boost", "g-presence", "b-sweep-scenarios"}           # choices of the card Comfort; the last two are never seen
    missing = sorted(i for i in ids - inside if not re.search(rf'(?:#{re.escape(i)}|"{re.escape(i)}")(?![\w-])', known))
    assert missing == []


# ---------- the walk
SCAN = r"""([doc, page]) => { const w = doc.defaultView, out = [], own = e => [...e.childNodes].filter(n => n.nodeType === 3).map(n => n.nodeValue.trim()).join(" ").trim();
  const seen = e => { const r = e.getBoundingClientRect(), s = w.getComputedStyle(e); return r.width > 2 && r.height > 2 && s.visibility !== "hidden" && s.display !== "none" && s.opacity !== "0"; };
  const walk = e => { if (/^(SCRIPT|STYLE|OPTION|IFRAME)$/.test(e.tagName) || e.id === "hm-tour") return;
    if (seen(e)) { const act = e.matches("button,input,select,textarea,a[href],[role=button],summary,canvas"), t = own(e);
      if (act || t) { const f = HM_HELP.lookup(doc, page, e); if (!f || f.row.wide) out.push([page, e.tagName, e.id || (e.dataset || {}).key || String(e.className || ""), (t || e.getAttribute("aria-label") || e.textContent || "").trim().slice(0, 60)].join(" | ")); else walk.n = (walk.n || 0) + 1; } }
    for (const c of e.children) walk(c); };
  walk(doc.body); return [out, walk.n || 0]; }"""
DOCS = "() => [[document, 'lab'], ...LAB.shown(document).map(([d, f]) => [d, f.help])].map(([, p]) => p)"


class Lab:
    """The app with a simulated house, and a browser on it."""

    def __init__(self, browser, data, lang):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
        self.app = subprocess.Popen([os.environ.get("MOPRECONT_PYTHON", sys.executable), "-m", "bench.desktop_app", "--no-browser", "--with-parent", "--data", str(data)],
                                    cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        url = next(json.loads(line[6:])["url"] for line in self.app.stdout if line.startswith("[app]"))
        self.base, self.lang, self.errors, self.missing, self.told = url[:-4], lang, [], set(), 0
        self.page = browser.new_page(viewport={"width": 1440, "height": 1000}, locale=f"{lang}-{'NL' if lang == 'nl' else 'GB'}")
        self.page.set_default_timeout(30000)
        self.page.on("pageerror", lambda e: self.errors.append(e.stack or str(e)))
        self.page.add_init_script("localStorage.setItem('hm_tour_seen','1')")
        self.page.goto(f"{url}{'&' if '?' in url else '?'}lang={lang}")

    def ask(self, path, body=None):
        request = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.load(answer)

    def until(self, what, seconds=40):
        end = time.time() + seconds
        while time.time() < end:
            if what():
                return
            self.page.wait_for_timeout(300)
        raise AssertionError("waited too long")

    def open(self, tab, part=None, ready="body *"):
        self.page.evaluate("id => LAB.open(id)", tab)
        if not part:
            return self.page.main_frame
        self.until(lambda: any(part in f.url for f in self.page.frames))
        frame = next(f for f in self.page.frames if part in f.url)
        frame.wait_for_selector(ready)
        return frame

    def look(self, frame=None):
        """What on the pages you see now has no explanation?"""
        if frame:
            frame.evaluate("document.querySelectorAll('details').forEach(d => d.open = true)")
        self.page.wait_for_timeout(250)
        for bad, good in self.page.evaluate(f"() => [[document, 'lab'], ...LAB.shown(document).filter(([, f]) => f.help.startsWith('lab')).map(([d, f]) => [d, f.help])].map({SCAN})"):
            self.missing.update(bad)
            self.told += good

    def close(self):
        self.page.close()
        self.app.stdin.close()
        self.app.wait(timeout=20)


@pytest.fixture(scope="module")
def browser():
    api = pytest.importorskip("playwright.sync_api", reason="playwright is not installed")
    if not PAGES.is_file():
        pytest.skip("the HeatMind pages are not here: python -m bench.get_dashboard")
    with api.sync_playwright() as p:
        b = p.chromium.launch(args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        yield b
        b.close()


@pytest.fixture
def lab(browser, tmp_path, request):
    it = Lab(browser, tmp_path, request.param)
    yield it
    it.close()


@pytest.mark.parametrize("lab", ["nl", "en"], indirect=True)
def test_the_whole_app_explains_itself(lab, tmp_path):
    page = lab.page
    lab.open("twin")
    lab.until(lambda: lab.ask("/api/house")["state"] == "running" and page.locator("#tweeling").is_visible())
    page.select_option("#snel", "3600")
    lab.until(lambda: (s := lab.ask("/api/house")).get("twin") and s["t"] - s["twin"]["since"] >= 4 * 3600)
    lab.look(page.main_frame)
    page.click("#bron")
    lab.look()
    page.keyboard.press("Escape")
    lab.ask("/api/library/keep-twin", {"name": "Demo"})
    page.select_option("#snel", "1")
    lab.ask("/api/queue/add", {"kind": "replay", "query": "days=0.5&step_s=3600", "tests": None})

    game = lab.open("game", "/app/game", ".missie")
    lab.look(game)
    game.evaluate("SPEL.begin('1.1')")
    lab.until(lambda: any(f.query_selector("#sp-go") for f in game.child_frames), 60)
    board = next(f for f in game.child_frames if f.query_selector("#sp-go"))
    unknown = """d => [...d.querySelectorAll('#paneel button, #paneel input, #paneel label, #paneel p, #paneel li, #paneel span')].filter(e => { const f = HM_HELP.lookup(d, 'diorama', e); return !f || f.row.wide; }).map(e => e.id || e.textContent)"""
    assert page.evaluate(f"() => LAB.shown(document).filter(([d]) => d.getElementById('sp-go')).flatMap(([d]) => ({unknown})(d))") == []
    board.evaluate("() => { const t = document.getElementById('sp-tempo'); t.value = 4; t.dispatchEvent(new Event('input')); document.getElementById('sp-go').click(); }")
    game.wait_for_selector("#uitslag:not([hidden])", timeout=90000)
    lab.look(game)
    game.click("#sp-huis")                                                                    # and back through the house
    board.wait_for_selector(".sp-moment")
    assert page.evaluate(f"() => LAB.shown(document).filter(([d]) => d.getElementById('sp-go')).flatMap(([d]) => ({unknown})(d))") == []
    kept = {m["id"]: {"stars": 1, "attempts": 1} for c in lab.ask("/api/game")["book"]["chapters"] for m in c.get("missions", [])}      # the shop has a panel of its own
    (tmp_path / "game.json").write_text(json.dumps({"attempts": 9, "counted": 9, "missions": kept}))
    game.evaluate("SPEL.begin('7.2')")
    lab.until(lambda: page.evaluate("() => LAB.shown(document).some(([d]) => d.querySelector('#sp-seizoenen button:enabled'))"), 90)      # the board of 7.2 takes the place of the other one
    assert page.evaluate(f"() => LAB.shown(document).filter(([d]) => d.getElementById('sp-winkel')).flatMap(([d]) => ({unknown})(d))") == []
    press = "sel => LAB.shown(document).map(([d]) => d.querySelector(sel)).find(e => e).click()"
    page.evaluate(press, "[data-koop=walls] button")
    lab.until(lambda: game.evaluate("SPEL.state.S.shop.basket.length") == 1)
    page.evaluate(press, "#sp-go")
    game.wait_for_selector("#sp-kasboek", timeout=90000)
    lab.look(game)
    game.evaluate("SPEL.begin('8.1')")                                                        # and so has your own house
    lab.until(lambda: page.evaluate("() => LAB.shown(document).some(([d]) => d.querySelector('[data-idee]'))"), 120)
    assert page.evaluate(f"() => LAB.shown(document).filter(([d]) => d.getElementById('sp-ideeen')).flatMap(([d]) => ({unknown})(d))") == []
    for idea in ("car", "walls", "glass"):
        page.evaluate(press, f"[data-idee={idea}] .sp-inzet")
        lab.until(lambda: idea in game.evaluate("SPEL.state.S.quest.podium"))
    lab.until(lambda: page.evaluate("() => LAB.shown(document).some(([d]) => d.querySelector('[data-idee]') && !d.getElementById('sp-go').disabled)"))
    page.evaluate(press, "#sp-go")
    game.wait_for_selector("#sp-rang", timeout=30000)
    lab.look(game)
    game.evaluate("SPEL.begin('8.3')")
    lab.until(lambda: game.evaluate("SPEL.state.S.state") == "starting")                       # the mouse leaves every graph while the next mission is being prepared
    game.evaluate("() => [document, ...[...document.querySelectorAll('iframe')].map(f => f.contentDocument)].forEach(d => d.querySelectorAll('svg').forEach(e => e.onpointerleave && e.onpointerleave()))")
    lab.until(lambda: page.evaluate("() => LAB.shown(document).some(([d]) => d.querySelector('#sp-bouw'))"), 120)
    page.evaluate("() => { for (const [d] of LAB.shown(document)) { const e = d.getElementById('sp-bouw'); if (e) e.open = true; } }")
    assert page.evaluate(f"() => LAB.shown(document).filter(([d]) => d.getElementById('sp-bouw')).flatMap(([d]) => ({unknown})(d))") == []
    page.evaluate("() => { const [d] = LAB.shown(document).find(([d]) => d.getElementById('sp-bouw')), t = d.getElementById('sp-tempo'); t.value = 4; t.dispatchEvent(new d.defaultView.Event('input')); d.getElementById('sp-go').click(); }")
    game.wait_for_selector("#sp-duel", timeout=90000)
    lab.look(game)

    what_if = lab.open("whatif", "/app/whatif", "#voet button")
    lab.look(what_if)
    what_if.evaluate("WATALS.example(() => ({V: {battery_kwh: [0, 20]}, from: 'app', days: 0.25, name: 'x'}))")
    what_if.wait_for_selector("table")
    lab.look(what_if)

    house = lab.open("house", "/app/houses", "#techniek h3")                                  # while those calculate
    for device in ("hot_water", "ventilation", "cooling"):
        house.locator(f'[data-key="d-{device}"]').check()
    house.locator('[data-key="d-blinds"]').select_option(index=1)
    lab.look(house)

    settings = lab.open("settings", "/app/settings", "#ai-aan")
    lab.look(settings)
    settings.locator("#ai-aan").check()
    settings.wait_for_selector("#s-ai .code")
    lab.look(settings)

    research = lab.open("lab", "/bench/replay_live.html", "#btn-newrun")
    research.click("#btn-newrun")
    for tab in ("overview", "rooms", "energy", "outlook", "goals", "model", "heatmind", "experiments"):
        research.click(f"#tab-{tab}")
        if tab == "goals":
            research.click("#btn-block")
        if tab == "heatmind":
            lab.until(lambda: any("/app/moments" in f.url for f in page.frames))
        lab.look(research)

    lab.open("whatif")
    lab.until(lambda: what_if.locator("td b").count() >= 3, 240)
    lab.look(what_if)
    lab.until(lambda: {"twin", "replay"} <= {r["kind"] for r in lab.ask("/api/library")["runs"]}, 60)
    library = lab.open("library", "/app/library", ".proef")
    lab.look(library)
    runs = lab.ask("/api/library")["runs"]
    for kind in ("twin", "replay"):
        library.evaluate("id => BIEB.show(id)", next(r["id"] for r in runs if r["kind"] == kind and not r.get("what_if")))
        library.wait_for_selector("#rechts textarea")
        lab.look(library)
        library.locator("#rechts .rij .btn", has_text={"nl": "Kopie met wijziging", "en": "Copy with a change"}[lab.lang]).click()
        library.wait_for_selector("dialog[open]")
        lab.look(library)
        library.locator("dialog .rij button").first.click()
    page.evaluate("ids => LAB.compare(ids)", [r["id"] for r in runs if r["kind"] in ("twin", "replay")][:2])
    library.wait_for_selector("#rechts h2")
    lab.look(library)

    assert sorted(lab.missing) == []
    assert lab.told > 1500 and lab.errors == []


@pytest.mark.parametrize("lab", ["nl"], indirect=True)
def test_point_search_and_go_on_in_another_tab(lab):
    """One card for the app and the page in it; what you look up opens its tab; and nothing is changed by accident."""
    page = lab.page
    lab.until(lambda: page.locator("#gids").is_visible() and lab.ask("/api/house")["state"] == "running")
    lab.open("house", "/app/houses", "#techniek h3")
    page.click("#gids")
    page.get_by_text("Uitleg bij elk veld").click()
    house = next(f for f in page.frames if "/app/houses" in f.url)
    page.wait_for_function("() => LAB.shown(document).every(([d]) => HM_TOUR.open(d))")
    before = house.locator('[data-key="t-bat"]').input_value()
    house.locator('[data-key="t-bat"]').hover()
    told = "() => [[document], ...LAB.shown(document)].map(([d]) => HM_TOUR.open(d)).filter(m => m && !m.hush).map(m => m.card.querySelector('h2').textContent)"
    page.wait_for_function(f"() => ({told})().join() === 'Thuisaccu'")
    page.locator("#snel").hover()
    page.wait_for_function(f"() => ({told})().join() === 'Snelheid'")
    page.locator("#speel").click()
    assert lab.ask("/api/house")["state"] == "running" and house.locator('[data-key="t-bat"]').input_value() == before
    page.locator("#t-library").click()                                                        # a click keeps the card where it is
    page.wait_for_function(f"() => ({told})().join() === 'Bibliotheek'")
    page.get_by_role("button", name="Ga erheen").click()
    page.wait_for_function("() => { const l = LAB.shown(document); return l.length === 1 && l[0][1].help === 'lab-library' && HM_TOUR.open(l[0][0]); }")
    page.keyboard.press("Escape")
    page.wait_for_function("() => [[document], ...LAB.shown(document)].every(([d]) => !HM_TOUR.open(d))")

    page.click("#gids")                                                                       # look something up that is on another page
    page.locator("#hm-tour input").fill("luchtstroom")
    page.get_by_text("Lucht bij stand 0").click()
    page.wait_for_function(f"() => ({told})().join() === 'Lucht bij stand 0'")
    research = next(f for f in page.frames if "replay_live" in f.url)
    assert research.locator("#g-ventilation_qv_offset").is_visible()                          # its tab is open, and the folded part too
    assert lab.errors == []
