"""The "?" help notes, as a reader sees them, in headless Edge.

Every expandable help body opened by a "?" button (Equity IV: one per panel;
Equities Scalp: the filter, candidate, geometry and health notes) wears
theme.css's .help-note. This renders both pages from the shipped templates,
CSS and JS and asks:

  style      every help body computes to 14px text, #D5D5D5, line-height 1.6,
             weight 400, 12-16px padding; its later paragraphs are spaced
  defaults   every Equity IV note is collapsed on load
  layout     opening each Equity IV note in turn (by clicking its "?"):
               - the note is shown and NOT clipped (no inner scroll, inside
                 its panel's box)
               - it covers no chart: every canvas of its panel ends above it
               - the other panels in the same row keep their height
               - clicking "?" again collapses it
  scalp      the scalp page's notes wear the same computed style

Equity IV is served the real /catalog and built-in structures (as
check_eq_pickers_ui), everything else stubbed. requestAnimationFrame is mapped
to setTimeout so Alpine's x-show runs under virtual time (the
check_oo_notes_ui shim); this gate asserts on layout after waits, not on
timing.

No Edge: SKIP, not PASS.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EXIT_SKIPPED = 3

spec = importlib.util.spec_from_file_location("eqp", ROOT / "scripts" / "check_eq_pickers_ui.py")
eqp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eqp)

COMMON = r"""
<script>
window.requestAnimationFrame = cb => setTimeout(() => cb(performance.now()), 0);
const __errs = [];
window.addEventListener('error', e => __errs.push('onerror: ' + e.message));
const __ce = console.error.bind(console);
console.error = (...a) => { __errs.push('console.error: ' + a.map(String).join(' ')); __ce(...a); };
const out = [];
const eq = (name, got, want) => out.push(`${JSON.stringify(got) === JSON.stringify(want) ? 'ok' : 'FAIL'}|${name}|${JSON.stringify(got)}|${JSON.stringify(want)}`);
const wait = ms => new Promise(r => setTimeout(r, ms));
function styleOf(el, where) {
  const cs = getComputedStyle(el);
  const pad = ['paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft'].map(k => parseFloat(cs[k]));
  eq(`${where}: 14px`, cs.fontSize, '14px');
  eq(`${where}: #D5D5D5`, cs.color, 'rgb(213, 213, 213)');
  eq(`${where}: line-height 1.6`, cs.lineHeight, '22.4px');
  eq(`${where}: weight 400`, cs.fontWeight, '400');
  eq(`${where}: 12-16px padding`, pad.every(p => p >= 12 && p <= 16), true);
  const ps = [...el.querySelectorAll('.help-p')].filter(p => p.previousElementSibling || p.previousSibling);
  eq(`${where}: later paragraphs spaced`, ps.every(p => p === el.firstElementChild || parseFloat(getComputedStyle(p).marginTop) >= 8), true);
}
function report() {
  out.push('errs|' + (__errs.length ? __errs.join(' ;; ') : 'clean'));
  const pre = document.createElement('pre');
  pre.id = 'report';
  pre.textContent = out.join('\n');
  document.body.appendChild(pre);
}
</script>
"""

EQ_DRIVER = r"""
<script>
(function () {
  const byCol = {};
  for (const m of PAY.catalog.metrics) byCol[m.column_name] = m;
  window.fetch = async (url) => {
    const u = String(url);
    const ok = b => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                       json: async () => b, text: async () => JSON.stringify(b) });
    if (u.includes('/equity-iv/catalog')) return ok(PAY.catalog);
    if (u.includes('/equity-iv/structures')) return ok(PAY.structures);
    if (u.includes('/equity-iv/calendar')) return ok({ dates: [{ date: '2026-12-29', snapshots: ['1545'] }] });
    return ok({ error: 'stubbed' });
  };
  const KNOWN = /Canvas is already in use\. Chart with ID '\d+' must be destroyed before the canvas with ID 'eq-gscat'/;
  async function run() {
    for (let i = 0; i < 100 && !(Alpine.$data(document.body).byCol || {}).iv_30d_atm; i++) await wait(50);
    const c = Alpine.$data(document.body);
    c.selectTicker('AAA');
    c.oiOpen = true;               // the collapsible OI panel, so its note exists
    await wait(1500);
    const secs = [...document.querySelectorAll('.eq-section')].filter(s => s.querySelector(':scope > .eq-section-hdr .eq-help'));
    eq('every panel with a "?" found', secs.length, 19);
    const notes = secs.map(s => s.querySelector('.eq-note.help-note'));
    const tl = s => ((s.querySelector('.eq-section-title') || {}).textContent || '?').trim();
    eq('every panel has its help body', secs.filter((s, i) => !notes[i]).map(tl), []);
    eq('all collapsed on load', secs.filter((s, i) => notes[i] && getComputedStyle(notes[i]).display !== 'none').map(tl), []);
    for (const [i, sec] of secs.entries()) {
      const title = (sec.querySelector('.eq-section-title') || {}).textContent || ('#' + i);
      const note = notes[i];
      if (!note) continue;
      const row = sec.parentElement;
      const sibs = [...row.children].filter(x => x !== sec && x.getBoundingClientRect().height > 0);
      const before = sibs.map(x => Math.round(x.getBoundingClientRect().height));
      sec.querySelector(':scope > .eq-section-hdr .eq-help').click();
      await wait(250);
      eq(`${title}: opens`, getComputedStyle(note).display !== 'none', true);
      styleOf(note, title);
      const nr = note.getBoundingClientRect(), sr = sec.getBoundingClientRect();
      eq(`${title}: not clipped (no inner scroll)`, note.scrollHeight <= note.clientHeight + 1, true);
      eq(`${title}: inside its panel`, nr.top >= sr.top - 1 && nr.bottom <= sr.bottom + 1, true);
      const cover = [...sec.querySelectorAll('canvas')].filter(cv => {
        const r = cv.getBoundingClientRect();
        return r.height > 0 && r.bottom > nr.top + 1 && r.top < nr.bottom - 1;
      });
      eq(`${title}: covers no chart`, cover.length, 0);
      const after = sibs.map(x => Math.round(x.getBoundingClientRect().height));
      eq(`${title}: neighbours keep their height`, after, before);
      sec.querySelector(':scope > .eq-section-hdr .eq-help').click();
      await wait(250);
      eq(`${title}: collapses again`, getComputedStyle(note).display, 'none');
      eq(`${title}: neighbours released`, sibs.filter(x => x.dataset.noteHold || x.style.minHeight).length, 0);
    }
    // Esc closes a note (the panel's own handler) and must release the hold too
    const sk = secs.find(s => /Skew curve/.test(s.textContent));
    if (sk) {
      sk.querySelector(':scope > .eq-section-hdr .eq-help').click(); await wait(250);
      const held = [...sk.parentElement.children].filter(x => x.dataset.noteHold).length;
      eq('Esc: a neighbour was held while open', held > 0, true);
      window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); await wait(250);
      eq('Esc: the note closes', getComputedStyle(sk.querySelector('.eq-note')).display, 'none');
      eq('Esc: neighbours released', [...sk.parentElement.children].filter(x => x.dataset.noteHold || x.style.minHeight).length, 0);
    }
    for (let k = __errs.length - 1; k >= 0; k--) if (KNOWN.test(__errs[k])) __errs.splice(k, 1);
  }
  document.addEventListener('alpine:initialized', () => setTimeout(async () => {
    try { await run(); } catch (e) { out.push(`FAIL|driver threw|${e && e.stack}|nothing`); }
    report();
  }, 50));
})();
</script>
"""

SC_DRIVER = r"""
<script>
(function () {
  window.fetch = async (url) => ({ ok: true, status: 200, headers: { get: () => 'application/json' },
                                    json: async () => ({}), text: async () => '{}' });
  async function run() {
    await wait(800);
    const notes = [...document.querySelectorAll('.sc-note')];
    eq('scalp: notes found', notes.length >= 4, true);
    eq('scalp: every note wears .help-note', notes.every(n => n.classList.contains('help-note')), true);
    // computed style does not need the note open
    notes.forEach((n, i) => styleOf(n, 'scalp note ' + i));
  }
  document.addEventListener('alpine:initialized', () => setTimeout(async () => {
    try { await run(); } catch (e) { out.push(`FAIL|driver threw|${e && e.stack}|nothing`); }
    __errs.length = 0;      // the scalp page is driven with empty stubs; only style is asked here
    report();
  }, 50));
})();
</script>
"""


def render(template: str, head: str, ctx: dict | None = None) -> str:
    import jinja2
    from app.assets import asset

    class _URL:
        hostname = "localhost"; scheme = "http"; path = "/"
        def __str__(self): return "http://localhost/"

    class _Req:
        url = _URL(); headers = {}; query_params = {}; scope = {"type": "http"}

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(ROOT / "templates")),
                             autoescape=True, keep_trailing_newline=True)
    env.globals["asset"] = asset
    env.globals["live_port"] = 8001
    html = env.get_template(template).render(request=_Req(), **(ctx or {}))
    html = html.replace('<script defer src="https://', '<script defer crossorigin="anonymous" src="https://')
    html = html.replace('<script src="https://', '<script crossorigin="anonymous" src="https://')
    html = re.sub(r'<link rel="stylesheet" href=[^>]*css/([a-z_]+\.css)[^>]*>',
                  lambda m: "<style>\n" + (ROOT / "static/css" / m.group(1)).read_text(encoding="utf-8") + "\n</style>",
                  html)
    first = [True]

    def inline(m):
        pre = head if first[0] else ""
        first[0] = False
        return pre + "<script>\n" + (ROOT / "static/js" / m.group(1)).read_text(encoding="utf-8") + "\n</script>"
    return re.sub(r"<script src=[^>]*?/static/js/([a-z_]+\.js)[^>]*></script>", inline, html)


def drive(browser, html, name, size="1600,1400"):
    tmp = ROOT / "scripts" / f"_help_{name}.html"
    tmp.write_text(html, encoding="utf-8")
    try:
        p = subprocess.run([browser, "--headless=new", "--disable-gpu", f"--window-size={size}",
                            "--dump-dom", "--virtual-time-budget=90000", tmp.as_uri()],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    finally:
        tmp.unlink(missing_ok=True)
    m = re.search(r'<pre id="report">(.*?)</pre>', p.stdout, re.S)
    if not m:
        print(f"  {name}: the page never reported —", (p.stdout or "")[-300:].replace("\n", " "))
        return 0, 1
    import html as _html
    n = fails = 0
    for line in _html.unescape(m.group(1)).strip().splitlines():
        parts = line.split("|", 3)
        if parts[0] == "errs":
            if parts[1] != "clean":
                print(f"  FAIL  {name}: console not clean: {parts[1][:800]}")
                fails += 1
            continue
        n += 1
        if parts[0] != "ok":
            fails += 1
            print("  FAIL  " + parts[1] + f": {parts[2][:200]} (want {parts[3][:120] if len(parts) > 3 else ''})")
    return n, fails


def main() -> int:
    sys.stdout.reconfigure(errors="backslashreplace")
    browser = next((p for p in eqp.EDGE if Path(p).exists()), None)
    if browser is None:
        print("SKIPPED: check_help_notes_ui -- no Edge/Chromium on this host")
        return EXIT_SKIPPED
    pay = eqp.payloads()
    eq_html = render("equity_iv.html", COMMON + f"<script>const PAY = {json.dumps(pay)};</script>" + EQ_DRIVER)
    from app.routers.equities_scalp import HIDDEN_SECTIONS
    sc_html = render("equities_scalp.html", COMMON + SC_DRIVER, {"hidden": []})
    n1, f1 = drive(browser, eq_html, "equity_iv")
    n2, f2 = drive(browser, sc_html, "equities_scalp")
    print(f"help notes UI: {n1 + n2} assertions, failures: {f1 + f2}")
    return 1 if (f1 or f2) else 0


if __name__ == "__main__":
    sys.exit(main())
