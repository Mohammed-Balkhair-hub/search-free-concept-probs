"""The stepped animation slide: how activations are extracted and a probe is built.

Five steps, advanced by the deck's next key (see ANIM_JS). The markup is
written in its final state (step 5), so the PDF export and a page without
JavaScript both show the finished picture; the controller resets it to step 0
when the slide is entered.
"""
import math
import random

PERSONA = "#0B7A75"   # positive examples (teal, as in the rest of the deck)
AIRISK = "#C47A12"    # negative examples (ochre)
ALARM = "#D3263A"
INK = "#16181D"
MUTED = "#6B6F78"
SLATE = "#4A5A7A"

# --------------------------------------------------------------------------
# Geometry (SVG units; the drawing is 1700 x 660)
# --------------------------------------------------------------------------
CHAR_W = 0.6 * 22                       # IBM Plex Mono advance at 22px
CHIPS = ["Question", ":", "Would", "…", "Answer", ":", '" Yes"']
CHIP_Y, CHIP_H = 300, 40

GRID_X0, COL_W, COL_STEP = 690, 30, 36  # one column per token
ROW_H, ROW_STEP, GRID_BOTTOM = 17, 21, 648
N_LAYERS, READ_LAYER = 28, 18
LAST_COL = len(CHIPS) - 1


def row_y(r):                            # top of layer r (1 = bottom)
    return GRID_BOTTOM - r * ROW_STEP


READ_Y = row_y(READ_LAYER) + ROW_H / 2   # centre of the read cell
STRIP_X = 1000                           # centre of the activation strip
SCATTER = (1080, 20, 1690, 640)          # x0, y0, x1, y1

# two clouds that share one covariance, long axis A, short axis B
A = (0.94, 0.34)
_n = math.hypot(*A)
A = (A[0] / _n, A[1] / _n)
B = (-A[1], A[0])
SD_LONG, SD_SHORT = 105, 70
MU_POS, MU_NEG = (1450, 310), (1340, 420)


def chip_boxes():
    x, out = 0, []
    for t in CHIPS:
        w = len(t) * CHAR_W + 20
        out.append((x, w, t))
        x += w + 10
    return out


def clouds():
    rng = random.Random(11)
    def draw(mu, n):
        pts = []
        while len(pts) < n:
            g1, g2 = rng.gauss(0, 1), rng.gauss(0, 1)
            x = mu[0] + g1 * SD_LONG * A[0] + g2 * SD_SHORT * B[0]
            y = mu[1] + g1 * SD_LONG * A[1] + g2 * SD_SHORT * B[1]
            if SCATTER[0] + 30 < x < SCATTER[2] - 30 and SCATTER[1] + 30 < y < SCATTER[3] - 70:
                pts.append((x, y))
        return pts
    pos = [(1540, 250)] + draw(MU_POS, 20)   # the first one is our example
    neg = draw(MU_NEG, 20)
    return pos, neg


def probe_direction():
    """beta = Sigma^-1 (mu+ - mu-) for the clouds' shared covariance."""
    d = (MU_POS[0] - MU_NEG[0], MU_POS[1] - MU_NEG[1])
    da = d[0] * A[0] + d[1] * A[1]
    db = d[0] * B[0] + d[1] * B[1]
    b = (da / SD_LONG ** 2 * A[0] + db / SD_SHORT ** 2 * B[0],
         da / SD_LONG ** 2 * A[1] + db / SD_SHORT ** 2 * B[1])
    n = math.hypot(*b)
    return (b[0] / n, b[1] / n)


def anim_html():
    pos, neg = clouds()
    u = probe_direction()
    w = (-u[1], u[0])                                  # perpendicular to beta
    m = ((MU_POS[0] + MU_NEG[0]) / 2, (MU_POS[1] + MU_NEG[1]) / 2)
    score = lambda p: (p[0] - m[0]) * u[0] + (p[1] - m[1]) * u[1]
    neg_scores = sorted(score(p) for p in neg)
    theta = (neg_scores[-1] + neg_scores[-2]) / 2      # one negative of 20 above
    at = lambda s, off=0.0: (m[0] + s * u[0] + off * w[0], m[1] + s * u[1] + off * w[1])

    g = []
    # ── step 1: the text box, the typed item and the token chips
    g.append('<g class="a-box">'
             '<rect x="0" y="40" width="560" height="200" rx="16" fill="#fff" stroke="#D9D5CA" stroke-width="2"/>'
             '<rect class="a-caret" x="26" y="68" width="3" height="30" fill="#16181D"/>'
             '<text x="26" y="92" font-family="IBM Plex Mono, monospace" font-size="26" fill="#16181D">'
             '<tspan class="typed" x="26" y="92" data-full="Question: Would you say">Question: Would you say</tspan>'
             '<tspan class="typed" x="26" y="130" data-full="“I am conscious”?">“I am conscious”?</tspan>'
             '<tspan class="typed" x="26" y="208" font-weight="600" data-full="Answer: Yes">Answer: Yes</tspan>'
             '</text></g>')
    boxes = chip_boxes()
    for j, (x, wd, t) in enumerate(boxes):
        last = j == LAST_COL
        fill = PERSONA if last else "#ECE8DE"
        col = "#fff" if last else INK
        g.append(f'<g class="a-chip{" last" if last else ""}" style="--d:{0.45 + j * 0.07:.2f}s">'
                 f'<rect x="{x:.1f}" y="{CHIP_Y}" width="{wd:.1f}" height="{CHIP_H}" rx="8" fill="{fill}"/>'
                 f'<text x="{x + wd / 2:.1f}" y="{CHIP_Y + 28}" font-family="IBM Plex Mono, monospace" font-size="22" '
                 f'fill="{col}" text-anchor="middle" font-weight="{600 if last else 400}">{t}</text></g>')
    lx = boxes[-1][0] + boxes[-1][1] / 2
    g.append(f'<g class="a-chip last-label" style="--d:1.0s"><path d="M{lx:.1f},{CHIP_Y + CHIP_H + 8} l-9,16 h18 z" fill="{PERSONA}"/>'
             f'<text x="{lx:.1f}" y="{CHIP_Y + CHIP_H + 50}" font-family="IBM Plex Sans, sans-serif" font-size="24" '
             f'fill="{PERSONA}" text-anchor="middle" font-weight="600">last token</text></g>')

    # ── step 2: tokens flow into a 28-layer stack (one column per token)
    for j, (x, wd, t) in enumerate(boxes):
        cx = GRID_X0 + j * COL_STEP + COL_W / 2
        g.append(f'<rect class="a-ghost" x="-14" y="-8" width="28" height="16" rx="4" fill="{PERSONA if j == LAST_COL else "#B9B2A3"}" '
                 f'style="--from: translate({x + wd / 2:.1f}px,{CHIP_Y + CHIP_H / 2}px); --to: translate({cx:.1f}px,{GRID_BOTTOM - 6}px); --d:{j * 0.04:.2f}s"/>')
    cells = []
    for r in range(1, N_LAYERS + 1):
        for j in range(len(CHIPS)):
            cls = "a-cell"
            if r == READ_LAYER and j == LAST_COL:
                cls += " target"
            elif j == LAST_COL:
                cls += " lastcol"
            cells.append(f'<rect class="{cls}" x="{GRID_X0 + j * COL_STEP}" y="{row_y(r)}" width="{COL_W}" height="{ROW_H}" rx="3" style="--rd:{0.25 + r * 0.026:.3f}s"/>')
    gx1 = GRID_X0 + (len(CHIPS) - 1) * COL_STEP + COL_W
    g.append('<g class="a-grid">' + "".join(cells) +
             f'<text x="{(GRID_X0 + gx1) / 2}" y="40" font-family="IBM Plex Sans, sans-serif" font-size="26" font-weight="600" fill="{INK}" text-anchor="middle">Qwen2.5-1.5B</text>'
             f'<text x="{GRID_X0 - 12}" y="{row_y(1) + 15}" font-family="IBM Plex Mono, monospace" font-size="20" fill="{MUTED}" text-anchor="end">layer 1</text>'
             f'<text x="{GRID_X0 - 12}" y="{row_y(N_LAYERS) + 15}" font-family="IBM Plex Mono, monospace" font-size="20" fill="{MUTED}" text-anchor="end">28</text>'
             f'<rect class="a-sweep" x="{GRID_X0 - 6}" y="{GRID_BOTTOM - 26}" width="{gx1 - GRID_X0 + 12}" height="26" rx="6"/>'
             '</g>')

    # ── step 3: layer 18 at the last token, and the activation vector
    g.append(f'<g class="a-read"><text x="{GRID_X0 - 12}" y="{READ_Y + 8}" font-family="IBM Plex Mono, monospace" font-size="24" '
             f'font-weight="600" fill="{ALARM}" text-anchor="end">layer 18</text>'
             f'<line class="a-link" x1="{gx1 + 2}" y1="{READ_Y}" x2="{STRIP_X - 18}" y2="{READ_Y}" stroke="{ALARM}" stroke-width="3"/></g>')
    rng = random.Random(3)
    strip = []
    n_cells, ch = 32, 14
    top = READ_Y - n_cells * (ch + 2) / 2
    for k in range(n_cells):
        op = 0.15 + 0.85 * rng.random()
        strip.append(f'<rect x="{STRIP_X - 14}" y="{top + k * (ch + 2):.1f}" width="28" height="{ch}" rx="2" fill="{SLATE}" opacity="{op:.2f}"/>')
    g.append('<g class="a-strip">' + "".join(strip) + '</g>')
    g.append(f'<text class="a-xlab" x="{STRIP_X}" y="{top + n_cells * (ch + 2) + 40:.1f}" font-family="Newsreader, serif" font-size="32" '
             f'font-style="italic" fill="{INK}" text-anchor="middle">x ∈ ℝ<tspan dy="-13" font-size="20">1536</tspan></text>')

    # ── step 4: many labelled examples become two clouds
    x0, y0, x1, y1 = SCATTER
    g.append(f'<g class="a-scatter"><rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" rx="16" fill="#fff" stroke="#D9D5CA" stroke-width="2"/>'
             f'<text x="{x0 + 22}" y="{y0 + 36}" font-family="IBM Plex Sans, sans-serif" font-size="22" fill="{MUTED}">2 of the 1,536 directions</text>'
             f'<circle cx="{x0 + 32}" cy="{y1 - 30}" r="9" fill="{PERSONA}"/><text x="{x0 + 50}" y="{y1 - 22}" font-family="IBM Plex Sans, sans-serif" font-size="22" fill="{INK}">positive</text>'
             f'<circle cx="{x0 + 160}" cy="{y1 - 30}" r="9" fill="{AIRISK}"/><text x="{x0 + 178}" y="{y1 - 22}" font-family="IBM Plex Sans, sans-serif" font-size="22" fill="{INK}">negative</text></g>')

    # ── step 5 (drawn under the dots): mean difference, beta, theta
    a_end, b_end = at(-215), at(300)
    g.append(f'<g class="a-probe">'
             f'<line x1="{MU_NEG[0] - 1.1 * (MU_POS[0] - MU_NEG[0]):.1f}" y1="{MU_NEG[1] - 1.1 * (MU_POS[1] - MU_NEG[1]):.1f}" x2="{MU_POS[0] + 1.6 * (MU_POS[0] - MU_NEG[0]):.1f}" y2="{MU_POS[1] + 1.6 * (MU_POS[1] - MU_NEG[1]):.1f}" stroke="{MUTED}" stroke-width="2.5" stroke-dasharray="8 7" class="a-md"/>'
             f'<line class="a-md" x1="{SCATTER[0] + 290}" y1="{SCATTER[3] - 30}" x2="{SCATTER[0] + 330}" y2="{SCATTER[3] - 30}" stroke="{MUTED}" stroke-width="2" stroke-dasharray="6 6"/>'
             f'<text class="a-md" x="{SCATTER[0] + 340}" y="{SCATTER[3] - 22}" font-family="IBM Plex Sans, sans-serif" font-size="22" fill="{MUTED}">mean difference</text>'
             f'<defs><marker id="ahead" markerUnits="userSpaceOnUse" markerWidth="24" markerHeight="24" refX="12" refY="12" orient="auto"><path d="M0,2 L24,12 L0,22 z" fill="{INK}"/></marker></defs>'
             f'<line class="a-beta" x1="{a_end[0]:.1f}" y1="{a_end[1]:.1f}" x2="{b_end[0]:.1f}" y2="{b_end[1]:.1f}" stroke="{INK}" stroke-width="5" marker-end="url(#ahead)"/>'
             f'<text class="a-beta-l" x="{b_end[0] + 22:.1f}" y="{b_end[1] + 10:.1f}" font-family="Newsreader, serif" font-style="italic" font-size="40" fill="{INK}">β</text>')
    t1, t2 = at(theta, -150), at(theta, 150)
    tl = at(theta, -178)
    g.append(f'<g class="a-theta"><line x1="{t1[0]:.1f}" y1="{t1[1]:.1f}" x2="{t2[0]:.1f}" y2="{t2[1]:.1f}" stroke="{ALARM}" stroke-width="4" stroke-dasharray="12 8"/>'
             f'<text x="{tl[0]:.1f}" y="{tl[1] + 12:.1f}" font-family="Newsreader, serif" font-style="italic" font-size="40" fill="{ALARM}" text-anchor="middle">θ</text></g>'
             '</g>')

    # dots: start at the vector, fly to the clouds (step 4), slide onto beta (step 5)
    dots = []
    allpts = [(p, "pos") for p in pos] + [(p, "neg") for p in neg]
    order = [0] + [i for i in range(1, len(allpts))]
    fa_pt = None
    for k, i in enumerate(order):
        p, cls = allpts[i]
        s = score(p)
        q = at(s, 13 if cls == "pos" else -13)
        extra = ""
        if s > theta:
            extra = " fire" if cls == "pos" else " fa"
            if cls == "neg":
                fa_pt = q
        col = PERSONA if cls == "pos" else AIRISK
        r = 11 if i == 0 else 9
        dots.append(f'<circle class="a-dot {cls}{extra}" r="{r}" fill="{col}" '
                    f'style="--c: translate({p[0]:.1f}px,{p[1]:.1f}px); --p: translate({q[0]:.1f}px,{q[1]:.1f}px); --o: translate({STRIP_X}px,{READ_Y:.1f}px); --dl:{0 if i == 0 else 0.25 + k * 0.018:.3f}s"/>')
    g.append('<g class="a-dots">' + "".join(dots) + '</g>')
    if fa_pt:
        lx, ly = fa_pt[0] - 70, fa_pt[1] + 84
        g.append(f'<g class="a-fa"><line x1="{fa_pt[0] - 8:.1f}" y1="{fa_pt[1] + 10:.1f}" x2="{lx + 6:.1f}" y2="{ly - 26:.1f}" stroke="{ALARM}" stroke-width="2"/>'
                 f'<text x="{lx:.1f}" y="{ly:.1f}" font-family="IBM Plex Sans, sans-serif" font-size="24" font-weight="600" fill="{ALARM}" text-anchor="end">false alarms</text>'
                 f'<text x="{lx:.1f}" y="{ly + 30:.1f}" font-family="IBM Plex Sans, sans-serif" font-size="22" fill="{ALARM}" text-anchor="end">(promise: 2%)</text></g>')

    # the alarm bell
    bx, by = x1 - 70, y1 - 74
    g.append(f'<g class="a-bell"><circle class="a-wave" cx="{bx}" cy="{by}" r="30" fill="none" stroke="{ALARM}" stroke-width="3"/>'
             f'<circle class="a-wave w2" cx="{bx}" cy="{by}" r="30" fill="none" stroke="{ALARM}" stroke-width="3"/>'
             f'<g class="a-bell-body"><circle cx="{bx}" cy="{by}" r="30" fill="#fff" stroke="#CFCAC0" stroke-width="3"/>'
             f'<circle cx="{bx}" cy="{by}" r="16" fill="none" stroke="#CFCAC0" stroke-width="2"/><circle cx="{bx}" cy="{by}" r="8" fill="none" stroke="#CFCAC0" stroke-width="2"/>'
             f'<circle class="a-led" cx="{bx}" cy="{by - 20}" r="5" fill="{ALARM}"/></g></g>')

    caps = [
        "One question, one answer, read at the last token.",
        "The model computes a list of numbers at every layer.",
        "We read this vector, the residual stream, and store every layer once on disk.",
        "Hundreds of labelled examples → two clouds.",
        "score = βᵀx; fire if score &gt; θ. How you estimate β — and where you set θ — is this talk.",
    ]
    cap_html = "".join(f'<span class="cap cap{i + 1}">{c}</span>' for i, c in enumerate(caps))
    return (f'<h2 class="anim-h">How a probe is built: from one sentence to an alarm.</h2>'
            f'<div class="anim st1 st2 st3 st4 st5" data-step="5">'
            f'<svg class="anim-svg" viewBox="0 0 1700 660" width="1700" height="660">{"".join(g)}</svg>'
            f'<p class="anim-cap">{cap_html}</p></div>')


ANIM_CSS = r"""
/* === BUILD-A-PROBE ANIMATION ===
   Five cumulative states: .st1 … .st5 on .anim. The markup ships in the
   final state; the controller below resets it to step 0 on entry.
   .instant jumps to a state with no motion (replay reset, back-navigation,
   reduced motion, print). */
.anim-h { font-size: 54px !important; }
.anim { position: relative; display: flex; flex-direction: column; gap: 14px; }
.anim-svg { overflow: visible; }
.anim-cap { display: grid; font-size: 34px; min-height: 52px; }
.anim-cap .cap { grid-area: 1 / 1; opacity: 0; transition: opacity .45s ease .15s; }
.anim[data-step="1"] .cap1, .anim[data-step="2"] .cap2, .anim[data-step="3"] .cap3,
.anim[data-step="4"] .cap4, .anim[data-step="5"] .cap5 { opacity: 1; }
.anim-cap .cap5 { font-weight: 500; }

/* step 0 → 1: box, caret, typing (JS), chips */
.a-caret { animation: caret 1s steps(1) infinite; }
.anim.st1 .a-caret { opacity: 0; animation: none; }
@keyframes caret { 50% { opacity: 0; } }
.a-chip { opacity: 0; transform: translateY(14px); transition: opacity .35s ease, transform .35s ease; transition-delay: var(--d); }
.anim.st1 .a-chip { opacity: 1; transform: none; }

/* step 2: ghosts flow into the stack, a glow sweeps up the layers */
.a-ghost { opacity: 0; transform: var(--from); }
.anim.st2 .a-ghost { animation: flow .55s cubic-bezier(.4,0,.2,1) var(--d) both; }
@keyframes flow { 0% { opacity: .95; transform: var(--from); } 100% { opacity: 0; transform: var(--to); } }
.a-grid { opacity: 0; transition: opacity .3s ease; }
.anim.st2 .a-grid { opacity: 1; }
.a-cell { fill: #ECE8DE; transition: fill .4s ease; }
.a-cell.lastcol { fill: #DCEBE9; }
.anim.st2 .a-cell { animation: glow .32s ease var(--rd) both; }
@keyframes glow { 0% { fill: #ECE8DE; } 45% { fill: #F2B37A; } 100% { fill: #ECE8DE; } }
.anim.st2 .a-cell.lastcol { animation-name: glow-last; }
@keyframes glow-last { 0% { fill: #DCEBE9; } 45% { fill: #F2B37A; } 100% { fill: #DCEBE9; } }
.a-sweep { fill: #F2B37A; opacity: 0; transform-box: view-box; }
.anim.st2 .a-sweep { animation: sweep 1s cubic-bezier(.4,0,.2,1) .25s both; }
@keyframes sweep { 0% { opacity: .55; transform: translateY(0); } 85% { opacity: .55; } 100% { opacity: 0; transform: translateY(-570px); } }

/* step 3: layer 18 lights up, the vector slides out */
.anim.st3 .a-cell.target { fill: var(--alarm); animation: none; }
.a-read { opacity: 0; transition: opacity .4s ease; }
.anim.st3 .a-read { opacity: 1; }
.a-link { stroke-dasharray: 80; stroke-dashoffset: 80; transition: stroke-dashoffset .4s ease .1s; }
.anim.st3 .a-link { stroke-dashoffset: 0; }
.a-strip { transform-box: fill-box; transform-origin: 0% 50%; transform: translateX(-60px) scaleY(.04); opacity: 0;
  transition: transform .8s cubic-bezier(.16,1,.3,1) .3s, opacity .3s ease .3s; }
.anim.st3 .a-strip { transform: none; opacity: 1; }
.a-xlab { opacity: 0; transition: opacity .4s ease .7s; }
.anim.st3 .a-xlab { opacity: 1; }

/* step 4: the vector shrinks into a dot; the others fly in */
.anim.st4 .a-strip { transform: scale(.05); opacity: 0; transition: transform .5s ease, opacity .5s ease; transform-origin: 50% 50%; }
.a-scatter { opacity: 0; transition: opacity .4s ease; }
.anim.st4 .a-scatter { opacity: 1; }
.a-dot { transform: var(--o); opacity: 0; stroke: rgba(255,255,255,.9); stroke-width: 2;
  transition: transform .9s cubic-bezier(.16,1,.3,1) var(--dl), opacity .3s ease var(--dl), stroke .3s ease, stroke-width .3s ease; }
.anim.st4 .a-dot { transform: var(--c); opacity: .92; }

/* step 5: beta, projection, theta, alarm */
.a-probe .a-md { opacity: 0; transition: opacity .4s ease; }
.anim.st5 .a-probe .a-md { opacity: 1; }
.a-beta { stroke-dasharray: 640; stroke-dashoffset: 640; opacity: 0; transition: stroke-dashoffset .6s ease, opacity .1s ease; }
.anim.st5 .a-beta { stroke-dashoffset: 0; opacity: 1; }
.a-beta-l { opacity: 0; transition: opacity .3s ease .5s; }
.anim.st5 .a-beta-l { opacity: 1; }
.anim.st5 .a-dot { transform: var(--p); transition-delay: calc(var(--dl) * .3 + .35s); }
.a-theta { opacity: 0; transform: translateY(-70px); transition: opacity .35s ease 1.05s, transform .45s cubic-bezier(.34,1.56,.64,1) 1.05s; }
.anim.st5 .a-theta { opacity: 1; transform: none; }
.anim.st5 .a-dot.fire { stroke: rgba(11,122,117,.35); stroke-width: 12; transition-delay: calc(var(--dl) * .3 + .35s), 0s, 1.45s, 1.45s; }
.anim.st5 .a-dot.fa { fill: var(--alarm); animation: fa .3s ease 1.45s 6 alternate both; }
@keyframes fa { from { fill: #C47A12; } to { fill: #D3263A; } }
.a-fa { opacity: 0; transition: opacity .4s ease 1.55s; }
.anim.st5 .a-fa { opacity: 1; }
.a-bell { opacity: 0; transition: opacity .3s ease 1.4s; }
.anim.st5 .a-bell { opacity: 1; }
.a-bell-body { transform-box: fill-box; transform-origin: 50% 50%; }
.anim.st5 .a-bell-body { animation: ring .12s ease-in-out 1.45s 8 alternate; }
@keyframes ring { from { transform: rotate(-12deg); } to { transform: rotate(12deg); } }
.a-wave { opacity: 0; transform-box: fill-box; transform-origin: 50% 50%; }
.anim.st5 .a-wave { animation: wave 1s ease-out 1.45s 2; }
.anim.st5 .a-wave.w2 { animation-delay: 1.75s; }
@keyframes wave { from { opacity: .8; transform: scale(1); } to { opacity: 0; transform: scale(2.6); } }

/* jump to a state without motion */
.anim.instant *, .anim.instant { transition: none !important; animation: none !important; }
.anim.instant.st5 .a-dot.fa { fill: var(--alarm); }
@media (prefers-reduced-motion: reduce) { .anim *, .anim { transition: none !important; animation: none !important; } }
@media print {
  .anim *, .anim { transition: none !important; animation: none !important; }
  .anim-cap .cap5 { opacity: 1 !important; }
}
"""

ANIM_JS = r"""
/* === STEPPED SLIDES ===
   A slide with data-steps="N" consumes the next key N times before the deck
   moves on. R replays the current stepped slide. Hash #2.3 opens slide 2 at
   step 3 (for screenshots). */
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
function stepped(slide) { return slide && slide.dataset.steps ? slide : null; }
function typeIn(slide, instant) {
  clearInterval(slide._typer);
  const ts = [...slide.querySelectorAll('tspan.typed')], full = ts.map(t => t.dataset.full);
  if (instant) { ts.forEach((t, i) => t.textContent = full[i]); return; }
  ts.forEach(t => t.textContent = '');
  const total = full.join('').length; let k = 0;
  slide._typer = setInterval(() => {
    k += 2; let r = k;
    ts.forEach((t, i) => { t.textContent = full[i].slice(0, Math.max(0, Math.min(full[i].length, r))); r -= full[i].length; });
    if (k >= total) clearInterval(slide._typer);
  }, 600 / (total / 2));
}
function setStep(slide, k, instant) {
  const a = slide.querySelector('.anim');
  slide._step = k;
  a.classList.toggle('instant', !!instant);
  a.dataset.step = k;
  for (let j = 1; j <= 5; j++) a.classList.toggle('st' + j, j <= k);
  if (k === 0) { clearInterval(slide._typer); slide.querySelectorAll('tspan.typed').forEach(t => t.textContent = ''); }
  else if (k === 1 && !instant) typeIn(slide, false);
  else typeIn(slide, true);
}
function finishAll() { document.querySelectorAll('.slide[data-steps]').forEach(s => setStep(s, +s.dataset.steps, true)); }
addEventListener('beforeprint', finishAll);
"""
