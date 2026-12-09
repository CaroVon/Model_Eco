"""Builds obsidian/ACMEC/slides.html: an 11-slide, fully offline progress report following the research story
(2026-12-03): fact -> tested intuition and three worlds -> contrast -> welfare yardsticks and the trade-off ->
mechanisms -> weights as attention (author types) -> position, with an opening summary and a closing limits slide;
notes 1. MODEL, 2. Comparison, 3. Welfare, 4. Mechanism and Position.

Design: a research-dashboard look (app bar with section tabs and progress, panels with header bars, stat tiles,
feature-group chips, model-card style worlds, data-grid tables), full-bleed layout, and a footer on every slide with
the references used on that slide (from paper/TODO-Foundation Model Race/refs.bib; two monoculture papers verified
online and marked as not yet in refs.bib). Figures are the PNGs in
obsidian/ACMEC/figures (base64); formulas are matplotlib mathtext rendered to inline SVG. No external resources.

Usage: python scripts/build_slides_obsidian.py
Keys: arrows / space / PageUp-PageDown or click (right half = next, left half = back); F = full screen; Home / End.
Print to PDF from the browser gives one slide per page."""
import base64
import io
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VAULT = Path("/home/caroyf/myproject/ACMEC/obsidian/ACMEC")
FIG = VAULT / "figures"
OUT = VAULT / "slides.html"
INK, MUTED, LINE = "#1f1f1d", "#5c5b57", "#e3e2de"
BLUE, GREEN, AMBER, ORANGE, GRAY = "#2a78d6", "#1baf7a", "#eda100", "#eb6834", "#8a8984"
TABS = [("overview", "Overview", BLUE), ("model", "1 · Fact", BLUE), ("comparison", "2 · Worlds", GREEN),
        ("welfare", "3 · Trade-off", AMBER), ("mechanism", "4 · Mechanism", GRAY), ("position", "5 · Position", GREEN),
        ("limits", "Limits", ORANGE)]
DATA = "Data: Hugging Face Hub snapshot (2025-07-12); 1.86M models, 133,390 first adoptions."
REF = {  # short reference strings (refs.bib keys in comments)
    "overgoor": "Overgoor, Benson &amp; Ugander (2019). Choosing to grow a graph: modeling network formation as discrete choice. <i>WWW</i>.",
    "mcf74": "McFadden (1974). Conditional logit analysis of qualitative choice behavior. <i>Frontiers in Econometrics</i>.",
    "mcf78": "McFadden (1978). Modelling the choice of residential location. <i>Spatial Interaction Theory and Planning Models</i>.",
    "krap": "Krapivsky, Redner &amp; Leyvraz (2000). Connectivity of growing random networks. <i>Phys. Rev. Lett.</i>",
    "ba": "Barab&aacute;si &amp; Albert (1999). Emergence of scaling in random networks. <i>Science</i>.",
    "jeong": "Jeong, N&eacute;da &amp; Barab&aacute;si (2003). Measuring preferential attachment in evolving networks. <i>Europhys. Lett.</i>",
    "chen": "Chen (2007). Large sample sieve estimation of semi-nonparametric models. <i>Handbook of Econometrics</i>.",
    "ross": "Ross, Gordon &amp; Bagnell (2011). A reduction of imitation learning and structured prediction to no-regret online learning. <i>AISTATS</i>.",
    "banerjee": "Banerjee (1992). A simple model of herd behavior. <i>QJE</i>.",
    "bhw": "Bikhchandani, Hirshleifer &amp; Welch (1992). A theory of fads, fashion, custom, and cultural change as informational cascades. <i>JPE</i>.",
    "train": "Train (2009). <i>Discrete Choice Methods with Simulation</i>. Cambridge University Press.",
    "salganik": "Salganik, Dodds &amp; Watts (2006). Experimental study of inequality and unpredictability in an artificial cultural market. <i>Science</i>.",
    # not yet in refs.bib (verified online 2026-12-03; to be added when the paper is revised)
    "kr": "Kleinberg &amp; Raghavan (2021). Algorithmic monoculture and social welfare. <i>PNAS</i> 118(22). [not yet in refs.bib]",
    "bom": "Bommasani, Creel, Kumar, Jurafsky &amp; Liang (2022). Picking on the same person: does algorithmic monoculture lead to outcome homogenization? <i>NeurIPS</i>. [not yet in refs.bib]",
}


def png(name):
    return "data:image/png;base64," + base64.b64encode((FIG / f"{name}.png").read_bytes()).decode()


def formula(tex, size=21):
    """mathtext formula -> inline SVG (glyphs as paths, metadata removed)."""
    plt.rcParams.update({"mathtext.fontset": "cm", "svg.fonttype": "path"})
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, f"${tex}$", fontsize=size, color=INK)
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    svg = buf.getvalue()
    svg = svg[svg.index("<svg"):]
    svg = re.sub(r"<metadata>.*?</metadata>", "", svg, flags=re.S)
    svg = re.sub(r'(<svg[^>]*?)\swidth="([\d.]+)pt"\s+height="([\d.]+)pt"',
                 lambda m: f'{m.group(1)} width="{float(m.group(2)) * 1.333:.1f}" height="{float(m.group(3)) * 1.333:.1f}"',
                 svg, count=1)
    return f'<div class="eq">{svg}</div>'


F_LOGIT = formula(r"P(j\mid M_k)=\frac{e^{\theta^{T}x_{jk}}}{\sum_{l\in M_k}e^{\theta^{T}x_{lk}}}")
F_KERNEL = formula(r"\log A(d,r)=\beta\,\mathbf{1}[d>0]+\varphi(\log d)+\psi(\log(1+r))")
F_WEIGHT = formula(r"V(c,f)=c\,\theta_{\mathrm{soc}}^{T}x^{\mathrm{soc}}+f\,\theta_{\mathrm{fit}}^{T}x^{\mathrm{fit}}"
                   r"+\theta_{\mathrm{rest}}^{T}x^{\mathrm{rest}}", size=19)


def panel(title, body, cls="", chip=""):
    chip = f'<span class="chip ghost">{chip}</span>' if chip else ""
    return f'<div class="panel {cls}"><div class="ph"><span>{title}</span>{chip}</div><div class="pb">{body}</div></div>'


def figpanel(title, name, caption, cls=""):
    return panel(title, f'<div class="imgwrap"><img src="{png(name)}" alt="{caption}"></div>'
                        f'<div class="cap">{caption}</div>', "fig " + cls)


def table(header, rows, hi=None):
    th = "".join(f'<th class="{"hi" if hi == k else ""}">{h}</th>' for k, h in enumerate(header))
    tr = "".join("<tr>" + "".join(f'<td class="{"hi" if hi == k else ""}">{c}</td>' for k, c in enumerate(r)) + "</tr>"
                 for r in rows)
    return f'<table class="grid"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table>'


def stat(value, label, color=BLUE):
    return f'<div class="stat" style="--c:{color}"><div class="v">{value}</div><div class="l">{label}</div></div>'


def chip(text, color, off=False):
    return f'<span class="chip{" off" if off else ""}" style="--c:{color}">{text}</span>'


def footer(refs, extra=""):
    items = "".join(f"<li>{REF[r]}</li>" for r in refs)
    src = f'<div class="src">{extra or DATA}</div>'
    return f'<footer><div class="refs"><span class="rl">References</span><ol>{items}</ol></div>{src}</footer>' if refs else \
        f'<footer><div class="refs"><span class="rl">Source</span><ol><li>{extra}</li></ol></div><div class="src">{DATA}</div></footer>'


SLIDES = []  # (tab id, title, body html, footer html)

# 1 ------------------------------------------------------------------------------------------------------- overview
SLIDES.append(("overview", "What does following popularity do to the open-model ecosystem?", f"""
<div class="stack">
  <div class="stats4">
    {stat("1.86M", "models on the Hub snapshot", GRAY)}
    {stat("133,390", "first adoptions, each a discrete choice", BLUE)}
    {stat("91.6%", "of the explained choice due to popularity", BLUE)}
    {stat("5.2%", "due to demand match; reported quality &asymp; 0", GREEN)}
  </div>
  <div class="cards3 grow">
    <div class="card" style="--c:{BLUE}"><div class="badge">Finding 1</div><h3>Popularity rules choice</h3>
      <p>Developers choose base models by what others adopted, in the network-formation-as-choice framework of
      Overgoor et&nbsp;al. (2019).</p>
      <div class="mini row2">{stat("344,678", "median candidates per choice", BLUE)}{stat("5", "feature groups compared", GRAY)}</div></div>
    <div class="card" style="--c:{GREEN}"><div class="badge">Finding 2</div><h3>It concentrates &mdash; and coordinates</h3>
      <p>Regrow the market without popularity: adoptions scatter over tens of thousands of models and the chosen
      parents fit <b>no better</b>.</p>
      <div class="mini row2">{stat("45,300", "eff. parents, fit only", AMBER)}{stat("761", "eff. parents, all features", GREEN)}</div></div>
    <div class="card" style="--c:{AMBER}"><div class="badge">Finding 3</div><h3>Developers gain; the ecosystem pays</h3>
      <p>Compared with themselves, developers do better on more popular parents; the price is paid in diversity:
      a <b>frontier, not an optimum</b>.</p>
      <div class="mini row2">{stat("+1.85 pp", "stay rate at c = 1.5, net of the author", BLUE)}{stat("761 &rarr; 69", "effective parents, c = 1 &rarr; 1.5", AMBER)}</div></div>
  </div>
  <div class="banner"><span class="chip" style="--c:{GREEN}">position</span> Do not suppress popularity; change
  <b>where</b> it acts. Cold-start exposure for new models buys diversity more cheaply than turning popularity down.</div>
</div>""", footer(["overgoor", "kr"])))

# 2 ------------------------------------------------------------------------------------------------------- model
SLIDES.append(("model", "Each first adoption is a discrete choice; popularity enters through an attachment kernel", f"""
<div class="cols c42">
  <div class="stack">
    {panel("Choice model", f'''<p>Choice <i>k</i>: pick a parent <i>j</i> from the market <i>M<sub>k</sub></i> of
    earlier models (median 344,678 candidates); Type-I extreme-value errors give the conditional logit
    (McFadden 1974).</p>{F_LOGIT}
    <div class="chips">{chip("popularity", BLUE)}{chip("quality", GRAY)}{chip("demand match", GREEN)}{chip("self-supply", AMBER)}{chip("habit", ORANGE)}</div>''', chip="5 feature groups")}
    {panel("Attachment kernel", f'''<p>The count part of popularity (Krapivsky et&nbsp;al. 2000):
    <i>d</i> = cumulative, <i>r</i> = last-30-day adoptions.</p>{F_KERNEL}
    <div class="kv"><span>Power law</span><b>one slope in log&nbsp;<i>d</i>, log(1+<i>r</i>)</b></div>
    <div class="kv"><span>Piecewise</span><b>knots <i>d</i> = 10, 100, 1000 &middot; <i>r</i> = 3, 10, 30, 100</b></div>
    <div class="kv"><span>Estimation</span><b>sampled candidates + correction (McFadden 1978)</b></div>''', "grow")}
  </div>
  <div class="stack">
    {figpanel("Estimated popularity response", "fig_kernel",
              "Returns fall as a model becomes popular. Lines: power law and piecewise kernels; points: fine steps, no imposed form (all training first adoptions).", "grow")}
    <div class="stats3">
      {stat("0.85 &rarr; 0.13", "slope in log d: d &lt; 10 vs 100&ndash;1,000", GREEN)}
      {stat("1.44 &rarr; 0.80", "share elasticity: take-off vs head", GREEN)}
      {stat("91.6%", "of the explained choice due to popularity", BLUE)}
    </div>
  </div>
</div>""", footer(["mcf74", "mcf78", "krap"])))

# 4 ------------------------------------------------------------------------------------------------------- worlds
def world(idx, name, color, on, off, note):
    chips = "".join(chip(x, color) for x in on) + "".join(chip(x, GRAY, off=True) for x in off)
    return (f'<div class="mcard" style="--c:{color}"><div class="mh"><span class="mono">world-{idx}</span>'
            f'<span class="mt">{name}</span></div><div class="chips">{chips}</div><div class="mn">{note}</div></div>')


SLIDES.append(("comparison", "The intuition we test, and three worlds to test it", f"""
<div class="cols c42">
  <div class="stack">
    <div class="banner small"><span class="chip" style="--c:{ORANGE}">intuition</span> Herding and monoculture:
    following popularity gives <b>winner-take-all</b> and <b>mismatch</b>; choice by fit should give a diverse,
    better-matched market.</div>
    {world(1, "popularity only", BLUE, ["threshold", "counts", "momentum", "brand", "visibility"], ["quality", "demand match", "inertia"], "A little more concentrated than world 2; less room for new models.")}
    {world(2, "all features (estimated)", GREEN, ["popularity", "quality", "demand match", "self-supply", "habit"], [], "Reproduces the structure of the market: top-10 0.233 vs 0.219, Gini 0.860 vs 0.854.")}
    {world(3, "quality + demand match", AMBER, ["quality", "demand match", "threshold", "visibility"], ["counts", "momentum", "brand", "inertia"], "Keeps &ldquo;adopted at least once&rdquo;; without it, a million models compete as equals.")}
    <div class="banner small">Same coefficients, others set to zero; each world is regrown on the real sequence of
    adoptions and releases (closed loop).</div>
  </div>
  {figpanel("Cumulative top-10 share by world", "fig_worlds",
            "Each world vs the real network (dashed); 3x = world 3 with fit weights &times;7.18 (appendix). Mean and range over seeds.", "grow")}
</div>""", footer(["banerjee", "bhw", "kr", "bom"])))

# 5 ------------------------------------------------------------------------------------------------------- comparison
SLIDES.append(("comparison", "Popularity concentrates the market &mdash; and coordinates choices", f"""
<div class="stack">
  {panel("Ecosystem at the end of the data", table(["", "World 1 &middot; popularity", "World 2 &middot; all", "World 2 &middot; popularity &times;1.5", "World 3 &middot; fit", "World 3x &middot; fit &times;7.18", "Real network"], [
      ["Top-10 share", "0.249", "0.233", "0.603", "0.001", "0.007", "0.219"],
      ["Effective parents", "620", "761", "69", "45,300", "41,772", "837"],
      ["Organization top-10 share", "0.486", "0.481", "0.735", "0.199", "0.238", "0.588"],
      ["Share to models &lt; 90 days old", "0.134", "0.152", "0.063", "0.307", "0.297", "0.269"],
      ["Match index of chosen parents", "0.52", "0.81", "0.91", "0.76", "1.02", "0.85"]], hi=2), "wide compact", chip="closed loop &middot; 5 seeds (3x: 2); real match index from the replay")}
  <div class="cards3 grow">
    <div class="card" style="--c:{BLUE}"><div class="badge">1</div><h3>Popularity concentrates</h3>
      <p>World 1 ends with a higher top-10 share than world 2 (0.249 vs 0.233) and gives fewer adoptions to new
      models (0.134 vs 0.152).</p>
      <div class="mini row2">{stat("0.249", "top-10 share, world 1", BLUE)}{stat("0.233", "top-10 share, world 2", GREEN)}</div></div>
    <div class="card" style="--c:{AMBER}"><div class="badge">2</div><h3>Without it, the market scatters</h3>
      <p>Many models fit a developer equally well; nothing picks among them, and fit does not improve
      (0.76 vs 0.81).</p>
      <div class="mini row2">{stat("0.001", "top-10 share, world 3", AMBER)}{stat("0.76", "match index, world 3", AMBER)}</div></div>
    <div class="card" style="--c:{GREEN}"><div class="badge">3</div><h3>Popularity coordinates</h3>
      <p>It selects one model among equals, as in herding and cascades (Banerjee 1992; Bikhchandani et&nbsp;al.
      1992). Only a far stronger fit weight (3x) makes fit selective.</p>
      <div class="mini row2">{stat("1.02", "match, world 3x", ORANGE)}{stat("0.007", "top-10, world 3x", ORANGE)}</div></div>
  </div>
</div>""", footer(["banerjee", "bhw"])))

# 6 ------------------------------------------------------------------------------------------------------- welfare 1-2
SLIDES.append(("welfare", "Welfare: separate what a parent gives from who adopts it", f"""
<div class="cols c42">
  <div class="stack">
    {panel("Measured by outcomes, not decision utility", '''<p>Two real outcomes per choice: the <b>stay rate</b>
    (the next decision reuses the parent) and the <b>child outcome</b> (fine-tunes of the developer's model within
    180 days). Not the logsum (Train 2009): it contains popularity by construction.</p>''')}
    {panel("Why on the real network (replay)", f'''{F_WEIGHT}
      <ul class="tight">
      <li><b>soc</b> = social signals, what other developers did: adoption counts, momentum, brand, co-use,
      redistribution. Only these are scaled by <i>c</i>.</li>
      <li><b>fit</b> = quality + demand match, scaled by <i>f</i>. <b>rest</b> = &ldquo;adopted at least once&rdquo;,
      visibility, self-supply, habit: unchanged.</li>
      <li><b>Closed loop:</b> other models win, most with no real record (3% coverage in world 3); scoring them with
      real-data coefficients credits popularity the simulation made itself.</li>
      <li><b>Replay:</b> every real choice keeps its real candidates and real state; only the probabilities change
      with (<i>c</i>, <i>f</i>), so each candidate is scored by what it really delivered.</li></ul>''', "grow")}
  </div>
  <div class="stack">
    {figpanel("Why EB misleads: composition, not crowding", "fig_mech_crowding",
              "Child outcome by siblings (other adoptions of the same parent within &plusmn;90 days): falls across choices, rises within author; slopes with 95% CI by fixed-effect specification.", "grow")}
    <div class="stats3">
      {stat("&minus;0.010", "slope across choices", GRAY)}
      {stat("+0.0096", "slope within author", BLUE)}
      {stat("&minus;0.007", "author + parent FE (n.s.)", GREEN)}
    </div>
  </div>
</div>""", footer(["train"])))

# 7 ------------------------------------------------------------------------------------------------------- welfare 2-3
SLIDES.append(("welfare", "Developers gain from popularity; the ecosystem pays", f"""
<div class="cols c42">
  <div class="stack">
    {panel("Why more than one yardstick", '''<ol class="steps">
      <li><b>Question:</b> under weight <i>c</i>, would developers do better?</li>
      <li><b>Problem:</b> each developer is seen only with the parent they chose. For every other candidate we
      have to <b>borrow</b> the outcomes of the people who did choose it.</li>
      <li><b>Risk:</b> those people differ. Popular parents are chosen mostly by novices, whose models are rarely
      reused whatever they start from.</li>
      <li><b>Three ways to borrow:</b> the raw average; the average <b>net of the adopter</b> (subtract each
      adopter's usual rate); the <b>same developer</b> across their own choices. If they agree, &ldquo;who
      adopts&rdquo; does not drive the result.</li></ol>''')}
    {panel("Example (illustration, stay rate)", table(["", "Model A &middot; popular", "Model B &middot; niche"], [
        ["Chosen mostly by", "novices", "experienced"],
        ["Adopters' usual stay rate", "10%", "40%"],
        ["Stay rate with the model", "12%", "40%"],
        ["Raw average says", "A worse", ""],
        ["Net of the adopter", "+2 pp", "0 pp"]]), "compact grow", chip="A is not worse")}
  </div>
  <div class="stack">
    {panel("Change vs c = 1 (fit &times;1)", table(["", "c = 0", "0.5", "1", "1.25", "1.5"], [
        ["Stay rate (pp) &middot; raw average", "&minus;7.84", "&minus;4.95", "0", "+1.52", "+2.48"],
        ["&nbsp;&nbsp;net of the adopter", "&minus;6.57", "&minus;4.09", "0", "+1.17", "+1.85"],
        ["&nbsp;&nbsp;same developer", "&minus;6.94", "&minus;4.68", "0", "+1.20", "+1.80"],
        ["Child outcome (%) &middot; raw average", "+0.64", "+0.44", "0", "&minus;0.18", "&minus;0.30"],
        ["&nbsp;&nbsp;net of the adopter", "&minus;0.81", "&minus;0.50", "0", "+0.13", "+0.20"],
        ["&nbsp;&nbsp;same developer", "&minus;2.38", "&minus;1.62", "0", "+0.43", "+0.66"],
        ["Effective parents, closed loop", "45,861", "24,542", "761", "139", "69"]], hi=3), "compact", chip="replay &middot; all 133,216 choices")}
    {panel("How one cell is computed", '''<ol class="steps tight">
      <li>take every real choice and its real candidate set;</li>
      <li>compute each candidate's probability under weight <i>c</i>;</li>
      <li>average the candidates' borrowed outcomes with these probabilities;</li>
      <li>subtract the same number at <i>c</i> = 1 (pp = percentage points).</li></ol>''')}
    <div class="banner"><span class="chip" style="--c:{AMBER}">result</span> Stay rises with c on all three. Child falls
    only on the raw average, so that fall is who adopts. What really falls is <b>diversity</b>: a frontier, not an optimum.</div>
  </div>
</div>""", footer([], "This study: replay on all first adoptions; raw average = EB, net of the adopter = B2, same developer = B1 (author fixed-effect retention model); closed-loop popularity-weight scan, 5 seeds.")))

# 3 ------------------------------------------------------------------------------------------------------- model 2-3
SLIDES.append(("mechanism", "The default power-law kernel fits every choice but grows the wrong market", f"""
<div class="cols c56">
  {figpanel("Closed loop vs the real market", "fig_traj",
            "Cumulative top-10 share: real network (dashed) vs closed loops of three kernels (5 seeds). Shaded: before 2024 no kernel reproduces the market.", "grow")}
  <div class="stack">
    {panel("Power law vs piecewise", table(["", "Power law", "Piecewise", "Real"], [
        ["Holdout gain (nats / choice)", "6.625", "6.664", "&ndash;"],
        ["Top-10 share, end", "0.395", "0.233", "0.219"],
        ["Effective parents, end", "509", "761", "837"],
        ["Top-10 change since 2024Q1", "+0.060", "&minus;0.094", "&minus;0.107"],
        ["Flow elasticity &eta;", "1.08", "0.89", "0.82"]], hi=2), chip="5 seeds")}
    {panel("Why the default fails", '''<ul class="tight">
      <li>Power law = preferential attachment (Barab&aacute;si &amp; Albert 1999), the default in discrete-choice
      network formation (Overgoor et&nbsp;al. 2019).</li>
      <li>Replay at real states matches (top-10 0.212); in the closed loop errors compound (cf. Ross et&nbsp;al. 2011).</li>
      <li>Shape estimated nonparametrically (cf. Jeong et&nbsp;al. 2003); finer steps overfit (holdout 6.638), the
      sieve criterion (Chen 2007).</li>
      <li>&eta; &lt; 1: the head gets less than its share of new adoptions.</li></ul>''', "grow")}
  </div>
</div>""", footer(["ba", "overgoor", "ross", "jeong", "chen"])))

# 8 ------------------------------------------------------------------------------------------------------- mechanism
SLIDES.append(("mechanism", "Why the measures move: four mechanisms", f"""
<div class="stack">
  {figpanel("1 &middot; Take-off threshold", "fig_mech_takeoff_wide",
            "Share elasticity of the piecewise kernel scaled by c (left): take-off crosses 1 at c* = 0.70, the head at 1.25; closed-loop concentration and diversity along c (5 seeds).", "grow")}
  <div class="cols c62" style="flex:none;height:288px">
    {figpanel("2 &middot; Raising c moves choices onto the super-hubs", "fig_mech_hubshift_wide",
              "Left: real stay rate by the parent's first adoptions. Right: replay share of choice probability on each bin, by c (dots = real choices).", "grow")}
    <div class="stack">
      <div class="note">Probability on the 12 super-hubs (real choices: 23.6%)</div>
      <div class="stats3">
        {stat("0.1%", "c = 0", BLUE)}
        {stat("17.6%", "c = 1", BLUE)}
        {stat("29.8%", "c = 1.5", BLUE)}
      </div>
      <div class="fix"><b>so</b> higher c &rarr; choices move to the only parents that are reused &rarr; stay up, diversity down</div>
      <div class="fix"><b>3 &middot; composition</b> who adopts popular parents (slide 6)</div>
      <div class="fix"><b>4 &middot; weak fit</b> 62% of sets tie at the best match; within-set SD: popularity 3.47, match 0.29</div>
    </div>
  </div>
</div>""", footer([], "This study: piecewise kernel on all training first adoptions; closed loops 5 seeds; real outcomes of all first adoptions.")))

# 9 ------------------------------------------------------------------------------------------------------- types
SLIDES.append(("mechanism", "The weights are attention, and real developers span the range", f"""
<div class="stack">
  {figpanel("Author types on the (c, f) plane, and markets in which everyone chooses like one type", "fig_types_worlds_wide",
            "(a) Each type's own choice model placed on the pooled model's social (c) and fit (f) weights; (b&ndash;d) closed loops with full-sample type fits, 5 seeds, vs world 2 and the real network.", "grow")}
  {panel("If everyone chose like &hellip;", table(["", "c", "f", "Top-10 share", "Effective parents", "Share to models &lt; 90 d", "Stay rate, B2 (pp)"], [
      ["Novices", "1.13", "0.74", "0.336", "298", "0.117", "+1.07"],
      ["Experienced individuals", "0.94", "1.16", "0.109", "1,598", "0.156", "&minus;1.36"],
      ["Organizations", "0.70", "1.25", "0.060", "8,437", "0.378", "&minus;1.83"],
      ["World 2 (pooled) / real", "1 / &ndash;", "1 / &ndash;", "0.233 / 0.219", "761 / 837", "0.152 / 0.269", "0"]]), "wide")}
</div>""", footer([], "This study: type-specific piecewise-kernel models on all training first adoptions of each type (61k / 47k / 9k).")))

# 10 ------------------------------------------------------------------------------------------------------ position
SLIDES.append(("position", "Position: do not suppress popularity &mdash; change where it acts", f"""
<div class="stack">
  {figpanel("Interventions against the popularity-weight frontier", "fig_pareto_wide",
            "Replay, all first adoptions. Line = lowering or raising c; points = platform interventions at c = 1 and type-anchored choice. Above the line = diversity bought more cheaply than by lowering c.", "grow")}
  <div class="cols c56" style="flex:none;height:238px">
    {panel("At c = 1, vs the status quo", table(["", "Eff. parents (replay / loop)", "Stay B2 (pp)", "vs frontier"], [
        ["Cold-start exposure", "+26% / +55%", "&minus;0.11", "above"],
        ["Demote the head", "+27% / +42%", "&minus;0.59", "below"],
        ["Cap displayed counts", "+176% / +190%", "&minus;2.95", "far below"],
        ["Match &times;2", "&minus;2% / +12%", "+0.01", "&ndash;"]], hi=0), chip="Pareto test")}
    <div class="card" style="--c:{GREEN}"><div class="badge">Reading</div><h3>Coordinate, but do not lock in</h3>
      <ul class="tight"><li>Useful where it picks among equally fitting models; harmful where it locks in the head.</li>
      <li>A start for new models costs at most 0.2 pp: the cheapest diversity on offer.</li>
      <li>Why diversity: monoculture lowers decision quality (Kleinberg &amp; Raghavan 2021); shared base models
      fail the same people (Bommasani et&nbsp;al. 2022).</li></ul></div>
  </div>
</div>""", footer(["kr", "bom"])))

# 11 ------------------------------------------------------------------------------------------------------- limits
SLIDES.append(("limits", "Limits and risks", f"""
<div class="cards3 full">
  <div class="card" style="--c:{ORANGE}"><div class="badge">Closed loop</div><h3>Structure, not composition</h3>
    <div class="top">{stat("0.152 / 0.269", "share to new models: model / real", ORANGE)}</div><ul>
    <li>Before 2024: real top-10 share 0.40&ndash;0.53 vs 0.14&ndash;0.27 in every closed loop.</li>
    <li>Head models are mostly not the real winners.</li>
    <li>New releases take off too slowly: 0.152 vs 0.269 of adoptions to models &lt; 90 days old.</li>
    <li>One closed loop is noisy: top-10 share SD 0.055 across seeds in world 2.</li></ul>
    <div class="fix"><b>Handling</b> compare the direction from 2024 and the level at the end, never which models win.</div>
</div>
  <div class="card" style="--c:{AMBER}"><div class="badge">Welfare</div><h3>What the outcomes measure</h3>
    <div class="top">{stat("28%", "coverage at c = 0 (88% at c = 1)", AMBER)}</div><ul>
    <li>The stay rate includes habit; the parent average mixes in who adopts.</li>
    <li>Associations within the data, not causal effects.</li>
    <li>Coverage: only 28% of choice probability has a real record at <i>c</i> = 0.</li>
    <li>B1 rests on the retention model; B2 on authors with several choices.</li></ul>
    <div class="fix"><b>Handling</b> three yardsticks (EB, within author, net of author); report a frontier, not one number.</div>
</div>
  <div class="card" style="--c:{GRAY}"><div class="badge">Counterfactuals</div><h3>Thought experiments</h3>
    <div class="top">{stat("fixed", "preferences elsewhere and the release sequence", GRAY)}</div><ul>
    <li>Developers' other weights and the release sequence are held fixed.</li>
    <li>The choice model is descriptive, not structural.</li>
    <li>Outcomes could respond if the market itself changed; who wins is partly unpredictable even in
    controlled markets (Salganik et&nbsp;al. 2006).</li>
    <li>Uploaders' behaviour (what is released, by whom) is not modeled; replay diversity has no feedback.</li></ul>
    <div class="fix"><b>Handling</b> anchor weights in real author types; check interventions in both replay and closed loop.</div>
</div>
</div>""", footer(["salganik"])))

CSS = f"""
*{{box-sizing:border-box;margin:0;padding:0}}
html,body{{height:100%;background:#232321;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,"Helvetica Neue",Arial,sans-serif;color:{INK}}}
#deck{{position:absolute;left:50%;top:50%;width:1280px;height:720px;transform-origin:center center}}
.slide{{position:absolute;inset:0;background:#f4f3f0;display:none;flex-direction:column;overflow:hidden}}
.slide.active{{display:flex}}
/* app bar */
.appbar{{height:44px;flex:none;background:{INK};color:#fff;display:flex;align-items:center;padding:0 18px;gap:18px}}
.brand{{display:flex;align-items:center;gap:8px;font-weight:700;letter-spacing:.04em;font-size:15px}}
.brand small{{font-weight:500;color:#bdbcb7;letter-spacing:0;font-size:13px}}
.tabs{{display:flex;gap:4px;margin-left:auto}}
.tab{{font-size:13px;color:#bdbcb7;padding:6px 12px;border-radius:6px}}
.tab.on{{color:#fff;background:#3a3a37;box-shadow:inset 0 -2px 0 var(--c)}}
.pager{{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;color:#fff;background:#3a3a37;border-radius:999px;padding:3px 10px}}
.progress{{height:3px;flex:none;background:#d9d8d3}}
.progress>div{{height:100%;background:var(--c)}}
/* title */
.titlebar{{flex:none;padding:14px 22px 10px;display:flex;align-items:baseline;gap:14px}}
.titlebar h2{{font-size:28px;line-height:1.2;font-weight:720;letter-spacing:-.01em}}
.slide.cover .titlebar h2{{font-size:38px}}
/* content */
.content{{flex:1;min-height:0;padding:0 22px 12px;display:flex;flex-direction:column}}
.cols{{display:grid;gap:14px;flex:1;min-height:0}}
.c42{{grid-template-columns:42fr 58fr}} .c56{{grid-template-columns:56fr 44fr}} .c58{{grid-template-columns:58fr 42fr}} .c62{{grid-template-columns:62fr 38fr}}
.stack{{display:flex;flex-direction:column;gap:12px;min-height:0;flex:1}}
.grow{{flex:1;min-height:0}}
/* panels */
.panel{{background:#fff;border:1px solid {LINE};border-radius:10px;display:flex;flex-direction:column;min-height:0;overflow:hidden}}
.ph{{display:flex;align-items:center;justify-content:space-between;padding:7px 14px;border-bottom:1px solid {LINE};
  font-size:12px;letter-spacing:.07em;text-transform:uppercase;font-weight:650;color:{MUTED};background:#fbfbfa}}
.pb{{padding:10px 14px;flex:1;min-height:0;display:flex;flex-direction:column;gap:6px}}
.pb p{{font-size:16px;line-height:1.42}}
.pb ul{{padding-left:18px;font-size:15.5px;line-height:1.4}}
.pb li{{margin:4px 0}}
.fig .pb{{padding:8px 10px 8px}}
.imgwrap{{flex:1;min-height:0;display:flex;align-items:center;justify-content:center}}
.imgwrap img{{max-width:100%;max-height:100%;object-fit:contain}}
.cap{{font-size:13px;color:{MUTED};line-height:1.35;border-top:1px dashed {LINE};padding-top:6px}}
.eq{{background:#f7f6f3;border-radius:8px;padding:6px 10px;display:flex;justify-content:center}}
.eq svg{{max-width:100%;height:auto}}
.kv{{display:flex;justify-content:space-between;gap:12px;font-size:15px;border-top:1px solid {LINE};padding-top:6px}}
.kv span{{color:{MUTED};font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase;letter-spacing:.04em;padding-top:2px}}
.kv b{{font-weight:600;text-align:right}}
/* chips */
.chips{{display:flex;flex-wrap:wrap;gap:6px}}
.chip{{display:inline-block;font:12.5px ui-monospace,SFMono-Regular,Menlo,monospace;padding:2px 9px;border-radius:999px;
  color:var(--c);background:color-mix(in srgb,var(--c) 12%,#fff);border:1px solid color-mix(in srgb,var(--c) 40%,#fff)}}
.chip.off{{color:#aaa9a4;background:#f4f3f0;border:1px dashed #cfcec9;text-decoration:line-through}}
.chip.ghost{{--c:{MUTED};text-transform:none;letter-spacing:0;font-weight:500}}
/* stat tiles */
.stats4{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.stats2{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
.note{{font-size:13.5px;color:{MUTED};font-weight:600;margin-bottom:-4px}}
.stats3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;flex:none}}
.mini.row2{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}
.mini.row2 .stat .v{{font-size:23px}}
.stats3 .stat .v{{font-size:23px;white-space:nowrap}}
.card .top .stat{{background:#fbfbfa}} .card .top .stat .v{{font-size:24px}}
.cards3.full .card .fix{{margin-top:auto}}
.slide.cover .card p{{font-size:18px}}
ul.tight{{font-size:14.5px;line-height:1.36}} ul.tight li{{margin:3px 0}}
.fix{{font-size:14.5px;line-height:1.4;background:#fbfbfa;border:1px dashed #cfcec9;border-radius:8px;padding:8px 10px;color:{MUTED}}}
.fix b{{color:{INK};font:11.5px ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase;letter-spacing:.05em;margin-right:6px}}
.stat{{background:#fff;border:1px solid {LINE};border-left:5px solid var(--c);border-radius:10px;padding:10px 14px}}
.stat .v{{font-size:27px;font-weight:760;color:var(--c);letter-spacing:-.01em;line-height:1.1}}
.stat .l{{font-size:13.5px;color:{MUTED};line-height:1.3;margin-top:3px}}
/* cards */
.cards3{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}
.cards3.full{{flex:1;min-height:0}}
.card{{background:#fff;border:1px solid {LINE};border-top:5px solid var(--c);border-radius:10px;padding:14px 16px;
  display:flex;flex-direction:column;gap:6px;min-height:0}}
.card h3{{font-size:19px;line-height:1.25}}
.card p,.card li{{font-size:16.5px;line-height:1.45}}
.cards3.full .card li{{font-size:17.5px;margin:7px 0}}
.card ul{{padding-left:18px}} .card li{{margin:5px 0}}
.badge{{align-self:flex-start;font:11.5px ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase;letter-spacing:.06em;
  color:#fff;background:var(--c);padding:2px 8px;border-radius:5px}}
.card .mini{{margin-top:auto}}
.card .mini .stat{{border-left-width:4px;background:#fbfbfa}}
.banner{{background:#fff;border:1px solid {LINE};border-radius:10px;padding:10px 14px;font-size:16px;line-height:1.4}}
.banner.small{{font-size:14.5px}}
/* model cards (worlds) */
.mcard{{background:#fff;border:1px solid {LINE};border-radius:10px;padding:10px 14px;display:flex;flex-direction:column;gap:7px;
  box-shadow:inset 4px 0 0 var(--c)}}
.mh{{display:flex;align-items:baseline;gap:10px}}
.mono{{font:13px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--c);font-weight:700}}
.mt{{font-size:17px;font-weight:650}}
.mn{{font-size:14.5px;color:{MUTED};line-height:1.35}}
/* data grid */
table.grid{{border-collapse:separate;border-spacing:0;width:100%;font-size:15px}}
.grid th,.grid td{{padding:6px 10px;text-align:right;border-bottom:1px solid {LINE};white-space:nowrap}}
.grid th:first-child,.grid td:first-child{{text-align:left;white-space:normal}}
.grid thead th{{font-size:12.5px;text-transform:uppercase;letter-spacing:.04em;color:{MUTED};font-weight:650;background:#fbfbfa}}
.grid tbody tr:nth-child(even) td{{background:#fbfbfa}}
.grid .hi{{background:color-mix(in srgb,{GREEN} 9%,#fff)!important;font-weight:650}}
.panel.wide .grid{{font-size:17px}} .panel.wide .grid td,.panel.wide .grid th{{padding:8px 14px}}
ol.steps{{padding-left:20px;font-size:14.5px;line-height:1.38}} ol.steps li{{margin:3px 0}} ol.steps.tight{{font-size:14px;line-height:1.3;margin:0}} ol.steps.tight li{{margin:1px 0}}
.panel.compact .grid{{font-size:15.5px}} .panel.compact .grid td,.panel.compact .grid th{{padding:5px 12px}}
.panel.compact .grid th{{white-space:normal;vertical-align:bottom}} .panel.compact .grid td:first-child{{white-space:nowrap}}
/* footer */
footer{{flex:none;min-height:38px;background:#fff;border-top:1px solid {LINE};display:flex;align-items:center;gap:20px;padding:5px 22px}}
.refs{{display:flex;align-items:baseline;gap:10px;flex:1;min-width:0}}
.rl{{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;text-transform:uppercase;letter-spacing:.06em;color:#fff;background:{MUTED};
  padding:2px 7px;border-radius:4px;flex:none}}
.refs ol{{list-style:none;columns:2;column-gap:22px;font-size:10.5px;line-height:1.35;color:{MUTED}}}
.refs ol li{{break-inside:avoid}}
.refs li::before{{content:"\\25B8 ";color:#bdbcb7}}
.src{{font-size:11px;color:#8a8984;max-width:300px;text-align:right;line-height:1.3;flex:none}}
#hint{{position:fixed;left:12px;bottom:6px;font-size:11px;color:#77766f}}
@media print{{
  @page{{size:1280px 720px;margin:0}}
  html,body{{background:#fff}}
  #deck{{position:static;transform:none!important;width:auto;height:auto}}
  .slide{{position:relative;display:flex!important;width:1280px;height:720px;page-break-after:always;break-after:page}}
  #hint{{display:none}}
}}
"""

JS = """
const slides=[...document.querySelectorAll('.slide')];let i=0;
const deck=document.getElementById('deck');
function fit(){const s=Math.min(innerWidth/1280,innerHeight/720);deck.style.transform=`translate(-50%,-50%) scale(${s})`;}
function show(n){i=Math.max(0,Math.min(slides.length-1,n));slides.forEach((s,k)=>s.classList.toggle('active',k===i));
  history.replaceState(null,'','#'+(i+1));}
addEventListener('resize',fit);
addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' ','Enter'].includes(e.key)){e.preventDefault();show(i+1);}
  else if(['ArrowLeft','PageUp','Backspace'].includes(e.key)){e.preventDefault();show(i-1);}
  else if(e.key==='Home')show(0);else if(e.key==='End')show(slides.length-1);
  else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen();}});
addEventListener('click',e=>{show(e.clientX>innerWidth/2?i+1:i-1);});
fit();show((parseInt(location.hash.slice(1))||1)-1);
"""

LOGO = ('<svg width="20" height="20" viewBox="0 0 20 20"><g stroke="#bdbcb7" stroke-width="1.4"><line x1="4" y1="15" x2="10" y2="5"/>'
        '<line x1="10" y1="5" x2="16" y2="14"/><line x1="4" y1="15" x2="16" y2="14"/></g><circle cx="10" cy="5" r="3.2" fill="#2a78d6"/>'
        '<circle cx="4" cy="15" r="2.4" fill="#1baf7a"/><circle cx="16" cy="14" r="2.4" fill="#eda100"/></svg>')


def render(k, tab, title, body, foot):
    n = len(SLIDES)
    color = dict((t, c) for t, _, c in TABS)[tab]
    tabs = "".join(f'<span class="tab{" on" if t == tab else ""}" style="--c:{c}">{lab}</span>' for t, lab, c in TABS)
    cover = " cover" if k == 0 else ""
    return (f'<section class="slide{cover}"><div class="appbar"><div class="brand">{LOGO}ACMEC <small>Base-model '
            f'choice on Hugging Face</small></div><div class="tabs">{tabs}</div><span class="pager">{k + 1} / {n}</span></div>'
            f'<div class="progress" style="--c:{color}"><div style="width:{100 * (k + 1) / n:.1f}%"></div></div>'
            f'<div class="titlebar"><h2>{title}</h2></div><div class="content">{body}</div>{foot}</section>')


def main():
    body = "\n".join(render(k, *s) for k, s in enumerate(SLIDES))
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>ACMEC progress report</title><style>{CSS}</style>'
            f'</head><body><div id="deck">{body}</div>'
            f'<script>{JS}</script></body></html>')
    OUT.write_text(html, encoding="utf-8")
    print(f"{OUT}: {len(SLIDES)} slides, {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
