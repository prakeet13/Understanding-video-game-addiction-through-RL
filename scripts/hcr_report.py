"""Tabulate the Hill Climb Racing results into a PDF.

    python scripts/hcr_report.py            -> docs/hcr_results.pdf

Reads everything from results/tables/, so re-running after new experiments
picks the new numbers up. A table whose source file is missing is reported as
not yet generated rather than faked.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

TABLES = ROOT / "results" / "tables"

INK = colors.HexColor("#1A1D23")
MUTED = colors.HexColor("#5C6472")
RULE = colors.HexColor("#C9CFD9")
GREEN = colors.HexColor("#2F6B4F")
BRICK = colors.HexColor("#9C4A3A")

styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=styles["Title"], fontName="Times-Bold",
                            fontSize=19, leading=23, textColor=INK,
                            alignment=TA_LEFT, spaceAfter=2),
    "sub": ParagraphStyle("s", parent=styles["Normal"], fontName="Helvetica-Oblique",
                          fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=10),
    "h": ParagraphStyle("h", parent=styles["Heading2"], fontName="Times-Bold",
                        fontSize=13, leading=16, textColor=INK,
                        spaceBefore=15, spaceAfter=3, keepWithNext=1),
    "intro": ParagraphStyle("i", parent=styles["Normal"], fontName="Helvetica",
                            fontSize=9.2, leading=13, textColor=INK,
                            spaceAfter=6, keepWithNext=1),
    "body": ParagraphStyle("b", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=9.2, leading=13, textColor=INK, spaceAfter=6),
    "note": ParagraphStyle("n", parent=styles["Normal"], fontName="Helvetica-Oblique",
                           fontSize=8.4, leading=11.5, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("c", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=8, leading=10.5, textColor=INK),
    "cellh": ParagraphStyle("ch", parent=styles["Normal"], fontName="Helvetica-Bold",
                            fontSize=7.6, leading=10, textColor=MUTED),
}


#: WinAnsiEncoding reaches past Latin-1 for a specific set of punctuation --
#: the dashes, curly quotes, bullet and ellipsis all render correctly in the
#: base-14 fonts. Everything else above U+00FF (Greek, CJK, arrows) is silently
#: dropped rather than raised on, leaving a hole in the sentence with nothing to
#: tell you. Only those get rejected.
WINANSI_EXTRAS = set("€‚ƒ„…†‡ˆ‰"
                     "Š‹ŒŽ‘’“”•"
                     "–—˜™š›œžŸ")


def safe(text: str) -> str:
    bad = sorted({c for c in text if ord(c) > 0xFF and c not in WINANSI_EXTRAS})
    if bad:
        raise ValueError(
            f"un-renderable character(s) {bad} in: {text[:70]!r}. "
            f"Spell Greek letters out, or register a Unicode TTF.")
    return text


def table(rows, widths, align_right_from=1, highlight=None):
    data = [[Paragraph(safe(str(c)), S["cellh"]) for c in rows[0]]]
    data += [[Paragraph(safe(str(c)), S["cell"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    cmds = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
            ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT")]
    for r in highlight or []:
        cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F3F5F9")))
    t.setStyle(TableStyle(cmds))
    return t


def read_csv(path: Path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def missing(story, what: str, how: str):
    story.append(Paragraph(f"<b>{what}</b> — not generated yet. Run "
                           f"<font face='Courier'>{how}</font>.", S["note"]))


# ------------------------------------------------------------------ sections
def section_env(story):
    story.append(Paragraph("1. What the environment actually provides", S["h"]))
    story.append(Paragraph(
        "Built on <font face='Courier'>alexzh3/hillclimbracing</font> "
        "(GPL-3.0), a Gymnasium environment with Box2D physics and Perlin-noise "
        "terrain. Two things had to be added before the pipeline could run.",
        S["intro"]))
    rows = [["", "Upstream", "Our wrapper"],
            ["Observation",
             "Dict: chassis position (2), chassis angle (1), wheel speeds (2), "
             "on-ground flags (2)",
             "flat 13-vector, adding angular velocity, chassis velocity and the "
             "gradient of the terrain ahead"],
            ["Action", "Discrete(3): idle, gas, reverse", "unchanged"],
            ["Physics levers",
             "gravity and terrain difficulty are module constants; motor torque, "
             "suspension and wheel friction are hard-coded",
             "six of them patched per reset, on the module before the world is "
             "built and on the Box2D objects after"],
            ["Fuel, coins, crash penalty",
             "none of the three exist",
             "added as a reward layer — so a sweep over them measures our design, "
             "not the shipped game"]]
    story.append(table(rows, [26*mm, 62*mm, 78*mm], align_right_from=0))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Install note: the package pins <font face='Courier'>box2d-py</font>, which "
        "needs SWIG at build time and fails on Windows. "
        "<font face='Courier'>pip install swig</font>, then "
        "<font face='Courier'>box2d</font>, then the package with "
        "<font face='Courier'>--no-deps</font>.", S["note"]))


def section_control(story):
    story.append(Paragraph("2. Driving is a skill here", S["h"]))
    story.append(Paragraph(
        "Naive full throttle wheelies the car and flips it inside 100 steps, at "
        "16 m. A controller that levels the chassis while airborne and lifts off "
        "the throttle when the nose starts rising reaches 502 m on the same "
        "terrain. That gap is the reason this game can support a play-style "
        "question that Flappy Bird could not: there, a flap bought a fixed 45 px "
        "arc and only one line through the gap survived.", S["body"]))


def section_styles(story):
    d = read_json(TABLES / "hcr_separability.json")
    story.append(Paragraph("3. How the three styles drive", S["h"]))
    story.append(Paragraph(
        "Each style is the same control law with a different appetite for "
        "throttle, airtime and braking. The random driver is the floor.",
        S["intro"]))
    if not d:
        missing(story, "Style behaviour", "scripts/hcr_separability.py")
        return
    rows = [["Style", "Distance (m)", "Gas", "Airtime", "Throttle hold",
             "Switch rate", "Near-flip"]]
    for r in d["behaviour"]:
        rows.append([r["style"], f"{r['mean_distance']:.1f}",
                     f"{r['gas_fraction']:.2f}", f"{r['airtime_ratio']:.2f}",
                     f"{r['throttle_hold']:.2f}", f"{r['action_switch_rate']:.2f}",
                     f"{r['near_flip_rate']:.2f}"])
    story.append(table(rows, [26*mm, 24*mm, 18*mm, 20*mm, 26*mm, 24*mm, 20*mm]))


def section_separability(story):
    d = read_json(TABLES / "hcr_separability.json")
    story.append(Paragraph("4. Can the styles be told apart?", S["h"]))
    story.append(Paragraph(
        "The question that decides whether the imitation half of the project is "
        "worth continuing, answered before any behavioural cloning is trained. "
        "Two families of measure are applied to the <i>same</i> rollouts: "
        "purpose-built driving features, and the generic trajectory distances "
        "used in the Flappy Bird work.", S["intro"]))
    if not d:
        missing(story, "Separability", "scripts/hcr_separability.py")
        return
    sf, cl = d["style_features"], d["classification"]
    rows = [["Measure family", "Within style", "Between styles", "Separation d"],
            ["driving-style features", f"{sf['within_style']:.3f}",
             f"{sf['between_style']:.3f}", f"{sf['separation_d']:+.2f}"]]
    for g in d["generic_metrics"]:
        rows.append([g["metric"].replace("_", " "), f"{g['within_style']:.2f}",
                     f"{g['between_style']:.2f}", f"{g['separation_d']:+.2f}"])
    story.append(table(rows, [46*mm, 26*mm, 28*mm, 26*mm], highlight=[1]))
    story.append(Spacer(1, 5))

    labels = cl["labels"]
    conf = [["actual \\ predicted"] + labels]
    for i, n in enumerate(labels):
        conf.append([n] + [str(v) for v in cl["confusion"][i]])
    story.append(Paragraph(
        f"Leave-one-out nearest-centroid classification of held-out runs: "
        f"<b>{cl['accuracy']:.1%}</b> against a {1/len(labels):.1%} chance rate.",
        S["intro"]))
    story.append(table(conf, [34*mm, 22*mm, 22*mm, 22*mm]))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "The shaded row separates the styles; the generic metrics barely do, and "
        "Euclidean distance has the wrong sign. Since both families saw the same "
        "rollouts, the Flappy Bird failure was mostly the <i>measure</i> rather "
        "than the game — though Flappy Bird's single viable line meant there was "
        "also less style to find.", S["note"]))
    story.append(Paragraph(
        "One limit: these three styles differ by construction, being different "
        "controller parameters. This shows the game admits distinguishable styles "
        "and that the features detect them. It does not yet show that a trained "
        "agent reproduces one.", S["note"]))


def section_levers(story):
    att = read_csv(TABLES / "hcr_lever_attribution.csv")
    sweep = read_csv(TABLES / "hcr_lever_sweep.csv")
    story.append(Paragraph("5. Design levers", S["h"]))
    story.append(Paragraph(
        "One lever at a time against the vanilla build, scored by the same "
        "engagement index as Flappy Bird. Effect size is in units of the sweep's "
        "own standard deviation.", S["intro"]))
    if not att:
        missing(story, "Lever attribution", "scripts/hcr_probe.py")
        return
    rows = [["Lever", "Values", "Effect size", "Best value", "Spearman rho",
             "Monotone", "Interior optimum"]]
    for r in att:
        rows.append([r["lever"].replace("_", " "), r["n"], r["effect_size"],
                     r["best_value"], r["spearman_rho"], r["monotone"],
                     r["interior_optimum"]])
    story.append(table(rows, [38*mm, 14*mm, 22*mm, 22*mm, 24*mm, 20*mm, 26*mm]))
    story.append(Spacer(1, 4))

    # A partial sweep must not read as a finished one. scripts/hcr_probe.py
    # overwrites these two files unconditionally, so a run restricted with
    # --levers leaves a table that looks complete but is not.
    try:
        sys.path.insert(0, str(ROOT / "scripts"))
        from hcr_probe import PHYSICS_GRID
        expected = len(PHYSICS_GRID)
    except Exception:
        expected = None
    if expected and len(att) < expected:
        done = ", ".join(r["lever"].replace("_", " ") for r in att)
        story.append(Paragraph(
            f"<b>Partial sweep.</b> {len(att)} of {expected} physics levers have "
            f"been measured so far ({done}). The remainder are still running; "
            f"rebuild this report when they finish.", S["note"]))

    story.append(Paragraph(
        "Physics levers only. The scripted driver never reads reward, so it is "
        "blind to the economy levers — coin payout, the variable-ratio schedule, "
        "the flip penalty — exactly as the Flappy Bird scripted pass was blind to "
        "its reward levers. Those need a trained agent.", S["note"]))
    story.append(Paragraph(
        "<b>These effect sizes are not yet stable.</b> The sweep was run three "
        "times while the motor-torque lever was being repaired. Across those "
        "runs <i>wheel friction</i> — whose values never changed — reported "
        "effect sizes of 0.034, 0.520 and 0.039. The index is z-scored within a "
        "sweep, so every lever's number moves when any other lever's spread "
        "moves, and at eight episodes per build the run-to-run noise is "
        "comparable to the smaller effects. Only the top two, suspension "
        "frequency and terrain difficulty, are large enough to read confidently. "
        "The fix is the one already applied on the Flappy Bird side: repeat the "
        "sweep and report each effect with a spread, rather than quoting a "
        "single number.", S["note"]))

    if sweep:
        base = next((r for r in sweep if r.get("lever") == "baseline"), None)
        if base:
            story.append(Spacer(1, 7))
            story.append(Paragraph("Baseline build", S["intro"]))
            keys = ["mean_score", "near_miss_rate", "mean_clearance",
                    "hazard_per_pipe", "near_death_ratio", "session_cv",
                    "score_tail_ratio"]
            story.append(table([[k.replace("_", " ") for k in keys],
                                [base.get(k, "") for k in keys]],
                               [24*mm] * len(keys), align_right_from=0))
            story.append(Spacer(1, 3))
            story.append(Paragraph(
                f"A near-miss rate of {base.get('near_miss_rate', '?')} is the one "
                f"channel that did not transfer: near-miss is sampled at scoring "
                f"events, and coins here are collected continuously along the "
                f"track rather than at a discrete risk moment like a pipe gap. "
                f"It needs a game-specific definition — peak pitch within a "
                f"window rather than pitch at the moment of scoring.", S["note"]))


def section_next(story):
    story.append(Paragraph("6. What remains", S["h"]))
    for i, t in enumerate([
        "Record human demonstrations. Upstream ships a "
        "<font face='Courier'>hill-climb-play</font> keyboard mode, so this is cheap.",
        "Train BC and GAIL on each style, and test whether the agent reproduces "
        "the demonstrator's style under the features validated above. This is the "
        "test Flappy Bird could not support.",
        "Re-define near-miss for this game and re-run the sweep with that channel live.",
        "Sweep the economy levers with a trained agent, which the scripted driver "
        "cannot do.",
    ], start=1):
        story.append(Paragraph(f"<b>{i}.</b> {t}", S["body"]))


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20*mm, 12*mm, "Hill Climb Racing — results")
    canvas.drawRightString(A4[0] - 20*mm, 12*mm, f"page {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20*mm, 15*mm, A4[0] - 20*mm, 15*mm)
    canvas.restoreState()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "hcr_results.pdf"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20*mm,
                            rightMargin=20*mm, topMargin=18*mm, bottomMargin=20*mm,
                            title="Hill Climb Racing results",
                            author="Prakeet Reddy, Atiksh Agarwal")
    story = [
        Paragraph("Hill Climb Racing: results", S["title"]),
        Paragraph(
            f"Extending the addictive-feature probe to a second game, and testing "
            f"whether driving styles can be told apart at all. "
            f"Prakeet Reddy (2023EE10482) and Atiksh Agarwal (2023EE10674). "
            f"Generated {date.today():%d %B %Y} from results/ by "
            f"scripts/hcr_report.py.", S["sub"]),
    ]
    for fn in (section_env, section_control, section_styles, section_separability,
               section_levers, section_next):
        fn(story)
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
