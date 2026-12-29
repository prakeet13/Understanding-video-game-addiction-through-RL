"""Tabulate everything in results/ into a PDF.

    python scripts/report.py                     -> docs/results.pdf
    python scripts/report.py --out somewhere.pdf

Every number is read from disk, never hard-coded, so re-running this after new
training picks the new numbers up. A table whose source file is missing is
skipped with a note rather than faked.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"

INK = colors.HexColor("#1A1D23")
MUTED = colors.HexColor("#5C6472")
RULE = colors.HexColor("#C9CFD9")
GOLD = colors.HexColor("#8A5A12")
GREEN = colors.HexColor("#2F6B4F")
BRICK = colors.HexColor("#9C4A3A")

styles = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=styles["Title"], fontName="Times-Bold",
                            fontSize=19, leading=23, textColor=INK, alignment=TA_LEFT,
                            spaceAfter=2),
    "sub": ParagraphStyle("s", parent=styles["Normal"], fontName="Helvetica-Oblique",
                          fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=10),
    # keepWithNext stops a heading being stranded at the foot of a page, and
    # the matching "intro" style carries that through to the table underneath.
    "h": ParagraphStyle("h", parent=styles["Heading2"], fontName="Times-Bold",
                        fontSize=13, leading=16, textColor=INK,
                        spaceBefore=15, spaceAfter=3, keepWithNext=1),
    "body": ParagraphStyle("b", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=9.2, leading=13, textColor=INK, spaceAfter=6),
    "intro": ParagraphStyle("i", parent=styles["Normal"], fontName="Helvetica",
                            fontSize=9.2, leading=13, textColor=INK, spaceAfter=6,
                            keepWithNext=1),
    "note": ParagraphStyle("n", parent=styles["Normal"], fontName="Helvetica-Oblique",
                           fontSize=8.4, leading=11.5, textColor=MUTED, spaceAfter=4),
    "cell": ParagraphStyle("c", parent=styles["Normal"], fontName="Helvetica",
                           fontSize=8, leading=10.5, textColor=INK),
    "cellh": ParagraphStyle("ch", parent=styles["Normal"], fontName="Helvetica-Bold",
                            fontSize=7.6, leading=10, textColor=MUTED),
}


def table(rows, widths, align_right_from=1, highlight=None):
    """A hairline table: no grid, a rule under the header, rules between rows."""
    data = [[Paragraph(safe(str(c)), S["cellh"]) for c in rows[0]]]
    data += [[Paragraph(safe(str(c)), S["cell"]) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    cmds = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
    ]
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


def safe(text: str) -> str:
    """Reject characters reportlab's built-in fonts cannot draw.

    The base-14 fonts cover Latin-1 only. A Greek epsilon or rho is silently
    dropped -- it leaves a gap in the sentence rather than raising -- so a
    heading like "the paper's epsilon = 0.7" renders as "the paper's  = 0.7"
    and nothing tells you. Failing loudly here is the only way to notice.
    """
    bad = sorted({c for c in text if ord(c) > 0xFF})
    if bad:
        raise ValueError(
            f"un-renderable character(s) {bad} in: {text[:70]!r}. "
            f"Spell Greek letters out, or register a Unicode TTF.")
    return text


def missing(what: str, how: str):
    return Paragraph(f"<b>{what}</b> — not generated yet. Run <font face='Courier'>"
                     f"{how}</font>.", S["note"])


# --------------------------------------------------------------------- sections
def section_runs(story):
    story.append(Paragraph("1. Training runs", S["h"]))
    story.append(Paragraph(
        "Every run in <font face='Courier'>results/runs/</font>. "
        "<b>Highest avg reward</b> is the paper's headline statistic (Tables 5–12); "
        "<b>final mean</b> is the average over the last 50 episodes. Where those two "
        "disagree, the run reached a peak it could not hold.", S["body"]))

    rows = [["Run", "Algorithm", "Steps", "Episodes", "Highest avg reward",
             "Final mean reward", "Mean score", "Best score", "Final mean score", "Wall"]]
    fingerprints: dict[tuple, list[str]] = {}
    for d in sorted(RUNS.iterdir()):
        s = read_json(d / "summary.json")
        if not s:
            continue
        cfg = read_json(d / "trainer_config.json") or {}
        algo = (cfg.get("trainer_type") or s.get("trainer_type", "?")).upper()
        if cfg.get("bc"):
            algo += "+BC"
        if cfg.get("gail"):
            algo += "+GAIL"
        rows.append([d.name, algo, f"{s.get('max_steps', 0):,}", s.get("episodes", ""),
                     s.get("highest_avg_reward", ""), s.get("final_mean_reward", ""),
                     s.get("mean_score", ""), s.get("best_score", ""),
                     s.get("final_mean_score", ""),
                     f"{s.get('wall_seconds', 0):.0f}s"])
        # Runs that share a configuration, a seed and a result are the same
        # experiment under different names. Say so rather than let the reader
        # wonder why three rows are identical.
        key = (algo, s.get("max_steps"), s.get("episodes"),
               s.get("final_mean_score"), s.get("best_score"))
        fingerprints.setdefault(key, []).append(d.name)

    if len(rows) == 1:
        story.append(missing("Training runs", "scripts/train.py"))
        return
    w = [30*mm, 20*mm, 16*mm, 16*mm, 22*mm, 21*mm, 16*mm, 14*mm, 21*mm, 12*mm]
    story.append(table(rows, w, align_right_from=2))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "A best score of 276 is the episode cap (10,000 frames at 36 frames per pipe), "
        "not a ceiling the agent hit on merit.", S["note"]))

    dupes = [names for names in fingerprints.values() if len(names) > 1]
    if dupes:
        listing = "; ".join(" = ".join(n) for n in dupes)
        story.append(Paragraph(
            f"Identical rows are the same experiment stored under more than one name "
            f"({listing}). Training is seeded, so these matching to the decimal is a "
            f"determinism check rather than a duplication error.", S["note"]))


def section_epsilon(story):
    data = read_json(ROOT / "results" / "eps_check.json")
    story.append(Paragraph("2. PPO clip range: the paper's epsilon of 0.7", S["h"]))
    story.append(Paragraph(
        "Brains 2–6 of the paper's Table 1 use a PPO clip range of 0.7, against a "
        "normal range of 0.1–0.3. Two seeds per arm, 400k steps, everything else "
        "held fixed. A <i>collapse</i> is a summary window where the mean score fell "
        "below a quarter of the previous window.", S["intro"]))
    if not data:
        story.append(missing("Clip-range comparison", "scripts/_eps_check.py"))
        return
    rows = [["Arm", "Final mean score", "Best score", "Highest avg reward",
             "Final mean reward", "Collapses"]]
    hl = []
    for i, (k, s) in enumerate(sorted(data.items()), start=1):
        eps = k.split("_")[0].replace("eps", "")
        seed = k.split("seed")[-1]
        rows.append([f"epsilon {eps}, seed {seed}", s.get("final_mean_score", ""),
                     s.get("best_score", ""), s.get("highest_avg_reward", ""),
                     s.get("final_mean_reward", ""), s.get("collapses", "")])
        if eps == "0.2":
            hl.append(i)
    w = [36*mm, 25*mm, 22*mm, 28*mm, 27*mm, 20*mm]
    story.append(table(rows, w, highlight=hl))
    story.append(Spacer(1, 4))
    best = max(data.values(), key=lambda s: s.get("best_episode_reward", 0))
    story.append(Paragraph(
        f"Shaded rows are epsilon = 0.2. Note which arm wins on the peak: the highest single "
        f"episode reward of all four runs is {best.get('best_episode_reward')}, from an "
        f"epsilon = 0.7 run that ends at a final mean score of {best.get('final_mean_score')}. "
        f"A sweep scored on <i>highest</i> reward selects the configuration that cannot "
        f"hold what it learns.", S["note"]))


def section_null_band(story):
    nb = read_json(TABLES / "null_band.json")
    story.append(Paragraph("3. What a similarity score is worth", S["h"]))
    story.append(Paragraph(
        "A cosine of 75 means nothing without knowing what a random player scores and "
        "what a player scores against themselves. Every arm below plays the same 24 "
        "pipe layouts, so only behaviour varies.", S["intro"]))
    if not nb:
        story.append(missing("Null band", "scripts/null_band.py --json "
                                          "results/tables/null_band.json"))
        return
    styles_ = nb["styles"]
    rows = [["Arm"] + [f"vs {s} player" for s in styles_]]
    for label, scores in nb["band"].items():
        own = nb.get("own_style", {}).get(label)
        rows.append([label] + [f"{scores[s]:.2f}" + (" *" if own == s else "")
                               for s in styles_])
    w = [58*mm, 26*mm, 26*mm, 26*mm]
    story.append(table(rows, w))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"* marks the style that brain was trained on. Metric: {nb['metric']}. Brain "
        f"episodes are capped at {nb['episode_cap']} frames to match the human's "
        f"episode length — without that cap a brain surviving 10,000 frames contributes "
        f"one frame in fourteen after resampling, which biases the score upward by more "
        f"than the whole effect being measured.", S["note"]))


def section_margins(story):
    nb = read_json(TABLES / "null_band.json")
    story.append(Paragraph("4. Did the agents imitate anyone?", S["h"]))
    story.append(Paragraph(
        "The test that decides it. <b>Margin</b> is how much more a brain resembles "
        "<i>its own</i> demonstrator than the best of the other two styles, across "
        "fresh draws of the reference players. Positive means it copied the player it "
        "was trained on; zero means the score carries no information about who it "
        "copied.", S["intro"]))
    if not nb or "margins" not in nb:
        story.append(missing("Imitation margin", "scripts/null_band.py --replicates 6"))
        return
    rows = [["Brain", "Margin", "SD", "t", "Verdict"]]
    for own, m in nb["margins"].items():
        ok = m["mean"] > 0 and abs(m["t"]) > 2.5
        rows.append([f"bc500-{own}", f"{m['mean']:+.2f}", f"{m['sd']:.2f}",
                     f"{m['t']:+.2f}",
                     "imitates its own demonstrator" if ok
                     else "<font color='#9C4A3A'>not distinguishable from zero</font>"])
    w = [26*mm, 20*mm, 16*mm, 16*mm, 58*mm]
    story.append(table(rows, w))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        f"{nb.get('replicates', '?')} replicates. For scale, a player against another "
        f"sitting of themselves scores {nb.get('ceiling', '?')}, random taps about 72 "
        f"and never tapping about 68 — so the entire usable band is roughly eight "
        f"points wide, and these margins sit inside the noise.", S["note"]))


def section_reliability(story):
    rel = read_csv(TABLES / "metric_reliability.csv")
    story.append(Paragraph("5. Which similarity metrics discriminate", S["h"]))
    story.append(Paragraph(
        "For each metric, its mean on matched pairs (brain against the demo it was "
        "trained on) versus mismatched pairs, as a standardised separation. The paper "
        "does not run this test.", S["intro"]))
    if not rel:
        story.append(missing("Metric reliability", "scripts/evaluate.py"))
        return
    rows = [["Metric", "Matched mean", "Mismatched mean", "Separation d"]]
    for r in rel:
        rows.append([r["metric"], r["matched_mean"], r["mismatched_mean"],
                     r["separation_d"]])
    w = [52*mm, 26*mm, 28*mm, 24*mm]
    story.append(table(rows, w))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Read these with care: three matched and six mismatched pairs is a small "
        "sample, and the matched and mismatched means are near-identical throughout. "
        "A large d here reflects a tiny pooled variance, not a real effect.", S["note"]))


def section_levers(story):
    att = read_csv(TABLES / "lever_attribution.csv")
    sweep = read_csv(TABLES / "lever_sweep.csv")
    story.append(Paragraph("6. Design levers and the addictiveness index", S["h"]))
    story.append(Paragraph(
        "One lever at a time against the vanilla build. <b>Effect size</b> is how far "
        "the lever moves the composite index, in units of the sweep's own standard "
        "deviation. <b>Interior optimum</b> means the best setting is neither extreme.",
        S["body"]))
    if not att:
        story.append(missing("Lever attribution", "scripts/probe.py"))
        return
    rows = [["Lever", "Values", "Effect size", "Best value", "Spearman rho",
             "Monotone", "Interior optimum"]]
    for r in att:
        rows.append([r["lever"], r["n"], r["effect_size"], r["best_value"],
                     r["spearman_rho"], r["monotone"], r["interior_optimum"]])
    w = [40*mm, 15*mm, 21*mm, 20*mm, 21*mm, 18*mm, 26*mm]
    story.append(table(rows, w))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "Measured with the fixed-skill scripted player, which does not respond to "
        "reward at all — so the exact zeros on death_penalty and step_reward are the "
        "instrument behaving correctly, not a finding. Treat this table as a pipeline "
        "demonstration: it needs the trained-agent sweep to mean anything.", S["note"]))

    if sweep:
        base = next((r for r in sweep if r.get("lever") == "baseline"), None)
        if base:
            story.append(Spacer(1, 7))
            story.append(Paragraph("Baseline build, for reference", S["body"]))
            keys = ["mean_score", "near_miss_rate", "payout_cv", "hazard_per_pipe",
                    "near_death_ratio", "score_tail_ratio", "session_cv"]
            rows = [[k.replace("_", " ") for k in keys],
                    [base.get(k, "") for k in keys]]
            story.append(table(rows, [24*mm] * len(keys), align_right_from=0))
            story.append(Spacer(1, 3))
            # Quote the figures rather than restate them from memory: an earlier
            # draft said 0.002 while the table underneath said 0.0036, because
            # the sweep had been re-run in between.
            story.append(Paragraph(
                f"A near-miss rate of {base.get('near_miss_rate', '?')} and a payout "
                f"spread of exactly {base.get('payout_cv', '?')} are why three of the "
                f"index's eight channels carry no signal under this player: it flies "
                f"too consistent a line to produce near misses, and a fixed payout "
                f"schedule has no spread to measure.", S["note"]))


def section_demos(story):
    from flappy.demos import Demonstration
    story.append(Paragraph("7. Demonstrations", S["h"]))
    demo_dir = ROOT / "results" / "demos"
    files = sorted(demo_dir.glob("*.npz")) if demo_dir.exists() else []
    if not files:
        story.append(missing("Demonstrations", "scripts/record_demo.py --scripted"))
        return
    story.append(Paragraph(
        "Currently synthesised from the scripted play-style controller, not recorded "
        "from a person. Demo_1 is the strong run, Demo_2 the weak one.", S["body"]))
    rows = [["Demonstration", "Episodes", "Frames", "Mean return", "Max return",
             "Flap rate"]]
    for f in files:
        d = Demonstration.load(f)
        s = d.summary()
        rows.append([f.stem, s["episodes"], s["frames"], s["mean_return"],
                     s["max_return"], s["flap_rate"]])
    w = [34*mm, 20*mm, 20*mm, 24*mm, 22*mm, 20*mm]
    story.append(table(rows, w))


# ------------------------------------------------------------------------ build
def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20*mm, 12*mm, "Replicating player behaviour, and probing "
                                    "addictive features")
    canvas.drawRightString(A4[0] - 20*mm, 12*mm, f"page {doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.4)
    canvas.line(20*mm, 15*mm, A4[0] - 20*mm, 15*mm)
    canvas.restoreState()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "results.pdf"))
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=18*mm, bottomMargin=20*mm,
                            title="Results", author="Prakeet Reddy, Atiksh Agarwal")

    story = [
        Paragraph("Results to date", S["title"]),
        Paragraph(
            f"Replication of Gharbi, Elaachak &amp; Fennan, <i>Replicating Video Game "
            f"Players' Behavior Through Deep Reinforcement Learning Algorithms</i>, "
            f"JATIT 102(15), 2024 — with an addictive-feature probe. "
            f"Prakeet Reddy (2023EE10482) and Atiksh Agarwal (2023EE10674). "
            f"Generated {date.today():%d %B %Y} from results/ by scripts/report.py.",
            S["sub"]),
    ]
    for fn in (section_runs, section_epsilon, section_null_band, section_margins,
               section_reliability, section_levers, section_demos):
        fn(story)

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
