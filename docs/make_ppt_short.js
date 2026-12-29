// Builds docs/BTP_progress_12.pptx -- the 12-slide talk cut.
// Same theme and layouts as the full deck; fewer, denser slides.
// Styled after the reference BTP deck: 13.33x7.5, Arial, dark/off-white
// sandwich with one brand colour, big slide numbers, per-slide footer.
// Palette is Mario's own rather than generic blue.
//
//   node docs/make_ppt.js
//
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(path.join(
  "C:", "Users", "prake", "AppData", "Roaming", "Claude",
  "local-agent-mode-sessions", "skills-plugin",
  "e571ec26-9714-45e6-abf3-7c708169c71c",
  "1f211aaa-7660-4ea2-9005-4f4ff397759d", "skills", "pptx",
  "scripts", "apply_theme.js"));

const THEME = {
  name: "Mario Probe",
  headFontFace: "Arial",
  bodyFontFace: "Arial",
  colors: {
    dk1: "1B1A1F", lt1: "FFFFFF",
    dk2: "4A4A55", lt2: "F6F5F8",
    accent1: "E52521", // Mario red  -- the brand colour
    accent2: "049CD8", // Mario blue
    accent3: "FBD000", // coin yellow
    accent4: "43B047", // pipe green
    accent5: "B7B3C2", // muted grey, for captions
    accent6: "F2871F", // orange
    hlink: "049CD8", folHlink: "B7B3C2",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.333 x 7.5 -- before any slide
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Prakeet Reddy; Atiksh Agarwal";
pres.title = "Agents as Behavioural Probes";
pres.subject = "B.Tech Project mid-term progress";

const C = pres.SchemeColor;
const TOTAL = 12;
const FOOT = "ADDICTIVE-FEATURE PROBE  ·  B.TECH PROJECT";

// ----------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk1 },
  objects: [
    { text: { text: FOOT, options: {
      x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 9, color: THEME.colors.accent5,
      charSpacing: 1.5, isTextBox: true, margin: 0 } } },
  ],
});

pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: THEME.colors.lt2 },
  objects: [
    { text: { text: FOOT, options: {
      x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 9, color: THEME.colors.dk2,
      charSpacing: 1.5, isTextBox: true, margin: 0 } } },
    { placeholder: { options: {
      name: "title", type: "title", x: 1.45, y: 0.52, w: 11.3, h: 0.72,
      fontSize: 34, bold: true, color: C.text1, align: "left", margin: 0 } } },
    { placeholder: { options: {
      name: "kicker", type: "body", x: 1.45, y: 1.26, w: 11.3, h: 0.42,
      fontSize: 14, color: THEME.colors.dk2, align: "left", margin: 0 } } },
  ],
});

// ------------------------------------------------------------------ helpers
let pageNo = 0;
function page(slide, n) {
  slide.addText(`${n}/${TOTAL}`, { x: 11.9, y: 6.95, w: 0.85, h: 0.3,
    fontSize: 9, color: THEME.colors.accent5, align: "right",
    isTextBox: true, margin: 0, objectName: "pagenum" });
}
// The recurring motif: a filled square holding the slide number, top-left.
function badge(slide, n, color) {
  slide.addShape(pres.ShapeType.rect, { x: 0.6, y: 0.52, w: 0.68, h: 0.68,
    fill: { color: color }, objectName: "badge" });
  slide.addText(String(n), { x: 0.6, y: 0.52, w: 0.68, h: 0.68,
    fontSize: 24, bold: true, color: "FFFFFF", align: "center",
    valign: "middle", isTextBox: true, margin: 0, objectName: "badgenum" });
}
function content(title, kicker, accent) {
  pageNo += 1;
  const s = pres.addSlide({ masterName: "LIGHT", sectionTitle: curSection });
  badge(s, pageNo, accent || THEME.colors.accent1);
  s.addText(title, { placeholder: "title" });
  if (kicker) s.addText(kicker, { placeholder: "kicker" });
  page(s, pageNo);
  return s;
}
// Card: tinted panel + heading + body. No edge stripes.
function card(s, x, y, w, h, head, body, accent, opts) {
  const o = opts || {};
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04,
    fill: { color: "FFFFFF" }, line: { color: THEME.colors.accent5, width: 0.5 },
    shadow: { type: "outer", color: "1B1A1F", opacity: 0.07, blur: 6,
      offset: 1.5, angle: 90 },
    objectName: `card-${head.slice(0, 14)}` });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.28, y: y + 0.26, w: 0.3, h: 0.3,
    fill: { color: accent }, objectName: `dot-${head.slice(0, 10)}` });
  s.addText(head, { x: x + 0.68, y: y + 0.22, w: w - 0.95, h: 0.38,
    fontSize: o.headSize || 15, bold: true, color: C.text1,
    isTextBox: true, margin: 0 });
  s.addText(body, { x: x + 0.28, y: y + 0.72, w: w - 0.56, h: h - 0.95,
    fontSize: o.size || 12.5, color: THEME.colors.dk2, lineSpacing: 16,
    isTextBox: true, margin: 0, valign: "top" });
}
// Big number + label, for stat rows.
function stat(s, x, y, w, value, label, accent) {
  s.addText(value, { x, y, w, h: 0.78, fontSize: 40, bold: true,
    color: accent, align: "center", isTextBox: true, margin: 0 });
  s.addText(label, { x, y: y + 0.76, w, h: 0.56, fontSize: 11,
    color: THEME.colors.dk2, align: "center", isTextBox: true, margin: 0 });
}
let curSection = "Overview";


// ====================================================== 1. title
pres.addSection({ title: "Overview" });
{
  pageNo = 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
  s.addText("B.TECH PROJECT  ·  MID-TERM PROGRESS", { x: 0.9, y: 0.9, w: 9,
    h: 0.3, fontSize: 11, color: THEME.colors.accent5, charSpacing: 2.2,
    isTextBox: true, margin: 0 });
  s.addText("AGENTS AS", { x: 0.9, y: 1.4, w: 8, h: 0.78, fontSize: 46,
    bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("BEHAVIOURAL PROBES", { x: 0.9, y: 2.1, w: 11, h: 0.78,
    fontSize: 46, bold: true, color: THEME.colors.accent1, isTextBox: true,
    margin: 0 });
  s.addText("Training agents to play games, then reading their behaviour to find the design features that make a game compulsive",
    { x: 0.9, y: 3.05, w: 8.6, h: 0.7, fontSize: 14,
      color: THEME.colors.accent5, lineSpacing: 20, isTextBox: true, margin: 0 });
  const g = [["FLAPPY BIRD", "replicated a paper, then broke it open", THEME.colors.accent3],
             ["HILL CLIMB", "a control, then paused", THEME.colors.accent4],
             ["SUPER MARIO", "where the literature's claims live", THEME.colors.accent1]];
  g.forEach((p, i) => {
    const x = 0.9 + i * 3.95;
    s.addShape(pres.ShapeType.rect, { x, y: 4.3, w: 0.5, h: 0.09,
      fill: { color: p[2] }, objectName: `tick${i}` });
    s.addText(p[0], { x, y: 4.52, w: 3.6, h: 0.34, fontSize: 15, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(p[1], { x, y: 4.88, w: 3.5, h: 0.6, fontSize: 11.5,
      color: THEME.colors.accent5, lineSpacing: 15, isTextBox: true, margin: 0 });
  });
  s.addText([
    { text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "  2023EE10482        ", options: { color: THEME.colors.accent5 } },
    { text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "  2023EE10674", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 6.0, w: 11, h: 0.32, fontSize: 12, isTextBox: true, margin: 0 });
  page(s, 1);
}

// ====================================================== 2. the question
{
  const s = content("The question, and how an agent answers it", "One question, asked of three games",
    THEME.colors.accent1);
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 1.95, w: 11.3, h: 1.1,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "rq" });
  s.addText("Can an agent that learns to play a game tell us which of its design features drive compulsive play?",
    { x: 1.85, y: 2.1, w: 10.5, h: 0.8, fontSize: 18, bold: true,
      color: "FFFFFF", lineSpacing: 26, isTextBox: true, margin: 0 });
  card(s, 1.45, 3.3, 3.55, 1.95, "Build the game",
    "A simulator whose design levers (gap size, difficulty ramp, payout schedule, loss penalty) can be set one at a time.",
    THEME.colors.accent2);
  card(s, 5.32, 3.3, 3.55, 1.95, "Train an agent",
    "PPO, A2C, behavioural cloning, GAIL and curiosity, so the player adapts to each build as a returning human would.",
    THEME.colors.accent3);
  card(s, 9.2, 3.3, 3.55, 1.95, "Read the behaviour",
    "Score risk-taking, payout variance and hazard structure, then attribute the result to the lever that moved it.",
    THEME.colors.accent4);
  s.addText("Scope, stated up front: an agent has no craving. We measure the structure of the risk-and-reward stream a build produces, which is where the behavioural literature locates compulsion.",
    { x: 1.45, y: 5.5, w: 11.3, h: 0.7, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== 3. flappy bird
pres.addSection({ title: "Flappy Bird" });
curSection = "Flappy Bird";
{
  const s = content("Flappy Bird, and what the replication showed", "JATIT 102(15), 2024. We rebuilt it, and three things came out of that",
    THEME.colors.accent3);
  const faults = [
    ["The clip range", "The paper's epsilon = 0.7 collapses three times per run. It wins only on peak reward, the statistic its sweeps are scored on, so every value it selects was chosen by a measure blind to the collapse.", THEME.colors.accent1],
    ["The similarity scores", "65–98 looks strong until a random floor is computed. The real matched-versus-mismatched gap is 0.18 points on a 0–100 scale.", THEME.colors.accent2],
    ["A dead channel", "Near-miss read 0.001 on every build while carrying the index's heaviest weight. Repairing it turned the difficulty ramp from unordered noise into a clean monotone response.", THEME.colors.accent6],
  ];
  faults.forEach((f, i) => {
    const y = 1.95 + i * 1.22;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 1.08,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `f${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.75, y: y + 0.38, w: 0.3, h: 0.3,
      fill: { color: f[2] }, objectName: `fd${i}` });
    s.addText(f[0], { x: 2.2, y: y + 0.12, w: 2.8, h: 0.84, fontSize: 13.5,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(f[1], { x: 5.15, y: y + 0.1, w: 7.4, h: 0.88, fontSize: 11.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("At a matched 500k budget: BC+PPO 156.4  ·  GAIL 112.2  ·  PPO alone 7.9  ·  A2C 0.0. The demonstration, not the tuning, is what makes the task learnable",
    { x: 1.45, y: 5.75, w: 11.3, h: 0.35, fontSize: 12, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText("Written up as a 13-page report. Flappy Bird is complete.",
    { x: 1.45, y: 6.15, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ====================================================== 4. HCR and the pivot
pres.addSection({ title: "Super Mario Bros" });
curSection = "Super Mario Bros";
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Super Mario Bros" });
  badge(s, pageNo, THEME.colors.accent4);
  s.addText("Hill Climb Racing, and why we moved on", { x: 1.45, y: 0.52,
    w: 11.3, h: 0.72, fontSize: 32, bold: true, color: "FFFFFF",
    isTextBox: true, margin: 0 });
  s.addText("A second game, to tell a property of the method from a property of Flappy Bird",
    { x: 1.45, y: 1.26, w: 11.3, h: 0.4, fontSize: 14,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  const rows = [
    ["What it settled", "Three driving styles separate at 97.2% on eleven behavioural features, where Flappy Bird's never did. The imitation failure there was mostly the measure, not the objective.", THEME.colors.accent4],
    ["What it cost", "Two levers turned out to be wired to nothing: motor torque behind four stacked faults, and fuel shipping a burn rate of zero. Both found by identical-output signatures; neither raised an error.", THEME.colors.accent6],
    ["Why Mario instead", "The most studied environment in player-experience research; its health buffer is the game's own rather than one we invented; and the NES exposes the RAM that per-frame hazard measurement needs.", THEME.colors.accent1],
  ];
  rows.forEach((r, i) => {
    const y = 2.0 + i * 1.45;
    s.addShape(pres.ShapeType.ellipse, { x: 1.45, y: y + 0.06, w: 0.32, h: 0.32,
      fill: { color: r[2] }, objectName: `hd${i}` });
    s.addText(r[0], { x: 1.98, y: y, w: 3.3, h: 0.44, fontSize: 15, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 5.4, y: y - 0.04, w: 7.35, h: 1.25, fontSize: 12,
      color: THEME.colors.accent5, lineSpacing: 16, valign: "top",
      isTextBox: true, margin: 0 });
  });
  s.addText("Hill Climb is paused, not abandoned; its separability result stands and is written up.",
    { x: 1.45, y: 6.5, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, pageNo);
}

// ====================================================== 5. mario setup
{
  const s = content("Super Mario: what we had to build", "The environment returns pixels; every measurement we need is in RAM",
    THEME.colors.accent2);
  const rows = [
    ["12-input flat observation", "Reuses the existing MLP trainer rather than a second pixel pipeline", THEME.colors.accent2],
    ["Per-frame enemy margin", "Coordinates at 0x006E / 0x0087 / 0x00CF. The package reports enemy types but no positions, and without them there is no near-miss and no hazard density", THEME.colors.accent1],
    ["Power-up pinning", "Status at 0x0756, so the buffer is a treatment rather than a consequence of skill", THEME.colors.accent3],
    ["Tile map and death cause", "Floor rows give gap count and width; falling versus contact separates pit deaths from enemy deaths", THEME.colors.accent4],
  ];
  rows.forEach((r, i) => {
    const y = 1.95 + i * 1.0;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 0.86,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `ms${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.72, y: y + 0.29, w: 0.28, h: 0.28,
      fill: { color: r[2] }, objectName: `msd${i}` });
    s.addText(r[0], { x: 2.14, y: y + 0.1, w: 3.1, h: 0.66, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 5.35, y: y + 0.08, w: 7.2, h: 0.7, fontSize: 11.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("The shared trainer now takes an environment factory, so Mario trains through the same PPO, BC, GAIL and curiosity loop at 12 inputs and 7 actions while Flappy Bird keeps running at 8 and 2.",
    { x: 1.45, y: 6.05, w: 11.3, h: 0.55, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== 6. risk result
{
  const s = content("A buffered Mario takes more risk", "One policy, evaluated with each power-up state pinned, matched on position in the level",
    THEME.colors.accent1);
  const rows = [
    ["", "Mean x\n(px)", "Frames\n(per run)", "Deaths\n(% of runs)", "Near-miss\n(% of frames)"],
    ["small  (no buffer)", "824", "128", "100%", "4.0%"],
    ["super  (one hit)", "1724", "314", "85%", "11.7%"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 2, fontSize: 12.5,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 2 ? THEME.colors.accent1 : C.text1),
      align: ci === 0 ? "left" : "center", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 7.05, colW: [2.25, 1.1, 1.2, 1.2, 1.3],
    rowH: 0.46, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "risktable" });
  card(s, 8.9, 1.95, 3.85, 1.9, "The effect",
    "At matched positions super Mario flies 5.2 px closer to the nearest enemy (t = −4.95) and triples its near-miss rate (t = +2.43).",
    THEME.colors.accent1, { size: 12 });

  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 4.1, w: 5.5, h: 1.6,
    rectRadius: 0.04, fill: { color: "FFFFFF" },
    line: { color: THEME.colors.accent4, width: 1 }, objectName: "repl" });
  s.addText("It replicates", { x: 1.75, y: 4.24, w: 4.9, h: 0.32, fontSize: 14,
    bold: true, color: THEME.colors.accent4, isTextBox: true, margin: 0 });
  s.addText("The same sign came out of a shield we added to Flappy Bird (t = −3.21). Getting it from a commercial game's own mechanic is the stronger version: we did not design the mechanic.",
    { x: 1.75, y: 4.6, w: 4.9, h: 1.0, fontSize: 11.5, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });

  s.addShape(pres.ShapeType.roundRect, { x: 7.25, y: 4.1, w: 5.5, h: 1.6,
    rectRadius: 0.04, fill: { color: "FFFFFF" },
    line: { color: THEME.colors.accent6, width: 1 }, objectName: "caveat" });
  s.addText("Two corrections", { x: 7.55, y: 4.24, w: 4.9, h: 0.32,
    fontSize: 14, bold: true, color: THEME.colors.accent6, isTextBox: true, margin: 0 });
  s.addText("The literature has buffered players sprinting; velocity goes down (t = −2.07), so the buffer buys proximity, not speed. And fire Mario is excluded: its wider margin is hazards shot, not avoided.",
    { x: 7.55, y: 4.6, w: 4.9, h: 1.0, fontSize: 11.5, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });

  s.addText("An RL agent has no loss aversion: the buffer lowers the expected cost of contact, so flying closer is arithmetic. What this shows is that the mechanic creates the gradient.",
    { x: 1.45, y: 5.95, w: 11.3, h: 0.55, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== 7. frustration model
{
  const s = content("A published affect model, applied", "Pedersen, Togelius & Yannakakis fitted models to 480 sessions of reported emotion",
    THEME.colors.accent3);
  const rows = [
    ["Their model", "Accuracy", "Status in our pipeline"],
    ["Frustration", "88.66%", "fully reproducible; all four inputs measurable"],
    ["Challenge", "77.77%", "needs coin blocks, cannonballs, stomp ratio"],
    ["Fun", "69.18%", "needs the stomp-kill ratio"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 1, fontSize: 12.5,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 1 ? THEME.colors.accent4 : C.text1),
      align: ci === 1 ? "center" : "left", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 6.6, colW: [2.0, 1.4, 3.2],
    rowH: 0.44, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "modeltable" });
  card(s, 8.45, 1.95, 4.3, 1.9, "The ranking",
    "Six levels, their four features z-scored with the reported signs. World 1-1 least frustrating, 6-1 most, the order a player would expect, and 1-1 is the only level our agent completes.",
    THEME.colors.accent3, { size: 11.5 });

  s.addText("Their central claim does not reproduce, and the reason is ours, not theirs",
    { x: 1.45, y: 4.15, w: 11.3, h: 0.34, fontSize: 15, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "No measured design feature predicts the ranking. But the design is recovered by playing: our geometry sample runs from 115 columns on 2-1 down to 28 on 6-1, so ", options: { color: THEME.colors.dk2 } },
    { text: "the levels where frustration is highest are the ones whose design we measured worst. ", options: { color: C.text1, bold: true } },
    { text: "Gap entropy is unusable too: identically zero, because shipped levels have one or two gaps where their generator placed many. A null from weak instrumentation, not evidence against them.", options: { color: THEME.colors.dk2 } },
  ], { x: 1.45, y: 4.58, w: 11.3, h: 1.1, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
  s.addText("Consequence: a better agent is now the binding constraint on this question, not a refinement of it.",
    { x: 1.45, y: 5.85, w: 11.3, h: 0.32, fontSize: 12, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ====================================================== 8. hazard walls
{
  const s = content("Every level has a wall", "lambda(x): probability of dying in a 128 px bin, given the bin was reached",
    THEME.colors.accent1);
  const bars = [
    ["5-1", 0.933, "100%", 1792], ["3-1", 0.786, "67%", 2048],
    ["4-1", 0.720, "79%", 1280], ["2-1", 0.675, "81%", 1408],
    ["6-1", 0.625, "74%", 896], ["1-1", 0.520, "69%", 1408],
  ];
  s.addText("Peak hazard", { x: 1.45, y: 1.95, w: 2.4, h: 0.3, fontSize: 11,
    bold: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  s.addText("peak at", { x: 9.72, y: 1.95, w: 1.5, h: 0.3, fontSize: 10,
    bold: true, color: THEME.colors.dk2, align: "center", isTextBox: true, margin: 0 });
  s.addText("Worst two bins\n(% of all death)", { x: 11.3, y: 1.82, w: 1.45,
    h: 0.46, fontSize: 10, bold: true, color: THEME.colors.dk2,
    align: "right", isTextBox: true, margin: 0 });
  bars.forEach((b, i) => {
    const y = 2.4 + i * 0.52;
    s.addText(b[0], { x: 1.45, y, w: 0.7, h: 0.4, fontSize: 13, bold: true,
      color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addShape(pres.ShapeType.rect, { x: 2.2, y: y + 0.08, w: 6.55, h: 0.24,
      fill: { color: "E4E2E9" }, objectName: `bg${i}` });
    s.addShape(pres.ShapeType.rect, { x: 2.2, y: y + 0.08, w: 6.55 * b[1],
      h: 0.24, fill: { color: i === 0 ? THEME.colors.accent1 : THEME.colors.accent2 },
      objectName: `bar${i}` });
    s.addText(b[1].toFixed(3), { x: 8.85, y, w: 0.8, h: 0.4, fontSize: 12,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(`x = ${b[3]}`, { x: 9.72, y, w: 1.5, h: 0.4, fontSize: 11,
      color: THEME.colors.dk2, align: "center", valign: "middle",
      isTextBox: true, margin: 0 });
    s.addText(b[2], { x: 11.5, y, w: 1.25, h: 0.4, fontSize: 13, bold: true,
      color: C.text1, align: "right", valign: "middle", isTextBox: true, margin: 0 });
  });
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 5.65, w: 11.3, h: 1.1,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "wallbox" });
  s.addText([
    { text: "A difficulty curve and a difficulty wall are different design objects. ", options: { color: "FFFFFF", bold: true } },
    { text: "1-1 and 5-1 have similar overall death rates (0.82 and 1.00) and completely different shapes: 1-1 spreads its deaths across two pits, 5-1 puts 14 of 15 runs at one place. Only the spatial form separates them, and the scalar death rate hid it.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.85, y: 5.82, w: 10.6, h: 0.8, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
}

// ====================================================== 9. architecture
pres.addSection({ title: "Agent architecture" });
curSection = "Agent architecture";
{
  const s = content("Four agent paradigms, built", "Three as specified; one replaced, with the reason stated",
    THEME.colors.accent2);
  const items = [
    ["Goal-conditioned personalities",
     "R(s,a) = wᵀr over seven named components. Five weight vectors on identical physics. One trajectory replayed under three returns 9.26, 1.83 and −7.54.",
     THEME.colors.accent2, "built"],
    ["Adversarial director",
     "An RL Bowser is not buildable: castle stages only, ROM-coded behaviour, spawn logic not addressable. A director over the conditions we do control is the same idea one level up.",
     THEME.colors.accent1, "replaced"],
    ["Playstyle analyst",
     "Telemetry to a described profile, every claim carrying the statistic behind it. Local deterministic renderer by default; an external model is an explicit opt-in.",
     THEME.colors.accent3, "built"],
    ["Hierarchical options",
     "GAP_JUMP, ENEMY_STOMP, ADVANCE, each a reward vector plus a termination rule read from the tile map and the RAM enemy margin.",
     THEME.colors.accent4, "built"],
  ];
  items.forEach((it, i) => {
    const y = 1.95 + i * 1.14;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 1.0,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `a${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.72, y: y + 0.35, w: 0.3, h: 0.3,
      fill: { color: it[2] }, objectName: `ad${i}` });
    s.addText(it[0], { x: 2.16, y: y + 0.08, w: 3.0, h: 0.54, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(it[3], { x: 2.16, y: y + 0.6, w: 3.0, h: 0.3, fontSize: 10,
      bold: true, color: it[2], isTextBox: true, margin: 0 });
    s.addText(it[1], { x: 5.3, y: y + 0.08, w: 7.25, h: 0.84, fontSize: 11,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("The analyst was pointed at small versus super with no knowledge of the risk experiment and ranked hazard proximity first, recovering that finding from telemetry alone.",
    { x: 1.45, y: 6.6, w: 11.3, h: 0.3, fontSize: 11, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ====================================================== 10. what they produced
{
  const s = content("What the four produced", "Two clean positives, two bounded negatives, reported as they came out",
    THEME.colors.accent4);
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 1.95, w: 11.3, h: 1.35,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "dirbox" });
  s.addText("The director rediscovers the buffer", { x: 1.85, y: 2.1, w: 10.6,
    h: 0.34, fontSize: 15, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText([
    { text: "Given twelve conditions and no knowledge of the risk result, it removed the power-up rather than choosing a harder level. ", options: { color: THEME.colors.accent5 } },
    { text: "Every unbuffered condition outranks every buffered one, with no overlap ", options: { color: "FFFFFF", bold: true } },
    { text: ", so the buffer dominates level selection as a difficulty lever.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.85, y: 2.5, w: 10.6, h: 0.72, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });

  card(s, 1.45, 3.5, 5.5, 1.75, "Reward vectors cannot create skill",
    "Two of five personalities separate perfectly; three collapse into one. hunter carries a kill weight of +4.0 and speedrunner −0.5, yet their kill rates are 0.636 and 0.651: stomping is never learned, so the term never fires.",
    THEME.colors.accent1, { size: 11 });
  card(s, 7.25, 3.5, 5.5, 1.75, "Options do not earn their complexity",
    "Scripted chooser 892 px against a flat policy's 840 at a matched budget, t = +0.60, no difference. Choosing options coherently does beat choosing them at random (t = +2.06).",
    THEME.colors.accent6, { size: 11 });

  s.addText("A reward vector can redirect competence the policy has; it cannot summon competence it lacks.",
    { x: 1.45, y: 5.45, w: 11.3, h: 0.32, fontSize: 13, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText("The personalities first scored 80%, not 60%: a coin counter that was secretly counting progress milestones separated three identical policies on a progress difference. The symptom was a collector collecting less than a speedrunner.",
    { x: 1.45, y: 5.85, w: 11.3, h: 0.6, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== 11. plan
pres.addSection({ title: "Plan" });
curSection = "Plan";
{
  const s = content("Plan to end term", "Super Mario is the single game from here",
    THEME.colors.accent2);
  const steps = [
    ["1", "A stronger Mario agent", "The binding constraint on three separate results: design features are recovered by traversal, kill-conditioned personalities fail because stomping is never learned, and the option layer has nothing to decompose while the agent dies in the first corridor.", THEME.colors.accent1],
    ["2", "Kill attribution", "Unlocks the challenge and fun models, lets the fire condition be analysed instead of discarded, and makes the hunter objective measurable rather than merely stated.", THEME.colors.accent3],
    ["3", "More seeds, longer curiosity", "Every number here is one training seed. Curiosity needs intrinsic reward logged against position, to separate “needs longer” from a noisy-TV.", THEME.colors.accent4],
    ["4", "A learned meta-controller", "Deliberately not trained yet: the scripted chooser already loses to a flat policy, so a learned one would be optimising inside a losing architecture.", THEME.colors.accent2],
  ];
  steps.forEach((st, i) => {
    const y = 1.95 + i * 1.14;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 1.0,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `p${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.75, y: y + 0.29, w: 0.42, h: 0.42,
      fill: { color: st[3] }, objectName: `pd${i}` });
    s.addText(st[0], { x: 1.75, y: y + 0.29, w: 0.42, h: 0.42, fontSize: 15,
      bold: true, color: "FFFFFF", align: "center", valign: "middle",
      isTextBox: true, margin: 0 });
    s.addText(st[1], { x: 2.38, y: y + 0.12, w: 2.95, h: 0.76, fontSize: 13.5,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(st[2], { x: 5.45, y: y + 0.08, w: 7.1, h: 0.84, fontSize: 11,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("Flappy Bird is complete at 13 pages; Super Mario is at 14. Hill Climb stays paused.",
    { x: 1.45, y: 6.6, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ====================================================== 12. closer
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Plan" });
  s.addText("What the project is actually about", { x: 0.9, y: 0.75, w: 11.5,
    h: 0.7, fontSize: 34, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Most of the work is establishing when a measurement means anything, and most candidate measurements turn out not to",
    { x: 0.9, y: 1.5, w: 11.5, h: 0.75, fontSize: 16, bold: true,
      color: THEME.colors.accent1, lineSpacing: 23, isTextBox: true, margin: 0 });
  const ev = [
    ["A dead channel", "Near-miss read 0.001 everywhere, at the index's heaviest weight", THEME.colors.accent1],
    ["A censored one", "Easy builds pin the score to the step cap and variance goes to zero", THEME.colors.accent6],
    ["A circular one", "Four separate churn rules each collapsed into score dispersion", THEME.colors.accent2],
    ["A confounded one", "Fire Mario's safety margin was hazards deleted, not avoided", THEME.colors.accent3],
    ["A degenerate one", "Gap entropy is identically zero on every shipped level", THEME.colors.accent4],
    ["An inflating one", "A coin counter secretly counting progress lifted a result from 60% to 80%", THEME.colors.accent5],
  ];
  ev.forEach((e, i) => {
    const x = 0.9 + (i % 3) * 4.0;
    const y = 2.6 + Math.floor(i / 3) * 1.3;
    s.addShape(pres.ShapeType.ellipse, { x, y: y + 0.02, w: 0.26, h: 0.26,
      fill: { color: e[2] }, objectName: `ed${i}` });
    s.addText(e[0], { x: x + 0.38, y, w: 3.2, h: 0.3, fontSize: 13, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(e[1], { x, y: y + 0.38, w: 3.7, h: 0.7, fontSize: 11,
      color: THEME.colors.accent5, lineSpacing: 14, isTextBox: true, margin: 0 });
  });
  s.addText("Each was found by an identical-output, impossible-value or wrong-sign signature. None raised an error. Each would have become a confident sentence in a report.",
    { x: 0.9, y: 5.4, w: 11.5, h: 0.5, fontSize: 12, italic: true,
      color: THEME.colors.accent5, lineSpacing: 16, isTextBox: true, margin: 0 });
  ["E52521", "049CD8", "FBD000", "43B047"].forEach((col, i) => {
    s.addShape(pres.ShapeType.rect, { x: 0.9 + i * 0.62, y: 6.1, w: 0.44,
      h: 0.14, fill: { color: col }, objectName: `tk${i}` });
  });
  s.addText("Thank you  ·  Questions?        Prakeet Reddy  2023EE10482        Atiksh Agarwal  2023EE10674",
    { x: 0.9, y: 6.45, w: 11.5, h: 0.32, fontSize: 12, color: "FFFFFF",
      isTextBox: true, margin: 0 });
  page(s, pageNo);
}

const out = path.join(__dirname, "BTP_progress_12.pptx");
pres.writeFile({ fileName: out })
  .then(() => applyTheme(out, THEME))
  .then(() => console.log("wrote " + out + "  slides=" + pageNo))
  .catch((e) => { console.error("FAILED:", e); process.exit(1); });
