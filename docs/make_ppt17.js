// Builds docs/BTP_progress_17.pptx -- the 15-slide talk plus two slides
// comparing our Mario agents with a real human player (Pinto dataset).
// Section skeleton follows the EEG BTP deck: an all-caps section label above
// each title, NN / 15 page numbers, numbered objectives, a method-evolution
// timeline, a milestone roadmap and a numbered summary before the Q&A.
//
//   node docs/make_ppt17.js
//
const pptxgen = require("pptxgenjs");
const path = require("path");
const { applyTheme } = require(path.join(
  "C:", "Users", "prake", "AppData", "Local", "Claude-Data",
  "claude_pzs8sxrjxfjjc", "local-agent-mode-sessions", "skills-plugin",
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
    accent1: "E52521", accent2: "049CD8", accent3: "FBD000",
    accent4: "43B047", accent5: "B7B3C2", accent6: "F2871F",
    hlink: "049CD8", folHlink: "B7B3C2",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Prakeet Reddy; Atiksh Agarwal";
pres.title = "Agents as Behavioural Probes";
pres.subject = "B.Tech Project mid-term progress";

const C = pres.SchemeColor;
const TOTAL = 17;
const FOOT = "ADDICTIVE-FEATURE PROBE  ·  B.TECH PROJECT";

pres.defineSlideMaster({
  title: "DARK",
  background: { color: THEME.colors.dk1 },
  objects: [{ text: { text: FOOT, options: {
    x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 9, color: THEME.colors.accent5,
    charSpacing: 1.5, isTextBox: true, margin: 0 } } }],
});

pres.defineSlideMaster({
  title: "LIGHT",
  background: { color: THEME.colors.lt2 },
  objects: [{ text: { text: FOOT, options: {
    x: 0.6, y: 6.95, w: 8, h: 0.3, fontSize: 9, color: THEME.colors.dk2,
    charSpacing: 1.5, isTextBox: true, margin: 0 } } }],
});

let pageNo = 0;
function page(s, n) {
  const label = (n < 10 ? "0" + n : String(n)) + " / " + TOTAL;
  s.addText(label, { x: 11.6, y: 6.95, w: 1.15, h: 0.3, fontSize: 9,
    color: THEME.colors.accent5, align: "right", charSpacing: 1,
    isTextBox: true, margin: 0, objectName: "pagenum" });
}
// Two-tier header: an all-caps section label, then the title, then the gloss.
function header(s, kicker, title, sub, accent, dark) {
  s.addText(kicker.toUpperCase(), { x: 0.9, y: 0.42, w: 11.8, h: 0.3,
    fontSize: 11, bold: true, color: accent, charSpacing: 2.2,
    isTextBox: true, margin: 0, objectName: "kicker" });
  s.addText(title, { x: 0.9, y: 0.76, w: 11.8, h: 0.6, fontSize: 30,
    bold: true, color: dark ? "FFFFFF" : C.text1, isTextBox: true, margin: 0,
    objectName: "title" });
  if (sub) {
    s.addText(sub, { x: 0.9, y: 1.4, w: 11.8, h: 0.34, fontSize: 13,
      color: dark ? THEME.colors.accent5 : THEME.colors.dk2,
      isTextBox: true, margin: 0, objectName: "sub" });
  }
}
function slide(kicker, title, sub, accent, dark) {
  pageNo += 1;
  const s = pres.addSlide({ masterName: dark ? "DARK" : "LIGHT",
    sectionTitle: curSection });
  header(s, kicker, title, sub, accent, dark);
  page(s, pageNo);
  return s;
}
function card(s, x, y, w, h, head, body, accent, opts) {
  const o = opts || {};
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04,
    fill: { color: "FFFFFF" }, line: { color: THEME.colors.accent5, width: 0.5 },
    shadow: { type: "outer", color: "1B1A1F", opacity: 0.07, blur: 6,
      offset: 1.5, angle: 90 },
    objectName: `card-${head.slice(0, 12)}` });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.26, y: y + 0.24, w: 0.28, h: 0.28,
    fill: { color: accent }, objectName: `dot-${head.slice(0, 10)}` });
  s.addText(head, { x: x + 0.64, y: y + 0.2, w: w - 0.9, h: 0.36,
    fontSize: o.headSize || 14, bold: true, color: C.text1,
    isTextBox: true, margin: 0 });
  s.addText(body, { x: x + 0.26, y: y + 0.66, w: w - 0.52, h: h - 0.88,
    fontSize: o.size || 11.5, color: THEME.colors.dk2, lineSpacing: 15,
    isTextBox: true, margin: 0, valign: "top" });
}
// Numbered row, used for objectives, milestones and the summary.
function numRow(s, i, x, y, w, h, title, body, accent, opts) {
  const o = opts || {};
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04,
    fill: { color: o.dark ? "262530" : "FFFFFF" },
    line: { color: o.dark ? "3A3945" : THEME.colors.accent5, width: 0.5 },
    objectName: `nr${i}-${y}` });
  s.addShape(pres.ShapeType.ellipse, { x: x + 0.28, y: y + h / 2 - 0.21,
    w: 0.42, h: 0.42, fill: { color: accent }, objectName: `nd${i}-${y}` });
  s.addText(String(i), { x: x + 0.28, y: y + h / 2 - 0.21, w: 0.42, h: 0.42,
    fontSize: 15, bold: true, color: "FFFFFF", align: "center",
    valign: "middle", isTextBox: true, margin: 0 });
  s.addText(title, { x: x + 0.86, y: y + 0.1, w: o.titleW || 2.9, h: h - 0.2,
    fontSize: 13, bold: true, color: o.dark ? "FFFFFF" : C.text1,
    valign: "middle", isTextBox: true, margin: 0 });
  s.addText(body, { x: x + 0.86 + (o.titleW || 2.9) + 0.25, y: y + 0.08,
    w: w - (o.titleW || 2.9) - 1.3, h: h - 0.16, fontSize: o.size || 11,
    color: o.dark ? THEME.colors.accent5 : THEME.colors.dk2, valign: "middle",
    lineSpacing: 14, isTextBox: true, margin: 0 });
}
// Game screenshots. Sized from the real aspect ratio so nothing is stretched,
// and framed so they read as figures rather than as floating rectangles.
const IMG = {
  flappy:  { f: "img/1.jpg", a: 1200 / 771 },
  flappy2: { f: "img/2.jpg", a: 1.0 },
  hcr:     { f: "img/3.jpg", a: 1.0 },
  hcr2:    { f: "img/4.jpg", a: 686 / 386 },
  hcr3:    { f: "img/5.jpg", a: 526 / 296 },
  mario:   { f: "img/6.jpg", a: 1600 / 1384 },
  mario2:  { f: "img/7.jpg", a: 960 / 720 },
  mario3:  { f: "img/8.jpg", a: 1300 / 1208 },
};
// Fit an image inside a box, centred, preserving aspect. `caption` sits under it.
function shot(s, key, x, y, boxW, boxH, caption, dark) {
  const im = IMG[key];
  let w = boxW, h = boxW / im.a;
  if (h > boxH) { h = boxH; w = boxH * im.a; }
  const ox = x + (boxW - w) / 2, oy = y + (boxH - h) / 2;
  s.addShape(pres.ShapeType.rect, { x: ox - 0.045, y: oy - 0.045,
    w: w + 0.09, h: h + 0.09,
    fill: { color: dark ? "2A2933" : "FFFFFF" },
    line: { color: dark ? "3A3945" : "D9D7DE", width: 1 },
    objectName: `frame-${key}` });
  s.addImage({ path: path.join(__dirname, im.f), x: ox, y: oy, w, h,
    objectName: `shot-${key}` });
  if (caption) {
    s.addText(caption, { x, y: y + boxH + 0.08, w: boxW, h: 0.26,
      fontSize: 9.5, italic: true, align: "center",
      color: dark ? THEME.colors.accent5 : THEME.colors.dk2,
      isTextBox: true, margin: 0, objectName: `cap-${key}` });
  }
}
let curSection = "Overview";

// ============================================================ 01 title
pres.addSection({ title: "Overview" });
{
  pageNo = 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
  s.addText("BACHELOR OF TECHNOLOGY PROJECT (BTP)", { x: 0.9, y: 0.95, w: 11,
    h: 0.3, fontSize: 11, bold: true, color: THEME.colors.accent5,
    charSpacing: 2.2, isTextBox: true, margin: 0 });
  s.addText("Using reinforcement-learning agents as behavioural probes to find the design features that make a game compulsive",
    { x: 0.9, y: 1.45, w: 10.8, h: 1.5, fontSize: 30, bold: true,
      color: "FFFFFF", lineSpacing: 40, isTextBox: true, margin: 0 });
  const g = [["FLAPPY BIRD", "replicated a paper, then broke it open", THEME.colors.accent3],
             ["HILL CLIMB RACING", "a control, now paused", THEME.colors.accent4],
             ["SUPER MARIO BROS", "where the literature's claims live", THEME.colors.accent1]];
  const thumbs = ["flappy", "hcr3", "mario2"];
  g.forEach((p, i) => {
    const x = 0.9 + i * 3.95;
    shot(s, thumbs[i], x, 3.1, 3.6, 1.35, null, true);
    s.addShape(pres.ShapeType.rect, { x, y: 4.62, w: 0.5, h: 0.09,
      fill: { color: p[2] }, objectName: `tick${i}` });
    s.addText(p[0], { x, y: 4.82, w: 3.7, h: 0.3, fontSize: 13, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(p[1], { x, y: 5.14, w: 3.6, h: 0.5, fontSize: 11,
      color: THEME.colors.accent5, lineSpacing: 14, isTextBox: true, margin: 0 });
  });
  s.addText("PRESENTERS", { x: 0.9, y: 5.85, w: 5, h: 0.26, fontSize: 10,
    bold: true, color: THEME.colors.accent5, charSpacing: 1.8,
    isTextBox: true, margin: 0 });
  s.addText([
    { text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10482", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 6.16, w: 5.5, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText([
    { text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10674", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 6.5, w: 5.5, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText("DEPARTMENT", { x: 7.3, y: 5.85, w: 5, h: 0.26, fontSize: 10,
    bold: true, color: THEME.colors.accent5, charSpacing: 1.8,
    isTextBox: true, margin: 0 });
  s.addText("Department of Electrical Engineering", { x: 7.3, y: 6.16, w: 5.4,
    h: 0.3, fontSize: 13, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Mid-term progress review", { x: 7.3, y: 6.5, w: 5.4, h: 0.3,
    fontSize: 13, color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, 1);
}

// ============================================================ 02 motivation
{
  const s = slide("Introduction and motivation",
    "Which design features make a game compulsive?",
    "A question usually answered with human playtests, asked here with an agent",
    THEME.colors.accent1);
  s.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 1.9, w: 11.8, h: 0.95,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "prob" });
  s.addText([
    { text: "Problem.  ", options: { bold: true, color: "FFFFFF" } },
    { text: "Measuring what makes a game compulsive normally needs recruited players and self-reported emotion. That is slow, expensive, and the labels are noisy. An agent can play thousands of variants of a game, but only if we can read something meaningful out of how it plays.",
      options: { color: THEME.colors.accent5 } },
  ], { x: 1.3, y: 2.05, w: 11, h: 0.68, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });

  s.addText("CORE OBJECTIVES", { x: 0.9, y: 3.08, w: 6, h: 0.28, fontSize: 10,
    bold: true, color: THEME.colors.accent1, charSpacing: 1.8,
    isTextBox: true, margin: 0 });
  const obj = [
    ["Instrument a game", "Expose its design levers one at a time, and record per-frame risk, payout and hazard telemetry the game does not normally emit.", THEME.colors.accent2],
    ["Train a player", "Imitation and reinforcement learning, so the agent adapts to each build the way a returning human would rather than at fixed skill.", THEME.colors.accent3],
    ["Attribute the result", "Score the behaviour, then establish which design lever moved it, and whether the measurement can be trusted at all.", THEME.colors.accent4],
  ];
  obj.forEach((o, i) => numRow(s, i + 1, 0.9, 3.42 + i * 1.08, 11.8, 0.95,
    o[0], o[1], o[2], { titleW: 2.7 }));
  s.addText("Scope: an agent has no craving. We measure the structure of the risk-and-reward stream a build produces.",
    { x: 0.9, y: 6.72, w: 11.8, h: 0.3, fontSize: 11, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ============================================================ 03 approach
{
  const s = slide("Approach", "The agent is the instrument, not the result",
    "Three stages, repeated for every game we move to", THEME.colors.accent2);
  const cols = [
    ["Build", "A simulator whose levers (gap size, difficulty ramp, payout schedule, loss penalty) can be set one at a time, so a change in behaviour is attributable.", THEME.colors.accent2],
    ["Train", "PPO and A2C written from scratch, behavioural cloning, GAIL with a learned discriminator, and intrinsic curiosity. One trainer, three games.", THEME.colors.accent3],
    ["Read", "Risk-taking, payout variance, hazard structure and spatial death. Then the question that turned out to matter most: does this number mean anything?", THEME.colors.accent4],
  ];
  cols.forEach((c, i) => card(s, 0.9 + i * 4.0, 1.95, 3.8, 2.1, c[0], c[1], c[2],
    { size: 12, headSize: 16 }));

  s.addText("ONE PIPELINE, THREE GAMES", { x: 0.9, y: 4.35, w: 6, h: 0.28,
    fontSize: 10, bold: true, color: THEME.colors.accent2, charSpacing: 1.8,
    isTextBox: true, margin: 0 });
  s.addText("The shared trainer takes an environment factory and the two widths, so Super Mario trains through the same PPO, behavioural-cloning, GAIL and curiosity loop at 12 inputs and 7 actions while Flappy Bird keeps running at 8 and 2. Hill Climb Racing uses the same engagement metrics without modification, because all three wrappers emit the same per-step fields.",
    { x: 0.9, y: 4.7, w: 11.8, h: 1.0, fontSize: 12.5, color: THEME.colors.dk2,
      lineSpacing: 18, isTextBox: true, margin: 0 });
  s.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 5.85, w: 11.8, h: 0.85,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "ded" });
  s.addText([
    { text: "What the project turned out to be about.  ", options: { bold: true, color: "FFFFFF" } },
    { text: "Most of the work is establishing when a measurement means anything, and most candidate measurements turn out not to.",
      options: { color: THEME.colors.accent5 } },
  ], { x: 1.3, y: 6.0, w: 11, h: 0.6, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
}

// ============================================================ 04 flappy
pres.addSection({ title: "Flappy Bird" });
curSection = "Flappy Bird";
{
  const s = slide("Game one · Flappy Bird",
    "Replicating a paper, and what the replication showed",
    "Gharbi, Elaachak and Fennan, JATIT 102(15), 2024",
    THEME.colors.accent3);
  const faults = [
    ["The clip range", "The paper's epsilon = 0.7 collapses three times per run. It wins only on peak reward, the statistic its sweeps are scored on, so every value it selects was chosen by a measure blind to the collapse.", THEME.colors.accent1],
    ["The similarity scores", "Scores of 65 to 98 look strong until a random floor is computed. The real matched-versus-mismatched gap is 0.18 points on a 0 to 100 scale.", THEME.colors.accent2],
    ["Imitation itself", "The clone beats the human it copies. Cloning inherits the strategy and discards the mistimed taps, so any claim that an agent imitates a player has to account for it being better.", THEME.colors.accent6],
  ];
  faults.forEach((f, i) => numRow(s, i + 1, 0.9, 1.95 + i * 1.12, 8.45, 1.0,
    f[0], f[1], f[2], { titleW: 2.35, size: 10.5 }));
  shot(s, "flappy", 9.6, 1.95, 3.1, 2.1, null);
  shot(s, "flappy2", 9.6, 4.45, 3.1, 1.6, null);
  s.addText("At a matched 500k-step budget:  BC+PPO 156.4  ·  GAIL 112.2  ·  PPO alone 7.9  ·  A2C 0.0",
    { x: 0.9, y: 5.45, w: 8.45, h: 0.32, fontSize: 12.5, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText("The demonstration, not the hyper-parameter tuning, is what makes this task learnable. Flappy Bird is complete and written up as a 13-page report.",
    { x: 0.9, y: 5.85, w: 8.45, h: 0.6, fontSize: 11.5, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 05 hill climb
pres.addSection({ title: "Hill Climb Racing" });
curSection = "Hill Climb Racing";
{
  const s = slide("Game two · Hill Climb Racing",
    "A control game, and why we moved on",
    "To tell a property of the method from a property of Flappy Bird",
    THEME.colors.accent4, true);
  const rows = [
    ["What it settled", "Three scripted driving styles separate at 97.2 per cent on eleven behavioural features, where Flappy Bird's styles never did. The imitation failure there was mostly the measure, not the objective.", THEME.colors.accent4],
    ["What it cost", "Two design levers turned out to be wired to nothing: motor torque behind four stacked faults, and fuel shipping a burn rate of zero. Both were found by an identical-output signature; neither raised an error.", THEME.colors.accent6],
    ["Why Mario next", "The most studied environment in player-experience research, its health buffer is the game's own rather than one we invented, and the NES exposes the RAM that per-frame hazard measurement needs.", THEME.colors.accent1],
  ];
  rows.forEach((r, i) => numRow(s, i + 1, 0.9, 1.95 + i * 1.3, 8.45, 1.15,
    r[0], r[1], r[2], { titleW: 2.35, dark: true, size: 10.5 }));
  shot(s, "hcr2", 9.6, 1.95, 3.1, 1.75, null, true);
  shot(s, "hcr", 9.6, 4.15, 3.1, 1.65, null, true);
  s.addText("Hill Climb Racing is paused, not abandoned. Its separability result stands and is written up.",
    { x: 0.9, y: 6.1, w: 11.8, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
}

// ============================================================ 06 mario build
pres.addSection({ title: "Super Mario Bros" });
curSection = "Super Mario Bros";
{
  const s = slide("Game three · Super Mario Bros",
    "What the environment gives, and what we had to add",
    "It returns pixels; every measurement we need is in RAM",
    THEME.colors.accent2);
  const rows = [
    ["12-input flat observation", "Reuses the existing MLP trainer rather than standing up a second, pixel-based pipeline", THEME.colors.accent2],
    ["Per-frame enemy margin", "Coordinates at 0x006E, 0x0087 and 0x00CF. The package reports enemy types but no positions, and without positions there is no near-miss and no hazard density", THEME.colors.accent1],
    ["Power-up pinning", "Status at 0x0756, so the health buffer becomes a treatment rather than a consequence of skill", THEME.colors.accent3],
    ["Tile map and death cause", "Floor rows give gap count and width; falling versus contact separates pit deaths from enemy deaths", THEME.colors.accent4],
  ];
  rows.forEach((r, i) => {
    const y = 1.95 + i * 1.0;
    s.addShape(pres.ShapeType.roundRect, { x: 0.9, y, w: 8.45, h: 0.86,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `ms${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.18, y: y + 0.29, w: 0.28, h: 0.28,
      fill: { color: r[2] }, objectName: `md${i}` });
    s.addText(r[0], { x: 1.6, y: y + 0.1, w: 2.7, h: 0.66, fontSize: 12,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 4.45, y: y + 0.08, w: 4.75, h: 0.7, fontSize: 10,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 13,
      isTextBox: true, margin: 0 });
  });
  shot(s, "mario", 9.6, 1.95, 3.1, 2.3, null);
  shot(s, "mario2", 9.6, 4.65, 3.1, 1.35, null);
  s.addText("Reading RAM rather than pixels is what makes the rest possible: the two instruments that survived scoring on all three games both need a per-frame distance to the nearest lethal thing that no game's own interface provides.",
    { x: 0.9, y: 6.1, w: 8.45, h: 0.6, fontSize: 10.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 07 risk
{
  const s = slide("Principal result", "A buffered Mario takes more risk",
    "One policy, evaluated with each power-up state pinned, matched on position in the level",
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
  s.addTable(tbl, { x: 0.9, y: 1.95, w: 7.0, colW: [2.2, 1.1, 1.2, 1.2, 1.3],
    rowH: 0.46, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "risktable" });
  card(s, 8.35, 1.95, 4.35, 1.9, "The effect",
    "At matched positions super Mario flies 5.2 px closer to the nearest enemy (t = -4.95) and triples its near-miss rate (t = +2.43).",
    THEME.colors.accent1, { size: 12 });
  // The measurement this slide rests on is a distance between two sprites, so
  // the frame showing exactly that is worth more here than any decoration.
  shot(s, "mario2", 8.35, 4.0, 4.35, 1.85, null);

  card(s, 0.9, 3.75, 3.55, 2.1, "It replicates",
    "The same sign came out of a shield we added to Flappy Bird (t = -3.21). Getting it from a commercial game's own mechanic is the stronger version: we did not design the mechanic.",
    THEME.colors.accent4, { size: 10.5 });
  card(s, 4.65, 3.75, 3.55, 2.1, "Two corrections",
    "Velocity goes down (t = -2.07), so the buffer buys proximity, not speed. Fire Mario is excluded: its wider margin is hazards shot, not avoided.",
    THEME.colors.accent6, { size: 10.5 });
  s.addText("A reinforcement learner has no loss aversion. The buffer lowers the expected cost of contact, so flying closer is arithmetic. What this establishes is that the mechanic creates the gradient.",
    { x: 0.9, y: 6.0, w: 7.3, h: 0.7, fontSize: 11, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 08 affect
{
  const s = slide("Player experience model", "Applying a published affect model",
    "Pedersen, Togelius and Yannakakis fitted models to 480 sessions of reported emotion",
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
  s.addTable(tbl, { x: 0.9, y: 1.95, w: 6.9, colW: [2.1, 1.5, 3.3],
    rowH: 0.44, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "modeltable" });
  card(s, 8.25, 1.95, 4.45, 1.9, "The ranking",
    "Six levels, their four features z-scored with the reported signs. World 1-1 least frustrating and 6-1 most, the order a player would expect, and 1-1 is the only level our agent completes.",
    THEME.colors.accent3, { size: 11.5 });

  s.addText("Their central claim does not reproduce, and the reason is ours rather than theirs",
    { x: 0.9, y: 4.15, w: 11.8, h: 0.34, fontSize: 15, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "No measured design feature predicts the ranking. But the design is recovered by playing: our geometry sample runs from 115 columns on World 2-1 down to 28 on 6-1, so ", options: { color: THEME.colors.dk2 } },
    { text: "the levels where frustration is highest are the ones whose design we measured worst. ", options: { color: C.text1, bold: true } },
    { text: "Gap-placement entropy is unusable too: identically zero, because shipped levels have one or two gaps where their generator placed many. This is a null from weak instrumentation, not evidence against them.", options: { color: THEME.colors.dk2 } },
  ], { x: 0.9, y: 4.58, w: 11.8, h: 1.15, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
  s.addText("Consequence: a stronger agent is now the binding constraint on this question, not a refinement of it.",
    { x: 0.9, y: 5.95, w: 11.8, h: 0.32, fontSize: 12, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ============================================================ 09 hazard
{
  const s = slide("Spatial hazard", "Every level has a wall",
    "Probability of dying in a 128 px bin, given the bin was reached",
    THEME.colors.accent1);
  const bars = [
    ["5-1", 0.933, "100%", 1792], ["3-1", 0.786, "67%", 2048],
    ["4-1", 0.720, "79%", 1280], ["2-1", 0.675, "81%", 1408],
    ["6-1", 0.625, "74%", 896], ["1-1", 0.520, "69%", 1408],
  ];
  s.addText("Peak hazard", { x: 0.9, y: 1.95, w: 2.4, h: 0.3, fontSize: 11,
    bold: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  s.addText("peak at", { x: 9.3, y: 1.95, w: 1.5, h: 0.3, fontSize: 10,
    bold: true, color: THEME.colors.dk2, align: "center", isTextBox: true,
    margin: 0 });
  s.addText("Worst two bins\n(% of all death)", { x: 11.2, y: 1.82, w: 1.5,
    h: 0.46, fontSize: 10, bold: true, color: THEME.colors.dk2,
    align: "right", isTextBox: true, margin: 0 });
  bars.forEach((b, i) => {
    const y = 2.42 + i * 0.5;
    s.addText(b[0], { x: 0.9, y, w: 0.7, h: 0.4, fontSize: 13, bold: true,
      color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addShape(pres.ShapeType.rect, { x: 1.65, y: y + 0.08, w: 6.65, h: 0.24,
      fill: { color: "E4E2E9" }, objectName: `bg${i}` });
    s.addShape(pres.ShapeType.rect, { x: 1.65, y: y + 0.08, w: 6.65 * b[1],
      h: 0.24, fill: { color: i === 0 ? THEME.colors.accent1 : THEME.colors.accent2 },
      objectName: `bar${i}` });
    s.addText(b[1].toFixed(3), { x: 8.4, y, w: 0.8, h: 0.4, fontSize: 12,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(`x = ${b[3]}`, { x: 9.3, y, w: 1.5, h: 0.4, fontSize: 11,
      color: THEME.colors.dk2, align: "center", valign: "middle",
      isTextBox: true, margin: 0 });
    s.addText(b[2], { x: 11.0, y, w: 1.7, h: 0.4, fontSize: 13, bold: true,
      color: C.text1, align: "right", valign: "middle", isTextBox: true,
      margin: 0 });
  });
  s.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 5.6, w: 11.8, h: 1.1,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "wallbox" });
  s.addText([
    { text: "A difficulty curve and a difficulty wall are different design objects. ", options: { color: "FFFFFF", bold: true } },
    { text: "World 1-1 and 5-1 have similar overall death rates, 0.82 and 1.00, and completely different shapes: 1-1 spreads its deaths across two pits, 5-1 puts 14 of 15 runs at one place. Only the spatial form separates them, and the scalar death rate hid it.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.3, y: 5.78, w: 11, h: 0.8, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
}

// ============================================================ 10 architecture
pres.addSection({ title: "Agent architecture" });
curSection = "Agent architecture";
{
  const s = slide("Agent architecture", "Four agent paradigms, built",
    "Three as specified; one replaced, with the reason stated",
    THEME.colors.accent2);
  const items = [
    ["Goal-conditioned personalities", "Reward becomes a weighted sum over seven named components. Five weight vectors on identical physics; one trajectory replayed under three returns 9.26, 1.83 and -7.54.", THEME.colors.accent2, "BUILT"],
    ["Adversarial director", "A reinforcement-learned Bowser is not buildable: castle stages only, ROM-coded behaviour, spawn logic not addressable. A director over the conditions we do control is the same idea one level up.", THEME.colors.accent1, "REPLACED"],
    ["Playstyle analyst", "Telemetry to a described profile, every claim carrying the statistic behind it. Local deterministic renderer by default; an external model is an explicit opt-in.", THEME.colors.accent3, "BUILT"],
    ["Hierarchical options", "Gap-jump, enemy-stomp and advance, each a reward vector plus a termination rule read from the tile map and the RAM enemy margin.", THEME.colors.accent4, "BUILT"],
  ];
  items.forEach((it, i) => {
    const y = 1.95 + i * 1.14;
    s.addShape(pres.ShapeType.roundRect, { x: 0.9, y, w: 11.8, h: 1.0,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `a${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.18, y: y + 0.36, w: 0.28, h: 0.28,
      fill: { color: it[2] }, objectName: `ad${i}` });
    s.addText(it[0], { x: 1.6, y: y + 0.1, w: 3.1, h: 0.52, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(it[3], { x: 1.6, y: y + 0.6, w: 3.1, h: 0.3, fontSize: 9.5,
      bold: true, color: it[2], charSpacing: 1.2, isTextBox: true, margin: 0 });
    s.addText(it[1], { x: 4.95, y: y + 0.08, w: 7.6, h: 0.84, fontSize: 11,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("The analyst was pointed at the small and super conditions with no knowledge of the risk experiment, and ranked hazard proximity first, recovering that finding from telemetry alone.",
    { x: 0.9, y: 6.55, w: 11.8, h: 0.3, fontSize: 11, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ============================================================ 11 arch results
{
  const s = slide("Agent architecture", "What the four produced",
    "Two clean positives, two bounded negatives, reported as they came out",
    THEME.colors.accent4);
  s.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 1.95, w: 11.8, h: 1.3,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "dirbox" });
  s.addText("The director rediscovers the buffer", { x: 1.3, y: 2.1, w: 11,
    h: 0.32, fontSize: 15, bold: true, color: "FFFFFF", isTextBox: true,
    margin: 0 });
  s.addText([
    { text: "Given twelve conditions and no knowledge of the risk result, it removed the power-up rather than choosing a harder level. ", options: { color: THEME.colors.accent5 } },
    { text: "Every unbuffered condition outranks every buffered one, with no overlap", options: { color: "FFFFFF", bold: true } },
    { text: ", so the buffer dominates level selection as a difficulty lever.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.3, y: 2.48, w: 11, h: 0.68, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });

  card(s, 0.9, 3.45, 5.75, 1.8, "Reward vectors cannot create skill",
    "Two of five personalities separate perfectly; three collapse into one. The hunter carries a kill weight of +4.0 and the speedrunner -0.5, yet their kill rates are 0.636 and 0.651. Stomping is never learned, so the term never fires.",
    THEME.colors.accent1, { size: 11 });
  card(s, 6.95, 3.45, 5.75, 1.8, "Options do not earn their complexity",
    "The scripted chooser reaches 892 px against a flat policy's 840 at a matched budget, t = +0.60, no difference. Choosing options coherently does beat choosing them at random, t = +2.06.",
    THEME.colors.accent6, { size: 11 });

  s.addText("A reward vector can redirect competence the policy already has; it cannot summon competence it lacks.",
    { x: 0.9, y: 5.45, w: 11.8, h: 0.32, fontSize: 13, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText("The personalities first scored 80 per cent, not 60: a coin counter that was secretly counting progress milestones separated three identical policies on a progress difference. The symptom was a collector collecting less than a speedrunner.",
    { x: 0.9, y: 5.85, w: 11.8, h: 0.6, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 12-13 real player
// Numbers come straight from results/tables/pinto_comparison.json, written by
// scripts/pinto_compare.py, so the slides cannot drift from the report.
const PC = JSON.parse(require("fs").readFileSync(
  path.join(__dirname, "..", "results", "tables", "pinto_comparison.json"), "utf8"));
const L3 = ["1-1", "2-1", "4-1"];
const STY = ["standard", "cautious", "collector"];
const fmt = (v, d) => v.toFixed(d);
// A range across the three levels, written "a to b" (no dashes in this deck).
const span = (vals, d) => {
  const v = vals.filter((x) => x !== null && x !== undefined);
  const lo = Math.min(...v), hi = Math.max(...v);
  return fmt(lo, d) === fmt(hi, d) ? fmt(lo, d) : `${fmt(lo, d)} to ${fmt(hi, d)}`;
};
const PD = PC.human_decisions;
const endedOnDeath = PD.sessions.filter((x) => x.ended_on === "fail").length;
const PINTO_TAKEAWAY_1 = [
  { text: "Our agents are novices next to a real player. ", options: { color: "FFFFFF", bold: true } },
  { text: "The human cleared every attempt on these levels; no agent life reached the flag. The agents rush ahead and tap jump three to four times a second, while the human moves steadily, holds run and keeps clear of enemies. Design results from our agents describe how a design treats a weak player.",
    options: { color: THEME.colors.accent5 } },
];
const PINTO_STATS = (D, P) => [
  [`${Math.round(100 * D.after_fail.retry)}%`,
    "of deaths were followed by another try at the same level", THEME.colors.accent4],
  [`${Math.round(100 * D.after_near_best_fail.retry)}% vs ${Math.round(100 * D.after_other_fail.retry)}%`,
    "retried after dying close to their best, against after other deaths: no sign of chasing",
    THEME.colors.accent2],
  [`${Math.round(D.gap_after_fail_s.median)} s`,
    `median time from a death to the next attempt; our model assumes ${Math.round(P.model_gap_s.p10)} to ${Math.round(P.model_gap_s.p90)} s`,
    THEME.colors.accent1],
];
const PINTO_TAKEAWAY_2 = [
  { text: `${endedOnDeath} of ${PD.sessions.length} sessions ended right after a death, and one level took ${PD.fail_streaks_before_clear.max} deaths in a row to clear. `,
    options: { color: C.text1, bold: true } },
  { text: "The recorded gap includes the game's own death and restart sequence, so it is an upper bound on decision time. One expert calibrates nothing on its own, but it shows that the restart timing our model assumes has to be measured, not guessed. That is the pilot study's first job.",
    options: { color: THEME.colors.dk2 } },
];
pres.addSection({ title: "A real player" });
curSection = "A real player";
{
  const s = slide("Validation · a real player", "Our agents against a real human player",
    "Pinto dataset: one expert, 280 level attempts on the original NES game, every frame and button logged",
    THEME.colors.accent2);
  const H = PC.human_gameplay, A = PC.agent_gameplay;
  const hClear = L3.reduce((n, l) => n + H[l].clears, 0), hAtt = L3.reduce((n, l) => n + H[l].attempts, 0);
  // Seconds to first reach x = 600: whole-level speed is not comparable,
  // because the human takes 1-1's underground pipe and the agents die early.
  const row = (name, key, g, clears, att) => [name, `${clears} of ${att}`,
    span(L3.map((l) => PC.pace_to_600px[`${key}/${l}`].median_s), 1),
    span(L3.map((l) => g(l).jumps_per_s), 1),
    span(L3.map((l) => g(l).near_miss_per_s), 2)];
  const rows = [["", "Attempts\ncleared", "Seconds to\nfirst 600 px", "Jumps\nper second", "Near misses\nper second"],
    row("human", "human", (l) => H[l], hClear, hAtt)];
  STY.forEach((st) => rows.push(row(`${st} agent`, st, (l) => A[`${st}/${l}`],
    L3.reduce((n, l) => n + A[`${st}/${l}`].clears, 0),
    L3.reduce((n, l) => n + A[`${st}/${l}`].attempts, 0))));
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({ text: cell, options: {
    bold: ri === 0 || ri === 1, fontSize: 11.5,
    color: ri === 0 ? THEME.colors.dk2 : (ri === 1 ? THEME.colors.accent2 : C.text1),
    align: ci === 0 ? "left" : "center", valign: "middle" } })));
  s.addTable(tbl, { x: 0.9, y: 1.95, w: 6.4, colW: [1.75, 1.0, 1.25, 1.1, 1.3], rowH: 0.5,
    border: { type: "solid", color: "D9D7DE", pt: 0.5 }, fill: { color: "FFFFFF" },
    objectName: "pintotable" });
  s.addText("On World 1-1, 2-1 and 4-1, the three levels both played", { x: 0.9, y: 4.6,
    w: 6.4, h: 0.3, fontSize: 10, italic: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });

  const BT = ["right", "B", "A", "left", "nothing"];
  const BL = ["right", "run (B)", "jump (A)", "left", "nothing"];
  const data = [{ name: "human", labels: BL, values: BT.map((b) => +(100 * H.all.buttons[b]).toFixed(1)) }]
    .concat(STY.map((st) => ({ name: `${st} agent`, labels: BL,
      values: BT.map((b) => +(100 * A[`${st}/all`].buttons[b]).toFixed(1)) })));
  s.addChart(pres.charts.BAR, data, { x: 7.6, y: 1.85, w: 5.1, h: 3.3, barDir: "col",
    barGrouping: "clustered", barGapWidthPct: 60,
    chartColors: [THEME.colors.accent2, THEME.colors.accent1, THEME.colors.accent4, THEME.colors.accent6],
    showTitle: true, title: "Share of play time each button is held (%)", titleFontSize: 11,
    titleColor: THEME.colors.dk2, titleFontFace: "+mn-lt",
    showLegend: true, legendPos: "b", legendFontSize: 9, legendFontFace: "+mn-lt",
    catAxisLabelColor: THEME.colors.dk2, valAxisLabelColor: THEME.colors.dk2,
    catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelFontFace: "+mn-lt", valAxisMaxVal: 100,
    valGridLine: { color: "E4E2E9", size: 0.5 }, catGridLine: { style: "none" },
    objectName: "buttonchart" });

  s.addShape(pres.ShapeType.roundRect, { x: 0.9, y: 5.35, w: 11.8, h: 1.25,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "pintobox" });
  s.addText(PINTO_TAKEAWAY_1, { x: 1.3, y: 5.47, w: 11, h: 1.0, fontSize: 12.5,
    lineSpacing: 17, isTextBox: true, margin: 0, valign: "middle" });
}
{
  const s = slide("Validation · a real player", "What one real player says about decisions",
    "The half of our player model that is assumed: when to try again, and how fast",
    THEME.colors.accent4);
  const D = PC.human_decisions;
  const stats = PINTO_STATS(D, PC);
  stats.forEach((st, i) => {
    const x = 0.9 + i * 2.75;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.95, w: 2.55, h: 1.75, rectRadius: 0.04,
      fill: { color: "FFFFFF" }, line: { color: THEME.colors.accent5, width: 0.5 },
      objectName: `pstat${i}` });
    s.addText(st[0], { x: x + 0.2, y: 2.05, w: 2.15, h: 0.8, fontSize: 24, bold: true,
      color: st[2], isTextBox: true, margin: 0, valign: "middle" });
    s.addText(st[1], { x: x + 0.2, y: 2.85, w: 2.15, h: 0.8, fontSize: 10.5,
      color: THEME.colors.dk2, lineSpacing: 13, isTextBox: true, margin: 0, valign: "top" });
  });
  const worlds = [1, 2, 3, 4, 5, 6, 7, 8];
  const per = D.per_level;
  const sumW = (w, k) => [1, 2, 3, 4].reduce((n, l) => n + ((per[`${w}-${l}`] || {})[k] || 0), 0);
  const cleared = worlds.map((w) => sumW(w, "clears"));
  const died = worlds.map((w) => sumW(w, "attempts") - sumW(w, "clears"));
  s.addChart(pres.charts.BAR, [
    { name: "cleared", labels: worlds.map((w) => `World ${w}`), values: cleared },
    { name: "died", labels: worlds.map((w) => `World ${w}`), values: died }],
    { x: 9.2, y: 1.85, w: 3.5, h: 4.0, barDir: "bar",
      barGrouping: "stacked", barGapWidthPct: 45,
      chartColors: [THEME.colors.accent4, THEME.colors.accent1],
      showTitle: true, title: "Attempts per world", titleFontSize: 11,
      titleColor: THEME.colors.dk2, titleFontFace: "+mn-lt",
      showLegend: true, legendPos: "b", legendFontSize: 9, legendFontFace: "+mn-lt",
      catAxisLabelColor: THEME.colors.dk2, valAxisLabelColor: THEME.colors.dk2,
      catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, catAxisLabelFontFace: "+mn-lt",
      valAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
      valGridLine: { color: "E4E2E9", size: 0.5 }, catGridLine: { style: "none" },
      objectName: "worldchart" });
  s.addText(PINTO_TAKEAWAY_2, { x: 0.9, y: 4.05, w: 8.0, h: 1.9, fontSize: 13,
    lineSpacing: 17, isTextBox: true, margin: 0, valign: "top" });
}

// ============================================================ 14 evolution
pres.addSection({ title: "Method" });
curSection = "Method";
{
  const s = slide("Method evolution", "How the measurement was repaired",
    "Each step was forced by a number that turned out to mean nothing",
    THEME.colors.accent6, true);
  const steps = [
    ["Raw similarity", "the paper's baseline", "Ten metrics, scores of 65 to 98, no floor to compare them against", THEME.colors.accent5],
    ["Null band", "ours", "Random floor and self-similarity ceiling; the real gap is 0.18 points", THEME.colors.accent2],
    ["Engagement index", "ours", "Eight z-scored behavioural channels with signed weights from the literature", THEME.colors.accent3],
    ["Near-miss repair", "ours", "Minimum clearance across the traversal, as a fraction of the fatal margin", THEME.colors.accent6],
    ["Per-frame hazard margin", "RAM", "Distance to the nearest lethal thing; the one metric that travels across games", THEME.colors.accent4],
    ["Published affect model", "Pedersen et al.", "Frustration at 88.66 per cent, the first instrument here validated against people", THEME.colors.accent1],
  ];
  steps.forEach((st, i) => {
    const y = 1.95 + i * 0.79;
    s.addShape(pres.ShapeType.ellipse, { x: 0.9, y: y + 0.12, w: 0.4, h: 0.4,
      fill: { color: st[3] }, objectName: `ev${i}` });
    s.addText(String(i + 1), { x: 0.9, y: y + 0.12, w: 0.4, h: 0.4,
      fontSize: 14, bold: true, color: i === 0 ? "1B1A1F" : "FFFFFF",
      align: "center", valign: "middle", isTextBox: true, margin: 0 });
    s.addText(st[0], { x: 1.48, y: y + 0.06, w: 3.1, h: 0.3, fontSize: 13,
      bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(st[1], { x: 1.48, y: y + 0.36, w: 3.1, h: 0.26, fontSize: 9.5,
      color: st[3], charSpacing: 1, isTextBox: true, margin: 0 });
    s.addText(st[2], { x: 4.9, y: y + 0.1, w: 7.8, h: 0.5, fontSize: 11.5,
      color: THEME.colors.accent5, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("Six measurement faults sit behind this list, and not one of them raised an error.",
    { x: 0.9, y: 6.7, w: 11.8, h: 0.3, fontSize: 10.5, italic: true,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
}

// ============================================================ 13 roadmap
pres.addSection({ title: "Plan" });
curSection = "Plan";
{
  const s = slide("Future directions", "Research goals and roadmap",
    "Super Mario Bros is the single game from here to the end of term",
    THEME.colors.accent2);
  const ms = [
    ["MILESTONE 1", "A stronger Mario agent", "The binding constraint on three separate results. Design features are recovered by traversal, the kill-conditioned personalities fail because stomping is never learned, and the option layer has nothing to decompose while the agent dies in the first corridor.", THEME.colors.accent1],
    ["MILESTONE 2", "Kill attribution", "Unlocks the challenge and fun models, lets the fire condition be analysed instead of discarded, and makes the hunter objective measurable rather than merely stated.", THEME.colors.accent3],
    ["MILESTONE 3", "Replication and scale", "More training seeds, curiosity at length with intrinsic reward logged against position, and a learned meta-controller, on a stage whose sub-problems actually separate.", THEME.colors.accent4],
  ];
  ms.forEach((m, i) => {
    const y = 1.95 + i * 1.5;
    s.addShape(pres.ShapeType.roundRect, { x: 0.9, y, w: 11.8, h: 1.34,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `m${i}` });
    s.addText(m[0], { x: 1.25, y: y + 0.18, w: 3.2, h: 0.28, fontSize: 10,
      bold: true, color: m[3], charSpacing: 1.6, isTextBox: true, margin: 0 });
    s.addText(m[1], { x: 1.25, y: y + 0.5, w: 3.3, h: 0.6, fontSize: 15,
      bold: true, color: C.text1, isTextBox: true, margin: 0 });
    s.addText(m[2], { x: 4.95, y: y + 0.16, w: 7.55, h: 1.02, fontSize: 11.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 15,
      isTextBox: true, margin: 0 });
  });
  s.addText("Flappy Bird is complete at 13 pages and Super Mario at 14. Hill Climb Racing stays paused.",
    { x: 0.9, y: 6.55, w: 11.8, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ============================================================ 14 summary
{
  const s = slide("Summary", "Key contributions",
    "Where the project stands at the mid-term review", THEME.colors.accent4);
  const items = [
    ["Replicated the paper, and found what it could not see", "A clip range that collapses, similarity scores with no floor, and a clone that beats its demonstrator.", THEME.colors.accent3],
    ["Built an engagement index and a null-band protocol", "Then repaired a channel reading 0.001 on every build while carrying the index's heaviest weight.", THEME.colors.accent2],
    ["Extended to a second and third game", "97.2 per cent style separability in Hill Climb, two dead levers found, and a RAM-based Super Mario probe.", THEME.colors.accent6],
    ["Showed the power-up buffer shifts risk", "5.2 px closer at t = -4.95, replicated independently by an adversarial director that was never told about it.", THEME.colors.accent1],
    ["Built four agent paradigms and reported them straight", "Two clean positives and two bounded negatives, including a hierarchy that does not beat a flat policy.", THEME.colors.accent4],
  ];
  items.forEach((it, i) => numRow(s, i + 1, 0.9, 1.95 + i * 0.94, 11.8, 0.82,
    it[0], it[1], it[2], { titleW: 4.5, size: 10.5 }));
  s.addText("Three reports, fourteen, thirteen and four pages. Every table in them is reproducible from the scripts.",
    { x: 0.9, y: 6.66, w: 11.8, h: 0.3, fontSize: 11, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ============================================================ 15 questions
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Plan" });
  s.addText("QUESTIONS AND FEEDBACK", { x: 0.9, y: 1.9, w: 11.5, h: 0.34,
    fontSize: 11, bold: true, color: THEME.colors.accent5, charSpacing: 2.2,
    isTextBox: true, margin: 0 });
  s.addText("Thank you", { x: 0.9, y: 2.35, w: 11.5, h: 1.0, fontSize: 50,
    bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Most of the work is establishing when a measurement means anything, and most candidate measurements turn out not to.",
    { x: 0.9, y: 3.5, w: 9.5, h: 0.6, fontSize: 15,
      color: THEME.colors.accent1, lineSpacing: 22, isTextBox: true, margin: 0 });
  ["E52521", "049CD8", "FBD000", "43B047"].forEach((col, i) => {
    s.addShape(pres.ShapeType.rect, { x: 0.9 + i * 0.62, y: 4.4, w: 0.44,
      h: 0.14, fill: { color: col }, objectName: `tk${i}` });
  });
  s.addText("PRESENTERS", { x: 0.9, y: 5.85, w: 5, h: 0.26, fontSize: 10,
    bold: true, color: THEME.colors.accent5, charSpacing: 1.8,
    isTextBox: true, margin: 0 });
  s.addText([
    { text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10482        ", options: { color: THEME.colors.accent5 } },
    { text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10674", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 5.26, w: 11, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText("Department of Electrical Engineering", { x: 0.9, y: 5.68, w: 11,
    h: 0.3, fontSize: 12, color: THEME.colors.accent5, isTextBox: true,
    margin: 0 });
  page(s, pageNo);
}

const out = path.join(__dirname, "BTP_progress_17.pptx");
pres.writeFile({ fileName: out })
  .then(() => applyTheme(out, THEME))
  .then(() => console.log("wrote " + out + "  slides=" + pageNo))
  .catch((e) => { console.error("FAILED:", e); process.exit(1); });
