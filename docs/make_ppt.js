// Builds docs/BTP_progress.pptx -- the mid-term progress deck.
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
const TOTAL = 21;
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
  s.addText("B.TECH PROJECT  ·  MID-TERM PROGRESS", { x: 0.9, y: 0.85, w: 9,
    h: 0.3, fontSize: 11, color: THEME.colors.accent5, charSpacing: 2.2,
    isTextBox: true, margin: 0 });
  s.addText("AGENTS AS", { x: 0.9, y: 1.3, w: 8, h: 0.78, fontSize: 46,
    bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("BEHAVIOURAL PROBES", { x: 0.9, y: 2.0, w: 11, h: 0.78,
    fontSize: 46, bold: true, color: THEME.colors.accent1, isTextBox: true,
    margin: 0 });
  s.addText("Training agents to play games, then reading their behaviour to find the design features that make a game compulsive",
    { x: 0.9, y: 2.95, w: 8.6, h: 0.7, fontSize: 14,
      color: THEME.colors.accent5, lineSpacing: 20, isTextBox: true, margin: 0 });

  const pillars = [
    ["PLAY", "PPO · A2C · BC · GAIL · curiosity", THEME.colors.accent2],
    ["MEASURE", "per-frame hazard margin, near-miss, hazard curves", THEME.colors.accent3],
    ["DIAGNOSE", "which design levers move the behaviour", THEME.colors.accent4],
  ];
  pillars.forEach((p, i) => {
    const x = 0.9 + i * 3.95;
    s.addShape(pres.ShapeType.rect, { x, y: 4.2, w: 0.5, h: 0.09,
      fill: { color: p[2] }, objectName: `tick${i}` });
    s.addText(p[0], { x, y: 4.42, w: 3.6, h: 0.34, fontSize: 15, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(p[1], { x, y: 4.78, w: 3.5, h: 0.62, fontSize: 11.5,
      color: THEME.colors.accent5, lineSpacing: 15, isTextBox: true, margin: 0 });
  });

  s.addText("Three games, in order: Flappy Bird to Hill Climb Racing to Super Mario Bros",
    { x: 0.9, y: 5.62, w: 11.5, h: 0.32, fontSize: 12, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "  2023EE10482        ", options: { color: THEME.colors.accent5 } },
    { text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "  2023EE10674", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 6.15, w: 11, h: 0.32, fontSize: 12, isTextBox: true, margin: 0 });
  page(s, 1);
  s.addNotes("Mid-term progress. The thread through all three games is that we use the agent as an instrument, not as the result.");
}

// ====================================================== 2. objective
{
  const s = content("What we set out to do", "One question, asked of three different games",
    THEME.colors.accent1);
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 1.95, w: 11.3, h: 1.15,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: "rq" });
  s.addText("Can an agent that learns to play a game tell us which of its design features drive compulsive play?",
    { x: 1.85, y: 2.08, w: 10.5, h: 0.9, fontSize: 18, bold: true,
      color: "FFFFFF", lineSpacing: 26, isTextBox: true, margin: 0 });

  card(s, 1.45, 3.35, 3.55, 2.0, "Build the game",
    "A simulator whose design levers (gap size, difficulty ramp, payout schedule, loss penalty) can be set one at a time.",
    THEME.colors.accent2);
  card(s, 5.32, 3.35, 3.55, 2.0, "Train an agent",
    "Imitation and reinforcement learning, so the player adapts to each build the way a returning human would.",
    THEME.colors.accent3);
  card(s, 9.2, 3.35, 3.55, 2.0, "Read the behaviour",
    "Score an engagement index from risk-taking, payout variance and hazard structure, then attribute it to levers.",
    THEME.colors.accent4);
  s.addText("Scope, stated up front: an agent has no craving. We measure the structure of the risk-and-reward stream a build produces, which is where the behavioural literature locates compulsion.",
    { x: 1.45, y: 5.58, w: 11.3, h: 0.7, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
  s.addNotes("The scope caveat matters and is in every report we wrote.");
}

// ====================================================== 3. the paper
{
  const s = content("Where we started", "Gharbi, Elaachak & Fennan, JATIT 102(15), 2024, replicate, then extend",
    THEME.colors.accent2);
  card(s, 1.45, 1.95, 5.45, 2.1, "What the paper does",
    "Trains agents on Flappy Bird with PPO, A2C, behavioural cloning and GAIL, then compares each agent's trajectory against human demonstrations using ten similarity measures.",
    THEME.colors.accent2, { size: 13 });
  card(s, 7.3, 1.95, 5.45, 2.1, "What we add",
    "Design levers the paper does not have, an engagement index built from the agent's behaviour, and a null band so a similarity score can be told from chance.",
    THEME.colors.accent1, { size: 13 });

  s.addText("Three faults we found while replicating", { x: 1.45, y: 4.3, w: 11.3,
    h: 0.36, fontSize: 15, bold: true, color: C.text1, isTextBox: true, margin: 0 });
  const faults = [
    ["Clip range", "The paper's ε = 0.7 collapses three times per run; it wins only on peak reward, the statistic used throughout its sweeps."],
    ["Similarity", "Scores of 65–98 look strong until a random floor is computed. Matched and mismatched pairs differ by ≤ 0.18 on a 0–100 scale."],
    ["Imitation", "The clone beats the human it copies, cloning keeps the strategy and discards the mistimed taps."],
  ];
  faults.forEach((f, i) => {
    const y = 4.76 + i * 0.56;
    s.addShape(pres.ShapeType.ellipse, { x: 1.45, y: y + 0.03, w: 0.26, h: 0.26,
      fill: { color: THEME.colors.accent1 }, objectName: `fd${i}` });
    s.addText(String(i + 1), { x: 1.45, y: y + 0.03, w: 0.26, h: 0.26,
      fontSize: 11, bold: true, color: "FFFFFF", align: "center",
      valign: "middle", isTextBox: true, margin: 0 });
    s.addText([{ text: f[0] + "  ", options: { bold: true, color: C.text1 } },
               { text: f[1], options: { color: THEME.colors.dk2 } }],
      { x: 1.85, y: y, w: 10.9, h: 0.5, fontSize: 12, lineSpacing: 15,
        isTextBox: true, margin: 0 });
  });
  s.addNotes("These three are the backbone of the Flappy Bird report.");
}

// ====================================================== 4. game 1
pres.addSection({ title: "Flappy Bird" });
curSection = "Flappy Bird";
{
  const s = content("Game 1, Flappy Bird", "A dependency-free simulator with nine design levers",
    THEME.colors.accent3);
  const rows = [
    ["Environment", "8-input observation, two actions, 10 design levers including a risk buffer we added later"],
    ["Algorithms", "PPO and A2C from scratch, behavioural cloning, GAIL with a learned discriminator, intrinsic curiosity"],
    ["Experiments", "44-build lever sweep with a fresh agent trained per build; null-band protocol; matched 500k-step comparison"],
  ];
  rows.forEach((r, i) => {
    const y = 2.0 + i * 1.12;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 0.95,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 },
      objectName: `row${i}` });
    s.addText(r[0], { x: 1.75, y: y + 0.12, w: 2.5, h: 0.7, fontSize: 14,
      bold: true, color: THEME.colors.accent1, valign: "middle",
      isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 4.3, y: y + 0.12, w: 8.2, h: 0.7, fontSize: 12.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 16,
      isTextBox: true, margin: 0 });
  });
  s.addText("Matched 500k-step budget, the demonstration, not the tuning, is what makes the task learnable",
    { x: 1.45, y: 5.45, w: 11.3, h: 0.3, fontSize: 12, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  const st = [["156.4", "BC + PPO", THEME.colors.accent4],
              ["112.2", "GAIL + PPO", THEME.colors.accent2],
              ["7.9", "PPO alone", THEME.colors.accent6],
              ["0.0", "A2C", THEME.colors.accent1]];
  st.forEach((v, i) => stat(s, 1.45 + i * 2.85, 5.75, 2.6, v[0], v[1], v[2]));
  s.addNotes("Imitation anchoring is worth about 17x over the same algorithm without it, at identical cost.");
}

// ====================================================== 5. flappy findings
{
  const s = content("What Flappy Bird taught us", "Most of the work was finding out when a number means nothing",
    THEME.colors.accent3);
  card(s, 1.45, 1.95, 3.55, 2.2, "The null band",
    "A similarity score needs a random floor and a self-similarity ceiling before it can be read. Ours put the real matched-vs-mismatched gap at 0.18 points.",
    THEME.colors.accent2, { size: 12 });
  card(s, 5.32, 1.95, 3.55, 2.2, "A dead channel",
    "Near-miss rate sat at 0.001 on every build. It sampled the frame the bird left the gap, not the tightest point of the pass, and it carried the index's heaviest weight.",
    THEME.colors.accent1, { size: 12 });
  card(s, 9.2, 1.95, 3.55, 2.2, "Censoring",
    "On easy builds a trained agent never dies, so its score is the step cap. Two sweep rows were fully censored and their variance statistics were degenerate.",
    THEME.colors.accent6, { size: 12 });

  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 4.4, w: 11.3, h: 1.9,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: "repair" });
  s.addText("Repairing near-miss changed the answer", { x: 1.85, y: 4.56, w: 10.6,
    h: 0.34, fontSize: 15, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText([
    { text: "The headline survived, gap size and payout variance still lead. ", options: { color: THEME.colors.accent5 } },
    { text: "What did not survive was every claim about the levers ranked third to ninth. ", options: { color: "FFFFFF", bold: true } },
    { text: "The difficulty ramp had been over-credited by a factor of two, and its dose-response curve went from unordered (Spearman −0.50) to cleanly monotone (−0.90) once the channel worked.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.85, y: 4.98, w: 10.6, h: 1.2, fontSize: 12.5, lineSpacing: 18,
       isTextBox: true, margin: 0 });
  s.addNotes("This is the lesson that shaped the rest of the project: audit the instrument before trusting the result.");
}

// ====================================================== 6. hill climb
pres.addSection({ title: "Hill Climb Racing" });
curSection = "Hill Climb Racing";
{
  const s = content("Game 2, Hill Climb Racing", "A second game, to tell a property of the method from a property of Flappy Bird",
    THEME.colors.accent4);
  card(s, 1.45, 1.95, 5.45, 1.75, "What worked",
    "Three scripted driving styles separate at 97.2% on eleven behavioural features. Flappy Bird's styles never did, there, one flap sets the whole arc, so the game admits essentially one survivable line.",
    THEME.colors.accent4, { size: 12.5 });
  card(s, 7.3, 1.95, 5.45, 1.75, "What it diagnosed",
    "The Flappy Bird imitation failure was mostly the measure, not the objective. A game with real stylistic room shows that generic trajectory metrics were the weak link.",
    THEME.colors.accent2, { size: 12.5 });

  s.addText("Two levers turned out to be wired to nothing", { x: 1.45, y: 3.95,
    w: 11.3, h: 0.34, fontSize: 15, bold: true, color: C.text1,
    isTextBox: true, margin: 0 });
  const dead = [
    ["Motor torque", "Four stacked faults: a write-only property, a method that overwrote our value every throttle frame, a write placed too late in the step order, and then a test range entirely above the ~12 N·m the car actually demands."],
    ["Fuel", "The vanilla preset ships a burn rate of zero, so the lever was off by default; where it is set, pickups refill faster than it drains and the tank never empties."],
  ];
  dead.forEach((d, i) => {
    const y = 4.38 + i * 0.95;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 0.82,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `dead${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.72, y: y + 0.27, w: 0.28, h: 0.28,
      fill: { color: THEME.colors.accent1 }, objectName: `deaddot${i}` });
    s.addText(d[0], { x: 2.12, y: y + 0.1, w: 2.0, h: 0.62, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(d[1], { x: 4.15, y: y + 0.08, w: 8.4, h: 0.66, fontSize: 11.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("Both were found by an identical-output signature, not by reading the code. Neither would have raised an error.",
    { x: 1.45, y: 6.3, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ====================================================== 7. the pivot
pres.addSection({ title: "Super Mario Bros" });
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Super Mario Bros" });
  badge(s, pageNo, THEME.colors.accent1);
  s.addText("Why we moved to Super Mario", { x: 1.45, y: 0.52, w: 11.3, h: 0.72,
    fontSize: 34, bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Hill Climb was a useful control, but it is not where this literature lives",
    { x: 1.45, y: 1.26, w: 11.3, h: 0.4, fontSize: 14,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });

  const why = [
    ["The studied domain", "Super Mario Bros is the most studied environment in player-experience research. Two landmark results are stated about this exact game, so our method can be checked against published claims instead of only against itself.", THEME.colors.accent3],
    ["The mechanic is native", "The health buffer whose effect we wanted to test, small vs super Mario, is the game's own. In Flappy Bird we had to invent a shield, which leaves open whether we designed the effect.", THEME.colors.accent2],
    ["The state is readable", "The NES exposes its RAM. Enemy positions, power-up state, the level tile map and death cause are all recoverable, which is what per-frame hazard measurement needs.", THEME.colors.accent4],
  ];
  why.forEach((w, i) => {
    const y = 2.05 + i * 1.42;
    s.addShape(pres.ShapeType.ellipse, { x: 1.45, y: y + 0.08, w: 0.34, h: 0.34,
      fill: { color: w[2] }, objectName: `whydot${i}` });
    s.addText(w[0], { x: 2.0, y: y, w: 3.4, h: 0.5, fontSize: 15, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
    s.addText(w[1], { x: 5.5, y: y - 0.04, w: 7.25, h: 1.3, fontSize: 12,
      color: THEME.colors.accent5, lineSpacing: 16, valign: "top",
      isTextBox: true, margin: 0 });
  });
  s.addText("Hill Climb Racing is paused, not abandoned; its separability result stands and is written up.",
    { x: 1.45, y: 6.4, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, pageNo);
  s.addNotes("Be direct about the pivot: HCR answered its question and Mario is where the claims we want to test actually are.");
}
curSection = "Super Mario Bros";

// ====================================================== 8. mario setup
{
  const s = content("Super Mario: what we had to build", "The environment returns pixels; every measurement we need is in RAM",
    THEME.colors.accent2);
  const rows = [
    ["12-input flat observation", "Reuses the existing MLP trainer unchanged, instead of a second pixel pipeline", THEME.colors.accent2],
    ["Per-frame enemy margin", "Enemy coordinates at 0x006E / 0x0087 / 0x00CF. The package reports enemy types but no positions, and without them there is no near-miss and no clutch density", THEME.colors.accent1],
    ["Power-up pinning", "Status at 0x0756, so the buffer is a treatment rather than a consequence of skill", THEME.colors.accent3],
    ["Tile map and death cause", "Floor rows give gap count and width; falling vs contact separates gap deaths from enemy deaths", THEME.colors.accent4],
  ];
  rows.forEach((r, i) => {
    const y = 1.95 + i * 0.98;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 0.84,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `ms${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.72, y: y + 0.28, w: 0.28, h: 0.28,
      fill: { color: r[2] }, objectName: `msdot${i}` });
    s.addText(r[0], { x: 2.14, y: y + 0.1, w: 3.1, h: 0.64, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 5.35, y: y + 0.08, w: 7.2, h: 0.68, fontSize: 11.5,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("The shared trainer now takes an environment factory, so Mario trains through the same PPO, BC, GAIL and curiosity loop at 12 inputs and 7 actions while Flappy Bird keeps running at 8 and 2.",
    { x: 1.45, y: 5.95, w: 11.3, h: 0.6, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== 9. risk result
{
  const s = content("Result, a buffered Mario takes more risk", "One policy, evaluated with each power-up state pinned, matched on position in the level",
    THEME.colors.accent1);
  const rows = [
    ["", "Mean x\n(px)", "Frames\n(per run)", "Deaths\n(% of runs)",
     "Near-miss\n(% of frames)"],
    ["small  (no buffer)", "824", "128", "100%", "4.0%"],
    ["super  (one hit)", "1724", "314", "85%", "11.7%"],
    ["fire  (one hit + weapon)", "1712", "317", "85%", "7.2%"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 2, fontSize: 12.5,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 2 ? THEME.colors.accent1 : C.text1),
      align: ri === 0 ? "center" : (r.indexOf(cell) === 0 ? "left" : "center"),
      valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 7.05, colW: [2.25, 1.1, 1.2, 1.2, 1.3],
    rowH: 0.46, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "risktable" });

  card(s, 8.9, 1.95, 3.85, 1.75, "The effect",
    "At matched positions, super Mario flies 5.2 px closer to the nearest enemy (t = −4.95) and triples its near-miss rate (t = +2.43).",
    THEME.colors.accent1, { size: 12 });

  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 4.35, w: 5.5, h: 1.45,
    rectRadius: 0.04, fill: { color: "FFFFFF" },
    line: { color: THEME.colors.accent4, width: 1 }, objectName: "replicates" });
  s.addText("It replicates", { x: 1.75, y: 4.49, w: 4.9, h: 0.32, fontSize: 14,
    bold: true, color: THEME.colors.accent4, isTextBox: true, margin: 0 });
  s.addText("The same sign came out of the shield we added to Flappy Bird (−0.0123, t = −3.21). Getting it from a commercial game's own mechanic is the stronger version: we did not design the mechanic.",
    { x: 1.75, y: 4.85, w: 4.9, h: 0.85, fontSize: 11.5, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });

  s.addShape(pres.ShapeType.roundRect, { x: 7.25, y: 4.35, w: 5.5, h: 1.45,
    rectRadius: 0.04, fill: { color: "FFFFFF" },
    line: { color: THEME.colors.accent6, width: 1 }, objectName: "wrong" });
  s.addText("One part of the claim is wrong", { x: 7.55, y: 4.49, w: 4.9, h: 0.32,
    fontSize: 14, bold: true, color: THEME.colors.accent6, isTextBox: true, margin: 0 });
  s.addText("The literature has buffered players sprinting through hazards. Velocity goes down (t = −2.07). The buffer buys proximity, not speed.",
    { x: 7.55, y: 4.85, w: 4.9, h: 0.85, fontSize: 11.5, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });

  s.addText("An RL agent has no loss aversion: the buffer lowers the expected cost of contact, so flying closer is arithmetic. What this shows is that the mechanic creates the gradient.",
    { x: 1.45, y: 5.95, w: 11.3, h: 0.6, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
  s.addNotes("Fire Mario is excluded as a condition - next slide explains why, and it was measured rather than assumed.");
}

// ====================================================== 10. fire disqualified
{
  const s = content("Why fire Mario had to be excluded", "Super and fire both absorb one hit, so as buffers they should agree, they did not",
    THEME.colors.accent6);
  const rows = [
    ["", "Enemies\n(per frame)", "Frames with no enemy\n(% of frames)",
     "B-press\n(% of frames)"],
    ["small", "1.264", "17.9%", "54.9%"],
    ["super", "1.553", "16.4%", "56.5%"],
    ["fire", "1.086", "31.4%", "62.9%"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 3, fontSize: 13,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 3 ? THEME.colors.accent6 : C.text1),
      align: ri === 0 || r.indexOf(cell) > 0 ? "center" : "left", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 2.05, w: 7.3, colW: [1.6, 1.95, 2.05, 1.7],
    rowH: 0.46, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "firetable" });

  card(s, 9.1, 2.05, 3.65, 2.3, "Hazards deleted, not avoided",
    "Fire Mario has the fewest enemies on screen, nearly double the enemy-free frames, and the highest rate of pressing B, which throws a fireball.",
    THEME.colors.accent6, { size: 12 });

  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 4.85, w: 11.3, h: 1.45,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: "limit" });
  s.addText("A limitation of the instrument, stated as one", { x: 1.85, y: 5.0,
    w: 10.6, h: 0.34, fontSize: 15, bold: true, color: "FFFFFF",
    isTextBox: true, margin: 0 });
  s.addText("The margin metric cannot distinguish “dodged it” from “shot it”. That disqualifies fire as a buffer condition and leaves super vs small as the only clean contrast, identical abilities plus one hit. A power-up that also changes what the player can do is not a health buffer.",
    { x: 1.85, y: 5.4, w: 10.6, h: 0.82, fontSize: 12.5,
      color: THEME.colors.accent5, lineSpacing: 17, isTextBox: true, margin: 0 });
}

// ====================================================== 11. curiosity
{
  const s = content("Result, curiosity persists, it does not travel", "Pathak et al. report that a reward-free agent still learned to run and jump in this game",
    THEME.colors.accent2);
  const rows = [
    ["Arm", "Mean x", "Frames", "px / frame", "Death rate"],
    ["extrinsic reward only", "860", "162", "5.31", "0.95"],
    ["curiosity only, no score", "391", "890", "0.44", "0.40"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 2, fontSize: 13,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 2 ? THEME.colors.accent2 : C.text1),
      align: ri === 0 || r.indexOf(cell) > 0 ? "center" : "left", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 2.0, w: 11.3, colW: [3.5, 1.95, 1.95, 1.95, 1.95],
    rowH: 0.46, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "curtable" });

  s.addText([
    { text: "45% ", options: { bold: true, fontSize: 22, color: THEME.colors.accent2 } },
    { text: "of the distance, but only ", options: { fontSize: 15, color: C.text1 } },
    { text: "8% ", options: { bold: true, fontSize: 22, color: THEME.colors.accent1 } },
    { text: "of the progress per frame", options: { fontSize: 15, color: C.text1 } },
  ], { x: 1.45, y: 3.6, w: 11.3, h: 0.5, isTextBox: true, margin: 0 });
  s.addText("The curiosity agent covers ground by staying alive 5.5× longer, not by moving faster. Reported as distance it looks like a partial replication; reported as a rate it is not one.",
    { x: 1.45, y: 4.12, w: 11.3, h: 0.5, fontSize: 12.5, color: THEME.colors.dk2,
      lineSpacing: 16, isTextBox: true, margin: 0 });

  card(s, 1.45, 4.8, 5.5, 1.5, "The failure mode is dwelling",
    "Death rate 0.40 against 0.95, it survives best of all. It has found somewhere its forward model stays uncertain and stopped.",
    THEME.colors.accent4, { size: 11.5 });
  card(s, 7.25, 4.8, 5.5, 1.5, "Masking terminal states matters",
    "Unmasked, the intrinsic reward pays the agent to crash: dying is the most surprising event available. Masking it doubled survival on Flappy Bird.",
    THEME.colors.accent3, { size: 11.5 });
  s.addNotes("We bound the claim rather than refute it: 100k PPO steps is well short of the original's budget.");
}

// ====================================================== 12. frustration model
{
  const s = content("Result, a published affect model, applied", "Pedersen, Togelius & Yannakakis fitted models to 480 sessions of reported emotion",
    THEME.colors.accent3);
  const rows = [
    ["Their model", "Accuracy", "Status in our pipeline"],
    ["Frustration", "88.66%", "fully reproducible; all four inputs measurable"],
    ["Challenge", "77.77%", "needs coin blocks, cannonballs, stomp ratio"],
    ["Fun", "69.18%", "needs the stomp-kill ratio"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 1, fontSize: 12.5,
      color: ri === 0 ? THEME.colors.dk2 : (ri === 1 ? THEME.colors.accent4 : C.text1),
      align: r.indexOf(cell) === 1 ? "center" : "left", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 6.6, colW: [2.0, 1.4, 3.2],
    rowH: 0.44, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "modeltable" });

  card(s, 8.45, 1.95, 4.3, 1.9, "The frustration ranking",
    "Six overworld levels, their four features z-scored with their reported signs. World 1-1 least frustrating, 6-1 most, the order a player would expect, and 1-1 is the only level our agent completes.",
    THEME.colors.accent3, { size: 11.5 });

  s.addText("Their central claim does not reproduce, and the reason is ours, not theirs",
    { x: 1.45, y: 4.1, w: 11.3, h: 0.34, fontSize: 15, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText([
    { text: "No measured design feature predicts the ranking. But the design is recovered by playing: our geometry sample runs from 115 columns on 2-1 down to 28 on 6-1, so ", options: { color: THEME.colors.dk2 } },
    { text: "the levels where frustration is highest are the ones whose design we measured worst. ", options: { color: C.text1, bold: true } },
    { text: "Gap-placement entropy is unusable too, identically zero, because shipped levels have one or two gaps where their generator placed many. This is a null from weak instrumentation, not evidence against them.", options: { color: THEME.colors.dk2 } },
  ], { x: 1.45, y: 4.52, w: 11.3, h: 1.1, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
  s.addText("Consequence: a better agent is now the binding constraint on this question, not a refinement of it.",
    { x: 1.45, y: 5.75, w: 11.3, h: 0.32, fontSize: 12, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ====================================================== 13. hazard walls
{
  const s = content("Result, every level has a wall", "λ(x): probability of dying in a 128 px bin, given the bin was reached",
    THEME.colors.accent1);
  const bars = [
    ["5-1", 0.933, "100%", 1792], ["3-1", 0.786, "67%", 2048],
    ["4-1", 0.720, "79%", 1280], ["2-1", 0.675, "81%", 1408],
    ["6-1", 0.625, "74%", 896], ["1-1", 0.520, "69%", 1408],
  ];
  s.addText("Peak hazard  λ(x)", { x: 1.45, y: 1.95, w: 2.4, h: 0.3,
    fontSize: 11, bold: true, color: THEME.colors.dk2, isTextBox: true,
    margin: 0 });
  s.addText("peak at", { x: 9.72, y: 1.95, w: 1.5, h: 0.3, fontSize: 10,
    bold: true, color: THEME.colors.dk2, align: "center", isTextBox: true,
    margin: 0 });
  s.addText("Worst two bins\n(% of all death)", { x: 11.3, y: 1.82, w: 1.45,
    h: 0.46, fontSize: 10, bold: true, color: THEME.colors.dk2,
    align: "right", isTextBox: true, margin: 0 });
  bars.forEach((b, i) => {
    const y = 2.35 + i * 0.52;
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
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 5.6, w: 11.3, h: 1.15,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: "wallbox" });
  s.addText([
    { text: "A difficulty curve and a difficulty wall are different design objects. ", options: { color: "FFFFFF", bold: true } },
    { text: "1-1 and 5-1 have similar overall death rates (0.82 and 1.00) and completely different shapes: 1-1 spreads its deaths across two pits, 5-1 puts 14 of 15 runs at one place. Only the spatial form separates them, and the scalar death rate hid it.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.85, y: 5.76, w: 10.6, h: 0.85, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
}

// ====================================================== 14. metrics travel
{
  const s = content("Which measurements travel between games", "Discriminability, between-condition spread over the metric's own bootstrap error",
    THEME.colors.accent4);
  const rows = [
    ["Metric", "Mario", "Flappy", "Verdict"],
    ["clutch_frac  (per-frame hazard proximity)", "5.38", "13.38", "travels"],
    ["cv_step  (reward-stream volatility)", "3.28", "58.41", "travels"],
    ["flow_share  (policy entropy in band)", "2.42", "6.46", "travels"],
    ["hazard_flatness", "1.82", "4.11", "travels"],
    ["tail_ratio  (P90 / P50 of score)", "1.44", "3.51", "game-dependent"],
    ["churn_games  (dual-threshold churn)", "0.69", "5.42", "fails in both"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 1, fontSize: 12,
      color: ri === 0 ? THEME.colors.dk2
        : (ri === 1 ? THEME.colors.accent4
        : (ri === 6 ? THEME.colors.accent1 : C.text1)),
      align: ci === 0 ? "left" : "center", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 11.3, colW: [5.3, 1.8, 1.8, 2.4],
    rowH: 0.4, border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "travel" });

  card(s, 1.45, 4.85, 5.5, 1.45, "The one that travels best",
    "clutch_frac separates well in both games and stays near-independent of score dispersion in both, and it needed the most instrumentation, a per-frame distance to the nearest lethal thing.",
    THEME.colors.accent4, { size: 11.5 });
  card(s, 7.25, 4.85, 5.5, 1.45, "The one that fails twice",
    "The churn rule failed on Flappy Bird because two builds were fully censored, and fails on Mario outright. Two games, two mechanisms, same conclusion.",
    THEME.colors.accent1, { size: 11.5 });
}


// ====================================================== 15. RL architecture
pres.addSection({ title: "Agent architecture" });
curSection = "Agent architecture";
{
  const s = content("Extending the agent architecture", "Four paradigms asked for; three built as specified, one replaced and the reason stated",
    THEME.colors.accent2);
  const items = [
    ["Goal-conditioned personalities",
     "R(s,a) = wᵀr over seven named components. Five weight vectors, speedrunner, hunter, collector, cautious, baseline, on identical physics. One trajectory replayed under three vectors returns 9.26, 1.83 and −7.54.",
     THEME.colors.accent2, "built"],
    ["Adversarial director",
     "An RL Bowser is not buildable: he appears only in castle stages, his behaviour is ROM code and spawn logic is not addressable. A director over the conditions we do control, level, power-up, economy, is the same idea one level up.",
     THEME.colors.accent1, "replaced"],
    ["Playstyle analyst",
     "Telemetry to a described profile, every claim carrying the statistic it came from. Local deterministic renderer by default; an external model is an explicit opt-in, since that ships gameplay data off the machine.",
     THEME.colors.accent3, "built"],
    ["Hierarchical options",
     "GAP_JUMP, ENEMY_STOMP, ADVANCE, each a reward vector plus a termination rule read from the tile map and the RAM enemy margin, so options end on observable conditions rather than a timer.",
     THEME.colors.accent4, "built"],
  ];
  items.forEach((it, i) => {
    const y = 1.95 + i * 1.18;
    s.addShape(pres.ShapeType.roundRect, { x: 1.45, y, w: 11.3, h: 1.04,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `arch${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 1.72, y: y + 0.36, w: 0.3, h: 0.3,
      fill: { color: it[2] }, objectName: `archdot${i}` });
    s.addText(it[0], { x: 2.16, y: y + 0.1, w: 3.0, h: 0.56, fontSize: 13,
      bold: true, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
    s.addText(it[3], { x: 2.16, y: y + 0.62, w: 3.0, h: 0.3, fontSize: 10,
      bold: true, color: it[2], isTextBox: true, margin: 0 });
    s.addText(it[1], { x: 5.3, y: y + 0.1, w: 7.25, h: 0.86, fontSize: 11,
      color: THEME.colors.dk2, valign: "middle", lineSpacing: 14,
      isTextBox: true, margin: 0 });
  });
  s.addText("The analyst was pointed at small vs super with no knowledge of the risk experiment, and ranked hazard_dwell first (0.025 vs 0.123), recovering that finding from telemetry alone.",
    { x: 1.45, y: 6.75, w: 11.3, h: 0.3, fontSize: 11, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}



// ====================================================== personalities result
{
  const s = content("Reward vectors cannot create skill", "Five weight vectors on identical physics, two produce distinct play, three collapse into one",
    THEME.colors.accent4);
  const rows = [
    ["Personality", "Forward", "Backtrack", "Idle", "Kills/100f", "Classified"],
    ["collector", "0.118", "0.304", "0.245", "0.172", "3 / 3"],
    ["cautious", "0.347", "0.093", "0.366", "0.475", "3 / 3"],
    ["speedrunner", "0.581", "0.021", "0.268", "0.651", "1 / 3"],
    ["hunter", "0.551", "0.039", "0.231", "0.636", "1 / 3"],
    ["baseline", "0.619", "0.022", "0.232", "0.666", "1 / 3"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0 || ri === 1 || ri === 2, fontSize: 12,
      color: ri === 0 ? THEME.colors.dk2
        : (ri <= 2 ? THEME.colors.accent4 : THEME.colors.accent1),
      align: ci === 0 ? "left" : "center", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 11.3,
    colW: [2.2, 1.7, 1.9, 1.6, 2.0, 1.9], rowH: 0.4,
    border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "perstable" });
  s.addText("60% leave-one-out accuracy against 20% chance; between/within distance ratio 1.93",
    { x: 1.45, y: 4.5, w: 11.3, h: 0.3, fontSize: 12, color: THEME.colors.dk2,
      isTextBox: true, margin: 0 });

  card(s, 1.45, 4.9, 5.5, 1.45, "Why three collapsed",
    "hunter carries a kill weight of +4.0 and speedrunner a penalty of −0.5, a swing of 4.5. Their kill rates are 0.636 and 0.651. Stomping is a timed manoeuvre the agent never learns in 100k steps, so the term never fires.",
    THEME.colors.accent1, { size: 11 });
  card(s, 7.25, 4.9, 5.5, 1.45, "Why two separated",
    "cautious and collector ask for things already in the repertoire, move slower, turn around. collector backtracks on 30% of frames against 2–4% for the three that collapsed.",
    THEME.colors.accent4, { size: 11 });

  s.addText("A reward vector can redirect competence the policy has; it cannot summon competence it lacks.",
    { x: 1.45, y: 6.5, w: 11.3, h: 0.3, fontSize: 12.5, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addNotes("The first run scored 80%, not 60% - the coin channel was counting progress milestones and separating three identical policies on a progress difference. Fixing it removed the spurious separation.");
}

// ====================================================== director result
{
  const s = content("The director rediscovers the buffer", "A bandit over 12 conditions, 4 levels × 3 power-up states, 300 rounds against a fixed player",
    THEME.colors.accent1);
  const rows = [
    ["Objective", "Arm spread", "Random", "Director", "Late", "Captured"],
    ["adversarial", "0.492", "0.6159", "0.6768  (+0.061)", "0.6878  (+0.072)", "28%"],
    ["flow", "0.581", "0.7471", "0.7822  (+0.035)", "0.7810  (+0.034)", "16%"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0, fontSize: 12,
      color: ri === 0 ? THEME.colors.dk2 : C.text1,
      align: ci === 0 ? "left" : "center", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 11.3,
    colW: [1.9, 1.7, 1.5, 2.5, 2.4, 1.3], rowH: 0.42,
    border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "dirtable" });

  s.addText("Every unbuffered condition beats every buffered one, no overlap", {
    x: 1.45, y: 3.45, w: 11.3, h: 0.34, fontSize: 15, bold: true,
    color: C.text1, isTextBox: true, margin: 0 });
  const left = [["3-1 small", "0.834"], ["2-1 small", "0.825"],
                ["1-1 small", "0.749"], ["4-1 small", "0.737"]];
  const right = [["3-1 super", "0.662"], ["4-1 fire", "0.611"],
                 ["2-1 super", "0.495"], ["1-1 fire", "0.482"]];
  s.addText("hardest four, all no-buffer", { x: 1.45, y: 3.9, w: 4.5, h: 0.3,
    fontSize: 11, bold: true, color: THEME.colors.accent1, isTextBox: true,
    margin: 0 });
  s.addText("every buffered condition, below", { x: 6.6, y: 3.9, w: 4.5, h: 0.3,
    fontSize: 11, bold: true, color: THEME.colors.accent2, isTextBox: true,
    margin: 0 });
  left.forEach((r, i) => {
    s.addText(r[0], { x: 1.45, y: 4.25 + i * 0.34, w: 2.2, h: 0.3, fontSize: 12,
      color: C.text1, isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 3.7, y: 4.25 + i * 0.34, w: 1.0, h: 0.3, fontSize: 12,
      bold: true, color: THEME.colors.accent1, isTextBox: true, margin: 0 });
  });
  right.forEach((r, i) => {
    s.addText(r[0], { x: 6.6, y: 4.25 + i * 0.34, w: 2.2, h: 0.3, fontSize: 12,
      color: C.text1, isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 8.85, y: 4.25 + i * 0.34, w: 1.0, h: 0.3, fontSize: 12,
      bold: true, color: THEME.colors.accent2, isTextBox: true, margin: 0 });
  });
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 5.75, w: 11.3, h: 1.0,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" },
    objectName: "dirbox" });
  s.addText([
    { text: "Given twelve ways to make the game harder, it removed the power-up rather than picking a harder stage. ", options: { color: "FFFFFF", bold: true } },
    { text: "The buffer dominates level selection as a difficulty lever, the risk result arriving from the opposite direction, with no knowledge of it.", options: { color: THEME.colors.accent5 } },
  ], { x: 1.85, y: 5.92, w: 10.6, h: 0.7, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0 });
}

// ====================================================== options result
{
  const s = content("Hierarchical options do not earn their complexity", "Three option policies at 40k steps each, against a flat policy given their combined 120k",
    THEME.colors.accent6);
  const rows = [
    ["Controller", "Mean x", "s.d.", "Frames", "Switches/100f"],
    ["scripted chooser", "892", "360", "230", "2.4"],
    ["flat, matched budget", "840", "421", "126", "-"],
    ["random option choice", "718", "394", "218", "5.8"],
  ];
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({
    text: cell,
    options: { bold: ri === 0, fontSize: 12.5,
      color: ri === 0 ? THEME.colors.dk2 : C.text1,
      align: ci === 0 ? "left" : "center", valign: "middle" },
  })));
  s.addTable(tbl, { x: 1.45, y: 1.95, w: 6.9,
    colW: [2.3, 1.1, 1.0, 1.1, 1.4], rowH: 0.42,
    border: { type: "solid", color: "D9D7DE", pt: 0.5 },
    fill: { color: "FFFFFF" }, objectName: "opttable" });

  const tests = [
    ["scripted vs flat", "+52 px", "t = +0.60", "no difference", THEME.colors.accent1],
    ["scripted vs random", "+174 px", "t = +2.06", "the chooser matters", THEME.colors.accent4],
  ];
  tests.forEach((t, i) => {
    const y = 2.05 + i * 0.95;
    s.addShape(pres.ShapeType.roundRect, { x: 8.75, y, w: 4.0, h: 0.8,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: t[4], width: 1 }, objectName: `t${i}` });
    s.addText(t[0], { x: 9.0, y: y + 0.08, w: 3.5, h: 0.28, fontSize: 11.5,
      bold: true, color: C.text1, isTextBox: true, margin: 0 });
    s.addText(`${t[1]}    ${t[2]}    ${t[3]}`, { x: 9.0, y: y + 0.4, w: 3.5,
      h: 0.3, fontSize: 10.5, color: t[4], isTextBox: true, margin: 0 });
  });

  card(s, 1.45, 4.0, 5.5, 1.5, "Why random is worse",
    "It fires GAP_JUMP on 17.2% of frames against 2.0%, running a gap-clearing skill where there is no gap, and switches 5.8 times per 100 frames against 2.4. Thrashing, not decomposing.",
    THEME.colors.accent4, { size: 11.5 });
  card(s, 7.25, 4.0, 5.5, 1.5, "What the distance hides",
    "The option controllers survive 230 frames against flat's 126 while covering similar ground. Reported as a direction, not a result, per-episode frame counts were not retained, so it carries no test.",
    THEME.colors.accent2, { size: 11.5 });

  s.addText("Having options is worth nothing; choosing them coherently is worth something.",
    { x: 1.45, y: 5.78, w: 11.3, h: 0.32, fontSize: 13, bold: true,
      color: C.text1, isTextBox: true, margin: 0 });
  s.addText("Neither beats one ordinary network trained for the same total. World 1-1 is a corridor where running right and jumping solves most of it, so the sub-problems are not separable enough to pay for the separation.",
    { x: 1.45, y: 6.16, w: 11.3, h: 0.55, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ====================================================== plan
pres.addSection({ title: "Plan" });
curSection = "Plan";
{
  const s = content("Plan to end term", "Four agent paradigms are built; what is left is mostly about measuring better",
    THEME.colors.accent2);
  const steps = [
    ["1", "A stronger Mario agent", "Now the binding constraint on everything else. Design features are recovered by playing, so the levels whose frustration is highest are the ones whose design we measure worst, 115 columns on 2-1 against 28 on 6-1.", THEME.colors.accent1],
    ["2", "Kill attribution", "Unlocks the challenge and fun models, and lets the fire condition be analysed instead of discarded. Enemy slots are readable; what is missing is deciding why one emptied.", THEME.colors.accent3],
    ["3", "Curiosity at scale, more seeds", "Longer training with intrinsic reward logged against position, to separate “needs longer” from a noisy-TV. Every number here is one training seed.", THEME.colors.accent4],
    ["4", "A learned meta-controller", "Not trained yet, deliberately: the scripted chooser already fails to beat a flat policy, so a learned one would be optimising inside a losing architecture. It is worth doing on a level where the sub-problems actually separate.", THEME.colors.accent2],
  ];
  s.addText("Hill Climb Racing stays paused. Flappy Bird is complete at 13 pages; Super Mario is at 12 and is the single game from here.",
    { x: 1.45, y: 6.5, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ====================================================== 16. what we learned
{
  const s = content("What the project is actually about", "Three games in, the recurring result is not about any one game",
    THEME.colors.accent3);
  s.addShape(pres.ShapeType.roundRect, { x: 1.45, y: 2.0, w: 11.3, h: 1.3,
    rectRadius: 0.04, fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: "thesis" });
  s.addText("Most of the work is establishing when a measurement means anything, and most candidate measurements turn out not to",
    { x: 1.9, y: 2.18, w: 10.4, h: 0.95, fontSize: 17, bold: true,
      color: "FFFFFF", lineSpacing: 25, isTextBox: true, margin: 0 });
  const ev = [
    ["A dead channel", "Near-miss read 0.001 everywhere at the index's heaviest weight", THEME.colors.accent1],
    ["A censored one", "Easy builds pin the score to the step cap, and variance goes to zero", THEME.colors.accent6],
    ["A circular one", "Four separate churn rules each collapsed into score dispersion", THEME.colors.accent2],
    ["A confounded one", "Fire Mario's safety margin was hazards deleted, not avoided", THEME.colors.accent3],
    ["A degenerate one", "Gap entropy is identically zero on every shipped level", THEME.colors.accent4],
    ["An inflating one", "A coin counter secretly counting progress lifted a separability result from 60% to 80%", THEME.colors.accent5],
  ];
  ev.forEach((e, i) => {
    const x = 1.45 + (i % 3) * 3.87;
    const y = 3.6 + Math.floor(i / 3) * 1.35;
    s.addShape(pres.ShapeType.roundRect, { x, y, w: 3.55, h: 1.15,
      rectRadius: 0.04, fill: { color: "FFFFFF" },
      line: { color: THEME.colors.accent5, width: 0.5 }, objectName: `ev${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.26, y: y + 0.24, w: 0.26, h: 0.26,
      fill: { color: e[2] }, objectName: `evdot${i}` });
    s.addText(e[0], { x: x + 0.62, y: y + 0.2, w: 2.7, h: 0.34, fontSize: 13,
      bold: true, color: C.text1, isTextBox: true, margin: 0 });
    s.addText(e[1], { x: x + 0.26, y: y + 0.58, w: 3.05, h: 0.5, fontSize: 11,
      color: THEME.colors.dk2, lineSpacing: 14, isTextBox: true, margin: 0 });
  });
  s.addText("Each was found by an identical-output or impossible-value signature. None raised an error.",
    { x: 1.45, y: 6.4, w: 11.3, h: 0.3, fontSize: 11.5, italic: true,
      color: THEME.colors.accent1, isTextBox: true, margin: 0 });
}

// ====================================================== 17. thank you
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Plan" });
  s.addText("THANK YOU", { x: 0.9, y: 2.2, w: 11.5, h: 0.95, fontSize: 52,
    bold: true, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("QUESTIONS?", { x: 0.9, y: 3.2, w: 11.5, h: 0.6, fontSize: 28,
    bold: true, color: THEME.colors.accent1, isTextBox: true, margin: 0 });
  s.addText("Flappy Bird, Hill Climb Racing and Super Mario Bros, used as instruments for the same question: which design features of a game drive compulsive play, and when can a measurement of that be trusted?",
    { x: 0.9, y: 4.1, w: 8.8, h: 0.95, fontSize: 13.5,
      color: THEME.colors.accent5, lineSpacing: 19, isTextBox: true, margin: 0 });
  ["E52521", "049CD8", "FBD000", "43B047"].forEach((col, i) => {
    s.addShape(pres.ShapeType.rect, { x: 0.9 + i * 0.62, y: 5.3, w: 0.44,
      h: 0.14, fill: { color: col }, objectName: `tick${i}` });
  });
  s.addText("Prakeet Reddy  2023EE10482        Atiksh Agarwal  2023EE10674",
    { x: 0.9, y: 5.75, w: 11, h: 0.32, fontSize: 12,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, pageNo);
}

const out = path.join(__dirname, "BTP_progress.pptx");
pres.writeFile({ fileName: out })
  .then(() => applyTheme(out, THEME))
  .then(() => console.log("wrote " + out + "  slides=" + pageNo))
  .catch((e) => { console.error("FAILED:", e); process.exit(1); });
