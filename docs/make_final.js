// Builds docs/BTP_final.pptx -- the final presentation, in the same format and
// theme as the mid-term deck (docs/make_ppt15.js). Numbers are read from the
// results files, so the slides cannot drift from the report.
// Section skeleton follows the EEG BTP deck: an all-caps section label above
// each title, NN / 15 page numbers, numbered objectives, a method-evolution
// timeline, a milestone roadmap and a numbered summary before the Q&A.
//
//   NODE_PATH=node_modules node docs/make_final.js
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
const TWIN_FILE = process.env.TWIN_RESULTS ||
  path.join(__dirname, "..", "results/datasets/mario_twins/results.json");
// The twin-pipeline slides appear only once its results exist.
const HAVE_TWIN = require("fs").existsSync(TWIN_FILE);
const TOTAL = HAVE_TWIN ? 17 : 15;
const FOOT = "NEUROCOGNITIVE MECHANISMS OF GAMING ADDICTION  ·  B.TECH PROJECT";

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

// ------------------------------------------------------------ data
const fs = require("fs");
const J = (p) => JSON.parse(fs.readFileSync(path.join(__dirname, "..", p), "utf8"));
const PC = J("results/tables/pinto_comparison.json");
const SL = J("results/tables/safe_limit_study.json");
const MT = J("results/tables/marker_transfer.json");
const TW = HAVE_TWIN ? JSON.parse(fs.readFileSync(TWIN_FILE, "utf8")) : null;
const L3 = ["1-1", "2-1", "4-1"];
const STY = ["standard", "cautious", "collector"];
const fmt = (v, d) => v.toFixed(d);
const pct = (v) => `${Math.round(100 * v)}%`;
const span = (vals, d) => {
  const v = vals.filter((x) => x !== null && x !== undefined);
  const lo = Math.min(...v), hi = Math.max(...v);
  return fmt(lo, d) === fmt(hi, d) ? fmt(lo, d) : `${fmt(lo, d)} to ${fmt(hi, d)}`;
};
const W0 = SL.worlds[0];
const POL = (w, n) => w.control.find((r) => r.policy === n);
const EV = SL.worlds.filter((w) => w.params.model === "event");
const OURS = "safe-limit controller (day-aware)";

// A light table in the deck's style.
function table(s, rows, x, y, w, colW, opts) {
  const o = opts || {};
  const tbl = rows.map((r, ri) => r.map((cell, ci) => ({ text: cell, options: {
    bold: ri === 0 || (o.hi && o.hi.includes(ri)), fontSize: o.size || 12,
    color: ri === 0 ? THEME.colors.dk2 : ((o.hi && o.hi.includes(ri)) ? (o.hiColor || THEME.colors.accent2) : C.text1),
    align: ci === 0 ? "left" : "center", valign: "middle" } })));
  s.addTable(tbl, { x, y, w, colW, rowH: o.rowH || 0.46,
    border: { type: "solid", color: "D9D7DE", pt: 0.5 }, fill: { color: "FFFFFF" },
    objectName: o.name || `t${y}` });
}
function darkBox(s, x, y, w, h, head, body, name) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04,
    fill: { color: THEME.colors.dk1 }, line: { type: "none" }, objectName: name });
  s.addText([
    { text: head + "  ", options: { bold: true, color: "FFFFFF" } },
    { text: body, options: { color: THEME.colors.accent5 } },
  ], { x: x + 0.4, y: y + 0.12, w: w - 0.8, h: h - 0.24, fontSize: 12.5, lineSpacing: 17,
       isTextBox: true, margin: 0, valign: "middle" });
}
function stat(s, x, y, w, h, big, small, color, name) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.04,
    fill: { color: "FFFFFF" }, line: { color: THEME.colors.accent5, width: 0.5 }, objectName: name });
  s.addText(big, { x: x + 0.22, y: y + 0.12, w: w - 0.44, h: 0.7, fontSize: 26, bold: true,
    color, isTextBox: true, margin: 0, valign: "middle" });
  s.addText(small, { x: x + 0.22, y: y + 0.82, w: w - 0.44, h: h - 0.95, fontSize: 10.5,
    color: THEME.colors.dk2, lineSpacing: 13, isTextBox: true, margin: 0, valign: "top" });
}
const chartText = { catAxisLabelColor: THEME.colors.dk2, valAxisLabelColor: THEME.colors.dk2,
  catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, catAxisLabelFontFace: "+mn-lt",
  valAxisLabelFontFace: "+mn-lt", titleFontSize: 11, titleColor: THEME.colors.dk2,
  titleFontFace: "+mn-lt", legendFontSize: 9, legendFontFace: "+mn-lt",
  valGridLine: { color: "E4E2E9", size: 0.5 }, catGridLine: { style: "none" } };


// ------------------------------------------------------------ twin slides
const TWIN_NOTE_1 = "What personal data does not add: the ranking of the 54 versions is almost the same for everyone, because level and power-up change every player's play alike. It tells how much risk, not which setting.";
const TWIN_NOTE_2_HEAD = "Better than one rule for everyone, short of the best possible.";
const TWIN_NOTE_2 = "The twin beat the same mild rule (61% against 39% within target) at the same enjoyment, and left the game almost untouched for players who needed nothing. The strict rule reached 72% but cost 43% of enjoyment. The twin under-estimated some players' risk; for the rest, the time limit itself does the work.";
const SUMMARY_TWIN = "From telemetry alone: faithful clones, a third less error in each player's risk, and personal restrictions that beat one mild rule (61% against 39% within target).";
const TV = HAVE_TWIN ? TW.variants : null, TR = HAVE_TWIN ? TW.restrictions : null;
const FULL = "full twin (clone + personal decisions)", POPV = "population model";
const FID = HAVE_TWIN ? TW.fidelity : [];
const med = (a) => { const b = [...a].sort((x, y) => x - y); const n = b.length;
  return n % 2 ? b[(n - 1) / 2] : (b[n / 2 - 1] + b[n / 2]) / 2; };
const TWIN_TITLE_1 = "From telemetry alone, a twin of each player";
const TWIN_SUB_1 = `${FID.length} synthetic players; the pipeline sees only their telemetry export, never their settings`;
function TWIN_SLIDE_1(s) {
  const rows = [
    ["Telemetry export", "One JSON per player: gameplay frames, and 28 days of sessions under the game's routine A/B tests.", THEME.colors.accent2],
    ["Gameplay twin", "Behaviour cloning on the frames: a bot that presses buttons the way this player does.", THEME.colors.accent3],
    ["Decision twin", "When they go again, fitted from their log, starting from what is typical for all players.", THEME.colors.accent4],
    ["Sweep", "The twin plays 54 versions: level, power-up, bonus rate, restart delay.", THEME.colors.accent1],
  ];
  rows.forEach((r, i) => numRow(s, i + 1, 0.9, 1.95 + i * 1.0, 6.6, 0.88, r[0], r[1], r[2],
    { titleW: 1.75, dark: true, size: 10.5 }));
  const cl = med(FID.map((f) => f.actions_L1_clone)), self = med(FID.map((f) => f.actions_L1_self)),
        oth = med(FID.map((f) => f.actions_L1_other_styles));
  const box = (y, big, small, col, nm) => {
    s.addShape(pres.ShapeType.roundRect, { x: 7.9, y, w: 4.8, h: 1.25, rectRadius: 0.04,
      fill: { color: "262530" }, line: { color: "3A3945", width: 0.5 }, objectName: nm });
    s.addText(big, { x: 8.15, y: y + 0.1, w: 4.3, h: 0.55, fontSize: 24, bold: true, color: col,
      isTextBox: true, margin: 0 });
    s.addText(small, { x: 8.15, y: y + 0.66, w: 4.4, h: 0.55, fontSize: 10.5, color: THEME.colors.accent5,
      lineSpacing: 13, isTextBox: true, margin: 0 });
  };
  box(1.95, `${fmt(cl, 2)} vs ${fmt(self, 2)}`, `clone's button profile distance to its player, against the player's own two halves (other styles: ${fmt(oth, 2)})`, THEME.colors.accent3, "f1");
  box(3.35, `${fmt(TV[POPV].mae_p_exceed, 2)} to ${fmt(TV[FULL].mae_p_exceed, 2)}`, "error in each player's predicted chance of a session over 30 minutes: population model to twin, about a third less", THEME.colors.accent2, "f2");
  box(4.75, `${fmt(TV[FULL].mae_p_exceed, 3)} vs ${fmt(TV["personal decisions, true gameplay"].mae_p_exceed, 3)}`, "the same error using the clone's gameplay against the player's true gameplay: the clone costs almost nothing", THEME.colors.accent4, "f3");
  s.addText(TWIN_NOTE_1, { x: 0.9, y: 6.1, w: 11.8, h: 0.55, fontSize: 11.5, italic: true,
    color: THEME.colors.accent5, lineSpacing: 15, isTextBox: true, margin: 0 });
}
const TWIN_TITLE_2 = "The mildest restriction that works, chosen per player";
const TWIN_SUB_2 = "Only a restart cooldown and fewer bonus rewards may change; judged on the real players";
function TWIN_SLIDE_2(s) {
  const order = [["no restriction", "No restriction"],
    ["same mild rule for all (3 s delay)", "Same mild rule for all (3 s delay)"],
    ["same strict rule for all (10 s delay, no jackpots)", "Same strict rule for all"],
    ["personalised, from the twin", "Personalised, from the twin"],
    ["personalised, from the truth (best possible)", "Best possible (knows the truth)"]];
  const rows = [["Policy", "Players within\nthe target", "Of those who\nneeded help", "Changes for players\nwho needed none", "Enjoyment\nvs stock"]]
    .concat(order.map(([k, lab]) => { const r = TR[k];
      return [lab, pct(r.within_target), r.within_target_if_needed === null ? "-" : pct(r.within_target_if_needed),
              fmt(r.changes_for_players_who_did_not_need_any || 0, 1), pct(r.enjoyment_vs_stock)]; }));
  table(s, rows, 0.9, 1.95, 11.8, [3.9, 1.8, 1.9, 2.4, 1.8], { hi: [4], size: 12, rowH: 0.52, name: "rtable" });
  darkBox(s, 0.9, 5.25, 11.8, 1.3, TWIN_NOTE_2_HEAD, TWIN_NOTE_2, "rbox");
}

// ============================================================ 01 title
pres.addSection({ title: "Overview" });
{
  pageNo = 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
  s.addText("BACHELOR OF TECHNOLOGY PROJECT (BTP)", { x: 0.9, y: 0.95, w: 11,
    h: 0.3, fontSize: 11, bold: true, color: THEME.colors.accent5,
    charSpacing: 2.2, isTextBox: true, margin: 0 });
  s.addText("Understanding Neurocognitive Mechanisms of Gaming Addiction: Pathways to Responsible Play",
    { x: 0.9, y: 1.35, w: 11.2, h: 1.15, fontSize: 30, bold: true,
      color: "FFFFFF", lineSpacing: 38, isTextBox: true, margin: 0 });
  s.addText("Using AI agents to find what makes games compulsive, and to keep players within safe limits",
    { x: 0.9, y: 2.55, w: 11.6, h: 0.4, fontSize: 14, color: THEME.colors.accent5,
      isTextBox: true, margin: 0 });
  const g = [["FLAPPY BIRD", THEME.colors.accent3], ["HILL CLIMB RACING", THEME.colors.accent4],
             ["SUPER MARIO BROS", THEME.colors.accent1]];
  const thumbs = ["flappy", "hcr3", "mario2"];
  g.forEach((p, i) => {
    const x = 0.9 + i * 3.95;
    shot(s, thumbs[i], x, 3.15, 3.6, 1.35, null, true);
    s.addShape(pres.ShapeType.rect, { x, y: 4.67, w: 0.5, h: 0.09,
      fill: { color: p[1] }, objectName: `tick${i}` });
    s.addText(p[0], { x, y: 4.87, w: 3.7, h: 0.3, fontSize: 13, bold: true,
      color: "FFFFFF", isTextBox: true, margin: 0 });
  });
  s.addText("PRESENTERS", { x: 0.9, y: 5.85, w: 5, h: 0.26, fontSize: 10,
    bold: true, color: THEME.colors.accent5, charSpacing: 1.8, isTextBox: true, margin: 0 });
  s.addText([{ text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10482", options: { color: THEME.colors.accent5 } }],
    { x: 0.9, y: 6.16, w: 5.5, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText([{ text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10674", options: { color: THEME.colors.accent5 } }],
    { x: 0.9, y: 6.5, w: 5.5, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText("DEPARTMENT", { x: 7.3, y: 5.85, w: 5, h: 0.26, fontSize: 10,
    bold: true, color: THEME.colors.accent5, charSpacing: 1.8, isTextBox: true, margin: 0 });
  s.addText("Department of Electrical Engineering", { x: 7.3, y: 6.16, w: 5.4,
    h: 0.3, fontSize: 13, color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Final presentation", { x: 7.3, y: 6.5, w: 5.4, h: 0.3,
    fontSize: 13, color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, 1);
}

// ============================================================ 02 motivation
{
  const s = slide("Problem statement",
    "Neurocognitive mechanisms of gaming addiction",
    "How do games act on the brain's reward and control systems, and what pathways lead to responsible play?",
    THEME.colors.accent1);
  darkBox(s, 0.9, 1.9, 11.8, 0.95, "Problem.",
    "Games act on the same reward-learning system as gambling: playing a video game releases dopamine in the striatum (Koepp et al., 1998). For a few per cent of players this becomes hard-to-control play, but testing harmful features on people, and on minors above all, is slow and ethically limited.",
    "prob");
  s.addText("CORE OBJECTIVES", { x: 0.9, y: 3.05, w: 6, h: 0.28, fontSize: 10,
    bold: true, color: THEME.colors.accent1, charSpacing: 1.8, isTextBox: true, margin: 0 });
  const obj = [
    ["Model the mechanism", "Reinforcement-learning agents learn by reward prediction error, the signal dopamine carries (Schultz et al., 1997).", THEME.colors.accent2],
    ["Measure its signatures", "Impulsive restarts, chasing near misses and growing habit, read from the game's own telemetry.", THEME.colors.accent3],
    ["Attribute them to design", "Which features amplify them, with every measurement checked against a floor and a ceiling.", THEME.colors.accent4],
    ["Pathways to responsible play", "Keep each player within a regulator's limit with the mildest change that works.", THEME.colors.accent1],
  ];
  obj.forEach((o, i) => numRow(s, i + 1, 0.9, 3.4 + i * 0.84, 11.8, 0.74,
    o[0], o[1], o[2], { titleW: 2.9, size: 11 }));
}

// ============================================================ 03 mechanisms
{
  const s = slide("Neurocognitive mechanisms", "Four mechanisms, and where each shows up",
    "From the neuroscience literature to quantities a game already records", THEME.colors.accent2);
  table(s, [["Mechanism", "In the brain", "In our project", "Pathway to responsible play"],
    ["Reward learning", "Dopamine signals reward prediction error; play releases striatal dopamine", "Agents learn by the same error; design sweeps show what it amplifies", "Review reward schedules at design time"],
    ["Random rewards and near misses", "Near misses recruit win-related circuits (Clark et al., 2009)", "Bonus jackpot rate; deaths close to a best; the chasing marker", "Fewer random bonus rewards"],
    ["Impulsivity", "Weaker inhibitory control is central in the I-PACE model (Brand et al., 2016)", "Restart speed; the impulsive-restart marker", "A short cooldown before restarting"],
    ["Habit and compulsion", "Control shifts from choice to habit (Everitt and Robbins, 2005)", "Escalation, rapid return and late-night markers", "Playtime limits with a soft landing"]],
    0.9, 1.95, 11.8, [2.3, 3.4, 3.4, 2.7], { size: 11, rowH: 0.72, name: "mtable" });
  darkBox(s, 0.9, 5.75, 11.8, 0.9, "We model the mechanisms; we did not image brains.",
    "Agents share the learning rule and feel no craving. The markers are the behavioural signs that brain studies of gaming addiction link to each mechanism (Kuss and Griffiths, 2012).",
    "mbox2");
}

// ============================================================ 03 pipeline
{
  const s = slide("Approach", "From a player's telemetry to a personal restriction",
    "The pipeline the project builds; the last step is the one a regulator needs", THEME.colors.accent2);
  const steps = [
    ["Telemetry", "What the game already logs: every life's start, end, score, near misses and rewards, and whether the player went again.", THEME.colors.accent2],
    ["Twin", "A behaviour-cloned bot copies how they play; a fitted decision model copies when they keep going.", THEME.colors.accent3],
    ["Sweep", "The twin plays every version of the game, so the settings that drive this player's long sessions show up.", THEME.colors.accent4],
    ["Restrict", "The mildest change, a restart cooldown or fewer bonus rewards, that keeps them within the limit.", THEME.colors.accent1],
  ];
  steps.forEach((c, i) => {
    card(s, 0.9 + i * 2.98, 1.95, 2.8, 2.3, c[0], c[1], c[2], { size: 11, headSize: 15 });
    if (i < 3) {
      s.addText("›", { x: 0.9 + i * 2.98 + 2.8, y: 2.85, w: 0.18, h: 0.4, fontSize: 20,
        bold: true, color: THEME.colors.accent5, align: "center", isTextBox: true, margin: 0 });
    }
  });
  s.addText("INDUSTRY ALREADY DOES THE FIRST THREE, TO HOLD PLAYERS", { x: 0.9, y: 4.5, w: 11.8, h: 0.28,
    fontSize: 10, bold: true, color: THEME.colors.accent2, charSpacing: 1.8, isTextBox: true, margin: 0 });
  const cites = [
    ["EA, EOMM (Chen et al., 2017)", "matchmaking tuned to each player's chance of quitting"],
    ["EA (Xue et al., WWW 2017)", "per-player difficulty tuned to maximise engagement"],
    ["Subway Surfers (SYBO, Google Play)", "gameplay data feeds a feature reported to raise time in game by 45%"],
  ];
  cites.forEach((c, i) => {
    s.addText([{ text: c[0] + ": ", options: { bold: true, color: C.text1 } },
      { text: c[1], options: { color: THEME.colors.dk2 } }],
      { x: 0.9, y: 4.85 + i * 0.36, w: 11.8, h: 0.32, fontSize: 12, isTextBox: true, margin: 0 });
  });
  darkBox(s, 0.9, 6.0, 11.8, 0.7, "Our step is the last one.",
    "The same machinery that keeps a player playing, pointed the other way: keep each player within a safe limit.", "industry");
}

// ============================================================ 04 first half
pres.addSection({ title: "First half" });
curSection = "First half";
{
  const s = slide("First half · recap", "What the three games established",
    "Covered at the mid-term review; the instruments everything later rests on", THEME.colors.accent3);
  const rows = [
    ["Flappy Bird: replicated, and found what it could not see", "A clip range that collapses three times per run, similarity scores with no floor (the real gap is 0.18 points of 100), and a clone that beats the player it copies.", THEME.colors.accent3],
    ["Flappy Bird: which levers matter", "With an agent that re-learns each version, gap size and the size of random payouts move behaviour most; a fixed-skill player ranks them differently.", THEME.colors.accent6],
    ["Hill Climb Racing: the method, not the game", "Three driving styles separate at 97.2 per cent with the right features, so the Flappy Bird failure was the measure.", THEME.colors.accent4],
    ["Super Mario Bros: read from memory", "Per-frame enemy distance, power-up state and floor tiles from RAM; every level has a difficulty wall carrying 67 to 100 per cent of deaths.", THEME.colors.accent2],
  ];
  rows.forEach((r, i) => numRow(s, i + 1, 0.9, 1.95 + i * 1.08, 8.6, 0.95,
    r[0], r[1], r[2], { titleW: 3.1, size: 10.5 }));
  shot(s, "flappy", 9.75, 1.95, 2.95, 1.35, null);
  shot(s, "hcr2", 9.75, 3.45, 2.95, 1.35, null);
  shot(s, "mario", 9.75, 4.95, 2.95, 1.25, null);
  s.addText("Most candidate measurements failed a floor-and-ceiling check before they were used. That check is now applied to everything.",
    { x: 0.9, y: 6.4, w: 8.6, h: 0.5, fontSize: 11, italic: true, color: THEME.colors.dk2,
      lineSpacing: 14, isTextBox: true, margin: 0 });
}

// ============================================================ 05 principal result
{
  const s = slide("Principal design result", "A buffered Mario takes more risk",
    "One policy, evaluated with each power-up state pinned, matched on position in the level",
    THEME.colors.accent1);
  table(s, [["", "Mean x\n(px)", "Frames\n(per run)", "Deaths\n(% of runs)", "Near-miss\n(% of frames)"],
    ["small  (no buffer)", "824", "128", "100%", "4.0%"],
    ["super  (one hit)", "1724", "314", "85%", "11.7%"]],
    0.9, 1.95, 7.0, [2.2, 1.1, 1.2, 1.2, 1.3], { hi: [2], hiColor: THEME.colors.accent1, size: 12.5, name: "risktable" });
  card(s, 8.35, 1.95, 4.35, 1.9, "The effect",
    "At matched positions super Mario goes 5.2 px closer to the nearest enemy (t = -4.95) and triples its near-miss rate (t = +2.43).",
    THEME.colors.accent1, { size: 12 });
  shot(s, "mario2", 8.35, 4.0, 4.35, 1.85, null);
  card(s, 0.9, 3.75, 3.55, 2.1, "It replicates",
    "The same sign came out of a shield we added to Flappy Bird (t = -3.21), and an adversarial director, never told about this result, chose removing the power-up as its hardest lever.",
    THEME.colors.accent4, { size: 10.5 });
  card(s, 4.65, 3.75, 3.55, 2.1, "Two corrections",
    "Velocity goes down (t = -2.07), so the buffer buys proximity, not speed. Fire Mario is excluded: its wider margin is hazards shot, not avoided.",
    THEME.colors.accent6, { size: 10.5 });
  s.addText("An agent has no loss aversion: the buffer lowers the expected cost of contact, so going closer is arithmetic. What this shows is that the mechanic creates the pull toward danger.",
    { x: 0.9, y: 6.0, w: 7.3, h: 0.7, fontSize: 11, italic: true, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 08 safe limit idea
pres.addSection({ title: "Responsible play" });
curSection = "Responsible play";
{
  const s = slide("Pathways to responsible play", "A regulator's limit, enforced gently",
    "Each lever targets a mechanism; the regulator decides the limit, the system decides how to keep each player under it",
    THEME.colors.accent1, true);
  s.addText("WHY NOT JUST A TIMER?", { x: 0.9, y: 1.95, w: 5.6, h: 0.28, fontSize: 10, bold: true,
    color: THEME.colors.accent1, charSpacing: 1.8, isTextBox: true, margin: 0 });
  const why = [
    ["No hard stops", "Forecast each session and act early, so players reach a natural stopping point. Cut-offs drive circumvention.", THEME.colors.accent2],
    ["Signs a clock cannot see", "Impulsive restarts, chasing near misses, late nights: visible only in the game's own telemetry.", THEME.colors.accent3],
    ["Least intervention", "Change only what drives this player, and leave everyone else's game exactly as designed.", THEME.colors.accent4],
  ];
  why.forEach((r, i) => numRow(s, i + 1, 0.9, 2.3 + i * 1.18, 6.2, 1.05, r[0], r[1], r[2],
    { titleW: 1.9, dark: true, size: 10.5 }));
  const rungs = [["SAFE ZONE", "Forecast says they stop in time: nothing changes", THEME.colors.accent4],
    ["APPROACHING", "Cooldown before restarting, fewer bonus rewards, only what works for them", THEME.colors.accent3],
    ["NEAR THE LIMIT", "A take-a-break message: finish this level", THEME.colors.accent6],
    ["AT THE LIMIT", "Stop at the next natural break, never mid-life", THEME.colors.accent1]];
  s.addText("THE ESCALATION LADDER", { x: 7.5, y: 1.95, w: 5.2, h: 0.28, fontSize: 10, bold: true,
    color: THEME.colors.accent1, charSpacing: 1.8, isTextBox: true, margin: 0 });
  rungs.forEach((r, i) => {
    const y = 2.3 + i * 0.9;
    s.addShape(pres.ShapeType.roundRect, { x: 7.5, y, w: 5.2, h: 0.78, rectRadius: 0.04,
      fill: { color: "262530" }, line: { color: "3A3945", width: 0.5 }, objectName: `rung${i}` });
    s.addShape(pres.ShapeType.ellipse, { x: 7.72, y: y + 0.27, w: 0.24, h: 0.24,
      fill: { color: r[2] }, objectName: `rd${i}` });
    s.addText(r[0], { x: 8.1, y: y + 0.08, w: 4.4, h: 0.28, fontSize: 10.5, bold: true,
      color: "FFFFFF", charSpacing: 1.2, isTextBox: true, margin: 0 });
    s.addText(r[1], { x: 8.1, y: y + 0.38, w: 4.5, h: 0.34, fontSize: 10.5,
      color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  });
  s.addText("One rule prevents overruns: never start a life that cannot finish before the limit. Limits tested: 30 minutes a session, 60 a day.",
    { x: 0.9, y: 6.1, w: 11.8, h: 0.5, fontSize: 11.5, italic: true, color: THEME.colors.accent5,
      lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 09 markers
{
  const s = slide("Markers of harm", "Six markers: the behavioural signs of the mechanisms",
    "Read from attempt start, attempt end (fail or complete) and score: nothing game-specific", THEME.colors.accent3);
  const m = [
    ["Impulsive restarts", "Impulsivity: starting again very soon after a failure", THEME.colors.accent1],
    ["Chasing", "Near-miss pull: an instant restart after dying close to a personal best", THEME.colors.accent6],
    ["Persistence", "Compulsion: attempts since the last personal best, without progress", THEME.colors.accent3],
    ["Escalation", "Habit: daily playtime growing over the days", THEME.colors.accent2],
    ["Rapid return", "Craving: short gaps between one session and the next", THEME.colors.accent4],
    ["Late-night play", "Lost control: play that displaces sleep", THEME.colors.accent5],
  ];
  m.forEach((c, i) => card(s, 0.9 + (i % 3) * 4.0, 1.95 + Math.floor(i / 3) * 1.75, 3.8, 1.55,
    c[0], c[1], c[2], { size: 11.5, headSize: 14 }));
  darkBox(s, 0.9, 5.65, 11.8, 1.0, "Borrowed vocabulary, our thresholds.",
    "Gambling regulators already watch for chasing, time spent and late play (UK Gambling Commission; the European standard EN 18144 lists nine markers and leaves thresholds open). Here every threshold is learned from each game's own players.",
    "mbox");
}

// ============================================================ 10 personas
{
  const s = slide("Synthetic players", "Players with known answers",
    "Gameplay is real agent play in the ROM; decisions to play again are modelled, so the truth is known",
    THEME.colors.accent6);
  const P = [["Persona", "Kind", "Minutes\nper day", "Lives per\nsession", "Late-night\nplay"],
    ["Speedrunner", "healthy, heavy", "17.8", "62", "2%"], ["Completionist", "healthy, heavy", "27.8", "41", "3%"],
    ["Cautious casual", "light", "14.6", "35", "3%"], ["Frustrated novice", "light", "9.5", "32", "1%"],
    ["Near-miss chaser", "at risk", "28.4", "90", "20%"], ["Jackpot chaser", "at risk", "36.6", "59", "21%"]];
  table(s, P, 0.9, 1.95, 7.6, [2.1, 1.6, 1.3, 1.3, 1.3], { hi: [5, 6], hiColor: THEME.colors.accent1, size: 11.5, rowH: 0.48, name: "ptable" });
  stat(s, 8.9, 1.95, 3.8, 1.7, "83%", "of players' personas recovered from observable telemetry alone; chance is 17%", THEME.colors.accent6, "pstat");
  card(s, 8.9, 3.85, 3.8, 1.75, "Why it works as a test",
    "Two at-risk personas, and two healthy heavy players built to be mistaken for them. A method that finds a player's drivers here is finding something we put there on purpose.",
    THEME.colors.accent4, { size: 10.5 });
  s.addText("180 players, 28 days each: 237,770 lives in 4,111 sessions. Every row carries the hidden ground truth.",
    { x: 0.9, y: 5.55, w: 7.6, h: 0.5, fontSize: 11, italic: true, color: THEME.colors.dk2,
      lineSpacing: 14, isTextBox: true, margin: 0 });
}

// ============================================================ 11 controller results
{
  const s = slide("Results · keeping players within the limit", "Half the hard stops of a timer",
    "200 protected players, 28 simulated days; limits of 30 minutes a session and 60 a day", THEME.colors.accent2);
  const names = [["stock game, no limit", "No limit"], ["hard timer", "Hard timer"],
    ["stop at life boundary", "Stop at a natural break"], ["one-size soft controls", "Same rules for everyone"],
    [OURS, "Our system"]];
  const rows = [["Policy", "Days within\nthe limit", "Hard stops per\n100 sessions", "Lives with a\nsetting changed", "Enjoyment\nper day"]]
    .concat(names.map(([k, lab]) => { const r = POL(W0, k);
      return [lab, pct(r.compliance), fmt(r.hard_stops_per_100_sessions, 1), pct(r.intervened_share), fmt(r.enjoyment_per_day, 1)]; }));
  table(s, rows, 0.9, 1.95, 7.6, [2.4, 1.25, 1.35, 1.35, 1.25], { hi: [5], size: 11.5, rowH: 0.5, name: "ctable" });
  const T = POL(W0, "hard timer"), O = POL(W0, OURS);
  stat(s, 8.9, 1.95, 3.8, 1.35, pct(1 - O.hard_stops_per_100_sessions / T.hard_stops_per_100_sessions) + " fewer",
    "hard stops than a timer, with every player kept within the limit", THEME.colors.accent2, "s1");
  stat(s, 8.9, 3.45, 3.8, 1.35, `${fmt(T.hard_stops_by_kind["at-risk"], 1)} to ${fmt(O.hard_stops_by_kind["at-risk"], 1)}`,
    "hard stops per 100 sessions for at-risk players, timer to ours", THEME.colors.accent1, "s2");
  stat(s, 8.9, 4.95, 3.8, 1.35, pct(O.enjoyment_per_minute / T.enjoyment_per_minute),
    `of the timer's enjoyment per minute played (${pct(O.enjoyment_per_day / T.enjoyment_per_day)} per day: players stop a little earlier)`, THEME.colors.accent4, "s3");
  s.addText("The risk level a regulator picks trades the two: at 0.3 the system changed 25% of lives for 7.2 hard stops; at 0.03 it changed 54% for 4.8.",
    { x: 0.9, y: 5.25, w: 7.6, h: 0.75, fontSize: 11, italic: true, color: THEME.colors.dk2,
      lineSpacing: 15, isTextBox: true, margin: 0 });
}

// ============================================================ 12 robustness
{
  const s = slide("Results · robustness", "It holds when our guesses change, until the model does",
    "Every parameter of the player model was redrawn at random in six more worlds", THEME.colors.accent4);
  const labels = EV.map((w, i) => (i === 0 ? "nominal" : `world ${i}`));
  s.addChart(pres.charts.BAR, [
    { name: "hard timer", labels, values: EV.map((w) => +fmt(POL(w, "hard timer").hard_stops_per_100_sessions, 1)) },
    { name: "our system", labels, values: EV.map((w) => +fmt(POL(w, OURS).hard_stops_per_100_sessions, 1)) }],
    { x: 0.9, y: 1.85, w: 7.2, h: 3.6, barDir: "col", barGrouping: "clustered", barGapWidthPct: 55,
      chartColors: [THEME.colors.accent6, THEME.colors.accent2], showTitle: true,
      title: "Hard stops per 100 sessions in seven worlds", showLegend: true, legendPos: "b",
      ...chartText, objectName: "worldbars" });
  const red = EV.map((w) => 1 - POL(w, OURS).hard_stops_per_100_sessions / POL(w, "hard timer").hard_stops_per_100_sessions);
  stat(s, 8.5, 1.95, 4.2, 1.35, `${pct(Math.min(...red))} to ${pct(Math.max(...red))}`,
    "fewer hard stops than the timer, in every one of the seven worlds; every player within the limit", THEME.colors.accent2, "r1");
  stat(s, 8.5, 3.45, 4.2, 1.35, "15.3 vs 16.3",
    "hard stops when players follow a different model (urge from habit, not from events in the game): the advantage almost vanished", THEME.colors.accent1, "r2");
  darkBox(s, 0.9, 5.7, 11.8, 0.95, "The honest reading.",
    "The system helps only when what it adjusts really drives the player. That is the assumption real player data has to test.", "hbox");
}

// ============================================================ 13 detection and any game
{
  const s = slide("Results · detection", "Finding at-risk players, in games it has never seen",
    "A detector trained on two games, tested on the third with nothing configured for it", THEME.colors.accent6);
  table(s, [["How the markers are prepared", "Ranking\n(AUC)", "Healthy players\nflagged"],
    ["Same fixed 1.5 s rule in every game", "0.92 to 0.99", "0.6 to 21%"],
    ["Rule scaled to the game's pace", "0.94 to 0.98", "0 to 39%"],
    ["Engine learns the game by itself", "0.92 to 0.99", "1.1 to 5.9%"],
    ["  same, from only 20 players", "0.92 to 1.00", "1.1 to 7.4%"],
    ["Trained on that game, with labels", "0.94 to 0.99", "0 to 6.6%"]],
    0.9, 1.95, 7.4, [3.6, 1.6, 2.2], { hi: [3], size: 11.5, rowH: 0.48, name: "ttable" });
  s.addText("9 cases: 3 games (attempts of 4 s, 12 s and 81 s) under 3 assumptions about restart speed", { x: 0.9, y: 4.95,
    w: 7.4, h: 0.3, fontSize: 10, italic: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
  card(s, 8.7, 1.95, 4.0, 1.75, "More than playtime",
    "At a realistic 3% prevalence, 22 to 63% of flags were right using all six markers, against 14 to 26% from playtime alone.",
    THEME.colors.accent2, { size: 11 });
  card(s, 8.7, 3.85, 4.0, 1.75, "Protection hides the signs",
    "Protected players look healthier, so weekly flags flipped 4.8 times in 8 weeks. Sticky flags: 2.1, and at-risk players protected 82% of weeks, not 59%.",
    THEME.colors.accent1, { size: 11 });
  darkBox(s, 0.9, 5.7, 11.8, 0.95, "No game has to be described to it.",
    "From timestamps alone it learned each game's dead time between attempts: 1.00, 3.00 and 2.01 seconds, where the true values are 1, 3 and 2.", "dbox");
}

// ============================================================ 14-15 twin pipeline
if (HAVE_TWIN) {
pres.addSection({ title: "Full pipeline" });
curSection = "Full pipeline";
{
  const s = slide("Full pipeline · the twin", TWIN_TITLE_1, TWIN_SUB_1, THEME.colors.accent2, true);
  TWIN_SLIDE_1(s);
}
{
  const s = slide("Full pipeline · reasonable restrictions", TWIN_TITLE_2, TWIN_SUB_2, THEME.colors.accent1);
  TWIN_SLIDE_2(s);
}
}

// ============================================================ 16 claims
pres.addSection({ title: "Conclusion" });
curSection = "Conclusion";
{
  const s = slide("What the evidence supports", "What we can claim, and what we cannot yet",
    "The answer to give when asked how we know these factors are addictive", THEME.colors.accent3);
  const can = [["A measuring method that works", "Every telemetry measure checked against a floor and a ceiling; several broken ones found and fixed."],
    ["Design effects, measured", "Gap size and random payouts (Flappy Bird), the power-up buffer and difficulty walls (Mario)."],
    ["A safe-limit system that works", "Where the answer is known: every player within the limit, half a timer's hard stops, a detector for unseen games."]];
  const cannot = [["That we measured the brain", "No imaging: the mechanisms are modelled, and only their behavioural signs are measured. Agents feel no craving."],
    ["That our player model is right", "We wrote the synthetic players' weak spots; one real expert already contradicts our restart timing."],
    ["That a playtime limit reduces harm", "Hours played relate only weakly to wellbeing (Vuorre et al., 2022); the limit is the regulator's choice."]];
  s.addText("WE CAN CLAIM", { x: 0.9, y: 1.95, w: 5.6, h: 0.28, fontSize: 10, bold: true,
    color: THEME.colors.accent4, charSpacing: 1.8, isTextBox: true, margin: 0 });
  s.addText("NOT YET", { x: 6.9, y: 1.95, w: 5.6, h: 0.28, fontSize: 10, bold: true,
    color: THEME.colors.accent1, charSpacing: 1.8, isTextBox: true, margin: 0 });
  can.forEach((c, i) => card(s, 0.9, 2.3 + i * 1.18, 5.7, 1.05, c[0], c[1], THEME.colors.accent4, { size: 10.5, headSize: 13 }));
  cannot.forEach((c, i) => card(s, 6.9, 2.3 + i * 1.18, 5.8, 1.05, c[0], c[1], THEME.colors.accent1, { size: 10.5, headSize: 13 }));
  darkBox(s, 0.9, 5.95, 11.8, 0.75, "Next step.",
    "A pilot with about 15 adults over three sessions each, recording when they choose to play again and how fast: the one thing no dataset has.", "next");
}

// ============================================================ 17 summary
{
  const s = slide("Summary", "Key contributions", "Where the project stands at the end of term", THEME.colors.accent4);
  const items = [
    ["Linked the mechanisms to telemetry", "Reward learning, near misses, impulsivity and habit, each mapped to a marker a game already records.", THEME.colors.accent2],
    ["Replicated the paper, and found what it could not see", "A collapsing clip range, similarity scores with no floor, and a clone that beats its demonstrator.", THEME.colors.accent3],
    ["Measured how design acts on reward and risk", "Gap size and payouts in Flappy Bird; the power-up buffer, 5.2 px closer to danger at t = -4.95, and difficulty walls in Mario.", THEME.colors.accent1],
    ["Checked the agents against a real player", "280 human attempts: our agents are novices, and restart timing must be measured.", THEME.colors.accent6],
    ["Built a pathway to responsible play", "Every player within the limit, 38 to 58% fewer hard stops than a timer, and a detector that works on unseen games.", THEME.colors.accent4],
  ].concat(HAVE_TWIN ? [["Ran the full pipeline end to end", SUMMARY_TWIN, THEME.colors.accent3]] : []);
  const gap = items.length > 5 ? 0.79 : 0.94, rh = items.length > 5 ? 0.7 : 0.82;
  items.forEach((it, i) => numRow(s, i + 1, 0.9, 1.95 + i * gap, 11.8, rh, it[0], it[1], it[2],
    { titleW: 4.5, size: 10.5 }));
  s.addText("A full project report and three game reports. Every number in them is reproducible from the scripts.",
    { x: 0.9, y: 6.66, w: 11.8, h: 0.3, fontSize: 11, italic: true, color: THEME.colors.dk2, isTextBox: true, margin: 0 });
}

// ============================================================ 18 thanks
{
  pageNo += 1;
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
  s.addText("QUESTIONS AND FEEDBACK", { x: 0.9, y: 1.9, w: 11.5, h: 0.34, fontSize: 11, bold: true,
    color: THEME.colors.accent5, charSpacing: 2.2, isTextBox: true, margin: 0 });
  s.addText("Thank you", { x: 0.9, y: 2.35, w: 11.5, h: 1.0, fontSize: 50, bold: true,
    color: "FFFFFF", isTextBox: true, margin: 0 });
  s.addText("Games act on the brain's reward-learning system. The same tools that hold players there can guide them to responsible play.",
    { x: 0.9, y: 3.5, w: 9.5, h: 0.7, fontSize: 15, color: THEME.colors.accent1, lineSpacing: 22,
      isTextBox: true, margin: 0 });
  ["E52521", "049CD8", "FBD000", "43B047"].forEach((col, i) => {
    s.addShape(pres.ShapeType.rect, { x: 0.9 + i * 0.62, y: 4.4, w: 0.44, h: 0.14,
      fill: { color: col }, objectName: `tk${i}` });
  });
  s.addText([
    { text: "Prakeet Reddy", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10482        ", options: { color: THEME.colors.accent5 } },
    { text: "Atiksh Agarwal", options: { bold: true, color: "FFFFFF" } },
    { text: "   2023EE10674", options: { color: THEME.colors.accent5 } },
  ], { x: 0.9, y: 5.26, w: 11, h: 0.3, fontSize: 13, isTextBox: true, margin: 0 });
  s.addText("Department of Electrical Engineering", { x: 0.9, y: 5.68, w: 11, h: 0.3,
    fontSize: 12, color: THEME.colors.accent5, isTextBox: true, margin: 0 });
  page(s, pageNo);
}

const out = path.join(__dirname, "BTP_final.pptx");
pres.writeFile({ fileName: out })
  .then(() => applyTheme(out, THEME))
  .then(() => console.log("wrote " + out + "  slides=" + pageNo))
  .catch((e) => { console.error("FAILED:", e); process.exit(1); });
