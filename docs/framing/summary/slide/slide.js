// One slide: how the input is fitted.   node slide.js panels_dir out.pptx
const path = require("path"), fs = require("fs"), pptxgen = require("pptxgenjs");
const skill = fs.readdirSync("/root/.claude/skills/synced").map(d => `/root/.claude/skills/synced/${d}/pptx/scripts/apply_theme.js`).find(fs.existsSync);
const [dir, out] = process.argv.slice(2), P = f => path.join(dir, f);
const THEME = { name: "CCFD", headFontFace: "Arial", bodyFontFace: "Arial", colors: {
  dk1: "222222", lt1: "FFFFFF", dk2: "1F3864", lt2: "EEF4FB", accent1: "338CED", accent2: "F4732F",
  accent3: "00B894", accent4: "8E5BD0", accent5: "C79A00", accent6: "666666", hlink: "1F3864", folHlink: "1F3864" } };
const pres = new pptxgen(); pres.layout = "LAYOUT_WIDE"; pres.title = "How the input is fitted";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
pres.defineSlideMaster({ title: "Title and graphic", background: { color: C.background1 }, objects: [
  { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.38, w: 12.1, h: 0.72, fontSize: 34, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } },
  { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 1.12, w: 12.1, h: 0.45, fontSize: 18, color: C.text1, align: "left", valign: "middle", margin: 0 }, text: "" } } ] });
const s = pres.addSlide({ masterName: "Title and graphic" });
s.addText("We fit the input, not the cortex", { placeholder: "title" });
s.addText("The cortex stays fixed. We search for how strongly, and when, to drive each of 100 input regions.", { placeholder: "body" });

const W = 2.75, G = 0.37, X = i => 0.6 + i * (W + G), top = 1.95;
// steps 2 and 3 are one loop
s.addShape(pres.ShapeType.roundRect, { x: X(1) - 0.16, y: top - 0.16, w: 2 * W + G + 0.32, h: 5.2, rectRadius: 0.12, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: "Fitting loop background" });
const steps = [
  ["Record each input alone", "1_record.png", "Drive one region once and record the wave it sends out. Repeat for all 100.", "One input region, outlined, and its wave at four moments", 2.25],
  ["Mix them", "2_mix.png", "Waves simply add up. So any input is a mix of the recordings, each with a strength and a delay.", "Six inputs drawn as waves with different strengths and delays", 2.25],
  ["Compare the FC", "3_compare.png", "Work out the FC that mix would give, and compare it with the real FC.", "FC matrices: the mix at the start, the mix after fitting, and the real FC", 2.25],
  ["Check by running it", "4_run.png", "Run the fitted input through the model from scratch and compare again.", "A moment of the full simulation on the brain", 2.05] ];
steps.forEach(([head, img, txt, alt, h], i) => {
  s.addText(String(i + 1), { isTextBox: true, shape: pres.ShapeType.ellipse, x: X(i), y: top, w: 0.42, h: 0.42, fill: { color: C.text2 }, color: C.background1, fontSize: 16, bold: true, align: "center", valign: "middle", margin: 0, objectName: `Step ${i + 1} number` });
  s.addText(head, { isTextBox: true, x: X(i) + 0.52, y: top - 0.04, w: W - 0.5, h: 0.5, fontSize: 16, bold: true, color: C.text2, valign: "middle", margin: 0, objectName: `Step ${i + 1} heading` });
  const w = i === 3 ? W : 2.25 * 5.5 / 4.5;
  s.addImage({ path: P(img), x: X(i), y: top + 0.62, w: W, h: W * (i === 3 ? 4.1 : 4.5) / 5.5, altText: alt, objectName: `Step ${i + 1} picture` });
  s.addText(txt, { isTextBox: true, x: X(i), y: top + 2.98, w: W, h: 1.12, fontSize: 14, color: C.text1, valign: "top", margin: 0, objectName: `Step ${i + 1} text` });
});
// arrows on, and the loop back
[0, 1, 2].forEach(i => s.addShape(pres.ShapeType.rightArrow, { x: X(i) + W + 0.05, y: top + 1.55, w: 0.28, h: 0.28, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: `Arrow ${i + 1} to ${i + 2}` }));
s.addText("Adjust the strengths and delays, and repeat", { isTextBox: true, shape: pres.ShapeType.leftArrow, x: X(1) + 0.1, y: top + 4.14, w: 2 * W + G - 0.2, h: 0.78, fill: { color: C.accent2 }, line: { color: C.accent2 }, color: C.background1, fontSize: 15, bold: true, align: "center", valign: "middle", margin: 0, objectName: "Loop back" });
s.addText([{ text: "0.76", options: { fontSize: 36, bold: true, color: C.accent1 } }, { text: "  match with real FC", options: { fontSize: 14, color: C.text1 } }], { isTextBox: true, x: X(3), y: top + 4.14, w: W, h: 0.78, valign: "middle", margin: 0, objectName: "Score" });
s.addNotes(fs.readFileSync(path.join(__dirname, "notes.txt"), "utf8"));
(async () => { await pres.writeFile({ fileName: out }); await require(skill).applyTheme(out, THEME); console.log("wrote", out); })();
