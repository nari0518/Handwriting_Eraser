/**
 * Synthetic-image tests for the handwriting erasure engine.
 * Run: npx tsx scripts/test_erasure.ts
 */
import { eraseHandwriting, sanitizeBoxes, type BoundingBox, type RasterImage } from '../src/lib/erasure';

// ---------- deterministic noise ----------
let seedState = 12345;
const rand = () => {
  seedState = (seedState * 1664525 + 1013904223) >>> 0;
  return seedState / 4294967296;
};
const randn = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());

// ---------- image helpers ----------
type RGB = [number, number, number];

function makeImage(w: number, h: number, base: (x: number, y: number) => RGB, noiseSigma = 0): RasterImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = base(x, y);
      const nz = noiseSigma > 0 ? randn() * noiseSigma : 0;
      const i = (y * w + x) * 4;
      data[i] = r + nz;
      data[i + 1] = g + nz;
      data[i + 2] = b + nz;
      data[i + 3] = 255;
    }
  }
  return { data, width: w, height: h };
}

function stamp(img: RasterImage, x: number, y: number, color: RGB, radius: number): void {
  const r0 = Math.ceil(radius);
  for (let dy = -r0; dy <= r0; dy++) {
    for (let dx = -r0; dx <= r0; dx++) {
      if (dx * dx + dy * dy > radius * radius) continue;
      const px = Math.round(x + dx);
      const py = Math.round(y + dy);
      if (px < 0 || py < 0 || px >= img.width || py >= img.height) continue;
      const i = (py * img.width + px) * 4;
      img.data[i] = color[0];
      img.data[i + 1] = color[1];
      img.data[i + 2] = color[2];
    }
  }
}

function drawLine(img: RasterImage, x0: number, y0: number, x1: number, y1: number, thickness: number, color: RGB): void {
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const steps = Math.max(2, Math.ceil(dist * 2));
  for (let s = 0; s <= steps; s++) {
    const t = s / steps;
    stamp(img, x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, color, thickness / 2);
  }
}

function drawDashes(img: RasterImage, x0: number, y0: number, x1: number, y1: number, thickness: number, color: RGB, dash: number, gap: number): void {
  const dist = Math.hypot(x1 - x0, y1 - y0);
  const ux = (x1 - x0) / dist;
  const uy = (y1 - y0) / dist;
  let pos = 0;
  while (pos < dist) {
    const end = Math.min(dist, pos + dash);
    drawLine(img, x0 + ux * pos, y0 + uy * pos, x0 + ux * end, y0 + uy * end, thickness, color);
    pos = end + gap;
  }
}

function fillRect(img: RasterImage, x0: number, y0: number, x1: number, y1: number, color: RGB): void {
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      img.data[i] = color[0];
      img.data[i + 1] = color[1];
      img.data[i + 2] = color[2];
    }
  }
}

function shiftRect(img: RasterImage, x0: number, y0: number, x1: number, y1: number, dr: number, dg: number, db: number): void {
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      img.data[i] += dr;
      img.data[i + 1] += dg;
      img.data[i + 2] += db;
    }
  }
}

function meanLuma(img: RasterImage, x0: number, y0: number, x1: number, y1: number): number {
  let sum = 0;
  let n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      sum += 0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2];
      n++;
    }
  }
  return sum / n;
}

function meanRGB(img: RasterImage, x0: number, y0: number, x1: number, y1: number): [number, number, number] {
  let sr = 0, sg = 0, sb = 0, n = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const i = (y * img.width + x) * 4;
      sr += img.data[i]; sg += img.data[i + 1]; sb += img.data[i + 2];
      n++;
    }
  }
  return [sr / n, sg / n, sb / n];
}

function pxBox(x0: number, y0: number, x1: number, y1: number, w: number, h: number): BoundingBox {
  return {
    xmin: Math.round((x0 / w) * 1000),
    ymin: Math.round((y0 / h) * 1000),
    xmax: Math.round((x1 / w) * 1000),
    ymax: Math.round((y1 / h) * 1000),
  };
}

// ---------- assertions ----------
let passed = 0;
let failed = 0;
function check(name: string, cond: boolean, detail = ''): void {
  if (cond) {
    passed++;
    console.log(`  ok   ${name}`);
  } else {
    failed++;
    console.log(`  FAIL ${name} ${detail}`);
  }
}

// =========================================================================
// Scene 1: printed rules + dotted line + handwriting crossing / sitting on rules
// =========================================================================
function scene1(): void {
  console.log('\nScene 1: rules, dotted line, handwriting interactions');
  const W = 800, H = 600;
  const img = makeImage(W, H, (x, y) => {
    const v = 252 - 12 * (y / H);
    return [v, v, v - 2];
  }, 2.2);
  const rule: RGB = [115, 115, 125];
  const ink: RGB = [35, 45, 130];
  const dot: RGB = [150, 150, 155];

  // rules (slight skew to simulate scanning)
  drawLine(img, 0, 150, 799, 155, 3, rule);
  drawLine(img, 0, 305, 799, 300, 3, rule);
  drawLine(img, 405, 0, 398, 599, 3, rule);
  drawDashes(img, 0, 452, 799, 450, 2, dot, 10, 8);

  // handwriting
  drawLine(img, 240, 115, 241, 195, 5, ink);        // W1: crosses rule 1
  drawLine(img, 300, 152, 365, 153, 8, ink);        // W2: written ON rule 1
  drawLine(img, 520, 415, 525, 490, 5, ink);        // W3: crosses dotted line
  drawLine(img, 620, 505, 690, 560, 5, ink);        // W4: whitespace
  drawLine(img, 640, 520, 660, 505, 5, ink);
  drawLine(img, 385, 218, 425, 222, 6, ink);        // W5: crosses vertical rule

  const snapshot = new Uint8ClampedArray(img.data);

  const boxes = [
    pxBox(215, 105, 270, 205, W, H),
    pxBox(290, 138, 375, 168, W, H),
    pxBox(500, 405, 555, 500, W, H),
    pxBox(605, 495, 705, 570, W, H),
    pxBox(375, 195, 435, 255, W, H),
  ];
  const stats = eraseHandwriting(img, boxes, { sensitivity: 50 });

  check('boxes processed', stats.boxesProcessed === 5, `got ${stats.boxesProcessed}`);
  check('W1 erased above rule', meanLuma(img, 235, 118, 247, 140) > 225, `mean=${meanLuma(img, 235, 118, 247, 140).toFixed(1)}`);
  check('W4 erased in whitespace', meanLuma(img, 615, 500, 700, 565) > 215, `mean=${meanLuma(img, 615, 500, 700, 565).toFixed(1)}`);
  check('W3 erased above dotted line', meanLuma(img, 515, 415, 535, 443) > 225, `mean=${meanLuma(img, 515, 415, 535, 443).toFixed(1)}`);
  check('W3 erased below dotted line', meanLuma(img, 515, 462, 535, 488) > 225, `mean=${meanLuma(img, 515, 462, 535, 488).toFixed(1)}`);

  // rule 1 continuity through box A (handwriting crossed it)
  let ruleCols = 0, ruleOk = 0;
  for (let x = 220; x <= 265; x++) {
    ruleCols++;
    const yPath = 150 + (5 * x) / 799;
    let dark = false;
    for (let y = Math.round(yPath) - 1; y <= Math.round(yPath) + 1; y++) {
      const i = (y * W + x) * 4;
      if (0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2] < 195) dark = true;
    }
    if (dark) ruleOk++;
  }
  check('rule 1 preserved through W1 crossing', ruleOk >= ruleCols * 0.95, `${ruleOk}/${ruleCols}`);

  // W2 (on rule): extra ink above/below rule erased, rule intact
  check('W2 ink above rule erased', meanLuma(img, 305, 148, 360, 151) > 210, `mean=${meanLuma(img, 305, 148, 360, 151).toFixed(1)}`);
  let r2 = 0, r2ok = 0;
  for (let x = 305; x <= 360; x++) {
    r2++;
    const yPath = 150 + (5 * x) / 799;
    let dark = false;
    for (let y = Math.round(yPath) - 1; y <= Math.round(yPath) + 1; y++) {
      const i = (y * W + x) * 4;
      if (0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2] < 195) dark = true;
    }
    if (dark) r2ok++;
  }
  check('rule 1 preserved under W2', r2ok >= r2 * 0.9, `${r2ok}/${r2}`);

  // dotted line: dashes preserved outside the crossing columns
  let dotCols = 0, dotOk = 0;
  for (let x = 505; x <= 550; x++) {
    if (x >= 518 && x <= 528) continue; // handwriting crossing zone
    const yPath = 452 - (2 * x) / 799;
    let dark = false;
    for (let y = Math.round(yPath) - 1; y <= Math.round(yPath) + 1; y++) {
      const i = (y * W + x) * 4;
      if (0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2] < 210) dark = true;
    }
    if (dark) dotOk++;
    dotCols++;
  }
  check('dotted line dashes preserved (phase kept)', dotOk >= dotCols * 0.35, `${dotOk}/${dotCols}`);

  // vertical rule through W5 crossing
  let vOk = 0, vCols = 0;
  for (let y = 200; y <= 245; y++) {
    vCols++;
    const xPath = 405 - (7 * y) / 599;
    let dark = false;
    for (let x = Math.round(xPath) - 1; x <= Math.round(xPath) + 1; x++) {
      const i = (y * W + x) * 4;
      if (0.299 * img.data[i] + 0.587 * img.data[i + 1] + 0.114 * img.data[i + 2] < 195) dark = true;
    }
    if (dark) vOk++;
  }
  check('vertical rule preserved through W5 crossing', vOk >= vCols * 0.9, `${vOk}/${vCols}`);
  check('W5 left of vrule erased', meanLuma(img, 386, 214, 396, 228) > 210, `mean=${meanLuma(img, 386, 214, 396, 228).toFixed(1)}`);

  // untouched far region: exact pixel equality
  let same = true;
  for (let y = 20; y < 80 && same; y++) {
    for (let x = 20; x < 120; x++) {
      const i = (y * W + x) * 4;
      if (img.data[i] !== snapshot[i] || img.data[i + 1] !== snapshot[i + 1] || img.data[i + 2] !== snapshot[i + 2]) {
        same = false;
        break;
      }
    }
  }
  check('out-of-box pixels untouched', same);
}

// =========================================================================
// Scene 2: gray printed shading + handwriting on it
// =========================================================================
function scene2(): void {
  console.log('\nScene 2: gray shading preserved');
  const W = 600, H = 400;
  const img = makeImage(W, H, (x, y) => {
    const v = 255 - 30 * (y / H);
    return [v, v, v];
  }, 2.0);
  shiftRect(img, 100, 80, 320, 300, -28, -28, -28); // printed gray patch
  const ink: RGB = [60, 60, 70];
  drawLine(img, 150, 120, 150, 220, 5, ink);
  drawLine(img, 180, 160, 280, 162, 5, ink);
  drawLine(img, 230, 115, 232, 215, 5, ink);

  const before = meanRGB(img, 140, 100, 290, 118); // clean shading strip inside the box
  const boxes = [pxBox(130, 105, 300, 240, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  const afterShading = meanRGB(img, 140, 100, 290, 118);
  const drift = Math.abs(afterShading[0] - before[0]) + Math.abs(afterShading[1] - before[1]) + Math.abs(afterShading[2] - before[2]);
  check('shading tone preserved', drift < 6, `drift=${drift.toFixed(1)}`);
  // strokes erased: their columns now match surrounding shading level
  const strokeCol = meanLuma(img, 146, 175, 155, 215);
  const around = meanLuma(img, 115, 175, 135, 215);
  check('stroke on shading erased to shading level', Math.abs(strokeCol - around) < 10, `stroke=${strokeCol.toFixed(1)} around=${around.toFixed(1)}`);
  const strokeRow = meanLuma(img, 195, 155, 275, 164);
  const aroundRow = meanLuma(img, 195, 172, 275, 181);
  check('horizontal stroke on shading erased', Math.abs(strokeRow - aroundRow) < 10, `stroke=${strokeRow.toFixed(1)} around=${aroundRow.toFixed(1)}`);
}

// =========================================================================
// Scene 3: faint pencil
// =========================================================================
function scene3(): void {
  console.log('\nScene 3: faint pencil at high sensitivity');
  const W = 400, H = 300;
  const img = makeImage(W, H, () => [246, 246, 244], 2.2);
  const pencil: RGB = [221, 221, 219];
  drawLine(img, 150, 80, 152, 200, 6, pencil);
  drawLine(img, 100, 140, 220, 142, 6, pencil);

  const boxes = [pxBox(90, 70, 235, 215, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 85 });

  check('faint vertical stroke erased', meanLuma(img, 146, 100, 156, 130) > 236, `mean=${meanLuma(img, 146, 100, 156, 130).toFixed(1)}`);
  check('faint horizontal stroke erased', meanLuma(img, 120, 136, 200, 146) > 236, `mean=${meanLuma(img, 120, 136, 200, 146).toFixed(1)}`);
}

// =========================================================================
// Scene 4: very thick marker blob (filled scribble)
// =========================================================================
function scene4(): void {
  console.log('\nScene 4: thick marker blob');
  const W = 400, H = 300;
  const img = makeImage(W, H, () => [250, 250, 249], 2.0);
  const marker: RGB = [45, 45, 55];
  fillRect(img, 150, 100, 195, 150, marker); // 45x50 solid blob
  drawLine(img, 195, 125, 230, 127, 4, marker);

  const boxes = [pxBox(140, 90, 245, 160, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  check('thick blob erased', meanLuma(img, 155, 105, 190, 145) > 225, `mean=${meanLuma(img, 155, 105, 190, 145).toFixed(1)}`);
  check('connected stroke erased', meanLuma(img, 200, 121, 228, 133) > 225, `mean=${meanLuma(img, 200, 121, 228, 133).toFixed(1)}`);
}

// =========================================================================
// Scene 5: colored pen over a printed rule (color repair)
// =========================================================================
function scene5(): void {
  console.log('\nScene 5: red pen written on a black rule');
  const W = 500, H = 300;
  const img = makeImage(W, H, () => [250, 250, 250], 1.8);
  drawLine(img, 0, 150, 499, 151, 3, [60, 60, 60]); // printed black rule
  drawLine(img, 100, 151, 200, 152, 10, [180, 30, 30]); // red pen ON the rule (rows ~146-157)

  const boxes = [pxBox(90, 135, 215, 168, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  // pen ink above / below the rule slice erased back to paper
  check('pen ink above rule erased', meanLuma(img, 110, 144, 190, 148) > 215, `mean=${meanLuma(img, 110, 144, 190, 148).toFixed(1)}`);
  check('pen ink below rule erased', meanLuma(img, 110, 154, 190, 159) > 215, `mean=${meanLuma(img, 110, 154, 190, 159).toFixed(1)}`);
  // remaining dark pixels must be rule-colored (red removed)
  let darkR = 0, darkG = 0, darkN = 0;
  for (let y = 145; y < 158; y++) {
    for (let x = 110; x < 190; x++) {
      const i = (y * W + x) * 4;
      if (img.data[i] < 170) { darkR += img.data[i]; darkG += img.data[i + 1]; darkN++; }
    }
  }
  check('no red remains on the rule', darkN > 50 && (darkR - darkG) / darkN < 30, `n=${darkN} r-g=${darkN ? ((darkR - darkG) / darkN).toFixed(1) : '-'}`);
  // rule continuity: every column still has ink
  let cols = 0, okCols = 0;
  for (let x = 110; x < 190; x++) {
    cols++;
    let dark = false;
    for (let y = 147; y < 156; y++) {
      const i = (y * W + x) * 4;
      if (img.data[i] < 190) dark = true;
    }
    if (dark) okCols++;
  }
  check('rule still continuous', okCols >= cols * 0.95, `${okCols}/${cols}`);
}

// =========================================================================
// Scene 6: background gradient continuity after erasure
// =========================================================================
function scene6(): void {
  console.log('\nScene 6: gradient continuity (no flat patches)');
  const W = 500, H = 300;
  const img = makeImage(W, H, (x, y) => {
    const v = 255 - 60 * ((x + y) / (W + H));
    return [v, v - 2, v - 6];
  }, 2.0);
  drawLine(img, 200, 120, 260, 180, 6, [50, 50, 60]);
  drawLine(img, 215, 175, 255, 125, 6, [50, 50, 60]);

  const boxes = [pxBox(185, 105, 275, 195, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  // sample the fill area vs neighbors: gradient should continue smoothly
  const fillL = meanLuma(img, 205, 130, 215, 140);
  const fillR = meanLuma(img, 250, 155, 260, 165);
  const expL = 255 - 60 * ((210 + 135) / (W + H));
  const expR = 255 - 60 * ((255 + 160) / (W + H));
  check('gradient level preserved (left)', Math.abs(fillL - expL) < 8, `fill=${fillL.toFixed(1)} exp=${expL.toFixed(1)}`);
  check('gradient level preserved (right)', Math.abs(fillR - expR) < 8, `fill=${fillR.toFixed(1)} exp=${expR.toFixed(1)}`);
}

// =========================================================================
// Scene 7: dense pencil hatching (~60% ink coverage inside the box)
// =========================================================================
function scene7(): void {
  console.log('\nScene 7: dense hatching (ink-dominant box)');
  const W = 500, H = 400;
  const img = makeImage(W, H, (x, y) => {
    const v = 255 - 20 * ((x + y) / (W + H));
    return [v, v, v - 1];
  }, 2.0);
  // vertical hatch lines: 3px every 5px -> 60% coverage, diff vs paper ~38
  for (let x = 40; x < W; x += 5) {
    for (let y = 30; y < 370; y++) {
      for (let dx = 0; dx < 3; dx++) {
        const i = (y * W + x + dx) * 4;
        if (x + dx < W) {
          img.data[i] = 212;
          img.data[i + 1] = 212;
          img.data[i + 2] = 214;
        }
      }
    }
  }

  const boxes = [pxBox(140, 110, 360, 290, W, H)];
  const outsideBefore = meanLuma(img, 60, 130, 130, 270);
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  const after = meanLuma(img, 160, 130, 340, 270);
  check('dense hatching erased', after > 232, `mean=${after.toFixed(1)}`);
  const beforePaper = 255 - 20 * ((250 + 200) / (W + H));
  check('gradient level kept in filled area', Math.abs(after - beforePaper) < 8, `after=${after.toFixed(1)} exp=${beforePaper.toFixed(1)}`);
  // hatching outside the box must be untouched
  const outsideAfter = meanLuma(img, 60, 130, 130, 270);
  check('hatching outside box untouched', Math.abs(outsideAfter - outsideBefore) < 2, `before=${outsideBefore.toFixed(1)} after=${outsideAfter.toFixed(1)}`);
}

// =========================================================================
// Scene 11: near-solid wide dark mass (diagonal hatch that merges into a
// solid fill through pixel rounding — closing can't remove it and the
// classifier sees almost nothing; rim + enclosed-hole path must handle it)
// =========================================================================
function scene11(): void {
  console.log('\nScene 11: near-solid diagonal hatch mass');
  const W = 500, H = 400;
  const img = makeImage(W, H, (x, y) => {
    const v = 255 - 20 * ((x + y) / (W + H));
    return [v, v, v - 1];
  }, 2.0);
  for (let x = -300; x < W + 300; x += 5) {
    drawLine(img, x, 20, x + 220, 300, 3, [212, 212, 214]);
  }

  const boxes = [pxBox(140, 110, 360, 290, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  const after = meanLuma(img, 160, 130, 340, 270);
  check('near-solid mass erased', after > 222, `mean=${after.toFixed(1)}`);
}

// =========================================================================
// Scene 8: sensitivity slider really controls faint-mark detection
// =========================================================================
function scene8(): void {
  console.log('\nScene 8: sensitivity dynamics on very faint marks');
  const build = (): RasterImage => {
    const W = 300, H = 200;
    const im = makeImage(W, H, () => [248, 248, 247], 2.2);
    drawLine(im, 120, 60, 121, 150, 6, [241, 241, 240]); // diff ~7
    drawLine(im, 80, 100, 180, 101, 6, [241, 241, 240]);
    return im;
  };
  const box = pxBox(70, 50, 195, 165, 300, 200);

  const hi = build();
  eraseHandwriting(hi, [box], { sensitivity: 85 });
  check('faint marks erased at high sensitivity', meanLuma(hi, 117, 80, 125, 120) > 240, `mean=${meanLuma(hi, 117, 80, 125, 120).toFixed(1)}`);

  const lo = build();
  eraseHandwriting(lo, [box], { sensitivity: 5 });
  check('faint marks kept at low sensitivity', meanLuma(lo, 117, 80, 125, 120) < 244, `mean=${meanLuma(lo, 117, 80, 125, 120).toFixed(1)}`);
}

// =========================================================================
// Scene 9: mid-gray thick blob (below the structural blob threshold)
// =========================================================================
function scene9(): void {
  console.log('\nScene 9: mid-gray thick marker blob (hole filling)');
  const W = 400, H = 300;
  const img = makeImage(W, H, () => [250, 250, 249], 2.0);
  fillRect(img, 150, 100, 195, 150, [200, 200, 205]); // 45x50, diff ~49 (< blobT 55)

  const boxes = [pxBox(140, 90, 245, 160, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  check('mid-gray thick blob erased', meanLuma(img, 158, 108, 188, 143) > 228, `mean=${meanLuma(img, 158, 108, 188, 143).toFixed(1)}`);
}

// =========================================================================
// Scene 10: soft page shadow / curl gradient must survive
// =========================================================================
function scene10(): void {
  console.log('\nScene 10: soft shadow preserved');
  const W = 400, H = 300;
  const img = makeImage(W, H, (x, y) => {
    // smooth shadow bump, up to -45 near (200,150)
    const d2 = (x - 200) ** 2 + (y - 150) ** 2;
    const shadow = 45 * Math.exp(-d2 / (2 * 90 * 90));
    const v = 255 - shadow;
    return [v, v, v];
  }, 1.8);
  drawLine(img, 178, 115, 183, 190, 5, [50, 50, 60]); // handwriting on the shadow

  const before = meanRGB(img, 205, 130, 240, 170)[0]; // clean shadow area inside box
  const boxes = [pxBox(155, 95, 255, 205, W, H)];
  eraseHandwriting(img, boxes, { sensitivity: 50 });

  const after = meanRGB(img, 205, 130, 240, 170)[0];
  check('shadow tone preserved', Math.abs(after - before) < 5, `before=${before.toFixed(1)} after=${after.toFixed(1)}`);
  const strokeArea = meanLuma(img, 174, 130, 188, 170);
  const shadowRef = meanLuma(img, 195, 130, 209, 170);
  check('handwriting on shadow erased', Math.abs(strokeArea - shadowRef) < 9, `stroke=${strokeArea.toFixed(1)} ref=${shadowRef.toFixed(1)}`);
}

// =========================================================================
// sanitizeBoxes unit checks
// =========================================================================
function sceneSanitize(): void {
  console.log('\nsanitizeBoxes');
  const out = sanitizeBoxes([
    { ymin: 500, xmin: 800, ymax: 100, xmax: 200 }, // corners swapped
    { ymin: -20, xmin: -5, ymax: 50, xmax: 60 },    // out of range -> clamped
    { ymin: 10, xmin: 10, ymax: 11, xmax: 11 },     // degenerate -> dropped
    { ymin: 500, xmin: 800, ymax: 100, xmax: 200 }, // duplicate -> dropped
  ]);
  check('swap+clamp+drops', out.length === 2, JSON.stringify(out));
  check('sorted corners', out[0].xmin === 200 && out[0].ymin === 100 && out[0].xmax === 800 && out[0].ymax === 500);
}

scene1();
scene2();
scene3();
scene4();
scene5();
scene6();
scene7();
scene8();
scene9();
scene10();
scene11();
sceneSanitize();

console.log(`\n${passed} passed, ${failed} failed`);
if (failed > 0) process.exit(1);
