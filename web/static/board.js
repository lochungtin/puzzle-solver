// The table: draws the pieces, and plays back how the solver put them together.
//
// Places are in photo pixels, with the finished puzzle's top left corner at (0, 0). Loose
// pieces lie beside it, drawn smaller.

import { bounds, middle, sidePath, wholePath } from "./shape.js";

const TINTS = ["#f0cf73", "#a3cf95", "#95c4ee", "#f0a3b3", "#c3aeee", "#f5b183", "#8bd3c9", "#d3d47c", "#e3a5dc", "#b9c0cc"];
const SMALL = 0.42; // size of loose pieces
const FLIGHT = 450; // ms for a piece to reach its place
const ATLAS = 4096; // pixels across the picture that holds all pieces
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const ease = (p) => 1 - (1 - p) ** 3;
const mix = (a, b, p) => a + (b - a) * p;

export class Board {
  // `onChange(board)` is called whenever the position in the replay changes, `onPoint(piece, x, y)`
  // when the pointer is over another piece, or over none.
  constructor(canvas, onChange, onPoint) {
    Object.assign(this, { canvas, onChange, onPoint, pen: canvas.getContext("2d") });
    this.pieces = [];
    this.key = null;
    this.reset();
    this.speed = 1;
    this.names = false;
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.wire();
  }

  reset() {
    this.answer = null;
    this.frames = [];
    this.starts = [];
    this.at = 0; // how many frames have been shown
    this.clock = 0;
    this.playing = false;
    this.say = null;
    this.flashes = [];
    this.tint = 1; // how strong the colours of the clusters are
    this.look = { zoom: 1, x: 0, y: 0 };
  }

  // ------------------------------------------------------------- the pieces

  // `pieces` are outlines with an id and a name; `source(piece, size)` is the address of a photo
  // and `size(piece)` its true [width, height]. Pieces with the same key are not loaded again.
  async load(pieces, key, source, size) {
    this.reset();
    if (key === this.key) {
      for (const piece of this.pieces) Object.assign(piece, { island: null, tint: null });
      this.arrange();
      return;
    }
    this.key = key;
    const span = Math.max(...pieces.map((piece) => ((piece.box = bounds(piece)), Math.max(piece.box[2] - piece.box[0], piece.box[3] - piece.box[1]))));
    const across = Math.ceil(Math.sqrt(pieces.length));
    // sharp enough for the finished puzzle, and some zooming in
    const { width, height } = this.canvas.getBoundingClientRect();
    const needed = (1.8 * this.dpr * Math.sqrt((width * height) / pieces.length)) / (0.65 * span);
    const scale = Math.min(1, needed, (Math.floor(ATLAS / across) - 3) / span);
    this.cell = Math.ceil(span * scale) + 3;
    this.scale = scale;
    this.span = span;
    this.plain = sheet(across * this.cell);
    this.tinted = sheet(across * this.cell);
    this.pieces = pieces.map((piece, i) => ({
      ...piece, middle: middle(piece), sides: [], ready: false, island: null, tint: null,
      cx: (i % across) * this.cell, cy: Math.floor(i / across) * this.cell,
      x: 0, y: 0, a: 0, s: 0, from: null, to: { x: 0, y: 0, a: 0, s: SMALL }, began: 0, lasts: 0,
    })); // prettier-ignore
    this.arrange(true);

    const waiting = [...this.pieces];
    const work = async () => {
      for (let piece; (piece = waiting.shift()) && this.key === key; ) {
        const [wide, tall] = size(piece), image = new Image();
        image.src = source(piece, Math.ceil((Math.max(wide, tall) * scale) / 20) * 20);
        try {
          await image.decode();
        } catch {
          continue; // drawn as a plain shape
        } finally {
          if (this.key === key) this.cutOut(piece, image, wide, tall);
        }
      }
    };
    await Promise.all(Array.from({ length: 6 }, work));
  }

  cutOut(piece, image, wide, tall) {
    const pen = this.plain;
    pen.save();
    pen.translate(piece.cx + 1, piece.cy + 1);
    pen.scale(this.scale, this.scale);
    pen.translate(-piece.box[0], -piece.box[1]);
    const shape = new Path2D(wholePath(piece));
    pen.fillStyle = "#dcdcd8";
    pen.fill(shape);
    pen.clip(shape);
    if (image.naturalWidth) pen.drawImage(image, 0, 0, wide, tall);
    pen.restore();
    piece.ready = true;
    if (piece.tint) this.colour(piece, piece.tint);
    this.wake();
  }

  colour(piece, tint) {
    piece.tint = tint;
    if (!piece.ready || !tint) return;
    const { cell } = this, { cx, cy } = piece, pen = this.tinted, area = [cx, cy, cell, cell];
    pen.save();
    pen.beginPath();
    pen.rect(...area);
    pen.clip();
    pen.clearRect(...area);
    pen.drawImage(this.plain.canvas, ...area, ...area);
    pen.globalCompositeOperation = "multiply";
    pen.fillStyle = tint;
    pen.fillRect(...area);
    pen.globalCompositeOperation = "destination-in";
    pen.drawImage(this.plain.canvas, ...area, ...area);
    pen.restore();
  }

  // ------------------------------------------------------------- the replay

  setAnswer(answer) {
    this.reset();
    this.answer = answer;
    this.frames = answer.frames;
    // A pause for every new stage; the rest takes a few seconds, however large the puzzle
    const busy = this.frames.filter((frame) => !frame.say).length;
    const pace = Math.min(22_000, Math.max(3_000, 110 * busy)) / Math.max(1, busy);
    let time = 500;
    for (const frame of this.frames) {
      this.starts.push(time);
      time += frame.say ? 700 : frame.move ? pace : 900;
    }
    this.seek(0);
    if (calm.matches) this.seek(this.frames.length);
    else this.play();
  }

  get finished() {
    return this.answer !== null && this.at === this.frames.length;
  }

  play() {
    if (this.finished) this.seek(0);
    this.playing = true;
    this.clock = this.at ? this.starts[this.at] : 0;
    this.last = null;
    this.onChange(this);
    this.wake();
  }

  pause() {
    this.playing = false;
    this.onChange(this);
  }

  // Show the table as it was after so many frames.
  seek(count) {
    const now = performance.now(), before = this.pieces.map(({ to }) => to);
    this.flashes = [];
    this.tint = 1;
    this.at = 0;
    this.say = null;
    for (const piece of this.pieces) Object.assign(piece, { island: null, next: null });
    while (this.at < count) this.step(null);
    this.arrange(false, now);
    this.pieces.forEach((piece, i) => {
      const tint = tintOf(piece.island);
      if (tint !== piece.tint) this.colour(piece, tint);
      const goal = piece.next ?? this.slot(i);
      if (!same(goal, before[i])) this.send(piece, goal, now, calm.matches ? 0 : 300);
      piece.next = null;
    });
    if (this.finished) this.tint = 0;
    this.clock = this.starts[this.at] ?? Infinity;
    this.onChange(this);
    this.wake();
  }

  // Carry out one frame. Without a time, pieces only note where they would go.
  step(now) {
    const { say, loose = [], move = [], island, joint } = this.frames[this.at++];
    if (say) this.say = say;
    const lasts = FLIGHT / Math.max(1, Math.sqrt(this.speed));
    for (const p of loose) {
      const piece = this.pieces[p];
      piece.island = null;
      piece.next = null;
      if (now !== null) this.send(piece, this.slot(p), now, lasts);
    }
    for (const [p, x, y, a] of move) {
      const piece = this.pieces[p], goal = { x, y, a, s: 1 };
      piece.island = island;
      if (now === null) piece.next = goal;
      else if (!same(goal, piece.to)) this.send(piece, goal, now, lasts);
      if (now !== null && island) this.colour(piece, tintOf(island));
    }
    if (joint && now !== null) this.flashes.push({ p: joint[0], side: joint[1], began: now + 0.6 * lasts });
    if (this.flashes.length > 40) this.flashes.shift();
  }

  send(piece, goal, now, lasts) {
    const turn = ((((goal.a - piece.a) % 360) + 540) % 360) - 180;
    piece.from = { x: piece.x, y: piece.y, a: piece.a, s: piece.s };
    piece.to = { ...goal, turn };
    piece.began = now;
    piece.lasts = lasts;
    if (!lasts) this.settle(piece, now);
  }

  settle(piece, now) {
    const { from, to } = piece, p = piece.lasts ? Math.min(1, (now - piece.began) / piece.lasts) : 1, q = ease(Math.max(0, p));
    piece.x = mix(from.x, to.x, q);
    piece.y = mix(from.y, to.y, q);
    piece.a = from.a + to.turn * q;
    piece.s = mix(from.s, to.s, q);
    if (p >= 1) piece.from = null;
  }

  counts() {
    const islands = new Set();
    let placed = 0;
    for (const { island } of this.pieces) {
      if (island === null) continue;
      placed++;
      islands.add(island);
    }
    return { placed, islands: islands.size, all: this.pieces.length };
  }

  // ------------------------------------------------------------- the layout

  get dpr() {
    return Math.min(2, devicePixelRatio || 1);
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.canvas.width = Math.round(width * this.dpr);
    this.canvas.height = Math.round(height * this.dpr);
    if (this.pieces.length) this.arrange(true);
  }

  // Find room for the puzzle and for the loose pieces beside or below it.
  arrange(jump = false, now = performance.now()) {
    const { width, height } = this.canvas.getBoundingClientRect(), count = this.pieces.length;
    if (!width || !height || !count) return;
    const { wide = 0, tall = 0 } = this.answer ?? {}, pad = 14, top = 34;
    const [w, h] = [width - 2 * pad, height - pad - top], pitch = 1.08 * this.span * SMALL;
    const loose = this.finished ? this.answer.count - this.answer.placed : count;

    const plan = (scale, below) => {
      const cell = pitch * scale, puzzle = [wide * scale, tall * scale], gap = wide && loose ? 24 : 0;
      const across = below || !wide ? Math.floor(w / cell) : Math.ceil(loose / Math.max(1, Math.floor(h / cell)));
      const down = Math.ceil(loose / Math.max(1, across));
      const fits = below || !wide
        ? across > 0 && puzzle[0] <= w && puzzle[1] + gap + down * cell <= h
        : puzzle[0] + gap + across * cell <= w && Math.max(puzzle[1], down * cell) <= h;
      return { fits, scale, cell, across, down, gap, puzzle, below: below || !wide };
    };
    let best = null;
    for (const below of [false, true]) {
      let low = 1e-4, high = wide ? 1 : 0.35 / SMALL;
      for (let i = 0; i < 30; i++) {
        const half = Math.sqrt(low * high);
        if (plan(half, below).fits) low = half;
        else high = half;
      }
      if (!best || low > best.scale) best = plan(low, below);
    }
    const { scale, cell, across, down, gap, puzzle } = best;
    const sum = best.below ? [Math.max(puzzle[0], Math.min(across, loose) * cell), puzzle[1] + gap + down * cell] : [puzzle[0] + gap + across * cell, Math.max(puzzle[1], down * cell)];
    const left = pad + (w - sum[0]) / 2, high = top + (h - sum[1]) / 2;
    const corner = best.below ? [pad + (w - puzzle[0]) / 2, high] : [left, high + (sum[1] - puzzle[1]) / 2];
    const tray = best.below ? [left, high + puzzle[1] + gap] : [left + puzzle[0] + gap, high];
    // where the loose pieces go, in the order of their names
    const order = this.finished ? this.pieces.flatMap((piece, i) => (piece.island === null ? [i] : [])) : null;
    this.slot = (i) => {
      const k = order ? Math.max(0, order.indexOf(i)) : i;
      return {
        x: (tray[0] + ((k % across) + 0.5) * cell - corner[0]) / scale,
        y: (tray[1] + (Math.floor(k / across) + 0.5) * cell - corner[1]) / scale,
        a: 0, s: SMALL,
      }; // prettier-ignore
    };
    const view = { scale, x: corner[0], y: corner[1] };
    const old = this.view;
    this.view = { ...view, from: jump || !old ? null : { scale: old.scale, x: old.x, y: old.y }, to: view, began: now };
    if (this.view.from) Object.assign(this.view, this.view.from);
    this.pieces.forEach((piece, i) => {
      if (piece.island === null && !same(this.slot(i), piece.to)) {
        if (jump) Object.assign(piece, this.slot(i), { from: null, to: { ...this.slot(i), turn: 0 } });
        else this.send(piece, this.slot(i), now, calm.matches ? 0 : 500);
      }
    });
    this.wake();
  }

  // ------------------------------------------------------------ the drawing

  wake() {
    this.waiting ??= requestAnimationFrame((now) => {
      this.waiting = null;
      if (this.tick(now)) this.wake();
    });
  }

  // Returns whether anything is still moving.
  tick(now) {
    let busy = this.playing;
    if (this.playing) {
      this.clock += Math.min(100, now - (this.last ?? now)) * this.speed;
      this.last = now;
      const before = this.at;
      while (this.at < this.frames.length && this.starts[this.at] <= this.clock) this.step(now);
      if (this.finished) {
        this.playing = false;
        this.fading = now + 300;
        this.arrange(false, now);
      }
      if (this.at !== before) this.onChange(this);
    }
    if (this.finished && this.tint > 0) {
      this.tint = Math.min(1, Math.max(0, 1 - (now - this.fading) / 900));
      busy = true;
    }
    for (const piece of this.pieces) {
      if (!piece.from) continue;
      this.settle(piece, now);
      busy = true;
    }
    const { view } = this;
    if (view?.from) {
      const p = calm.matches ? 1 : Math.min(1, (now - view.began) / 700), q = ease(Math.max(0, p));
      for (const part of ["scale", "x", "y"]) view[part] = mix(view.from[part], view.to[part], q);
      if (p >= 1) view.from = null;
      busy = true;
    }
    this.flashes = this.flashes.filter(({ began }) => now - began < 600);
    this.draw(now);
    return busy || this.flashes.length > 0;
  }

  // Screen place of a point on the table, and pixels per photo pixel.
  onScreen(x, y) {
    const { view, look } = this;
    return [(view.x + x * view.scale) * look.zoom + look.x, (view.y + y * view.scale) * look.zoom + look.y];
  }

  // From here on, draw in photo pixels with the piece's middle at (0, 0).
  hold({ x, y, a, s }) {
    const [left, top] = this.onScreen(x, y), size = this.dpr * this.view.scale * this.look.zoom * s;
    const cos = size * Math.cos((a * Math.PI) / 180), sin = size * Math.sin((a * Math.PI) / 180);
    this.pen.setTransform(cos, sin, -sin, cos, left * this.dpr, top * this.dpr);
    return size;
  }

  draw(now) {
    const { pen, canvas, answer, dpr } = this;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.clearRect(0, 0, canvas.width, canvas.height);
    if (!this.view) return;
    if (answer && !this.finished) this.drawGrid();
    const moving = [];
    for (const piece of this.pieces) piece.from ? moving.push(piece) : this.drawPiece(piece);
    moving.forEach((piece) => this.drawPiece(piece));

    pen.lineCap = "round";
    for (const { p, side, began } of this.flashes) {
      if (now > began) this.drawSide(this.pieces[p], side, `rgb(255 255 255 / ${1 - (now - began) / 600})`, 4);
    }
    if (this.finished) for (const [p, side] of answer.loose) this.drawSide(this.pieces[p], side, "#e4362f", 3);
    if (this.pointed) this.drawOutline(this.pointed);
    if (this.names) this.drawNames();
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  drawGrid() {
    const { pen, answer, dpr } = this, [x0, y0] = this.onScreen(0, 0), [x1, y1] = this.onScreen(answer.wide, answer.tall);
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
    pen.fillStyle = "#1f1f1e";
    pen.fillRect(x0, y0, x1 - x0, y1 - y0);
    if (Math.max(answer.rows, answer.cols) > 60) return;
    pen.strokeStyle = "#2c2c2a";
    pen.lineWidth = 1;
    pen.beginPath();
    for (let c = 0; c <= answer.cols; c++) pen.moveTo(mix(x0, x1, c / answer.cols), y0), pen.lineTo(mix(x0, x1, c / answer.cols), y1);
    for (let r = 0; r <= answer.rows; r++) pen.moveTo(x0, mix(y0, y1, r / answer.rows)), pen.lineTo(x1, mix(y0, y1, r / answer.rows));
    pen.stroke();
  }

  drawPiece(piece) {
    if (!piece.ready || !piece.s) return;
    const { pen, cell, scale } = this, [x, y] = this.onScreen(piece.x, piece.y);
    const reach = this.span * this.view.scale * this.look.zoom;
    if (x < -reach || y < -reach || x > this.canvas.width / this.dpr + reach || y > this.canvas.height / this.dpr + reach) return;
    this.hold(piece);
    const place = [piece.cx, piece.cy, cell, cell, piece.box[0] - piece.middle[0] - 1 / scale, piece.box[1] - piece.middle[1] - 1 / scale, cell / scale, cell / scale];
    const tinted = piece.tint && piece.island !== null && this.tint > 0;
    if (!tinted || this.tint < 1) pen.drawImage(this.plain.canvas, ...place);
    if (tinted) {
      pen.globalAlpha = this.tint;
      pen.drawImage(this.tinted.canvas, ...place);
      pen.globalAlpha = 1;
    }
  }

  drawSide(piece, side, colour, thick) {
    const { pen } = this, size = this.hold(piece);
    pen.translate(-piece.middle[0], -piece.middle[1]);
    pen.strokeStyle = colour;
    pen.lineWidth = (thick * this.dpr) / size;
    pen.stroke((piece.sides[side] ??= new Path2D(sidePath(piece, side))));
  }

  drawOutline(piece) {
    const { pen } = this, size = this.hold(piece);
    pen.translate(-piece.middle[0], -piece.middle[1]);
    pen.strokeStyle = "#2456d6";
    pen.lineWidth = (3 * this.dpr) / size;
    pen.lineJoin = "round";
    pen.stroke((piece.shape ??= new Path2D(wholePath(piece))));
  }

  drawNames() {
    const { pen, dpr } = this, zoom = this.view.scale * this.look.zoom;
    pen.setTransform(dpr, 0, 0, dpr, 0, 0);
    pen.fillStyle = "#1d1d1b";
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    for (const piece of this.pieces) {
      const size = Math.min(16, (0.95 * 290 * zoom * piece.s) / Math.max(3, piece.label.length));
      if (size < 5) continue;
      pen.font = `600 ${size}px Bahnschrift, "Segoe UI", system-ui, sans-serif`;
      pen.fillText(piece.label, ...this.onScreen(piece.x, piece.y));
    }
  }

  // ------------------------------------------------------------ the pointer

  wire() {
    const { canvas } = this;
    const spot = (event) => {
      const box = canvas.getBoundingClientRect();
      return [event.clientX - box.left, event.clientY - box.top];
    };
    canvas.addEventListener("pointerdown", (event) => canvas.setPointerCapture(event.pointerId));
    canvas.addEventListener("pointermove", (event) => {
      if (event.buttons & 1) {
        this.look.x += event.movementX;
        this.look.y += event.movementY;
      }
      this.point(...spot(event));
    });
    canvas.addEventListener("pointerleave", () => this.point(null));
    canvas.addEventListener("dblclick", () => this.fit());
    canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      this.zoom(Math.exp(-event.deltaY * (event.deltaMode ? 0.05 : 0.0015)), ...spot(event));
    }, { passive: false }); // prettier-ignore
    canvas.addEventListener("keydown", (event) => {
      const { width, height } = canvas.getBoundingClientRect(), pan = { ArrowLeft: [60, 0], ArrowRight: [-60, 0], ArrowUp: [0, 60], ArrowDown: [0, -60] }[event.key];
      if (pan) (this.look.x += pan[0]), (this.look.y += pan[1]);
      else if (event.key === "+" || event.key === "=") this.zoom(1.25, width / 2, height / 2);
      else if (event.key === "-") this.zoom(0.8, width / 2, height / 2);
      else if (event.key === "0") this.fit();
      else return;
      event.preventDefault();
      this.wake();
    });
  }

  zoom(factor, x, y) {
    const { look } = this, zoom = Math.min(40, Math.max(1, look.zoom * factor));
    look.x = x - ((x - look.x) * zoom) / look.zoom;
    look.y = y - ((y - look.y) * zoom) / look.zoom;
    look.zoom = zoom;
    if (zoom === 1) look.x = look.y = 0;
    this.wake();
  }

  fit() {
    this.look = { zoom: 1, x: 0, y: 0 };
    this.wake();
  }

  point(x, y) {
    let found = null, nearest = Infinity;
    if (x !== null && this.view) {
      for (const piece of this.pieces) {
        const [left, top] = this.onScreen(piece.x, piece.y), away = Math.hypot(left - x, top - y);
        if (away < nearest && away < 0.36 * this.span * this.view.scale * this.look.zoom * piece.s) [found, nearest] = [piece, away];
      }
    }
    this.pointed = found;
    this.onPoint(found, x, y);
    this.wake();
  }
}

const tintOf = (island) => (island ? TINTS[(island - 1) % TINTS.length] : null);
const same = (a, b) => a.x === b.x && a.y === b.y && a.a === b.a && a.s === b.s;

function sheet(side) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  return canvas.getContext("2d");
}
