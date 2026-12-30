// The threshold step: slider, chart and close-up. Asks the server for outlines while the slider moves.

import { $, ask, number, post } from "./api.js";
import { COLOURS, kindPaths } from "./shape.js";

const CHART = { joints: [22, 78], bright: [104, 142], cut: [16, 148], tall: 148 };

export class Threshold {
  // `onOutlines(answer)` gets every answer that has outlines, `onLevel(level)` every new value.
  constructor(onOutlines, onLevel, onError) {
    Object.assign(this, { onOutlines, onLevel, onError });
    this.level = 45;
    this.version = null; // of the crop that everything below belongs to
    this.known = new Map(); // level -> {matching, possible, readable}
    this.bright = null;
    this.latest = null; // the last answer with outlines
    this.photo = null;
    this.view = null; // the pixels of the photo in the close-up
    this.wire();
  }

  wire() {
    $("level").addEventListener("input", () => this.set($("level").valueAsNumber));
    $("level-number").addEventListener("change", () => this.set($("level-number").valueAsNumber || this.level));
    $("scan").addEventListener("click", () => (this.scanning ? (this.scanning = false) : this.scan()));
    const chart = $("level-chart");
    const under = (event) => {
      const box = chart.getBoundingClientRect();
      return Math.round(((event.clientX - box.left) / box.width) * 255);
    };
    chart.addEventListener("pointerdown", (event) => {
      chart.setPointerCapture(event.pointerId);
      this.set(under(event));
    });
    chart.addEventListener("pointermove", (event) => {
      if (event.buttons & 1) this.set(under(event));
      this.aim = under(event);
      this.draw();
    });
    chart.addEventListener("pointerleave", () => {
      this.aim = null;
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(chart);
  }

  // ------------------------------------------------------------------ outlines

  // Call this when the step opens or the crop may have changed.
  async enter(version) {
    if (version !== this.version) {
      Object.assign(this, { version, bright: null, latest: null, scanning: false });
      this.known.clear();
      $("scan-text").textContent = "";
      ask("GET", "/api/brightness").then((counts) => {
        if (this.version !== version) return;
        this.bright = counts;
        this.draw();
      }, this.onError);
    }
    this.set(this.level);
    await this.settled();
  }

  set(level) {
    this.level = Math.min(254, Math.max(1, level));
    $("level").value = $("level-number").value = this.level;
    this.onLevel(this.level);
    this.draw();
    this.paint();
    this.refresh();
  }

  get fresh() {
    return this.latest?.threshold === this.level && this.latest.version === this.version;
  }

  // Resolves once the outlines belong to the value of the slider.
  settled() {
    return this.refresh();
  }

  // Only one question at a time; while it is being answered, only the latest value counts.
  refresh() {
    // Without this, work that ends before its first `await` would be stored after it is over
    if (this.fresh) return Promise.resolve();
    this.running ??= (async () => {
      try {
        while (!this.fresh) {
          $("readout").classList.add("stale");
          const { version } = this;
          const answer = await post("/api/outlines", { threshold: this.level });
          if (answer.version !== this.version) {
            if (version !== this.version) continue; // the crop has changed meanwhile: ask again
            break; // this page is behind; enter() is called when it has caught up
          }
          this.latest = answer;
          this.learn(answer);
          this.onOutlines(answer);
          this.paint();
        }
      } catch (error) {
        this.onError(error);
      } finally {
        this.running = null;
      }
    })();
    return this.running;
  }

  learn(answer) {
    this.known.set(answer.threshold, answer);
    if (answer.threshold === this.level) {
      tally($("read-count"), answer.readable, answer.readable + Object.keys(answer.unreadable).length);
      tally($("match-count"), answer.matching, answer.possible);
      $("readout").classList.remove("stale");
    }
    this.draw();
  }

  // ---------------------------------------------------------- the best value

  // The values worth trying: from just above the background to halfway to the pieces.
  range() {
    const peak = (from) => this.bright.reduce((best, n, i) => (i >= from && n > this.bright[best] ? i : best), from);
    const dark = peak(0), light = peak(Math.min(dark + 40, 254));
    const low = dark + 4, high = Math.max(low + 10, Math.round((dark + light) / 2));
    const step = Math.max(1, Math.round((high - low) / 18));
    return Array.from({ length: Math.floor((high - low) / step) + 1 }, (_, i) => low + i * step).filter((v) => v < 255);
  }

  async scan() {
    if (!this.bright) return;
    const { version } = this, levels = this.range();
    this.scanning = true;
    $("scan").textContent = "Stop";
    try {
      for (const [i, level] of levels.entries()) {
        if (!this.scanning) break;
        $("scan-text").textContent = `Trying ${level} (${i + 1} of ${levels.length})`;
        if (this.known.has(level)) continue;
        const found = await post("/api/outlines", { threshold: level, detail: false });
        if (version !== this.version || found.version !== version) break;
        this.learn(found);
      }
      if (this.scanning && version === this.version) this.choose(levels);
      else $("scan-text").textContent = "";
    } catch (error) {
      $("scan-text").textContent = "";
      this.onError(error);
    } finally {
      this.scanning = false;
      $("scan").textContent = "Find the best value";
    }
  }

  // The middle of the stretch of values that are as good as the best one, or nearly.
  choose(levels) {
    const score = levels.map((level) => this.known.get(level).matching);
    const top = Math.max(...score);
    if (!top) {
      $("scan-text").textContent = "No value gives joints that match. Are the pieces lighter than the background?";
      return;
    }
    let first = score.indexOf(top), last = first;
    while (score[first - 1] >= 0.985 * top) first--;
    while (score[last + 1] >= 0.985 * top) last++;
    const best = levels[(first + last) >> 1];
    $("scan-text").textContent = `Best value: ${best}`;
    this.set(best);
  }

  // ---------------------------------------------------------------- the chart

  draw() {
    const box = $("level-chart"), wide = box.clientWidth;
    if (!wide) return;
    const x = (level) => (level / 255) * wide;
    const points = [...this.known].sort((a, b) => a[0] - b[0]);
    const most = Math.max(1, ...points.map(([, found]) => found.possible));
    const [top, foot] = CHART.joints, y = (matching) => foot - ((foot - top) * matching) / most;
    const parts = [`<svg viewBox="0 0 ${wide} ${CHART.tall}" height="${CHART.tall}" aria-hidden="true">`];
    const halo = `paint-order="stroke" stroke="#ededea" stroke-width="4"`;

    if (this.bright) {
      const [high, low] = CHART.bright, peak = Math.sqrt(Math.max(...this.bright));
      const line = this.bright.map((n, i) => `L${x(i).toFixed(1)} ${(low - ((low - high) * Math.sqrt(n)) / peak).toFixed(1)}`);
      parts.push(`<path class="bright" d="M0 ${low}${line.join("")}L${wide} ${low}Z"/>`);
    }
    parts.push(`<path class="rule" d="M0 ${foot + 0.5}H${wide}M0 ${CHART.bright[1] + 0.5}H${wide}"/>`);
    parts.push(`<path class="cut" d="M${x(this.level)} ${CHART.cut[0]}V${CHART.cut[1]}"/>`);
    parts.push(`<text x="0" y="12" ${halo}>Joints that match${points.length ? "" : " at each value"}</text>`);
    if (most > 1) parts.push(`<text x="${wide}" y="12" text-anchor="end">of ${number(most)}</text>`);
    parts.push(`<text x="0" y="98" ${halo}>Brightness of the photos</text>`);

    const path = points.map(([level, found]) => `${x(level).toFixed(1)} ${y(found.matching).toFixed(1)}`);
    if (path.length > 1) parts.push(`<path class="line" d="M${path.join("L")}"/>`);
    let last = -Infinity;
    for (const [level, found] of points) {
      if (level !== this.level && x(level) - last < 11) continue;
      parts.push(`<circle class="dot" cx="${x(level)}" cy="${y(found.matching)}" r="${level === this.level ? 5 : 4}"/>`);
      last = x(level);
    }

    let tip = null;
    if (this.aim != null && points.length) {
      const [level, found] = points.reduce((a, b) => (Math.abs(b[0] - this.aim) < Math.abs(a[0] - this.aim) ? b : a));
      parts.push(`<path class="aim" d="M${x(level)} ${top - 4}V${foot}"/>`);
      tip = document.createElement("output");
      tip.textContent = `${number(found.matching)} of ${number(found.possible)} at ${level}`;
      tip.style.left = `${Math.min(x(level) + 8, wide - 130)}px`;
      tip.style.top = `${foot - 24}px`;
    }
    box.innerHTML = parts.join("") + "</svg>"; // numbers only, nothing from outside
    if (tip) box.append(tip);
  }

  // ------------------------------------------------------------- the close-up

  async show(photo) {
    this.photo = photo;
    $("loupe-name").textContent = photo.name;
    const image = new Image();
    image.fetchPriority = "high"; // ahead of the many small ones
    image.src = `/api/photos/${photo.id}/piece?v=${this.version}`;
    try {
      await image.decode();
    } catch {
      return;
    }
    if (this.photo !== photo) return;
    const canvas = $("loupe"), { naturalWidth: wide, naturalHeight: tall } = image;
    canvas.width = wide;
    canvas.height = tall;
    const pen = canvas.getContext("2d", { willReadFrequently: true });
    pen.drawImage(image, 0, 0);
    this.view = { pen, wide, tall, colour: pen.getImageData(0, 0, wide, tall), soft: null };
    this.view.soft = soften(this.view.colour);
    this.paint();
  }

  paint() {
    if (!this.view) return;
    const { pen, wide, tall, colour, soft } = this.view, cut = new ImageData(new Uint8ClampedArray(colour.data), wide, tall);
    for (let i = 0; i < soft.length; i++) {
      if (soft[i] > this.level) continue;
      cut.data[4 * i] *= 0.3;
      cut.data[4 * i + 1] *= 0.3;
      cut.data[4 * i + 2] = 0.3 * cut.data[4 * i + 2] + 40;
    }
    pen.putImageData(cut, 0, 0);
    const piece = this.latest?.version === this.version && this.latest.pieces?.[this.photo.id];
    if (!piece) return;
    pen.globalAlpha = this.fresh ? 1 : 0.4;
    pen.lineWidth = 2.5 * Math.max(wide / (pen.canvas.clientWidth || wide), tall / (pen.canvas.clientHeight || tall));
    pen.lineJoin = "round";
    kindPaths(piece).forEach((path, kind) => {
      pen.strokeStyle = COLOURS[kind];
      pen.stroke(new Path2D(path));
    });
    pen.globalAlpha = 1;
  }
}

function tally(place, count, whole) {
  const rest = document.createElement("small");
  rest.textContent = ` of ${number(whole)}`;
  place.replaceChildren(number(count), rest);
}

// Grey, then lightly blurred, just as the solver does it.
function soften({ data, width: wide, height: tall }) {
  const gray = new Uint8Array(wide * tall), soft = new Uint8Array(wide * tall);
  for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2] + 0.5;
  for (let y = 0; y < tall; y++) {
    const above = Math.max(y - 1, 0) * wide, here = y * wide, below = Math.min(y + 1, tall - 1) * wide;
    for (let x = 0; x < wide; x++) {
      const l = Math.max(x - 1, 0), r = Math.min(x + 1, wide - 1);
      const row = (at) => gray[at + l] + 2 * gray[at + x] + gray[at + r];
      soft[here + x] = (row(above) + 2 * row(here) + row(below) + 8) >> 4;
    }
  }
  return soft;
}
