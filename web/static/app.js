// The four steps: photos, crop, threshold, solve.

import { $, ask, follow, number, plural, post, sentence } from "./api.js";
import { Board } from "./board.js";
import { KINDS, kindPaths } from "./shape.js";
import { Threshold } from "./threshold.js";

const PICTURE = /\.(png|jpe?g|webp|bmp|tiff?)$/i;
const LARGEST = 200 * 2 ** 20; // bytes, as in server.py
const DOUBTFUL = 0.4; // with fewer joints than this matching, a complete puzzle can still be wrong
const state = { photos: [], crop: null, step: "photos", chosen: null, solved: null, loading: false };
const tiles = new Map(); // photo id -> its element

const fail = (error) => {
  if (error.name === "AbortError") return;
  $("error").textContent = error.message;
  $("error").hidden = false;
};
// Runs what a button does, and shows what goes wrong.
const attempt = async (work) => {
  $("error").hidden = true;
  try {
    return await work();
  } catch (error) {
    fail(error);
  }
};

// Changes to the photos or the crop, one after the other. The steps after them wait for the last one.
let changing = Promise.resolve();
const change = (work) => (changing = changing.then(() => attempt(work)));

const threshold = new Threshold(showOutlines, () => showSteps(), fail);
const board = new Board($("board"), showReplay, showTip);

// ---------------------------------------------------------------------- steps

function showSteps() {
  const { photos, crop, step } = state, any = photos.length > 0;
  $("value-photos").textContent = any ? plural(photos.length, "photo") : "none yet";
  $("value-crop").textContent = !any ? "–" : crop.on ? `${crop.size} px` : "not needed";
  if (any && !crop.on && !crop.automatic) $("value-crop").textContent = "off";
  $("value-threshold").textContent = any ? threshold.level : "–";
  const answer = solvedNow() ? state.solved.answer : null;
  $("value-solve").textContent = answer ? `${number(answer.placed)} of ${number(answer.count)}` : "–";
  for (const button of document.querySelectorAll("nav button")) {
    const here = button.dataset.step === step;
    button.disabled = !any && button.dataset.step !== "photos";
    button.parentElement.className = `${button.disabled ? "" : "open"} ${here ? "here" : ""}`;
    here ? button.setAttribute("aria-current", "step") : button.removeAttribute("aria-current");
  }
  for (const part of document.querySelectorAll("[data-needs-photos]")) part.hidden = !any;
}

async function go(step) {
  if (state.step === "threshold") threshold.scanning = false;
  state.step = step;
  document.body.dataset.step = step;
  $("error").hidden = true;
  for (const part of document.querySelectorAll("#card > section")) part.hidden = part.dataset.for !== step;
  const any = state.photos.length > 0;
  $("empty").hidden = any;
  $("tiles").hidden = !any || step === "solve";
  $("table").hidden = step !== "solve";
  $("tiles").classList.toggle("only-bad", step === "threshold" && $("only-bad").checked);
  showSteps();
  if (step === "threshold" || step === "solve") {
    $("readout").classList.add("stale");
    await changing;
    if (state.step !== step) return;
  }
  if (step !== "solve") repaint();
  if (step === "crop") showCrop();
  if (step === "threshold") {
    choose(state.chosen ?? state.photos[0]?.id);
    await threshold.enter(state.crop.version);
  }
  if (step === "solve") await attempt(layOut);
}

// The server's list of photos has changed.
function take(news) {
  Object.assign(state, news);
  if (!state.photos.some((photo) => photo.id === state.chosen)) state.chosen = state.photos[0]?.id ?? null;
  buildTiles();
  showSteps();
}

// ---------------------------------------------------------------------- photos

function choice(list) {
  const files = [], inside = [];
  for (const { file, deep } of list) if (PICTURE.test(file.name)) (deep ? inside : files).push(file);
  return { files, inside: inside.length };
}

// The new photos replace those already here: two puzzles together cannot be solved.
async function upload({ files, inside }) {
  if (state.loading) return;
  if (!files.length) {
    fail(new Error(inside ? "The pictures are in folders inside this one. Choose the folder that they are in." : "There are no pictures among these files."));
    return;
  }
  state.loading = true;
  $("error").hidden = true;
  await removePhotos(); // always: another tab may have loaded some
  if (state.photos.length) {
    state.loading = false; // the page already says why they are still here
    return;
  }
  $("upload-report").replaceChildren();
  $("uploading").hidden = false;
  for (const id of ["choose-files", "choose-folder", "remove-all"]) $(id).disabled = true;
  const waiting = [...files], wrong = [];
  let done = 0, twice = 0;
  const work = async () => {
    for (let file; (file = waiting.shift()); ) {
      try {
        if (file.size > LARGEST) throw new Error("The file is larger than 200 MB.");
        const { added } = await ask("POST", `/api/photos?name=${encodeURIComponent(file.name)}`, file);
        if (!added) twice++;
      } catch (error) {
        wrong.push(`${file.name}: ${error.message}`);
      }
      $("upload-bar").value = ++done / files.length;
      $("upload-text").textContent = `Loading ${number(done)} of ${plural(files.length, "photo")}`;
    }
  };
  await Promise.all(Array.from({ length: 6 }, work));
  $("uploading").hidden = true;
  for (const id of ["choose-files", "choose-folder", "remove-all"]) $(id).disabled = false;
  state.loading = false;
  const notes = [];
  if (twice) notes.push([`${plural(twice, "photo is a copy", "photos are copies")} of another one and left out.`]);
  if (inside) notes.push([`${plural(inside, "photo")} in folders inside this one left out.`]);
  for (const line of wrong.slice(0, 5)) notes.push([line, true]);
  if (wrong.length > 5) notes.push([`${number(wrong.length - 5)} more could not be loaded.`, true]);
  showNotes($("upload-report"), notes);
  await attempt(async () => take(await ask("GET", "/api/state")));
  await go(state.step === "solve" ? "photos" : state.step);
}

function showNotes(place, notes) {
  place.replaceChildren(
    ...notes.map(([text, bad]) => {
      const line = document.createElement("p");
      line.textContent = text;
      if (bad) line.className = "bad";
      return line;
    }),
  );
}

// Files, and those directly inside folders, that were dropped on the page.
async function dropped(transfer) {
  const list = [];
  const entries = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...transfer.files].map((file) => ({ file }));
  const open = (entry) => new Promise((done, bad) => entry.file(done, bad));
  for (const entry of entries) {
    if (entry.isFile) {
      list.push({ file: await open(entry) });
      continue;
    }
    const reader = entry.createReader();
    for (;;) {
      const some = await new Promise((done, bad) => reader.readEntries(done, bad));
      if (!some.length) break;
      for (const child of some) if (child.isFile) list.push({ file: await open(child) });
    }
  }
  return list;
}

// ---------------------------------------------------------------------- tiles

const seen = new IntersectionObserver(
  (entries) => {
    for (const { target, isIntersecting } of entries) {
      target.shown = isIntersecting;
      if (isIntersecting) paintTile(target);
    }
  },
  { root: $("tiles"), rootMargin: "400px" },
);

function buildTiles() {
  seen.disconnect();
  const old = new Map(tiles);
  tiles.clear();
  for (const photo of state.photos) {
    const tile = old.get(photo.id) ?? makeTile();
    tile.photo = photo;
    tile.pick.title = photo.name;
    tile.remove.ariaLabel = `Remove ${photo.name}`;
    tiles.set(photo.id, tile);
  }
  $("tiles").style.setProperty("--tile", state.photos.length > 400 ? "92px" : "146px");
  $("tiles").replaceChildren(...tiles.values());
  for (const tile of tiles.values()) seen.observe(tile);
}

function makeTile() {
  const tile = document.createElement("div");
  tile.className = "tile";
  tile.innerHTML = `<button type="button" class="pick"><span class="view"><img alt="" decoding="async"><svg></svg></span><span class="label"></span></button>
    <button type="button" class="remove">×</button>`;
  tile.pick = tile.querySelector(".pick");
  tile.remove = tile.querySelector(".remove");
  tile.view = tile.querySelector(".view");
  tile.image = tile.querySelector("img");
  tile.drawing = tile.querySelector("svg");
  tile.label = tile.querySelector(".label");
  tile.pick.addEventListener("click", () => choose(tile.photo.id));
  tile.remove.addEventListener("click", () => removePhotos(`/${tile.photo.id}`));
  return tile;
}

const removePhotos = (which = "") =>
  change(async () => {
    take(await ask("DELETE", `/api/photos${which}`));
    if (!state.photos.length) {
      $("upload-report").replaceChildren();
      going?.abort();
    }
    if (state.step === "photos" || !state.photos.length) go("photos");
  });

function repaint() {
  for (const tile of tiles.values()) if (tile.shown) paintTile(tile);
}

function paintTile(tile) {
  const { photo } = tile, { step, crop } = state, [left, top, wide, tall] = photo.frame;
  const small = state.photos.length > 400 ? 200 : 360, piece = step === "threshold";
  const source = piece ? pieceSource(photo.id, small) : `/api/photos/${photo.id}/whole?size=${small}`;
  if (tile.image.getAttribute("src") !== source) tile.image.src = source;
  const [w, h] = piece ? [wide, tall] : [photo.wide, photo.tall];
  tile.view.style.aspectRatio = `${w} / ${h}`;
  tile.drawing.setAttribute("viewBox", `0 0 ${w} ${h}`);
  tile.classList.toggle("chosen", photo.id === state.chosen && step !== "photos");
  let paths = [], wrong = null;
  if (step === "crop" && crop.on) {
    const frame = `M${left} ${top}h${wide}v${tall}h${-wide}z`;
    paths = [["outside", `M0 0h${w}v${h}h${-w}z${frame}`], ["frame", frame]];
    if (crop.doubtful.includes(photo.id)) wrong = "piece not found";
  }
  const found = threshold.latest;
  if (piece && found?.version === crop.version) {
    const outline = found.pieces?.[photo.id];
    if (outline) paths = kindPaths(outline).map((path, kind) => [KINDS[kind], path]);
    wrong = found.unreadable[photo.id];
  }
  tile.drawing.innerHTML = paths.map(([kind, path]) => `<path class="${kind}" d="${path}"/>`).join("");
  tile.classList.toggle("bad", Boolean(wrong));
  tile.label.textContent = wrong ? `${photo.label}: ${wrong}` : photo.label;
}

const pieceSource = (id, size) => `/api/photos/${id}/piece?size=${size}&v=${state.crop.version}`;

function choose(id) {
  if (!id) return;
  const before = tiles.get(state.chosen);
  state.chosen = id;
  for (const tile of [before, tiles.get(id)]) if (tile) paintTile(tile);
  if (state.step === "crop") showFrame();
  if (state.step === "threshold") threshold.show(tiles.get(id).photo);
}

// ---------------------------------------------------------------------- crop

function showCrop() {
  const { crop, photos } = state;
  $("crop-on").checked = crop.on;
  $("crop-options").hidden = !crop.on;
  $("room").value = Math.round(100 * crop.room);
  $("room-value").textContent = `${Math.round(100 * crop.room)}%`;
  let why = "";
  if (crop.automatic) why = crop.on ? "On, because the pieces fill only a small part of your photos." : "Not needed: the pieces already fill your photos.";
  if (crop.on) why += ` Every photo is cut to ${crop.size} × ${crop.size} px. Your files are not changed.`;
  $("crop-why").textContent = why.trim();
  const notes = [];
  if (crop.on && crop.doubtful.length)
    notes.push([`In ${plural(crop.doubtful.length, "photo")} the piece was not found, or has an odd size. Select each one and drag the frame over the piece.`, true]);
  showNotes($("crop-notes"), notes);
  if (crop.on && photos.length) showFrame();
}

const changeCrop = (path, wish) =>
  change(async () => {
    take(await post(path, wish));
    if (state.step === "crop") showCrop();
  });
const setCrop = (on, room) => changeCrop("/api/crop", { on, room });
const moveFrame = (centre) => changeCrop(`/api/centre/${state.chosen}`, { centre });

let framed = null; // the photo in the crop view

async function showFrame(shift = [0, 0]) {
  const { photo } = tiles.get(state.chosen), canvas = $("crop-view");
  if (framed?.id !== photo.id) {
    const image = new Image();
    image.fetchPriority = "high"; // ahead of the many small ones
    image.src = `/api/photos/${photo.id}/whole?size=900`;
    await image.decode().catch(() => {});
    if (state.chosen !== photo.id) return;
    framed = { id: photo.id, image };
  }
  const { image } = framed, scale = image.naturalWidth / photo.wide, pen = canvas.getContext("2d");
  if (canvas.width !== image.naturalWidth || canvas.height !== image.naturalHeight) {
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
  }
  const [left, top, wide, tall] = photo.frame.map((v) => v * scale);
  const x = Math.min(Math.max(left + shift[0] * scale, 0), canvas.width - wide);
  const y = Math.min(Math.max(top + shift[1] * scale, 0), canvas.height - tall);
  pen.drawImage(image, 0, 0);
  pen.fillStyle = "rgb(0 0 0 / .62)";
  pen.beginPath();
  pen.rect(0, 0, canvas.width, canvas.height);
  pen.rect(x, y, wide, tall);
  pen.fill("evenodd");
  pen.strokeStyle = "#ededea";
  pen.lineWidth = 4;
  pen.strokeRect(x, y, wide, tall);
  $("crop-caption").textContent = `${photo.name}. Drag the frame to move it.`;
  $("recentre").hidden = !photo.moved;
}

function shifted([x, y]) {
  const { photo } = tiles.get(state.chosen), [left, top, wide, tall] = photo.frame;
  const within = (at, size, all) => Math.min(Math.max(at, 0), all - size) + size / 2;
  return [within(left + x, wide, photo.wide), within(top + y, tall, photo.tall)];
}

// ---------------------------------------------------------------------- threshold

function showOutlines(found) {
  const bad = Object.keys(found.unreadable).length;
  $("only-bad-label").hidden = !bad;
  $("only-bad-text").textContent = `Show only the ${plural(bad, "photo")} that cannot be read`;
  if (!bad) {
    $("only-bad").checked = false;
    $("tiles").classList.remove("only-bad");
  }
  showSteps();
  if (state.step === "threshold") repaint();
}

// ---------------------------------------------------------------------- solve

const solvedNow = () => state.solved?.key === `${state.crop?.version} ${threshold.level}`;
let going = null; // the solver at work: an AbortController, with the `key` of what it solves

// All pieces on the table, nothing solved yet; or the last answer if it still holds.
async function layOut() {
  if (going?.key === `${state.crop.version} ${threshold.level}`) return; // still at it
  going?.abort(); // it solves something that has changed since
  going = null;
  $("solve").hidden = $("size").hidden = $("stop").hidden = true;
  $("phase").textContent = "";
  $("solve-title").textContent = "Solve";
  $("result").hidden = $("transport").hidden = true;
  $("solve-text").textContent = "Laying out the pieces…";
  await threshold.enter(state.crop.version);
  const found = threshold.latest;
  if (state.step !== "solve" || !threshold.fresh) return;
  $("solve").hidden = $("size").hidden = false;
  if (!found.readable) {
    $("solve").disabled = true;
    $("solve-text").textContent = "No piece can be read at this threshold. Go back one step and change it.";
    return;
  }
  $("solve").disabled = false;
  $("solve").className = "main";
  $("solve").textContent = "Solve the puzzle";
  const bad = Object.keys(found.unreadable).length;
  $("solve-text").textContent =
    `${plural(found.readable, "piece is", "pieces are")} on the table.` +
    (bad ? ` ${plural(bad, "photo")} cannot be read at this threshold and will be left out.` : "");
  const loading = place(Object.entries(found.pieces).map(([id, about]) => ({ id, ...about })));
  if (solvedNow()) showAnswer(state.solved.answer);
  await loading;
}

function place(pieces) {
  const photo = (piece) => tiles.get(piece.id).photo;
  return board.load(
    pieces.map((piece) => ({ ...piece, name: photo(piece).name, label: photo(piece).label })),
    `${state.crop.version} ${threshold.level}`,
    (piece, size) => pieceSource(piece.id, size),
    (piece) => photo(piece).frame.slice(2),
  );
}

const STAGES = {
  outlines: (count) => `Tracing ${plural(count, "outline")}`,
  matching: () => "Comparing all studs with all sockets",
  grow: () => "Joining the pieces that fit each other best",
  fill: (left) => `Filling the last ${plural(left, "gap")}`,
  beam: (width) => `Filling the grid line by line, keeping the ${number(width)} best partial grids`,
  repair: (tries) => `Taking doubtful joints apart${tries ? `, ${number(tries)} attempts so far` : ""}`,
  done: () => (state.solved.answer.complete ? "Solved" : "This is as far as it gets"),
};

async function solve() {
  const sides = [$("rows").valueAsNumber, $("cols").valueAsNumber], given = sides.filter(Number.isFinite).length;
  if (given === 1) throw new Error("Give both rows and columns, or neither.");
  const key = `${state.crop.version} ${threshold.level}`, began = performance.now();
  const mine = (going = Object.assign(new AbortController(), { key }));
  state.solved = null;
  board.reset();
  board.load(board.pieces, board.key); // back on the table
  $("solve").hidden = $("size").hidden = $("result").hidden = $("transport").hidden = true;
  $("stop").hidden = false;
  $("solve-title").textContent = "Solving";
  const timer = setInterval(() => {
    if (going === mine) $("solve-text").textContent = `${((performance.now() - began) / 1000).toFixed(0)} s so far`;
  }, 1000);
  $("solve-text").textContent = "";
  try {
    for await (const { stage, details, answer } of follow("/api/solve", { threshold: threshold.level, size: given ? sides : null }, mine.signal)) {
      if (STAGES[stage]) $("phase").textContent = STAGES[stage](details);
      if (answer) state.solved = { key, answer };
    }
    if (!state.solved) throw new Error("The solver stopped without an answer.");
    if (state.step === "solve" && solvedNow()) showAnswer(state.solved.answer);
  } finally {
    clearInterval(timer);
    if (going === mine) {
      going = null;
      $("stop").hidden = true;
      $("solve").hidden = $("size").hidden = false;
      if (!state.solved) {
        $("solve-title").textContent = "Solve";
        $("phase").textContent = $("solve-text").textContent = "";
      }
    }
    showSteps();
  }
}

function showAnswer(answer) {
  board.setAnswer(answer);
  $("transport").hidden = $("result").hidden = false;
  $("scrub").max = answer.frames.length;
  $("solve").textContent = "Solve again";
  $("solve").className = "quiet";
  $("solve-title").textContent = answer.complete ? "Solved" : "Partly solved";
  const seconds = Object.values(answer.seconds).reduce((a, b) => a + b, 0);
  $("solve-text").textContent = `It took ${seconds < 10 ? seconds.toFixed(2) : seconds.toFixed(0)} s on the ${answer.device.split(",")[0]}. The replay shows the steps that led to this answer, slowed down.`;
  const figure = (name, value) => {
    const row = document.createElement("div"), dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    row.append(dt, dd);
    return row;
  };
  $("figures").replaceChildren(
    figure("Pieces placed", `${number(answer.placed)} of ${number(answer.count)}`),
    figure("Rows × columns", `${answer.rows} × ${answer.cols}`),
    figure("Usual gap in a joint", `${answer.typical} px`),
    figure("Largest gap", `${answer.worst} px`),
  );
  const notes = [], bad = Object.keys(answer.unreadable).length;
  if (answer.matching < DOUBTFUL * answer.possible)
    notes.push([`Only ${number(answer.matching)} of ${plural(answer.possible, "joint")} match at this threshold, so parts of this may be wrong. Another threshold may help.`, true]);
  if (answer.placed < answer.count) notes.push([`${plural(answer.count - answer.placed, "piece")} could not be placed.`, true]);
  if (answer.missing) notes.push([`${plural(answer.missing, "place")} in the grid ${answer.missing === 1 ? "stays" : "stay"} empty.${bad ? "" : " Is a photo missing?"}`, true]);
  if (bad) notes.push([`${plural(bad, "photo")} could not be read and ${bad === 1 ? "was" : "were"} left out.`, true]);
  if (answer.loose.length) notes.push([`${plural(answer.loose.length, "joint is", "joints are")} looser than usual, with a gap of more than ${answer.refused_above} px. Drawn in red.`]);
  if (answer.note) notes.push([sentence(answer.note)]);
  showNotes($("solve-notes"), notes);
  showSteps();
}

function showReplay({ at, playing, say, frames }) {
  $("scrub").value = at;
  $("play").ariaLabel = playing ? "Pause" : "Play";
  $("play").querySelector("path").setAttribute("d", playing ? "M3 2h4v12H3zM9 2h4v12H9z" : "M4 2l10 6-10 6z");
  if (!frames.length) return;
  $("phase").textContent = say ? STAGES[say[0]](say[1]) : "All pieces loose";
  const { placed, islands, all } = board.counts();
  $("counts").textContent = `${number(placed)} of ${number(all)} placed` + (islands > 1 ? `, ${plural(islands, "island")}` : "");
}

function showTip(piece, x, y) {
  const tip = $("tip");
  tip.hidden = !piece;
  if (!piece) return;
  let text = piece.name;
  const about = board.answer?.pieces.find(({ id }) => id === piece.id);
  if (about?.spot) text += `: row ${about.spot[0] + 1}, column ${about.spot[1] + 1}, turned ${Math.round(about.degrees) % 360}° clockwise`;
  tip.textContent = text;
  const { clientWidth: wide, clientHeight: tall } = $("table");
  tip.style.left = `${Math.max(0, Math.min(x + 14, wide - tip.offsetWidth))}px`;
  tip.style.top = `${y + 18 + tip.offsetHeight > tall ? y - tip.offsetHeight - 10 : y + 18}px`;
}

// ---------------------------------------------------------------------- wiring

document.querySelectorAll("nav button").forEach((button) => button.addEventListener("click", () => attempt(() => go(button.dataset.step))));
document.querySelectorAll("[data-go]").forEach((button) => button.addEventListener("click", () => attempt(() => go(button.dataset.go))));

$("choose-files").addEventListener("click", () => $("files").click());
$("choose-folder").addEventListener("click", () => $("folder").click());
$("files").addEventListener("change", (event) => {
  const files = [...event.target.files];
  event.target.value = ""; // so that the same choice can be made again
  upload(choice(files.map((file) => ({ file }))));
});
$("folder").addEventListener("change", (event) => {
  const files = [...event.target.files];
  event.target.value = "";
  upload(choice(files.map((file) => ({ file, deep: file.webkitRelativePath.split("/").length > 2 }))));
});
$("remove-all").addEventListener("click", () => removePhotos());
let over = 0;
addEventListener("dragenter", (event) => {
  if (![...event.dataTransfer.types].includes("Files")) return;
  over++;
  $("dropping").hidden = false;
});
addEventListener("dragleave", () => {
  over = Math.max(0, over - 1);
  $("dropping").hidden = over === 0;
});
addEventListener("dragover", (event) => event.preventDefault());
addEventListener("drop", (event) => {
  event.preventDefault();
  over = 0;
  $("dropping").hidden = true;
  attempt(async () => upload(choice(await dropped(event.dataTransfer))));
});

$("crop-on").addEventListener("change", (event) => setCrop(event.target.checked, state.crop.room));
$("room").addEventListener("input", (event) => ($("room-value").textContent = `${event.target.value}%`));
$("room").addEventListener("change", (event) => setCrop(true, event.target.valueAsNumber / 100));
$("recentre").addEventListener("click", () => moveFrame(null));
const view = $("crop-view");
let drag = null;
const reach = (event) => {
  const { photo } = tiles.get(state.chosen), scale = photo.wide / view.clientWidth;
  return [(event.clientX - drag[0]) * scale, (event.clientY - drag[1]) * scale];
};
view.addEventListener("pointerdown", (event) => {
  drag = [event.clientX, event.clientY];
  view.setPointerCapture(event.pointerId);
});
view.addEventListener("pointermove", (event) => drag && showFrame(reach(event)));
view.addEventListener("pointerup", (event) => {
  const shift = reach(event);
  drag = null;
  if (Math.hypot(...shift) > 2) moveFrame(shifted(shift));
});
view.addEventListener("keydown", (event) => {
  const shift = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, -10], ArrowDown: [0, 10] }[event.key];
  if (!shift) return;
  event.preventDefault();
  moveFrame(shifted(shift));
});

$("only-bad").addEventListener("change", (event) => $("tiles").classList.toggle("only-bad", event.target.checked));
$("solve").addEventListener("click", () => attempt(solve));
$("stop").addEventListener("click", () => going?.abort());
$("play").addEventListener("click", () => (board.playing ? board.pause() : board.play()));
$("scrub").addEventListener("input", (event) => {
  const at = event.target.valueAsNumber; // read this first: pausing sets the slider
  board.pause();
  board.seek(at);
});
$("speed").addEventListener("change", (event) => (board.speed = Number(event.target.value)));
$("fit").addEventListener("click", () => board.fit());
$("names").addEventListener("change", (event) => {
  board.names = event.target.checked;
  board.wake();
});

attempt(async () => take(await ask("GET", "/api/state"))).then(() => go("photos"));
attempt(async () => {
  const { device, note } = await ask("GET", "/api/device");
  $("device").textContent = `Runs on: ${device}`;
  if (note) $("device").title = note;
});
