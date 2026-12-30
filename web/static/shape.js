// Outlines, as the server sends them: [x, y, x, y, ...] in quarters of a photo pixel, the four
// corners as positions in that list, and the kind of the side that starts at each corner.

export const KINDS = ["flat", "stud", "socket"];
export const COLOURS = ["#00a888", "#e76624", "#338ced"];

const at = (line, i) => `${line[2 * i] / 4 + 0.5} ${line[2 * i + 1] / 4 + 0.5}`;

export function sidePath({ line, corner }, side) {
  const count = line.length / 2, stop = corner[(side + 1) % 4], points = [];
  for (let i = corner[side]; ; i = (i + 1) % count) {
    points.push(at(line, i));
    if (i === stop) return "M" + points.join("L");
  }
}

// One path for each kind of side.
export function kindPaths(piece) {
  const paths = ["", "", ""];
  piece.kind.forEach((kind, side) => (paths[kind] += sidePath(piece, side)));
  return paths;
}

export function wholePath({ line }) {
  const points = [];
  for (let i = 0; i < line.length / 2; i++) points.push(at(line, i));
  return "M" + points.join("L") + "Z";
}

export function bounds({ line }) {
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  for (let i = 0; i < line.length; i += 2) {
    const x = line[i] / 4 + 0.5, y = line[i + 1] / 4 + 0.5;
    if (x < box[0]) box[0] = x;
    if (y < box[1]) box[1] = y;
    if (x > box[2]) box[2] = x;
    if (y > box[3]) box[3] = y;
  }
  return box;
}

// The middle of the four corners. The server places pieces by this point.
export function middle({ line, corner }) {
  const mean = (d) => corner.reduce((sum, i) => sum + line[2 * i + d], 0) / 16 + 0.5;
  return [mean(0), mean(1)];
}
