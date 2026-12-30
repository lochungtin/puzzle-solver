"""Stage 7 pictures: the solved puzzle, and a sheet for checking corners and edges."""

import cv2
import numpy as np

SIDE_COLOURS = ((60, 60, 255), (60, 200, 60), (255, 120, 40), (0, 200, 255))


def piece_sheet(pieces, images, tile=160, across=12):
    """Every photo with its four sides coloured and corners marked."""
    down = -(-len(pieces) // across)
    sheet = np.zeros((down * tile, across * tile, 3), np.uint8)
    for i, piece in enumerate(pieces):
        view = images[piece.name].copy()
        for side, colour in zip(piece.sides, SIDE_COLOURS):
            cv2.polylines(view, [np.round(side).astype(np.int32)], False, colour, 7)
        for x, y in piece.corners:
            cv2.circle(view, (round(x), round(y)), 12, (255, 0, 255), -1)
        small = cv2.resize(view, (tile - 3, tile - 3), interpolation=cv2.INTER_AREA)
        cv2.putText(small, piece.name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        r, c = divmod(i, across)
        sheet[r * tile : r * tile + tile - 3, c * tile : c * tile + tile - 3] = small
    return sheet


def _fit(points, target):
    """Angle and shift that best move points onto target."""
    pm, tm = points.mean(0), target.mean(0)
    p, t = points - pm, target - tm
    angle = np.arctan2((p[:, 0] * t[:, 1] - p[:, 1] * t[:, 0]).sum(), (p * t).sum())
    return angle, tm - _rot(angle) @ pm


def _rot(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def lay_out(solution, edges, sweeps=60):
    """{piece: (angle, shift)}: real positions, with fitting error shared evenly."""
    near = {p: [] for p in solution.spots}
    for a, b, _ in solution.joints:
        near[a // 4].append((a, b))
        near[b // 4].append((b, a))
    curve = edges.curve[:, ::4]
    pose = {}
    pitch = float(edges.length.mean())
    for root, (r, c, t) in sorted(solution.spots.items(), key=lambda kv: kv[1]):
        if root in pose:
            continue
        pose[root] = (np.pi / 2 * t, np.array([c * pitch, r * pitch]))
        queue = [root]
        for p in queue:
            for mine, theirs in near[p]:
                q = theirs // 4
                if q not in pose:
                    angle, shift = pose[p]
                    pose[q] = _fit(curve[theirs], curve[mine] @ _rot(angle).T + shift)
                    queue.append(q)
    for _ in range(sweeps):
        for p, links in near.items():
            if links:
                own = np.concatenate([curve[mine] for mine, _ in links])
                goal = np.concatenate(
                    [curve[t] @ _rot(pose[t // 4][0]).T + pose[t // 4][1] for _, t in links]
                )
                pose[p] = _fit(own, goal)
    return pose


def solution_picture(solution, pieces, images, edges, poor, scale=0.4, margin=40):
    """The photos laid out as solved. Joints costing more than `poor` are red."""
    pose = lay_out(solution, edges)
    # level the whole puzzle: average lean of the pieces' own squared-up axes
    lean = [a - np.pi / 2 * solution.spots[p][2] + np.radians(pieces[p].tilt) for p, (a, _) in pose.items()]
    level = _rot(-float(np.angle(np.exp(1j * np.array(lean)).mean())))
    place = {p: (level @ _rot(a) * scale, level @ s * scale) for p, (a, s) in pose.items()}
    shapes = {p: pieces[p].outline @ m.T + s for p, (m, s) in place.items()}
    low = np.min([s.min(0) for s in shapes.values()], axis=0) - margin
    high = np.max([s.max(0) for s in shapes.values()], axis=0) + margin
    wide, tall = np.ceil(high - low).astype(int)
    canvas = np.full((tall, wide, 3), 30, np.uint8)
    for p, (m, s) in place.items():
        shape = shapes[p] - low
        x0, y0 = np.floor(shape.min(0)).astype(int) - 2
        x1, y1 = np.ceil(shape.max(0)).astype(int) + 3
        spot = canvas[y0:y1, x0:x1]
        matrix = np.c_[m, s - low - (x0, y0)]
        photo = cv2.warpAffine(images[pieces[p].name], matrix, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA)
        mask = np.zeros(spot.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.round((shape - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        blend = mask[..., None] / 255.0
        spot[:] = (photo * blend + spot * (1 - blend)).astype(np.uint8)
    for p, (m, s) in place.items():
        x, y = pieces[p].corners.mean(0) @ m.T + s - low
        cv2.putText(canvas, pieces[p].name, (int(x) - 16, int(y) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 60, 20), 1, cv2.LINE_AA)
    for a, _, cost in solution.joints:
        if cost > poor:
            m, s = place[a // 4]
            line = np.round((edges.curve[a] @ m.T + s - low) * 16).astype(np.int32)
            cv2.polylines(canvas, [line], False, (0, 0, 255), 3, cv2.LINE_AA, 4)
    return canvas
