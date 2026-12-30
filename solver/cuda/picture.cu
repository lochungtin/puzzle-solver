// Stage 7: the pictures. Colours are blue, green, red.

constexpr int TILE = 157;  // pixels across one photo on the piece sheet

// ------------------------------------------------------------------- cutouts

// How much of each pixel lies inside the outline, computed exactly: every stretch of
// outline adds its signed area to the pixels it crosses, and a running sum along each
// row fills in the inside. One block per piece; `cover` starts at zero.
KERNEL void cover_outline(const float2* outline, const float2* origin, int side, float* cover)
{
    int piece = blockIdx.x, wide = side + 1;
    cover += (size_t)piece * side * wide;
    auto at = [&](int k) { return 0.5f * (outline[piece * OUTLINE + k % OUTLINE] - origin[piece] + make_float2(0.5f, 0.5f)); };
    for (int k = threadIdx.x; k < OUTLINE; k += blockDim.x) {
        float2 a = at(k), b = at(k + 1);
        if (a.y == b.y) continue;
        float sign = a.y < b.y ? 1 : -1;
        if (sign < 0) { float2 t = a; a = b; b = t; }
        float slope = (b.x - a.x) / (b.y - a.y), x = a.x;
        for (int y = max(0, (int)a.y); y < side && y < b.y; ++y) {
            float tall = min(y + 1.f, b.y) - max((float)y, a.y), x2 = x + slope * tall;
            float low = min(x, x2), high = max(x, x2);
            if (high - low < 1e-5f) high = low;
            // the share of this stretch that falls in each pixel it crosses
            for (int c = max(0, (int)low); c <= (int)high && c < side; ++c) {
                float from = max(low, (float)c), to = min(high, c + 1.f);
                float part = high == low ? 1 : (to - from) / (high - low);
                float right = c + 1 - (from + to) / 2;
                atomicAdd(cover + y * wide + c, sign * tall * part * right);
                atomicAdd(cover + y * wide + c + 1, sign * tall * part * (1 - right));
            }
            x = x2;
        }
    }
}

// Half-size cutouts with transparent surroundings: colour times cover, then cover.
// One thread per row.
KERNEL void cut_out(const u8* photos, const int2* shape, int tall, int wide, const float2* origin, int side,
                    int rows, const float* cover, uchar4* cutout)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int piece = row / side, y = 2 * (row % side) + (int)origin[piece].y;
    const u8* photo = photos + (size_t)piece * tall * wide * 3;
    int2 s = shape[piece];
    float inside = 0;
    for (int c = 0; c < side; ++c) {
        inside += cover[(size_t)row * (side + 1) + c];
        float a = min(fabsf(inside), 1.f);
        int x = 2 * c + (int)origin[piece].x;
        uchar4 out = make_uchar4(0, 0, 0, 255 * a + 0.5f);
        if (out.w && y >= 0 && x >= 0 && y + 1 < s.x && x + 1 < s.y) {
            const u8 *p = photo + (y * wide + x) * 3, *q = p + wide * 3;
            out.x = a * (p[0] + p[3] + q[0] + q[3]) / 4 + 0.5f;
            out.y = a * (p[1] + p[4] + q[1] + q[4]) / 4 + 0.5f;
            out.z = a * (p[2] + p[5] + q[2] + q[5]) / 4 + 0.5f;
        }
        cutout[(size_t)row * side + c] = out;
    }
}

// --------------------------------------------------------------- piece sheet

__constant__ float INK[4][3] = {{60, 60, 255}, {60, 200, 60}, {255, 120, 40}, {0, 200, 255}};

// Distance from each tile pixel to the nearest coloured side, for pixels near one.
// Packed as distance in 1/1024 pixels, then the side in the lowest two bits.
KERNEL void trace_sides(const float2* outline, const int* corner, const int2* shape, u32* nearest)
{
    int piece = blockIdx.x;
    const int* c = corner + 4 * piece;
    float2 scale = make_float2((float)TILE / shape[piece].y, (float)TILE / shape[piece].x);
    auto at = [&](int k) {
        float2 p = outline[piece * OUTLINE + k % OUTLINE];
        return make_float2((p.x + 0.5f) * scale.x - 0.5f, (p.y + 0.5f) * scale.y - 0.5f);
    };
    for (int k = threadIdx.x; k < OUTLINE; k += blockDim.x) {
        int side = 0;
        while (side < 3 && (k - c[side] + OUTLINE) % OUTLINE >= (c[side + 1] - c[side] + OUTLINE) % OUTLINE) ++side;
        float2 a = at(k), d = at(k + 1) - a;
        float inverse = 1 / (dot(d, d) + 1e-12f);
        for (int y = max(0, (int)a.y - 2); y <= min(TILE - 1, (int)a.y + 3); ++y) {
            for (int x = max(0, (int)a.x - 2); x <= min(TILE - 1, (int)a.x + 3); ++x) {
                float2 rel = make_float2(x, y) - a;
                float far = size(rel - __saturatef(dot(rel, d) * inverse) * d);
                atomicMin(nearest + (piece * TILE + y) * TILE + x, (u32)(far * 1024) << 2 | side);
            }
        }
    }
}

// Each photo shrunk by averaging, with its sides coloured and its corners marked.
KERNEL void draw_tiles(const u8* photos, const int2* shape, int tall, int wide, const float2* outline,
                       const int* corner, const u32* nearest, int pixels, u8* tiles)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    int piece = i / (TILE * TILE), y = i / TILE % TILE, x = i % TILE;
    const u8* photo = photos + (size_t)piece * tall * wide * 3;
    float h = (float)shape[piece].x / TILE, w = (float)shape[piece].y / TILE;
    float y0 = y * h, y1 = min(y0 + h, (float)shape[piece].x), x0 = x * w, x1 = min(x0 + w, (float)shape[piece].y);
    float3 sum = make_float3(0, 0, 0);
    float weight = 0;
    for (int r = y0; r < y1; ++r) {
        float part = min(y1, r + 1.f) - max(y0, (float)r);
        for (int c = x0; c < x1; ++c) {
            float k = part * (min(x1, c + 1.f) - max(x0, (float)c));
            const u8* p = photo + (r * wide + c) * 3;
            sum.x += k * p[0], sum.y += k * p[1], sum.z += k * p[2];
            weight += k;
        }
    }
    float3 out = make_float3(sum.x / weight, sum.y / weight, sum.z / weight);
    auto paint = [&](float3 ink, float a) {
        a = __saturatef(a);
        out = make_float3(out.x + a * (ink.x - out.x), out.y + a * (ink.y - out.y), out.z + a * (ink.z - out.z));
    };
    u32 side = nearest[i];
    if (side != ~0u) {
        const float* ink = INK[side & 3];
        paint(make_float3(ink[0], ink[1], ink[2]), 3.5f / w - (side >> 2) / 1024.f + 0.5f);
    }
    for (int k = 0; k < 4; ++k) {
        float2 c = outline[piece * OUTLINE + corner[4 * piece + k]];
        float2 d = make_float2((c.x + 0.5f) / w - 0.5f - x, (c.y + 0.5f) / h - 0.5f - y);
        paint(make_float3(255, 0, 255), 12 / w - size(d) + 0.5f);
    }
    tiles[3 * i] = out.x + 0.5f, tiles[3 * i + 1] = out.y + 0.5f, tiles[3 * i + 2] = out.z + 0.5f;
}

// -------------------------------------------------------------------- layout

struct Pose {
    float2 turn, shift;
};

// What a fit needs to know about one joint: the mean of each curve and how the two
// line up. With these, a fit costs the same however many points the curves have.
struct Tie {
    float2 mine, other;
    float along, across;
};

// Four ties per piece, one for each neighbour (-1 where there is none).
KERNEL void tie_joints(const float2* curve, const int* mine, const int* other, int count, Tie* tie)
{
    int i = blockIdx.x * (blockDim.x / 32) + warp();
    if (i >= count || mine[i] < 0) return;
    const float2 *p = curve + mine[i] * CURVE, *q = curve + other[i] * CURVE;
    float2 a = make_float2(0, 0), b = a, line = a;
    for (int k = lane(); k < CURVE; k += 32) a = a + p[k], b = b + q[k];
    a = 1.f / CURVE * make_float2(warp_sum(a.x), warp_sum(a.y));
    b = 1.f / CURVE * make_float2(warp_sum(b.x), warp_sum(b.y));
    for (int k = lane(); k < CURVE; k += 32) line = line + make_float2(dot(p[k] - a, q[k] - b), cross(p[k] - a, q[k] - b));
    line = 1.f / CURVE * make_float2(warp_sum(line.x), warp_sum(line.y));
    if (!lane()) tie[i] = {a, b, line.x, line.y};
}

// The pose that best joins a piece to those of its neighbours picked out by `use`.
__device__ bool fit_piece(const Tie* tie, const int* next, const Pose* pose, int piece, int use, Pose& out)
{
    float2 mine = make_float2(0, 0), other = mine, line = mine;
    int count = 0;
    for (int k = 0; k < 4; ++k) {
        int at = 4 * piece + k;
        if (next[at] < 0 || !(use >> k & 1)) continue;
        const Pose& near = pose[next[at]];
        float2 goal = turn(near.turn, tie[at].other) + near.shift;
        line = line + turn(near.turn, make_float2(tie[at].along, tie[at].across)) +
               make_float2(dot(tie[at].mine, goal), cross(tie[at].mine, goal));
        mine = mine + tie[at].mine, other = other + goal;
        ++count;
    }
    if (!count) return false;
    line = line - 1.f / count * make_float2(dot(mine, other), cross(mine, other));
    out.turn = unit(line);
    out.shift = 1.f / count * (other - turn(out.turn, mine));
    return true;
}

// Real positions, with the fitting error shared evenly. Pieces are placed corner to
// corner across the grid, then refitted to their neighbours, the two colours of a
// chessboard taking turns. `cell` holds rows and columns; `pose` starts as a guess.
// One block does it all.
KERNEL void lay_out(const int2* cell, const Tie* tie, const int* next, int count, int diagonals, int sweeps, Pose* pose)
{
    // neighbours are numbered 0 up, 1 right, 2 down, 3 left
    for (int d = 0; d < diagonals; ++d) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            Pose now;
            if (cell[i].x + cell[i].y == d && fit_piece(tie, next, pose, i, 1 | 8, now)) pose[i] = now;
        }
        SYNC;
    }
    for (int half = 0; half < 2 * sweeps; ++half) {
        for (int i = threadIdx.x; i < count; i += blockDim.x) {
            Pose now;
            if (((cell[i].x + cell[i].y) & 1) == (half & 1) && fit_piece(tie, next, pose, i, 15, now)) pose[i] = now;
        }
        SYNC;
    }
}

// ------------------------------------------------------------------- picture

// The box each posed outline fills: lowest x and y, highest x and y.
KERNEL void find_boxes(const float2* outline, const int* piece, const Pose* pose, float4* box)
{
    int i = blockIdx.x;
    float2 low = make_float2(FAR, FAR), high = make_float2(-FAR, -FAR);
    for (int k = threadIdx.x; k < OUTLINE; k += 32) {
        float2 p = turn(pose[i].turn, outline[piece[i] * OUTLINE + k]) + pose[i].shift;
        low.x = min(low.x, p.x), low.y = min(low.y, p.y), high.x = max(high.x, p.x), high.y = max(high.y, p.y);
    }
    for (int d = 16; d; d >>= 1) {
        low.x = min(low.x, __shfl_xor_sync(~0u, low.x, d)), low.y = min(low.y, __shfl_xor_sync(~0u, low.y, d));
        high.x = max(high.x, __shfl_xor_sync(~0u, high.x, d)), high.y = max(high.y, __shfl_xor_sync(~0u, high.y, d));
    }
    if (!threadIdx.x) box[i] = make_float4(low.x, low.y, high.x, high.y);
}

// Adds the cutouts to the canvas. Each pixel sums colour and cover, 16 bits apiece,
// so the order does not matter and neighbours blend without a seam.
// corner = top left of each piece's box on the canvas.
KERNEL void paste(const uchar4* cutout, const float2* origin, int side, const int* slot, const Pose* pose,
                  const int2* corner, int box, float scale, int tall, int wide, u64* canvas)
{
    int blocks = (box * box + blockDim.x - 1) / blockDim.x, i = blockIdx.x / blocks;
    int at = blockIdx.x % blocks * blockDim.x + threadIdx.x;
    int x = corner[i].x + at % box, y = corner[i].y + at / box;
    if (at >= box * box || x < 0 || y < 0 || x >= wide || y >= tall) return;
    float2 p = unturn(pose[i].turn, 1 / scale * make_float2(x, y) - pose[i].shift);
    p = 0.5f * (p - origin[slot[i]] - make_float2(0.5f, 0.5f));
    int c = floorf(p.x), r = floorf(p.y);
    if (c < 0 || r < 0 || c >= side - 1 || r >= side - 1) return;
    float fx = p.x - c, fy = p.y - r;
    const uchar4* q = cutout + ((size_t)slot[i] * side + r) * side + c;
    float weight[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    uchar4 near[4] = {q[0], q[1], q[side], q[side + 1]};
    float4 sum = make_float4(0, 0, 0, 0);
    for (int k = 0; k < 4; ++k) {
        float w = 64 * weight[k];
        sum.x += w * near[k].x, sum.y += w * near[k].y, sum.z += w * near[k].z, sum.w += w * near[k].w;
    }
    if (sum.w < 1) return;
    atomicAdd(canvas + (size_t)y * wide + x, (u64)sum.x | (u64)sum.y << 16 | (u64)sum.z << 32 | (u64)sum.w << 48);
}

// Averages what was pasted; `blank` is the grey of the empty table.
KERNEL void finish(const u64* canvas, int blank, int pixels, u8* picture)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    u64 v = canvas[i];
    float cover = (v >> 48) / (255 * 64.f), k = 1 / (64 * max(cover, 1.f)), rest = blank * max(0.f, 1 - cover) + 0.5f;
    for (int c = 0; c < 3; ++c) picture[3 * (size_t)i + c] = min(255.f, k * (v >> 16 * c & 65535) + rest);
}
