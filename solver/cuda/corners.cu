// Stages 2 to 4: outline -> four corners -> four labelled edges and their curves.

constexpr int CANDIDATES = 96;  // peaks are at least 13 of 1200 points apart, so 92 at most

// How unlike a flat, stud or socket side the outline from corner a to corner b is.
// One warp shares the points between its lanes.
F1 side_penalty(const float2* p, int a, int b)
{
    float2 chord = p[b] - p[a];
    float length = size(chord);
    float2 u = 1 / length * chord;
    int points = (b - a + OUTLINE) % OUTLINE + 1, shoulder = max(3, int(0.12f * points));
    float ends = 0, tip = 0, along = 0;
    for (int i = lane(); i < points; i += 32) {
        float2 rel = p[(a + i) % OUTLINE] - p[a];
        float away = fabsf(cross(rel, u));
        if (i < shoulder || i >= points - shoulder) ends = max(ends, away);
        if (away > tip) tip = away, along = dot(rel, u) / length;
    }
    for (int d = 16; d; d >>= 1) {
        ends = max(ends, __shfl_xor_sync(~0u, ends, d));
        float tip2 = __shfl_xor_sync(~0u, tip, d), along2 = __shfl_xor_sync(~0u, along, d);
        if (tip2 > tip) tip = tip2, along = along2;
    }
    return ends / 40 + (tip > 22 ? fabsf(along - 0.5f) : 0);
}

// One block of 256 threads per piece.
// state = 0 if four corners were found, -4 - m if there are only m candidates,
// or -10 if no four of them form a piece shape. margin = lead over the runner-up.
KERNEL void find_corners(const float2* outline, float min_turn, float* penalties, int* corner, float* margin, int* state)
{
    constexpr int TEAM = 256;
    __shared__ float2 p[OUTLINE];
    __shared__ float bend[OUTLINE], cell[TEAM / 32], best[TEAM], next_best[TEAM];
    __shared__ u32 peaks[(OUTLINE + 31) / 32], who[TEAM];
    __shared__ int cand[CANDIDATES];
    int image = blockIdx.x, me = threadIdx.x;
    float* penalty = penalties + image * CANDIDATES * CANDIDATES;

    for (int k = me; k < OUTLINE; k += TEAM) p[k] = outline[image * OUTLINE + k];
    if (me < (OUTLINE + 31) / 32) peaks[me] = 0;
    SYNC;
    float area = 0;
    for (int k = me; k < OUTLINE; k += TEAM) {
        area += cross(p[k] - p[0], p[(k + 1) % OUTLINE] - p[0]) / 2;
        float2 before = p[k] - p[(k - REACH + OUTLINE) % OUTLINE], after = p[(k + REACH) % OUTLINE] - p[k];
        bend[k] = DEGREES * atan2f(cross(before, after), dot(before, after));
    }
    float side = sqrtf(team_sum(area, cell, 0, TEAM / 32));

    // candidates: sharp turns that are the sharpest within 12 points either way
    for (int k = me; k < OUTLINE; k += TEAM) {
        bool peak = bend[k] > min_turn;
        for (int j = 1; peak && j <= 12; ++j)
            peak = bend[k] >= bend[(k + j) % OUTLINE] && bend[k] >= bend[(k - j + OUTLINE) % OUTLINE];
        if (peak) atomicOr(peaks + k / 32, 1u << (k & 31));
    }
    SYNC;
    int m = 0;
    for (int k = 0; k < (OUTLINE + 31) / 32; ++k) {
        for (u32 bits = peaks[k]; bits; bits &= bits - 1) {
            if (m % TEAM == me && m < CANDIDATES) cand[m] = 32 * k + __ffs(bits) - 1;
            ++m;
        }
    }
    if (m < 4) {
        if (!me) state[image] = -4 - m;
        return;
    }
    m = min(m, CANDIDATES);
    SYNC;

    // every side that could run from candidate i to candidate j
    for (int pair = warp(); pair < m * m; pair += TEAM / 32) {
        int a = cand[pair / m], b = cand[pair % m];
        float length = size(p[b] - p[a]), cost = FAR;
        if (length > 0.65f * side && length < 1.5f * side) cost = side_penalty(p, a, b);
        if (!lane()) penalty[pair] = cost;
    }
    SYNC;

    // every set of four, skipping those with an impossible side
    float low = FAR, second = FAR;
    u32 chosen = 0;
    for (int pair = me; pair < m * m; pair += TEAM) {
        int a = pair / m, b = pair % m;
        if (b <= a || penalty[pair] >= FAR) continue;
        float2 A = p[cand[a]], B = p[cand[b]], ab = B - A;
        for (int c = b + 1; c < m; ++c) {
            float side_bc = penalty[b * m + c];
            if (side_bc >= FAR) continue;
            float2 C = p[cand[c]], bc = C - B;
            for (int d = c + 1; d < m; ++d) {
                float side_cd = penalty[c * m + d], side_da = penalty[d * m + a];
                if (side_cd >= FAR || side_da >= FAR) continue;
                float2 D = p[cand[d]], cd = D - C, da = A - D;
                float L0 = size(ab), L1 = size(bc), L2 = size(cd), L3 = size(da), mean = (L0 + L1 + L2 + L3) / 4;
                float s0 = fabsf(dot(ab, bc)) / (L0 * L1), s1 = fabsf(dot(bc, cd)) / (L1 * L2);
                float s2 = fabsf(dot(cd, da)) / (L2 * L3), s3 = fabsf(dot(da, ab)) / (L3 * L0);
                float sharp = min(bend[cand[a]], 90.f) + min(bend[cand[b]], 90.f) + min(bend[cand[c]], 90.f) +
                              min(bend[cand[d]], 90.f);
                float score = s0 + s1 + s2 + s3 + (fabsf(L0 - L2) + fabsf(L1 - L3)) / mean - 0.02f * sharp / 4 +
                              penalty[pair] + side_bc + side_cd + side_da +
                              (max(max(s0, s1), max(s2, s3)) > 0.5f ? 1000 : 0);
                if (score < low) second = low, low = score, chosen = a << 24 | b << 16 | c << 8 | d;
                else if (score < second) second = score;
            }
        }
    }
    best[me] = low, next_best[me] = second, who[me] = chosen;
    SYNC;
    if (me) return;
    for (int k = 1; k < TEAM; ++k) {
        if (best[k] < low) second = min(low, next_best[k]), low = best[k], chosen = who[k];
        else second = min(second, best[k]);
    }
    state[image] = low > 500 ? -10 : 0;
    margin[image] = second - low;
    for (int k = 0; k < 4; ++k) corner[4 * image + k] = cand[chosen >> (24 - 8 * k) & 255];
}

// One block of 256 threads per piece, 64 per side.
//
// Turns the corner list so that side 0 faces up once the piece is turned by -tilt,
// then measures each side and resamples it to CURVE points. Sockets are reversed, so
// that a stud and its socket run alike.
KERNEL void cut_edges(const float2* outline, const int* found, const int* state, float flat_limit, int* corner,
                      float* tilt, int* kind, float* length, float* height, float2* curve, float2* centred)
{
    constexpr int SQUAD = 64;
    __shared__ float2 p[OUTLINE];
    __shared__ float far[OUTLINE + 4], part[4][SQUAD], cell[8];
    int image = blockIdx.x, me = threadIdx.x % SQUAD, side = threadIdx.x / SQUAD;
    if (state[image]) return;  // no corners, so nothing to cut
    for (int k = threadIdx.x; k < OUTLINE; k += 4 * SQUAD) p[k] = outline[image * OUTLINE + k];
    SYNC;

    const int* c = found + 4 * image;
    float2 lean = make_float2(0, 0);
    for (int k = 0; k < 4; ++k) {
        float2 d = p[c[(k + 1) & 3]] - p[c[k]];
        float angle = atan2f(d.y, d.x) - k * 1.570796327f;
        lean = lean + make_float2(cosf(angle), sinf(angle));
    }
    float lead = DEGREES * atan2f(lean.y, lean.x);
    int quarter = floorf(lead / 90 + 0.5f);
    int first = -quarter & 3, a = c[(side + first) & 3], b = c[(side + first + 1) & 3];
    if (!threadIdx.x) tilt[image] = lead - 90 * quarter;
    int edge = 4 * image + side, steps = (b - a + OUTLINE) % OUTLINE;
    if (!me) corner[edge] = a;
    auto at = [&](int i) { return p[(a + i) % OUTLINE]; };

    // height: furthest distance from the straight line between the corners
    float2 chord = p[b] - p[a], u = 1 / size(chord) * chord;
    float high = 0, low = 0;
    for (int i = me; i <= steps; i += SQUAD) {
        float away = cross(at(i) - p[a], u);
        high = max(high, away), low = min(low, away);
    }
    for (int d = 16; d; d >>= 1) {
        high = max(high, __shfl_xor_sync(~0u, high, d));
        low = min(low, __shfl_xor_sync(~0u, low, d));
    }
    if (!lane()) part[side][warp() & 1] = high, part[side][2 + (warp() & 1)] = -low;
    SYNC;
    high = max(part[side][0], part[side][1]), low = max(part[side][2], part[side][3]);
    float reach = max(high, low);
    int type = reach < flat_limit ? FLAT : high > low ? STUD : SOCKET;
    if (!me) kind[edge] = type, height[edge] = reach, length[edge] = size(chord);
    SYNC;

    // distance along the side
    float* along = far + (a - c[first] + OUTLINE) % OUTLINE + side;
    int share = (steps + SQUAD - 1) / SQUAD, from = min(steps, me * share), to = min(steps, from + share);
    float sum = 0;
    for (int i = from; i < to; ++i) sum += size(at(i + 1) - at(i));
    part[side][me] = sum;
    SYNC;
    if (!me) {
        float run = 0;
        for (int k = 0; k < SQUAD; ++k) {
            float x = part[side][k];
            part[side][k] = run;
            run += x;
        }
        along[steps] = run;
    }
    SYNC;
    float run = part[side][me], whole = along[steps];
    for (int i = from; i < to; ++i) {
        along[i] = run;
        run += size(at(i + 1) - at(i));
    }
    SYNC;

    float2 total = make_float2(0, 0), mine[(CURVE + SQUAD - 1) / SQUAD];
    for (int k = me; k < CURVE; k += SQUAD) {
        float want = whole * k / (CURVE - 1);
        int i = min(first_above(along, 0, steps + 1, want) - 1, steps - 1);
        float t = min(1.f, (want - along[i]) / (along[i + 1] - along[i]));
        float2 x = at(i) + t * (at(i + 1) - at(i));
        mine[k / SQUAD] = x;
        total = total + x;
    }
    total.x = team_sum(total.x, cell, warp() & ~1, 2) / CURVE;
    total.y = team_sum(total.y, cell, warp() & ~1, 2) / CURVE;
    for (int k = me; k < CURVE; k += SQUAD) {
        int slot = edge * CURVE + (type == SOCKET ? CURVE - 1 - k : k);
        curve[slot] = mine[k / SQUAD];
        centred[slot] = mine[k / SQUAD] - total;
    }
}
