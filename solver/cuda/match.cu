// Stage 5: score studs against sockets.
//
// Studs and sockets are sorted by length, so the sockets that could fit a stud form
// one unbroken run. Costs are stored run after run: the cost of stud s and socket k
// is at offset[s] + k - first[s].

// ------------------------------------------------------------- closest point

// Closest place to `a` on path q, looking at the 2 * WINDOW segments around point i.
// `inverse` holds 1 / length^2 of each segment, or 0 for the padding at both ends,
// which lies too far away to be chosen. Returns the offset from that place to `a`.
F2 to_path(const float2* q, const float* inverse, float2 a, int i)
{
    float best = FAR;
    float2 gap = make_float2(0, 0), here = a - q[i];
#pragma unroll
    for (int j = 0; j < 2 * WINDOW; ++j) {
        float2 next = a - q[i + j + 1], step = here - next;
        float2 off = here - __saturatef(dot(here, step) * inverse[i + j]) * step;
        float d = dot(off, off);
        if (d < best) best = d, gap = off;
        here = next;
    }
    return gap;
}

// RMS gap between two edges once one is laid over the other as well as it can be.
// One block of CURVE threads per pair; thread i looks after point i of both curves.
// The curves stay put. Only the rotation and shift from stud to socket change.
KERNEL void closest_point(const float2* studs, const float2* sockets, const u32* pair, const int* offset,
                          const int* first, int rows, float* cost)
{
    __shared__ float2 p[CURVE + 2 * WINDOW], q[CURVE + 2 * WINDOW];
    __shared__ float inverse_p[CURVE + 2 * WINDOW], inverse_q[CURVE + 2 * WINDOW], cell[CURVE / 32][6];
    int i = threadIdx.x, at = pair[blockIdx.x];
    int s = first_above(offset, 0, rows + 1, at) - 1, k = at - offset[s] + first[s];
    float2 mine = studs[s * CURVE + i], other = sockets[k * CURVE + i];
    p[WINDOW + i] = mine, q[WINDOW + i] = other;
    if (i < WINDOW) {
        p[i] = q[i] = make_float2(1e6f, 1e6f);
        inverse_p[i] = inverse_q[i] = 0;
        p[CURVE + WINDOW + i] = q[CURVE + WINDOW + i] = make_float2(1e6f, 1e6f);
        inverse_p[CURVE + WINDOW + i] = inverse_q[CURVE + WINDOW + i] = 0;
    }
    SYNC;
    float2 dp = p[WINDOW + i + 1] - mine, dq = q[WINDOW + i + 1] - other;
    inverse_p[WINDOW + i] = i < CURVE - 1 ? 1 / (dot(dp, dp) + 1e-12f) : 0;
    inverse_q[WINDOW + i] = i < CURVE - 1 ? 1 / (dot(dq, dq) + 1e-12f) : 0;

    auto sum = [&](float* v, int n) {
        for (int a = 0; a < n; ++a) v[a] = warp_sum(v[a]);
        if (!lane())
            for (int a = 0; a < n; ++a) cell[warp()][a] = v[a];
        SYNC;
        for (int a = 0; a < n; ++a) {
            v[a] = 0;
            for (int w = 0; w < CURVE / 32; ++w) v[a] += cell[w][a];
        }
        SYNC;
    };
    // both curves are centred, so the first fit is a rotation only
    float v[6] = {dot(mine, other), cross(mine, other)};
    sum(v, 2);
    float2 angle = unit(make_float2(v[0], v[1])), shift = make_float2(0, 0);
    for (int round = 0;; ++round) {
        float2 a = turn(angle, mine) + shift, b = unturn(angle, other - shift);
        float2 gap_a = to_path(q, inverse_q, a, i), gap_b = to_path(p, inverse_p, b, i);
        if (round == ROUNDS) {
            v[0] = dot(gap_a, gap_a) + dot(gap_b, gap_b);
            sum(v, 1);
            if (!i) cost[at] = sqrtf(v[0] / (2 * CURVE));
            return;
        }
        // refit: this stud point should meet hit_a, and hit_b should meet this socket point
        float2 hit_a = a - gap_a, hit_b = b - gap_b;
        v[0] = mine.x + hit_b.x, v[1] = mine.y + hit_b.y;
        v[2] = hit_a.x + other.x, v[3] = hit_a.y + other.y;
        v[4] = dot(mine, hit_a) + dot(hit_b, other);
        v[5] = cross(mine, hit_a) + cross(hit_b, other);
        sum(v, 6);
        float2 from = make_float2(v[0], v[1]), to = make_float2(v[2], v[3]);
        constexpr float each = 1.f / (2 * CURVE);
        angle = unit(make_float2(v[4] - each * dot(from, to), v[5] - each * cross(from, to)));
        shift = each * (to - turn(angle, from));
    }
}

// ----------------------------------------------------------------------- DTW

// Dynamic time warping (summed squared distance) for every pair of similar length.
//
// A block takes 32 neighbouring sockets, one per lane, and each of its warps works
// through different studs. All 2 * BAND + 1 cells of a row live in registers.
KERNEL void warp_costs(const float2* studs, const float2* sockets, const int* offset, const int* first,
                       const int* low, const int* high, int rows, int columns, float* cost)
{
    __shared__ float2 q[CURVE][32];
    constexpr int CELLS = 2 * BAND + 1;
    int me = lane(), k = blockIdx.x * 32 + me, warps = blockDim.x / 32;
    for (int i = warp(); i < CURVE; i += warps)
        q[i][me] = k < columns ? sockets[k * CURVE + i] : make_float2(0, 0);
    SYNC;
    // the studs whose run touches this group of sockets
    int s = first_above(high, 0, rows, (int)blockIdx.x * 32) + warp();
    int stop = first_above(low, 0, rows, min((int)blockIdx.x * 32 + 31, columns - 1));
    for (; s < stop; s += warps) {
        const float2* p = studs + s * CURVE;
        float2 fit = make_float2(0, 0);
        for (int i = 0; i < CURVE; ++i) {
            float2 a = p[i], b = q[i][me];
            fit = fit + make_float2(dot(a, b), cross(a, b));
        }
        fit = unit(fit);

        // cell[n] is the best total up to stud point i and socket point i + n - BAND
        float cell[CELLS + 1];
        float2 near[CELLS];
#pragma unroll
        for (int n = 0; n <= CELLS; ++n) cell[n] = FAR;
        cell[BAND] = 0;  // the diagonal step into the first pair of points is free
#pragma unroll
        for (int n = 1; n < CELLS; ++n) near[n] = n > BAND ? q[n - BAND - 1][me] : make_float2(1e12f, 1e12f);
        for (int i = 0; i < CURVE; ++i) {
#pragma unroll
            for (int n = 0; n < CELLS - 1; ++n) near[n] = near[n + 1];
            near[CELLS - 1] = i + BAND < CURVE ? q[i + BAND][me] : make_float2(1e12f, 1e12f);
            float2 a = turn(fit, p[i]);
            float left = FAR;
#pragma unroll
            for (int n = 0; n < CELLS; ++n) {
                float2 d = a - near[n];
                left = min(dot(d, d) + min(left, min(cell[n], cell[n + 1])), FAR);
                cell[n] = left;
            }
        }
        if (k >= low[s] && k < high[s]) cost[offset[s] + k - first[s]] = cell[BAND];
    }
}

// ------------------------------------------------------------- best partners

// The `keep` cheapest partners of every stud, or of every socket if by_socket is set,
// cheapest first. One block per edge. `mark`, if given, is set to 1 for those pairs.
//
// The cost of the last one kept is found first, one byte at a time: the bits of
// positive floats sort like whole numbers.
KERNEL void nearest(const float* cost, const int* offset, const int* first, const int* low, const int* high,
                    int by_socket, int keep, float* near_cost, int* near_who, u8* mark)
{
    __shared__ int histogram[256], taken;
    __shared__ float kept[256];
    __shared__ int who[256];
    int row = blockIdx.x, me = threadIdx.x, team = blockDim.x, from = low[row], to = high[row];
    auto place = [&](int j) { return by_socket ? offset[j] + row - first[j] : offset[row] + j - first[row]; };

    u32 last = 0;
    int want = keep;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int b = me; b < 256; b += team) histogram[b] = 0;
        SYNC;
        for (int j = from + me; j < to; j += team) {
            float c = cost[place(j)];
            u32 bits = __float_as_uint(c);
            if (c < FAR && (shift == 24 || bits >> (shift + 8) == last)) atomicAdd(histogram + (bits >> shift & 255), 1);
        }
        SYNC;
        int b = 0, before = 0;
        while (b < 255 && before + histogram[b] < want) before += histogram[b++];
        last = last << 8 | b, want -= before;
        SYNC;
    }
    if (!me) taken = 0;
    SYNC;
    // everything cheaper than the last one kept, then as many as fit of those that tie
    for (int ties = 0; ties < 2; ++ties) {
        for (int j = from + me; j < to; j += team) {
            float c = cost[place(j)];
            u32 bits = __float_as_uint(c);
            if (!(c < FAR) || (ties ? bits != last : bits >= last)) continue;
            int slot = atomicAdd(&taken, 1);
            if (slot < keep) {
                kept[slot] = c, who[slot] = j;
                if (mark) mark[place(j)] = 1;
            }
        }
        SYNC;
    }
    int found = min(taken, keep);
    for (int a = me; a < keep; a += team) {
        if (a >= found) {
            near_cost[row * keep + a] = FAR, near_who[row * keep + a] = -1;
            continue;
        }
        int rank = 0;
        for (int b = 0; b < found; ++b) rank += kept[b] < kept[a] || (kept[b] == kept[a] && who[b] < who[a]);
        near_cost[row * keep + rank] = kept[a], near_who[row * keep + rank] = who[a];
    }
}

// Marks every pair within its stud's run. One warp per stud.
KERNEL void mark_runs(const int* offset, const int* first, const int* low, const int* high, int rows, u8* mark)
{
    int s = blockIdx.x * (blockDim.x / 32) + warp();
    if (s >= rows) return;
    for (int k = low[s] + lane(); k < high[s]; k += 32) mark[offset[s] + k - first[s]] = 1;
}
