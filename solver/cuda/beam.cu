// Stage 6c: beam search over partial grids, filled row by row.
//
// All partial grids are extended at once. Two that used the same pieces and show the
// same open edges have the same future, so only the cheaper one is kept: a hash table
// finds them. The cheapest `width` survive to the next cell.
//
// A placement is named by the edge that faces up: 4 * piece + side. The sides facing
// right, down and left then follow clockwise.

__device__ __forceinline__ int side_of(int up, int direction) { return (up & ~3) | ((up + direction) & 3); }

// The cost table from match.cu, looked up by edge id.
struct Costs {
    const float* table;
    const int *kind, *rank, *offset, *first, *stop;
    __device__ __forceinline__ float operator()(int a, int b) const
    {
        if (kind[a] == SOCKET) { int t = a; a = b; b = t; }
        if (kind[a] != STUD || kind[b] != SOCKET) return FAR;
        int s = rank[a], k = rank[b];
        if (k < first[s] || k >= stop[s]) return FAR;
        float c = table[offset[s] + k - first[s]];
        return c < FAR ? c : FAR;  // also turns "not scored" (NaN) into FAR
    }
};

// Partial grids, one row per state.
struct States {
    float* cost;
    u64* key;     // hash of the pieces used and the open edges below
    int* holes;
    int* right;   // the edge open to the right of the last cell, or -1
    int* below;   // the edge open under each column, or -1
    u32* used;    // one bit per piece
};

struct Candidates {
    float* cost;
    u64* key;
    int *state, *up;  // up = -1 leaves the cell empty
    int* slot;        // place in the hash table, or -1 if it was full
};

// Everything the kernels share, passed as one argument.
struct Beam {
    Costs costs;
    const int *near, *border, *fits, *fit_start;
    States states[2];
    Candidates found;
    u64 *table_key, *table_best;
    u32 *found_count, *state_count, *lowest, *highest, *cut, *histogram;  // per step, except the histogram
    int *trail_parent, *trail_up;  // for every step, where each state came from
    int width, cols, words, keep, limit, table_mask, missing;
    float poor;
};

constexpr int BUCKETS = 4096, PROBES = 32;

__device__ __forceinline__ u64 scramble(u64 x)
{
    x = (x ^ x >> 30) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ x >> 27) * 0x94d049bb133111ebull;
    return x ^ x >> 31;
}
__device__ __forceinline__ u64 piece_key(int p) { return scramble(0x9e3779b97f4a7c15ull * (p + 1)); }
__device__ __forceinline__ u64 edge_key(int column, int edge)
{
    return scramble(0xd1342543de82ef95ull * ((u64)(column + 1) << 32 | (u32)(edge + 2)));
}

// Adds one candidate per lane where `good` is set, and files it in the hash table.
__device__ __forceinline__ void add_candidates(const Beam& b, int step, int column, bool good, int state, int up, float cost)
{
    u32 votes = __ballot_sync(~0u, good);
    if (!votes) return;
    u32 base = 0;
    if (!lane()) base = atomicAdd(b.found_count + step, __popc(votes));
    base = __shfl_sync(~0u, base, 0);
    float low = good ? cost : FAR, high = good ? cost : 0;
    for (int d = 16; d; d >>= 1) {
        low = min(low, __shfl_xor_sync(~0u, low, d));
        high = max(high, __shfl_xor_sync(~0u, high, d));
    }
    if (!lane()) {
        atomicMin(b.lowest + step, __float_as_uint(low));
        atomicMax(b.highest + step, __float_as_uint(high));
    }
    int at = base + __popc(votes & ((1u << lane()) - 1));
    if (!good || at >= b.limit) return;
    const States& s = b.states[step & 1];
    u64 key = s.key[state] ^ edge_key(column, s.below[state * b.cols + column]) ^
              edge_key(column, up < 0 ? -1 : side_of(up, 2)) ^ (up < 0 ? 0 : piece_key(up >> 2));
    key |= key == 0;  // 0 marks an empty slot
    int slot = -1;
    for (int probe = 0; probe < PROBES; ++probe) {
        int here = (key + probe) & b.table_mask;
        u64 old = atomicCAS(b.table_key + here, 0ull, key);
        if (old == 0 || old == key) {
            slot = here;
            break;
        }
    }
    if (slot >= 0) atomicMin(b.table_best + slot, (u64)__float_as_uint(cost) << 32 | (u32)at);
    b.found.cost[at] = cost, b.found.key[at] = key;
    b.found.state[at] = state, b.found.up[at] = up, b.found.slot[at] = slot;
}

// Extends every state by the best partners of the edges above and to the left.
KERNEL void beam_extend(Beam b, int step, int row, int column, int border)
{
    int slots = 2 * b.keep + 1, i = blockIdx.x * blockDim.x + threadIdx.x, state = i / slots, slot = i % slots;
    const States& s = b.states[step & 1];
    bool good = false;
    int up = -1;
    float cost = 0;
    if (state < min(b.state_count[step], (u32)b.width)) {
        int above = row ? s.below[state * b.cols + column] : -1, left = column ? s.right[state] : -1;
        if (slot == 2 * b.keep) {
            good = s.holes[state] < b.missing;
            cost = s.cost[state] + b.poor;
        } else {
            int from = slot < b.keep ? above : left, partner = from < 0 ? -1 : b.near[from * b.keep + slot % b.keep];
            if (partner >= 0) {
                up = slot < b.keep ? partner : side_of(partner, 1);
                if (b.border[up] == border && !(s.used[state * b.words + (up >> 7)] >> (up >> 2 & 31) & 1)) {
                    float add = 0;
                    if (above >= 0) add += b.costs(above, up);
                    if (left >= 0) add += b.costs(left, side_of(up, 3));
                    good = add <= 2 * b.poor;
                    cost = s.cost[state] + add;
                }
            }
        }
    }
    add_candidates(b, step, column, good, state, up, cost);
}

// The same for states with nothing above or to the left: any piece with the right
// border fits. One block per state and group of 256 placements.
KERNEL void beam_begin(Beam b, int step, int row, int column, int border)
{
    int from = b.fit_start[border], count = b.fit_start[border + 1] - from;
    int group = (count + blockDim.x - 1) / blockDim.x;
    if (!group) return;
    int state = blockIdx.x / group, i = blockIdx.x % group * blockDim.x + threadIdx.x;
    const States& s = b.states[step & 1];
    if (state >= min(b.state_count[step], (u32)b.width)) return;
    if ((row && s.below[state * b.cols + column] >= 0) || (column && s.right[state] >= 0)) return;
    int up = i < count ? b.fits[from + i] : 0;
    bool good = i < count && !(s.used[state * b.words + (up >> 7)] >> (up >> 2 & 31) & 1);
    add_candidates(b, step, column, good, state, up, s.cost[state]);
}

__device__ __forceinline__ int bucket_of(const Beam& b, int step, float cost)
{
    float low = __uint_as_float(b.lowest[step]), high = __uint_as_float(b.highest[step]);
    return min(int((cost - low) / (high - low + 1e-9f) * BUCKETS), BUCKETS - 1);
}

// Marks candidates that lost to a cheaper twin and sorts the rest into cost buckets.
KERNEL void beam_compare(Beam b, int step)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= min(b.found_count[step], (u32)b.limit)) return;
    float cost = b.found.cost[i];
    int slot = b.found.slot[i];
    if (slot >= 0 && b.table_best[slot] != ((u64)__float_as_uint(cost) << 32 | (u32)i)) {
        b.found.cost[i] = FAR;
        return;
    }
    atomicAdd(b.histogram + bucket_of(b, step, cost), 1);
}

// Finds how many buckets fit within the width, then empties them. One block.
KERNEL void beam_cut(Beam b, int step)
{
    __shared__ u32 part[256], last;
    constexpr int SHARE = BUCKETS / 256;
    int me = threadIdx.x;
    u32 sum = 0, count[SHARE];
    for (int k = 0; k < SHARE; ++k) {
        sum += count[k] = b.histogram[me * SHARE + k];
        b.histogram[me * SHARE + k] = 0;
    }
    part[me] = sum;
    if (!me) last = 0;
    SYNC;
    sum = 0;
    for (int k = 0; k < me; ++k) sum += part[k];
    for (int k = 0; k < SHARE; ++k) {
        sum += count[k];
        if (sum <= b.width) atomicMax(&last, me * SHARE + k + 1);
    }
    SYNC;
    // if even the first bucket is too full, keep whichever of it come first
    if (!me) b.cut[step] = max(last, 1u);
}

// Turns the survivors into the next generation of states.
KERNEL void beam_keep(Beam b, int step, int column)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool here = i < min(b.found_count[step], (u32)b.limit);
    float cost = here ? b.found.cost[i] : FAR;
    if (here && b.found.slot[i] >= 0) {
        b.table_key[b.found.slot[i]] = 0;
        b.table_best[b.found.slot[i]] = ~0ull;
    }
    bool stays = cost < FAR && bucket_of(b, step, cost) < b.cut[step];
    u32 votes = __ballot_sync(~0u, stays);
    if (!votes) return;
    u32 base = 0;
    if (!lane()) base = atomicAdd(b.state_count + step + 1, __popc(votes));
    base = __shfl_sync(~0u, base, 0);
    int to = base + __popc(votes & ((1u << lane()) - 1));
    if (!stays || to >= b.width) return;

    const States &s = b.states[step & 1], &t = b.states[~step & 1];
    int from = b.found.state[i], up = b.found.up[i];
    t.cost[to] = cost;
    t.key[to] = b.found.key[i];
    t.holes[to] = s.holes[from] + (up < 0);
    t.right[to] = up < 0 ? -1 : side_of(up, 1);
    for (int k = 0; k < b.cols; ++k) t.below[to * b.cols + k] = s.below[from * b.cols + k];
    t.below[to * b.cols + column] = up < 0 ? -1 : side_of(up, 2);
    for (int k = 0; k < b.words; ++k) t.used[to * b.words + k] = s.used[from * b.words + k];
    if (up >= 0) t.used[to * b.words + (up >> 7)] |= 1u << (up >> 2 & 31);
    int trail = step * b.width + to;
    b.trail_parent[trail] = from, b.trail_up[trail] = up;
}

// Walks back from the cheapest state of the last step that had any. One thread.
// path[0] = number of cells filled, then the placement of each.
KERNEL void beam_unwind(Beam b, int steps, int* path)
{
    if (blockIdx.x || threadIdx.x) return;
    int step = 0;
    while (step < steps && b.state_count[step + 1]) ++step;
    path[0] = step;
    if (!step) return;
    const float* cost = b.states[step & 1].cost;  // later steps, having no states, left these alone
    int at = 0, count = min(b.state_count[step], (u32)b.width);
    for (int i = 1; i < count; ++i)
        if (cost[i] < cost[at]) at = i;
    while (step--) {
        path[step + 1] = b.trail_up[step * b.width + at];
        at = b.trail_parent[step * b.width + at];
    }
}
