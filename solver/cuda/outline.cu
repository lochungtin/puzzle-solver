// Stage 1: photo -> one closed, clockwise outline.
//
// Marching squares gives one short segment per boundary cell. Pointer doubling then
// finds which segments form a loop and each one's place along it, in log2(n) rounds.

// ------------------------------------------------------------- grey and blur

__device__ __forceinline__ u32 luma(u32 b, u32 g, u32 r)
{
    // OpenCV's rounding, so both versions of the solver see the same pixels
    return ((b & 255) * 3735 + (g & 255) * 19235 + (r & 255) * 9798 + 16384) >> 15;
}

// Four pixels per thread: 12 bytes in, 4 bytes out.
KERNEL void to_gray(const u32* bgr, u32* gray, int words)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    u32 a = bgr[3 * i], b = bgr[3 * i + 1], c = bgr[3 * i + 2];
    gray[i] = luma(a, a >> 8, a >> 16) | luma(a >> 24, b, b >> 8) << 8 |
              luma(b >> 16, b >> 24, c) << 16 | luma(c >> 8, c >> 16, c >> 24) << 24;
}

// 3x3 Gaussian with mirrored borders, rounded as OpenCV does.
KERNEL void blur(const u8* gray, const int2* shape, int tall, int wide, int pixels, u8* out)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels) return;
    int image = i / (tall * wide), r = i / wide % tall, c = i % wide;
    int h = shape[image].x, w = shape[image].y;
    if (r >= h || c >= w) return;
    const u8* p = gray + i;
    int up = r ? -wide : wide, down = r < h - 1 ? wide : -wide;
    int left = c ? -1 : 1, right = c < w - 1 ? 1 : -1;
    int sum = p[up + left] + 2 * p[up] + p[up + right] + p[down + left] + 2 * p[down] +
              p[down + right] + 2 * (p[left] + 2 * p[0] + p[right]);
    out[i] = (sum + 8) >> 4;
}

// ---------------------------------------------------------- marching squares

// The sides of a cell are 0 top, 1 right, 2 bottom, 3 left. A cell's case has a bit
// for each corner above the level: 1 top left, 2 top right, 4 bottom left, 8 bottom
// right. Cases 6 and 9 hold two segments. The directions match skimage's.
__constant__ u8 FROM[2][16] = {{0, 0, 1, 1, 3, 0, 1, 1, 2, 0, 2, 2, 3, 0, 3, 0},
                               {0, 0, 1, 1, 3, 0, 3, 1, 2, 2, 2, 2, 3, 0, 3, 0}};
__constant__ u8 TO[2][16] = {{0, 3, 0, 3, 2, 2, 0, 2, 1, 3, 0, 3, 1, 1, 0, 0},
                             {0, 3, 0, 3, 2, 2, 2, 2, 1, 1, 0, 3, 1, 1, 0, 0}};

// A segment is packed as row (12 bits), column (12), case (4), which of the two (1).
struct Segment {
    int r, c, kind, half;
    __device__ __forceinline__ Segment(u32 x) : r(x >> 17), c(x >> 5 & 4095), kind(x >> 1 & 15), half(x & 1) {}
};

template <bool WRITE>
__device__ __forceinline__ int scan_row(const u8* gray, const int2* shape, int tall, int wide, int row,
                                        float level, int at, u32* segment, int* where)
{
    int2 s = shape[row / tall];
    int r = row % tall, me = lane();
    if (r + 1 >= s.x) return at;
    const u8* p = gray + (size_t)row * wide;
    for (int c = me; c - me < s.y - 1; c += 32) {
        int kind = 0;
        if (c < s.y - 1) {
            kind = (p[c] > level) | (p[c + 1] > level) << 1 | (p[c + wide] > level) << 2 |
                   (p[c + wide + 1] > level) << 3;
        }
        u32 one = __ballot_sync(~0u, kind != 0 && kind != 15), two = __ballot_sync(~0u, kind == 6 || kind == 9);
        if (WRITE && (one >> me & 1)) {
            u32 before = (1u << me) - 1;
            int k = at + __popc(one & before) + __popc(two & before);
            where[(size_t)row * wide + c] = k;
            segment[k] = r << 17 | c << 5 | kind << 1;
            if (two >> me & 1) segment[k + 1] = r << 17 | c << 5 | kind << 1 | 1;
        }
        at += __popc(one) + __popc(two);
    }
    return at;
}

// One warp per image row: count the segments, then list them in raster order.
KERNEL void count_segments(const u8* gray, const int2* shape, int tall, int wide, int rows, float level, int* count)
{
    int row = blockIdx.x * (blockDim.x >> 5) + warp();
    if (row >= rows) return;
    int found = scan_row<false>(gray, shape, tall, wide, row, level, 0, 0, 0);
    if (!lane()) count[row] = found;
}

// Replaces each count by the sum of those before it, with the total at the end. One block.
KERNEL void running_total(int* count, int rows)
{
    __shared__ int part[257];
    int me = threadIdx.x, share = (rows + 255) / 256, from = min(rows, me * share), to = min(rows, from + share), sum = 0;
    for (int i = from; i < to; ++i) sum += count[i];
    part[me] = sum;
    SYNC;
    if (!me) {
        int run = 0;
        for (int k = 0; k <= 256; ++k) {
            int x = k < 256 ? part[k] : 0;
            part[k] = run;
            run += x;
        }
        count[rows] = run;
    }
    SYNC;
    sum = part[me];
    for (int i = from; i < to; ++i) {
        int x = count[i];
        count[i] = sum;
        sum += x;
    }
}

KERNEL void list_segments(const u8* gray, const int2* shape, int tall, int wide, int rows, float level,
                          const int* start, u32* segment, int* where)
{
    int row = blockIdx.x * (blockDim.x >> 5) + warp();
    if (row >= rows) return;
    scan_row<true>(gray, shape, tall, wide, row, level, start[row], segment, where);
}

// Where a segment starts, with the crossing placed by linear interpolation.
F2 start_point(const u8* gray, int wide, Segment s, float level)
{
    int side = FROM[s.half][s.kind];
    const u8* p = gray + s.r * wide + s.c;
    float x = s.c, y = s.r;
    if (side == 1) { p += 1; x += 1; }
    if (side == 2) { p += wide; y += 1; }
    float here = p[0], next = p[side & 1 ? wide : 1];
    float along = (level - here) / (next - here);
    if (side & 1) y += along;
    else x += along;
    return make_float2(x, y);
}

// One block per image. Finds the longest closed loop and writes its points in order,
// beginning where skimage would. They go to points[begin] onwards. found = how many, or:
// -1 no outline, -2 it leaves the image, -3 a second outline is over half as long.
KERNEL void trace(const u8* gray, const int2* shape, int tall, int wide, float level, const u32* segment,
                  const int* where, const int* start, int* scratch, int total, float2* points, int* begin, int* found)
{
    __shared__ u64 longest;
    __shared__ int second;
    int image = blockIdx.x, me = threadIdx.x, team = blockDim.x;
    int low = start[image * tall], high = start[(image + 1) * tall], count = high - low;
    if (!me) begin[image] = low;
    if (!count) {
        if (!me) found[image] = -1;
        return;
    }
    const u8* photo = gray + (size_t)image * tall * wide;
    const int* index = where + (size_t)image * tall * wide;
    int h = shape[image].x, w = shape[image].y;
    int *link = scratch, *next = link + total, *next2 = next + total, *value = next2 + total;
    int *value2 = value + total, *members = value2 + total, *loop = members + total;
#define MINE(i) for (int i = low + me; i < high; i += team)
#define SWAP(a, b) { int* t = a; a = b; b = t; }

    // A segment that ends on a cell's side is followed by the one starting there in
    // the next cell. At the edge of the image there is none, so it points to itself.
    MINE(i) {
        Segment s(segment[i]);
        int side = TO[s.half][s.kind];
        int r = s.r + (side == 2) - (side == 0), c = s.c + (side == 1) - (side == 3), after = i;
        if (r >= 0 && c >= 0 && r < h - 1 && c < w - 1) {
            after = index[r * wide + c];
            if (FROM[0][Segment(segment[after]).kind] != (side ^ 2)) after += 1;
        }
        link[i] = next[i] = after;
        value[i] = i;
        members[i] = 0;
    }
    SYNC;
    // Doubling: the largest index within reach. Once the reach covers the loop, all of
    // its segments agree on that one, which names the loop.
    for (int reach = 1; reach < count; reach <<= 1) {
        MINE(i) {
            int j = next[i];
            next2[i] = next[j];
            value2[i] = max(value[i], value[j]);
        }
        SYNC;
        SWAP(next, next2);
        SWAP(value, value2);
    }
    if (!me) longest = 0, second = 0;
    MINE(i) {
        int end = next[i];
        loop[i] = link[end] == end ? end : value[i];
        atomicAdd(members + loop[i], 1);
    }
    SYNC;
    MINE(i) if (members[i]) atomicMax(&longest, (u64)members[i] << 32 | (u32)~i);
    SYNC;
    int name = ~(u32)longest, length = longest >> 32;
    MINE(i) if (members[i] && i != name) atomicMax(&second, members[i]);
    SYNC;
    int state = link[name] == name ? -2 : 2 * second > length ? -3 : length;
    if (!me) found[image] = state;
    if (state < 0) return;

    // Doubling again, now adding up the steps from each segment to the named one.
    MINE(i) {
        next[i] = i == name ? i : link[i];
        value[i] = i != name;
    }
    SYNC;
    for (int reach = 1; reach < length; reach <<= 1) {
        MINE(i) {
            if (loop[i] != name) continue;
            int j = next[i];
            next2[i] = next[j];
            value2[i] = value[i] + value[j];
        }
        SYNC;
        SWAP(next, next2);
        SWAP(value, value2);
    }
    MINE(i) if (loop[i] == name) points[low + length - 1 - value[i]] = start_point(photo, wide, segment[i], level);
}

// ---------------------------------------------------------------------- tidy

// Any closed outline -> clockwise, OUTLINE evenly spaced points, lightly smoothed.
// One block of 256 threads per outline. `far` needs one more entry than there are points.
KERNEL void tidy(const float2* points, const int* start, const int* length, const float* weight, int reach,
                 float* far, float2* outline)
{
    constexpr int TEAM = 256;
    __shared__ float2 even[OUTLINE];
    __shared__ float part[TEAM + 1], cell[TEAM / 32];
    int image = blockIdx.x, me = threadIdx.x, n = length[image];
    if (n < 3) return;
    const float2* p = points + start[image];
    far += start[image] + image;

    float area = 0;
    for (int i = me; i < n; i += TEAM) area += cross(p[i] - p[0], p[i + 1 == n ? 0 : i + 1] - p[0]);
    bool flip = team_sum(area, cell, 0, TEAM / 32) < 0;
    auto at = [&](int i) {
        i = i == n ? 0 : i;
        return p[flip ? n - 1 - i : i];
    };

    // distance along the outline: each thread adds up a stretch, then the stretches join
    int share = (n + TEAM - 1) / TEAM, from = min(n, me * share), to = min(n, from + share);
    float sum = 0;
    for (int i = from; i < to; ++i) sum += size(at(i + 1) - at(i));
    part[me] = sum;
    SYNC;
    if (!me) {
        float run = 0;
        for (int k = 0; k <= TEAM; ++k) {
            float x = k < TEAM ? part[k] : 0;
            part[k] = run;
            run += x;
        }
        far[n] = run;
    }
    SYNC;
    float run = part[me], whole = part[TEAM];
    for (int i = from; i < to; ++i) {
        far[i] = run;
        run += size(at(i + 1) - at(i));
    }
    SYNC;
    for (int k = me; k < OUTLINE; k += TEAM) {
        float want = whole * k / OUTLINE;
        int i = min(first_above(far, 0, n + 1, want) - 1, n - 1);
        float part = (want - far[i]) / (far[i + 1] - far[i]);
        even[k] = at(i) + part * (at(i + 1) - at(i));
    }
    SYNC;
    for (int k = me; k < OUTLINE; k += TEAM) {
        float2 mean = make_float2(0, 0);
        for (int j = -reach; j <= reach; ++j) mean = mean + weight[j + reach] * even[(k + j + OUTLINE) % OUTLINE];
        outline[image * OUTLINE + k] = mean;
    }
}
