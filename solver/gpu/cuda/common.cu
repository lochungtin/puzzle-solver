// Shared helpers. The settings arrive as macros: OUTLINE, CURVE, REACH, WINDOW,
// ROUNDS and BAND (see kernels.py).

#define KERNEL extern "C" __global__
#define SYNC __syncthreads()

typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;

constexpr float FAR = 1e30f;
constexpr float DEGREES = 57.29577951f;
constexpr int FLAT = 0, STUD = 1, SOCKET = 2;

#define F2 __device__ __forceinline__ float2
#define F1 __device__ __forceinline__ float
F2 operator+(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
F2 operator-(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
F2 operator*(float k, float2 a) { return make_float2(k * a.x, k * a.y); }
F1 dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
F1 cross(float2 a, float2 b) { return a.x * b.y - a.y * b.x; }
F1 size(float2 a) { return sqrtf(dot(a, a)); }
F2 unit(float2 a) { return rsqrtf(dot(a, a) + 1e-20f) * a; }
// Rotation by an angle given as (cosine, sine), and its reverse.
F2 turn(float2 r, float2 a) { return make_float2(r.x * a.x - r.y * a.y, r.y * a.x + r.x * a.y); }
F2 unturn(float2 r, float2 a) { return make_float2(r.x * a.x + r.y * a.y, r.x * a.y - r.y * a.x); }

__device__ __forceinline__ int lane() { return threadIdx.x & 31; }
__device__ __forceinline__ int warp() { return threadIdx.x >> 5; }

// Sum over the 32 lanes of a warp; every lane gets the total.
F1 warp_sum(float x)
{
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(~0u, x, d);
    return x;
}

// Sum over a run of `warps` warps starting at warp `from`. `cell` is shared memory
// with one entry per warp of the block.
F1 team_sum(float x, float* cell, int from, int warps)
{
    x = warp_sum(x);
    if (!lane()) cell[warp()] = x;
    SYNC;
    x = 0;
    for (int w = 0; w < warps; ++w) x += cell[from + w];
    SYNC;
    return x;
}

// First index in [low, high) whose value exceeds x, for ascending values.
template <typename T>
__device__ __forceinline__ int first_above(const T* values, int low, int high, T x)
{
    while (low < high) {
        int middle = (low + high) >> 1;
        if (values[middle] > x) high = middle;
        else low = middle + 1;
    }
    return low;
}
