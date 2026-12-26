#include <hip/hip_runtime.h>
#include <stdint.h>

__global__ void aabb_broad_phase_kernel(
    const float* __restrict__ t_boxes, int n_t,
    const float* __restrict__ r_boxes, int n_r,
    int* __restrict__ out_pairs,
    int* __restrict__ out_count,
    int max_pairs
) {
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= n_t) return;

    float tminx = t_boxes[ti * 4 + 0];
    float tminy = t_boxes[ti * 4 + 1];
    float tmaxx = t_boxes[ti * 4 + 2];
    float tmaxy = t_boxes[ti * 4 + 3];

    for (int ri = 0; ri < n_r; ++ri) {
        float rminx = r_boxes[ri * 4 + 0];
        float rminy = r_boxes[ri * 4 + 1];
        float rmaxx = r_boxes[ri * 4 + 2];
        float rmaxy = r_boxes[ri * 4 + 3];

        if (tminx <= rmaxx && tmaxx >= rminx && tminy <= rmaxy && tmaxy >= rminy) {
            int idx = atomicAdd(out_count, 1);
            if (idx < max_pairs) {
                out_pairs[idx * 2 + 0] = ti;
                out_pairs[idx * 2 + 1] = ri;
            }
        }
    }
}

extern "C" int run_hip_broad_phase(
    const float* h_t_boxes, int n_t,
    const float* h_r_boxes, int n_r,
    int* h_out_pairs, int max_pairs
) {
    int dev_count = 0;
    if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
        return -1;
    }

    float *d_t = nullptr, *d_r = nullptr;
    int *d_pairs = nullptr, *d_count = nullptr;
    size_t t_bytes = (size_t)n_t * 4 * sizeof(float);
    size_t r_bytes = (size_t)n_r * 4 * sizeof(float);
    size_t p_bytes = (size_t)max_pairs * 2 * sizeof(int);

    if (hipMalloc(&d_t, t_bytes) != hipSuccess) return -2;
    if (hipMalloc(&d_r, r_bytes) != hipSuccess) { hipFree(d_t); return -2; }
    if (hipMalloc(&d_pairs, p_bytes) != hipSuccess) { hipFree(d_t); hipFree(d_r); return -2; }
    if (hipMalloc(&d_count, sizeof(int)) != hipSuccess) { hipFree(d_t); hipFree(d_r); hipFree(d_pairs); return -2; }

    hipMemcpy(d_t, h_t_boxes, t_bytes, hipMemcpyHostToDevice);
    hipMemcpy(d_r, h_r_boxes, r_bytes, hipMemcpyHostToDevice);
    hipMemset(d_count, 0, sizeof(int));

    int threads = 256;
    int blocks = (n_t + threads - 1) / threads;
    hipLaunchKernelGGL(
        aabb_broad_phase_kernel, dim3(blocks), dim3(threads), 0, 0,
        d_t, n_t, d_r, n_r, d_pairs, d_count, max_pairs
    );
    hipDeviceSynchronize();

    int count = 0;
    hipMemcpy(&count, d_count, sizeof(int), hipMemcpyDeviceToHost);
    int copy_n = count < max_pairs ? count : max_pairs;
    if (copy_n > 0) {
        hipMemcpy(h_out_pairs, d_pairs, (size_t)copy_n * 2 * sizeof(int), hipMemcpyDeviceToHost);
    }

    hipFree(d_t);
    hipFree(d_r);
    hipFree(d_pairs);
    hipFree(d_count);
    return copy_n;
}
