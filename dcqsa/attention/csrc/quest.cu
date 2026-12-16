#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cub/block/block_radix_sort.cuh>
#include <c10/cuda/CUDAException.h>

__global__ void update_bounds(const half* key, half* lower, half* upper,
                              int input, int capacity, int offset) {
    const int h = blockIdx.x;
    const int page = (offset / 16) + blockIdx.y;
    const int dim = threadIdx.x;
    const int begin = max(page * 16, offset);
    const int end = min((page + 1) * 16, offset + input);
    const int dst = (h * capacity + page) * 128 + dim;
    float lo = begin == page * 16 ? INFINITY : __half2float(lower[dst]);
    float hi = begin == page * 16 ? -INFINITY : __half2float(upper[dst]);
    for (int t = begin; t < end; ++t) {
        const float x = __half2float(key[(h * input + t - offset) * 128 + dim]);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    lower[dst] = __float2half(lo);
    upper[dst] = __float2half(hi);
}

__global__ void page_scores(const half* query, const half* lower, const half* upper,
                            float* scores, int capacity, int pages, int recent_page) {
    const int h = blockIdx.x, page = blockIdx.y, d = threadIdx.x;
    const int pos = (h * capacity + page) * 128 + d;
    const float lo = __half2float(lower[pos]), hi = __half2float(upper[pos]);
    __shared__ float partial[4][4];
    for (int g = 0; g < 4; ++g) {
        const float q = __half2float(query[(h * 4 + g) * 128 + d]);
        float total = fmaxf(q * lo, q * hi);
        for (int shift = 16; shift; shift /= 2)
            total += __shfl_down_sync(0xffffffff, total, shift);
        if ((d & 31) == 0) partial[g][d / 32] = total;
    }
    __syncthreads();
    if (d == 0) {
        float score = -INFINITY;
        for (int g = 0; g < 4; ++g)
            score = fmaxf(score, partial[g][0] + partial[g][1] + partial[g][2] + partial[g][3]);
        scores[h * capacity + page] = page == 0 || page >= recent_page ? INFINITY : score;
    }
}

template<int Items>
__global__ void select_pages(const float* scores, int* out, int capacity, int pages, int selected) {
    using Sort = cub::BlockRadixSort<float, 128, Items, int>;
    __shared__ typename Sort::TempStorage scratch;
    float keys[Items];
    int ids[Items];
    for (int i = 0; i < Items; ++i) {
        const int p = threadIdx.x * Items + i;
        ids[i] = p;
        keys[i] = p < pages ? scores[blockIdx.x * capacity + p] : -INFINITY;
    }
    Sort(scratch).SortDescending(keys, ids);
    for (int i = 0; i < Items; ++i) {
        const int rank = threadIdx.x * Items + i;
        if (rank < selected) out[blockIdx.x * selected + rank] = ids[i];
    }
}

void update(torch::Tensor key, torch::Tensor lower, torch::Tensor upper, int64_t offset) {
    int n = key.size(1), cap = lower.size(1);
    TORCH_CHECK(n > 0 && (offset + n + 15) / 16 <= cap);
    const int pages = (offset + n + 15) / 16 - offset / 16;
    update_bounds<<<dim3(key.size(0), pages), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        (half*)key.data_ptr(), (half*)lower.data_ptr(), (half*)upper.data_ptr(), n, cap, offset);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void quest_select(torch::Tensor query, torch::Tensor lower, torch::Tensor upper,
            torch::Tensor scores, torch::Tensor out, int64_t length) {
    const int pages = (length + 15) / 16, cap = lower.size(1), heads = query.size(0);
    TORCH_CHECK(pages <= 1024 && cap >= pages && out.size(1) <= pages);
    auto stream = at::cuda::getCurrentCUDAStream();
    page_scores<<<dim3(heads, pages), 128, 0, stream>>>(
        (half*)query.data_ptr(), (half*)lower.data_ptr(), (half*)upper.data_ptr(),
        scores.data_ptr<float>(), cap, pages, std::max(int(length) - 60, 0) / 16);
    if (pages <= 512)
        select_pages<4><<<heads,128,0,stream>>>(scores.data_ptr<float>(),out.data_ptr<int>(),cap,pages,out.size(1));
    else
        select_pages<8><<<heads,128,0,stream>>>(scores.data_ptr<float>(),out.data_ptr<int>(),cap,pages,out.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("update",&update);
    m.def("select",&quest_select);
}
