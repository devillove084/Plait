#include <cuda_bf16.h>
#include <cuda_fp16.h>

extern "C" __global__ void plait_add_inplace(
    float* dst,
    const float* src,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] += src[i];
    }
}

extern "C" __global__ void plait_ring_allreduce(
    float* data,
    float* recv,
    unsigned int* flags,
    unsigned long long next_data,
    unsigned long long next_recv,
    unsigned long long next_flags,
    int rank,
    int ranks,
    int count,
    int width,
    int mode,
    int channels,
    int data_stride,
    int recv_stride,
    int flag_stride)
{
    int channel = blockIdx.x;
    if (channel >= channels) {
        return;
    }
    int tid = threadIdx.x;
    float* next_data_ptr = reinterpret_cast<float*>(next_data) + channel * data_stride;
    float* next_recv_ptr = reinterpret_cast<float*>(next_recv) + channel * recv_stride;
    unsigned int* next_flags_ptr = reinterpret_cast<unsigned int*>(next_flags) + channel * flag_stride;
    data += channel * data_stride;
    recv += channel * recv_stride;
    flags += channel * flag_stride;
    int prev = (rank + ranks - 1) % ranks;
    (void)count;
    bool vector = (width % 4) == 0
        && ((reinterpret_cast<unsigned long long>(data) & 15ull) == 0)
        && ((reinterpret_cast<unsigned long long>(next_recv_ptr) & 15ull) == 0)
        && ((reinterpret_cast<unsigned long long>(recv) & 15ull) == 0);
    if (mode != 1) {
    for (int step = 0; step < ranks - 1; ++step) {
        int send_chunk = (rank + ranks - step) % ranks;
        int recv_chunk = (rank + ranks - step - 1) % ranks;
        if (vector) {
            float4* dst = reinterpret_cast<float4*>(next_recv_ptr + step * width);
            const float4* src = reinterpret_cast<const float4*>(data + send_chunk * width);
            for (int i = tid; i < width / 4; i += blockDim.x) dst[i] = src[i];
        } else {
            for (int i = tid; i < width; i += blockDim.x) {
                next_recv_ptr[step * width + i] = data[send_chunk * width + i];
            }
        }
        __threadfence_system();
        if (tid == 0) {
            next_flags_ptr[step] = (unsigned int)(rank + 1);
        }
        if (tid == 0) {
            while (*(volatile unsigned int*)(flags + step) != (unsigned int)(prev + 1)) {
            }
        }
        __syncthreads();
        __threadfence_system();
        if (vector) {
            float4* dst = reinterpret_cast<float4*>(data + recv_chunk * width);
            const float4* src = reinterpret_cast<const float4*>(recv + step * width);
            for (int i = tid; i < width / 4; i += blockDim.x) {
                float4 a = dst[i];
                float4 b = src[i];
                a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
                dst[i] = a;
            }
        } else {
            for (int i = tid; i < width; i += blockDim.x) {
                data[recv_chunk * width + i] += recv[step * width + i];
            }
        }
        __syncthreads();
    }
    }
    if (mode != 2) {
    for (int step = 0; step < ranks - 1; ++step) {
        int send_chunk = (mode == 1)
            ? (rank + ranks - step) % ranks
            : (rank + ranks - step + 1) % ranks;
        if (vector) {
            float4* dst = reinterpret_cast<float4*>(next_data_ptr + send_chunk * width);
            const float4* src = reinterpret_cast<const float4*>(data + send_chunk * width);
            for (int i = tid; i < width / 4; i += blockDim.x) dst[i] = src[i];
        } else {
            for (int i = tid; i < width; i += blockDim.x) {
                next_data_ptr[send_chunk * width + i] = data[send_chunk * width + i];
            }
        }
        __threadfence_system();
        if (tid == 0) {
            next_flags_ptr[ranks - 1 + step] = (unsigned int)(rank + 1);
        }
        if (tid == 0) {
            while (*(volatile unsigned int*)(flags + ranks - 1 + step) != (unsigned int)(prev + 1)) {
            }
        }
        __syncthreads();
        __threadfence_system();
    }
    }
}

extern "C" __global__ void plait_alltoall(
    float* output,
    unsigned long long* peers,
    int rank,
    int ranks,
    int chunk)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int source = 0; source < ranks; ++source) {
        const float* src = reinterpret_cast<const float*>(peers[source]);
        for (int i = tid; i < chunk; i += stride) {
            output[source * chunk + i] = src[rank * chunk + i];
        }
    }
}

extern "C" __global__ void plait_broadcast_chain(
    float* data,
    unsigned int* flags,
    unsigned long long next_data,
    unsigned long long next_flags,
    int rank,
    int ranks,
    int root,
    int count)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float* next = reinterpret_cast<float*>(next_data);
    unsigned int* next_flags_ptr = reinterpret_cast<unsigned int*>(next_flags);
    for (int step = 0; step < ranks - 1; ++step) {
        int source = (root + step) % ranks;
        int destination = (source + 1) % ranks;
        if (rank == source) {
            for (int i = tid; i < count; i += stride) next[i] = data[i];
            __threadfence_system();
            if (tid == 0) next_flags_ptr[step] = (unsigned int)(step + 1);
        }
        if (rank == destination) {
            if (tid == 0) {
                while (*(volatile unsigned int*)(flags + step) != (unsigned int)(step + 1)) {
                }
            }
            __syncthreads();
            __threadfence_system();
        }
        __syncthreads();
    }
}

extern "C" __global__ void plait_broadcast_fanout(
    const float* source,
    unsigned long long* peers,
    int ranks,
    int count)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int peer = 0; peer < ranks; ++peer) {
        float* destination = reinterpret_cast<float*>(peers[peer]);
        for (int i = tid; i < count; i += stride) {
            destination[i] = source[i];
        }
    }
}

extern "C" __global__ void plait_alltoall_push(
    const float* input,
    unsigned long long* output_peers,
    int rank,
    int ranks,
    int chunk)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int destination = 0; destination < ranks; ++destination) {
        float* dst = reinterpret_cast<float*>(output_peers[destination]);
        for (int i = tid; i < chunk; i += stride) {
            dst[rank * chunk + i] = input[destination * chunk + i];
        }
    }
}

extern "C" __global__ void plait_scatter_root(
    const float* source,
    unsigned long long* peers,
    int ranks,
    int width)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int peer = 0; peer < ranks; ++peer) {
        float* destination = reinterpret_cast<float*>(peers[peer]);
        for (int i = tid; i < width; i += stride) {
            destination[peer * width + i] = source[peer * width + i];
        }
    }
}

extern "C" __global__ void plait_scatter_pull(
    const float* root,
    float* local,
    int rank,
    int width)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = tid; i < width; i += stride) {
        local[rank * width + i] = root[rank * width + i];
    }
}

extern "C" __global__ void plait_ll128_allreduce(
    float* data,
    float* recv,
    unsigned int* flags,
    unsigned long long next_data,
    unsigned long long next_recv,
    unsigned long long next_flags,
    int rank,
    int ranks,
    int width,
    int lines)
{
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int line = blockIdx.x * (blockDim.x / 32) + warp;
    if (line >= lines) return;
    int tid = lane;
    float* next_data_ptr = reinterpret_cast<float*>(next_data);
    float* next_recv_ptr = reinterpret_cast<float*>(next_recv);
    unsigned int* next_flags_ptr = reinterpret_cast<unsigned int*>(next_flags);
    int prev = (rank + ranks - 1) % ranks;
    for (int step = 0; step < ranks - 1; ++step) {
        int send_chunk = (rank + ranks - step) % ranks;
        int recv_chunk = (rank + ranks - step - 1) % ranks;
        int start = line * 32;
        int end = min(width, start + 32);
        for (int i = start + tid; i < end; i += blockDim.x) {
            next_recv_ptr[step * width + i] = data[send_chunk * width + i];
        }
        __syncwarp();
        __threadfence_system();
        if (tid == 0) {
            next_flags_ptr[step * lines + line] = (unsigned int)(rank + 1);
            while (*(volatile unsigned int*)(flags + step * lines + line) !=
                   (unsigned int)(prev + 1)) {
            }
        }
        __syncwarp();
        __threadfence_system();
        for (int i = start + tid; i < end; i += blockDim.x) {
            data[recv_chunk * width + i] += recv[step * width + i];
        }
        __syncwarp();
    }
    for (int step = 0; step < ranks - 1; ++step) {
        int send_chunk = (rank + ranks - step + 1) % ranks;
        int start = line * 32;
        int end = min(width, start + 32);
        for (int i = start + tid; i < end; i += blockDim.x) {
            next_data_ptr[send_chunk * width + i] = data[send_chunk * width + i];
        }
        __syncwarp();
        __threadfence_system();
        if (tid == 0) {
            next_flags_ptr[(ranks - 1) * lines + step * lines + line] =
                (unsigned int)(rank + 1);
            while (*(volatile unsigned int*)(flags + (ranks - 1) * lines +
                                             step * lines + line) !=
                   (unsigned int)(prev + 1)) {
            }
        }
        __syncwarp();
        __threadfence_system();
    }
}

extern "C" __global__ void plait_add_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __hadd(dst[i], src[i]);
    }
}

extern "C" __global__ void plait_add_f16(
    __half* dst,
    const __half* src,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __hadd(dst[i], src[i]);
    }
}

struct PlaitPeerInputs {
    const void* ptrs[16];
};

__device__ inline float plait_read(float value) { return value; }
__device__ inline float plait_read(__half value) { return __half2float(value); }
__device__ inline float plait_read(__nv_bfloat16 value) { return __bfloat162float(value); }

template <typename T>
__device__ void plait_peer_sum_element(T* output, PlaitPeerInputs inputs, int peers, int i) {
    float sum = plait_read(static_cast<const T*>(inputs.ptrs[0])[i]);
    for (int slot = 1; slot < peers; ++slot) {
        sum += plait_read(static_cast<const T*>(inputs.ptrs[slot])[i]);
    }
    output[i] = static_cast<T>(sum);
}

template <typename T>
__device__ void plait_peer_sum(T* output, PlaitPeerInputs inputs, int peers, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) {
        plait_peer_sum_element(output, inputs, peers, i);
    }
}

extern "C" __global__ void plait_peer_sum_f32(
    float* output, PlaitPeerInputs inputs, int peers, int elements)
{
    plait_peer_sum(output, inputs, peers, elements);
}

extern "C" __global__ void plait_peer_sum_f16(
    __half* output, PlaitPeerInputs inputs, int peers, int elements)
{
    plait_peer_sum(output, inputs, peers, elements);
}

extern "C" __global__ void plait_peer_sum_bf16(
    __nv_bfloat16* output, PlaitPeerInputs inputs, int peers, int elements)
{
    plait_peer_sum(output, inputs, peers, elements);
}

__device__ inline float plait_unpack_bf16(unsigned int bits) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(bits)));
}

__device__ inline unsigned int plait_pack_bf16(float low, float high) {
    return static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(low))) |
           (static_cast<unsigned int>(__bfloat16_as_ushort(__float2bfloat16_rn(high))) << 16);
}

extern "C" __global__ void plait_peer_sum_bf16_packed(
    __nv_bfloat16* output, PlaitPeerInputs inputs, int peers, int elements)
{
    int pack = blockIdx.x * blockDim.x + threadIdx.x;
    int first = pack * 4;
    if (first >= elements) {
        return;
    }
    if (elements - first < 4) {
        for (int i = first; i < elements; ++i) {
            plait_peer_sum_element(output, inputs, peers, i);
        }
        return;
    }
    // The launcher verifies 8-byte alignment. Keep each element's additions
    // in slot order and write only after consuming all inputs for this pack.
    uint2 initial = static_cast<const uint2*>(inputs.ptrs[0])[pack];
    float sum0 = plait_unpack_bf16(initial.x);
    float sum1 = plait_unpack_bf16(initial.x >> 16);
    float sum2 = plait_unpack_bf16(initial.y);
    float sum3 = plait_unpack_bf16(initial.y >> 16);
    for (int slot = 1; slot < peers; ++slot) {
        uint2 value = static_cast<const uint2*>(inputs.ptrs[slot])[pack];
        sum0 += plait_unpack_bf16(value.x);
        sum1 += plait_unpack_bf16(value.x >> 16);
        sum2 += plait_unpack_bf16(value.y);
        sum3 += plait_unpack_bf16(value.y >> 16);
    }
    reinterpret_cast<uint2*>(output)[pack] = make_uint2(
        plait_pack_bf16(sum0, sum1), plait_pack_bf16(sum2, sum3));
}

__device__ __forceinline__ unsigned int plait_sum_bf16_pair(
    unsigned int a, unsigned int b, unsigned int c, unsigned int d)
{
    float low = ((plait_unpack_bf16(a) + plait_unpack_bf16(b))
                  + plait_unpack_bf16(c)) + plait_unpack_bf16(d);
    float high = ((plait_unpack_bf16(a >> 16) + plait_unpack_bf16(b >> 16))
                   + plait_unpack_bf16(c >> 16)) + plait_unpack_bf16(d >> 16);
    return plait_pack_bf16(low, high);
}

extern "C" __global__ void plait_peer_sum_bf16_four(
    __nv_bfloat16* output, PlaitPeerInputs inputs, int peers, int elements)
{
    int pack = blockIdx.x * blockDim.x + threadIdx.x;
    int first = pack * 8;
    if (first >= elements) {
        return;
    }
    if (elements - first < 8) {
        for (int i = first; i < elements; ++i) {
            plait_peer_sum_element(output, inputs, peers, i);
        }
        return;
    }

    // Load whole aligned packs before writing the output, which can alias one
    // peer's local shard. Each packed sum retains the same FP32 slot order.
    uint4 a = static_cast<const uint4*>(inputs.ptrs[0])[pack];
    uint4 b = static_cast<const uint4*>(inputs.ptrs[1])[pack];
    uint4 c = static_cast<const uint4*>(inputs.ptrs[2])[pack];
    uint4 d = static_cast<const uint4*>(inputs.ptrs[3])[pack];
    reinterpret_cast<uint4*>(output)[pack] = make_uint4(
        plait_sum_bf16_pair(a.x, b.x, c.x, d.x),
        plait_sum_bf16_pair(a.y, b.y, c.y, d.y),
        plait_sum_bf16_pair(a.z, b.z, c.z, d.z),
        plait_sum_bf16_pair(a.w, b.w, c.w, d.w));
}
