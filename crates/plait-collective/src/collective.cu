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

// Each block owns a strided slice and a separate ready/consumed sequence.
// Consumed is published only after every thread has stopped reading peers.
struct alignas(128) PlaitReplaySlot {
    unsigned long long ready[2];
    unsigned long long consumed;
    unsigned int busy;
};

__device__ __forceinline__ unsigned int plait_sum_bf16_pair(
    unsigned int a, unsigned int b, unsigned int c, unsigned int d);
__device__ inline float plait_unpack_bf16(unsigned int bits);
__device__ inline unsigned int plait_pack_bf16(float low, float high);

__device__ static unsigned long long replay_load(const unsigned long long* address)
{
    unsigned long long value;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
    return value;
}

__device__ static unsigned int replay_load_word(const unsigned int* address)
{
    unsigned int value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}

__device__ static void replay_publish(unsigned long long* address, unsigned long long value)
{
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(address), "l"(value) : "memory");
}

__device__ static unsigned long long replay_now()
{
    unsigned long long ticks;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ticks));
    return ticks;
}

__device__ static bool replay_stopped(const unsigned int* status)
{
    unsigned long long value;
    // Keep the host cancellation and device failure latches in one
    // naturally aligned system-memory read.
    asm volatile("ld.global.cv.u64 %0, [%1];" : "=l"(value) : "l"(status) : "memory");
    return value != 0;
}

__device__ static bool replay_wait(
    const unsigned long long* address, unsigned long long sequence,
    const unsigned int* status, unsigned long long deadline, unsigned long long& observed)
{
    unsigned int polls = 0;
    for (;;) {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(observed) : "l"(address) : "memory");
        if (observed >= sequence) {
            observed = replay_load(address);
            return observed >= sequence;
        }
        if (++polls % 16 == 0 && (replay_stopped(status) || replay_now() >= deadline))
            return false;
        __nanosleep(64);
    }
}

__device__ static void replay_failed(unsigned int* status, PlaitReplaySlot* owned)
{
    if (replay_load_word(status) == 0) {
        unsigned int failed = 1;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(status + 1), "r"(failed) : "memory");
    }
    if (owned != nullptr)
        atomicExch(&owned->busy, 0);
}

extern "C" __global__ void plait_peer_gather_signal(
    unsigned long long* ready, unsigned long long generation)
{
    replay_publish(ready, generation);
}

extern "C" __global__ void plait_peer_gather_wait(
    unsigned char* output, PlaitPeerInputs inputs, PlaitPeerInputs signals,
    int peers, unsigned int bytes, unsigned long long generation,
    unsigned int* status, unsigned long long timeout)
{
    __shared__ bool proceed;
    const unsigned int lane = threadIdx.x;
    if (lane < 32) {
        bool ready = true;
        if (lane < peers) {
            auto signal = static_cast<const unsigned long long*>(signals.ptrs[lane]);
            unsigned long long observed = 0;
            ready = !replay_stopped(status)
                && replay_wait(signal, generation, status, replay_now() + timeout, observed)
                && observed == generation;
        }
        // Transfer each peer acquire to the threads that consume its payload.
        __syncwarp();
        const bool all_ready = __all_sync(0xffffffff, ready);
        if (lane == 0) {
            proceed = all_ready && !replay_stopped(status);
            if (!proceed)
                replay_failed(status, nullptr);
        }
    }
    __syncthreads();
    if (!proceed)
        return;

    const unsigned int peer = blockIdx.y;
    auto source = static_cast<const unsigned char*>(inputs.ptrs[peer]);
    auto destination = output + static_cast<size_t>(peer) * bytes;
    const unsigned int first = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = gridDim.x * blockDim.x;
    if (reinterpret_cast<size_t>(destination) % 16 == 0) {
        const unsigned int packs = bytes / 16;
        for (unsigned int i = first; i < packs; i += stride)
            reinterpret_cast<uint4*>(destination)[i] = __ldcg(reinterpret_cast<const uint4*>(source) + i);
        for (unsigned int i = packs * 16 + first; i < bytes; i += stride)
            destination[i] = __ldcg(source + i);
    } else {
        for (unsigned int i = first; i < bytes; i += stride)
            destination[i] = __ldcg(source + i);
    }
}

__device__ __forceinline__ unsigned int replay_bf16_word(const unsigned int* source, int valid)
{
    if (valid >= 2)
        return __ldcg(source);
    if (valid == 1)
        return __ldcg(reinterpret_cast<const unsigned short*>(source));
    return 0;
}

__device__ __forceinline__ uint4 replay_bf16_load(const uint4* source, int valid)
{
    if (valid == 8)
        return __ldcg(source);

    // A sender publishes only valid lanes of the last pack. Read just that
    // prefix so a peer can use the same replay window layout across builds.
    auto words = reinterpret_cast<const unsigned int*>(source);
    return make_uint4(replay_bf16_word(words, valid),
                      replay_bf16_word(words + 1, valid - 2),
                      replay_bf16_word(words + 2, valid - 4),
                      replay_bf16_word(words + 3, valid - 6));
}

__device__ __forceinline__ uint4 replay_bf16_pack(
    PlaitPeerInputs regions, int peers, int offset, int pack, int valid = 8)
{
    float sums[8] = {};
    for (int peer = 0; peer < peers; ++peer) {
        auto base = static_cast<const char*>(regions.ptrs[peer]) + offset;
        const uint4 values = replay_bf16_load(reinterpret_cast<const uint4*>(base) + pack, valid);
        const unsigned int words[4] = {values.x, values.y, values.z, values.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = plait_unpack_bf16(words[i]);
            const float hi = plait_unpack_bf16(words[i] >> 16);
            sums[2 * i] = peer == 0 ? lo : sums[2 * i] + lo;
            sums[2 * i + 1] = peer == 0 ? hi : sums[2 * i + 1] + hi;
        }
    }
    return make_uint4(
        plait_pack_bf16(sums[0], sums[1]), plait_pack_bf16(sums[2], sums[3]),
        plait_pack_bf16(sums[4], sums[5]), plait_pack_bf16(sums[6], sums[7]));
}

template <typename T, unsigned int type, bool generic_bf16 = false>
__device__ void plait_peer_replay(
    T* output, const T* input, PlaitPeerInputs regions, int slot, int peers, int elements,
    unsigned int* status, unsigned long long timeout)
{
    constexpr int staging_offset = 64 * 1024;
    constexpr int staging_bytes = 256 * 1024;
    constexpr int descriptor_bits = 20;
    constexpr int peer_lanes = 16;
    constexpr unsigned int peer_mask = (1u << peer_lanes) - 1;
    const int lane = threadIdx.x;
    auto own_region = const_cast<char*>(static_cast<const char*>(regions.ptrs[slot]));
    auto own = reinterpret_cast<PlaitReplaySlot*>(own_region) + blockIdx.x;
    __shared__ bool proceed;
    __shared__ unsigned long long sequence;
    __shared__ unsigned long long deadline;
    const unsigned int descriptor = (static_cast<unsigned int>(elements) << 2) | type;

    if (lane < peer_lanes) {
        bool owns_slot = false;
        if (lane == 0) {
            proceed = false;
            if (!replay_stopped(status)) {
                owns_slot = atomicCAS(&own->busy, 0, 1) == 0;
                if (owns_slot) {
                    deadline = replay_now() + timeout;
                    sequence = replay_load(&own->consumed) + 1;
                    proceed = sequence < (1ULL << (64 - descriptor_bits));
                } else {
                    // The caller must order its replays across streams.
                    replay_failed(status, nullptr);
                }
            }
        }
        __syncwarp(peer_mask);
        bool reuse = proceed;
        if (reuse && sequence > 2 && lane < peers && lane != slot) {
            auto remote = static_cast<const PlaitReplaySlot*>(regions.ptrs[lane]) + blockIdx.x;
            unsigned long long observed;
            reuse = replay_wait(&remote->consumed, sequence - 2, status, deadline, observed);
        }
        const bool reusable = __all_sync(peer_mask, reuse);
        if (lane == 0) {
            proceed = reusable;
            if (!reusable && owns_slot)
                replay_failed(status, own);
        }
    }
    __syncthreads();
    if (!proceed)
        return;

    const int bank = (sequence - 1) % 2;
    const int offset = staging_offset + bank * staging_bytes;
    T* staged = reinterpret_cast<T*>(own_region + offset);
    const auto signal = (sequence << descriptor_bits) | descriptor;
    constexpr int elements_per_pack = 16 / sizeof(T);
    const int first_pack = blockIdx.x * blockDim.x + threadIdx.x;
    const int pack_stride = 4 * blockDim.x;
    // A byte pack always belongs to the same block, even across shapes and
    // dtypes. A previous replay may still be reading another block's packs.
    for (int pack = first_pack; pack * elements_per_pack < elements; pack += pack_stride) {
        const int begin = pack * elements_per_pack;
        if (elements - begin >= elements_per_pack && reinterpret_cast<size_t>(input) % 16 == 0) {
            reinterpret_cast<uint4*>(staged)[pack] = reinterpret_cast<const uint4*>(input)[pack];
        } else {
            for (int i = begin; i < min(elements, begin + elements_per_pack); ++i)
                staged[i] = input[i];
        }
    }
    __syncthreads();

    if (lane < peer_lanes) {
        if (lane == 0)
            replay_publish(&own->ready[bank], signal);
        __syncwarp(peer_mask);
        bool ready = true;
        if (lane < peers && lane != slot) {
            auto remote = static_cast<const PlaitReplaySlot*>(regions.ptrs[lane]) + blockIdx.x;
            unsigned long long observed;
            ready = replay_wait(&remote->ready[bank], sequence << descriptor_bits, status, deadline, observed)
                && observed == signal;
        }
        // The warp rendezvous orders each remote acquire before lane 0
        // releases the block into the payload loads.
        __syncwarp(peer_mask);
        const bool all_ready = __all_sync(peer_mask, ready);
        if (lane == 0) {
            proceed = all_ready && !replay_stopped(status);
            if (!proceed)
                replay_failed(status, own);
        }
    }
    __syncthreads();
    if (!proceed)
        return;

    for (int pack = first_pack; pack * elements_per_pack < elements; pack += pack_stride) {
        const int begin = pack * elements_per_pack;
        const bool packed = type == 2 && (generic_bf16 || peers == 4)
            && elements - begin >= elements_per_pack
            && reinterpret_cast<size_t>(output) % 16 == 0;
        if (packed) {
            if (generic_bf16) {
                reinterpret_cast<uint4*>(output)[pack] = replay_bf16_pack(regions, peers, offset, pack);
            } else {
                auto a_region = static_cast<const char*>(regions.ptrs[0]) + offset;
                auto b_region = static_cast<const char*>(regions.ptrs[1]) + offset;
                auto c_region = static_cast<const char*>(regions.ptrs[2]) + offset;
                auto d_region = static_cast<const char*>(regions.ptrs[3]) + offset;
                uint4 a = __ldcg(reinterpret_cast<const uint4*>(a_region) + pack);
                uint4 b = __ldcg(reinterpret_cast<const uint4*>(b_region) + pack);
                uint4 c = __ldcg(reinterpret_cast<const uint4*>(c_region) + pack);
                uint4 d = __ldcg(reinterpret_cast<const uint4*>(d_region) + pack);
                reinterpret_cast<uint4*>(output)[pack] = make_uint4(
                    plait_sum_bf16_pair(a.x, b.x, c.x, d.x),
                    plait_sum_bf16_pair(a.y, b.y, c.y, d.y),
                    plait_sum_bf16_pair(a.z, b.z, c.z, d.z),
                    plait_sum_bf16_pair(a.w, b.w, c.w, d.w));
            }
        } else if (type == 2) {
            // The staged inputs are aligned even when the output is a view.
            // Sum packs before writing the valid lanes to the output.
            const int valid = min(elements - begin, elements_per_pack);
            const uint4 value = replay_bf16_pack(regions, peers, offset, pack, valid);
            const unsigned int words[] = {value.x, value.y, value.z, value.w};
            auto target = reinterpret_cast<__nv_bfloat16*>(output) + begin;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < valid)
                    target[i] = __ushort_as_bfloat16(words[i / 2] >> ((i % 2) * 16));
            }
        } else {
            for (int i = begin; i < min(elements, begin + elements_per_pack); ++i) {
                auto first = static_cast<const char*>(regions.ptrs[0]) + offset;
                float value = plait_read(__ldcg(reinterpret_cast<const T*>(first) + i));
                for (int peer = 1; peer < peers; ++peer) {
                    auto region = static_cast<const char*>(regions.ptrs[peer]) + offset;
                    value += plait_read(__ldcg(reinterpret_cast<const T*>(region) + i));
                }
                output[i] = static_cast<T>(value);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        replay_publish(&own->consumed, sequence);
        atomicExch(&own->busy, 0);
    }
}

extern "C" __global__ void plait_peer_replay_f32(
    float* output, const float* input, PlaitPeerInputs regions, int slot, int peers,
    int elements, unsigned int* status, unsigned long long timeout)
{
    plait_peer_replay<float, 0>(output, input, regions, slot, peers, elements, status, timeout);
}

extern "C" __global__ void plait_peer_replay_f16(
    __half* output, const __half* input, PlaitPeerInputs regions, int slot, int peers,
    int elements, unsigned int* status, unsigned long long timeout)
{
    plait_peer_replay<__half, 1>(output, input, regions, slot, peers, elements, status, timeout);
}

extern "C" __global__ void plait_peer_replay_bf16(
    __nv_bfloat16* output, const __nv_bfloat16* input, PlaitPeerInputs regions, int slot, int peers,
    int elements, unsigned int* status, unsigned long long timeout)
{
    plait_peer_replay<__nv_bfloat16, 2>(output, input, regions, slot, peers, elements, status, timeout);
}

extern "C" __global__ void plait_peer_replay_bf16_packed(
    __nv_bfloat16* output, const __nv_bfloat16* input, PlaitPeerInputs regions, int slot, int peers,
    int elements, unsigned int* status, unsigned long long timeout)
{
    plait_peer_replay<__nv_bfloat16, 2, true>(output, input, regions, slot, peers, elements, status, timeout);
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
