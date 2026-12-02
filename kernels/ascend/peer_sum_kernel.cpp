#include "kernel_operator.h"

namespace {

constexpr uint32_t tile_elements = 2048;

class PeerSum {
public:
    __aicore__ inline void init(GM_ADDR left, GM_ADDR right, GM_ADDR output, uint32_t elements) {
        this->elements = elements;
        lhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(left), elements);
        rhs.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(right), elements);
        out.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(output), elements);
        pipe.InitBuffer(left_queue, 1, tile_elements * sizeof(bfloat16_t));
        pipe.InitBuffer(right_queue, 1, tile_elements * sizeof(bfloat16_t));
        pipe.InitBuffer(output_queue, 1, tile_elements * sizeof(bfloat16_t));
        pipe.InitBuffer(left_f32, tile_elements * sizeof(float));
        pipe.InitBuffer(right_f32, tile_elements * sizeof(float));
    }

    __aicore__ inline void run() {
        const uint32_t stride = AscendC::GetBlockNum() * tile_elements;
        for (uint32_t start = AscendC::GetBlockIdx() * tile_elements;
             start < elements; start += stride) {
            const uint32_t remaining = elements - start;
            const uint32_t count = remaining < tile_elements ? remaining : tile_elements;
            auto left = left_queue.AllocTensor<bfloat16_t>();
            auto right = right_queue.AllocTensor<bfloat16_t>();
            AscendC::DataCopy(left, lhs[start], count);
            AscendC::DataCopy(right, rhs[start], count);
            left_queue.EnQue(left);
            right_queue.EnQue(right);
            left = left_queue.DeQue<bfloat16_t>();
            right = right_queue.DeQue<bfloat16_t>();

            auto wide_left = left_f32.Get<float>();
            auto wide_right = right_f32.Get<float>();
            auto output = output_queue.AllocTensor<bfloat16_t>();
            AscendC::Cast(wide_left, left, AscendC::RoundMode::CAST_NONE, count);
            AscendC::Cast(wide_right, right, AscendC::RoundMode::CAST_NONE, count);
            AscendC::Add(wide_left, wide_left, wide_right, count);
            AscendC::Cast(output, wide_left, AscendC::RoundMode::CAST_RINT, count);
            left_queue.FreeTensor(left);
            right_queue.FreeTensor(right);
            output_queue.EnQue(output);
            output = output_queue.DeQue<bfloat16_t>();
            AscendC::DataCopy(out[start], output, count);
            output_queue.FreeTensor(output);
        }
    }

private:
    uint32_t elements = 0;
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> left_queue;
    AscendC::TQue<AscendC::TPosition::VECIN, 1> right_queue;
    AscendC::TQue<AscendC::TPosition::VECOUT, 1> output_queue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> left_f32;
    AscendC::TBuf<AscendC::TPosition::VECCALC> right_f32;
    AscendC::GlobalTensor<bfloat16_t> lhs;
    AscendC::GlobalTensor<bfloat16_t> rhs;
    AscendC::GlobalTensor<bfloat16_t> out;
};

}  // namespace

extern "C" __global__ __aicore__ void plait_ascend_peer_bf16_sum(
    GM_ADDR left, GM_ADDR right, GM_ADDR output, uint32_t elements) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    // The host selects this kernel only for 32-byte-aligned tensors.
    if (elements == 0 || elements % 16 != 0) return;
    PeerSum sum;
    sum.init(left, right, output, elements);
    sum.run();
}
