#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::models::bailingmoe3 {

constexpr int kVocab = 157184, kWidth = 1536, kHeads = 16, kInner = 2048;
constexpr int kLayers = 24, kKda = 18, kMla = 6;
constexpr int kExperts = 128, kUsed = 8, kHidden = 512;
constexpr int kConv = 4 * 3 * kInner, kState = kInner * 128;
constexpr int kKv = 576;
constexpr int kGateBytes = kHidden * (kWidth / 256) * 144;

struct Matrix {
    const uint8_t* data = nullptr;
    int type = 0, cols = 0, rows = 0, pitch = 0;
};

struct Layer {
    const float *attn_norm, *ffn_norm;
    Matrix output, gate, up, down, router;
    const float* bias;
    const uint8_t* experts;
    int blob, down_type;

    // KDA, in the shared scan's layout.
    Matrix q, k, v, decay, z, beta;
    const float *dt, *o_norm, *a, *taps[3];
    float *conv, *negative_a, *history, *state;

    // Multi-head latent attention. Each position stores a single [512 + 64] key per layer.
    Matrix qa, qb, kva, kb, vb, head_gate;
    const float *qa_norm, *kva_norm;
    uint16_t* cache;
};

struct Step { int token, pos; };
struct Scratch {
    Step step;
    alignas(16) float x[kWidth], norm[kWidth], delta[kWidth];
    float in[kInner], out[kInner], z[kInner], decay[kInner], beta[kHeads];
    float fronts[4 * kInner + 2 * kHeads];
    float qa[256], qb[kHeads * 192], kv[kKv], query[kHeads * kKv], value[kHeads * 512];
    float gate[4608], up[4608], expert[kUsed * kWidth], scores[kExperts], weights[kUsed];
    int ids[kUsed], pick;
    float logits[kVocab];
    alignas(16) uint8_t q8[9216];
    float compact[kInner], partial[64*kHeads*512];
};

struct Network {
    Matrix embedding, classifier;
    const float* final_norm;
    Layer layers[kLayers];
    Scratch* tmp;
    float* attention;
    void* blas;
};

constexpr int kChunk = 768;
class Prompt;
size_t prompt_bytes(int device);
Prompt* create_prompt(Network& n, cudaStream_t s);
void destroy_prompt(Prompt* p);
void process_prompt(Prompt* p, const Network& n, const int* ids, int rows, int pos);
void prepare_kda(const Layer& layer, cudaStream_t stream);
void forward(const Network& net, int token, int pos, bool head, cudaStream_t stream);

}  // namespace basalt::models::bailingmoe3
