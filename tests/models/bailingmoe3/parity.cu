// Compile the private stages here as well to exercise the same launches in isolation.
#include "models/bailingmoe3/forward.cu"
#include "basalt/artifact/dequant.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace basalt::models::bailingmoe3 {
namespace {

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n",cudaGetErrorString(code));
        std::exit(1);
    }
}

template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    T& operator[](size_t i) { return p[i]; }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

std::mt19937 rng(0x51a7);
float sample() { return std::uniform_real_distribution<float>(-0.75f,0.75f)(rng); }
int bad = 0;
struct Errors {
    const char* stage;
    double absolute = 0, relative = 0;
    explicit Errors(const char* name) : stage(name) {}
    void compare(double value, double expected, double tol = 3e-5) {
        const double a = std::abs(value-expected), r = a/std::max(1e-10,std::abs(expected));
        absolute = std::max(absolute,a);
        relative = std::max(relative,r);
        if (!std::isfinite(a) || a > tol*(1+std::abs(expected))) {
            if (bad++ < 5) std::printf("FAIL %s: %g vs %.12g\n",stage,value,expected);
        }
    }
    ~Errors() { std::printf("%s max_abs %.7g max_rel %.7g\n",stage,absolute,relative); }
};

void projection(int type, int cols, int rows, int batches, const char* stage) {
    Errors e(stage);
    const int block = type == 6 ? 32 : 256;
    const int bytes = type == 6 ? 22 : type == 12 ? 144 : 210;
    const int pitch = cols/block*bytes, count = rows*batches;
    Buffer<uint8_t> data(size_t(count)*pitch);
    Buffer<float> x(cols*batches), y(count), solo(rows);
    for (int i = 0; i < batches*cols; ++i) x[i] = sample();
    for (int j = 0; j < count*pitch; j += bytes) {
        auto* b = data.p + j;
        for (int i = 0; i < bytes; ++i) b[i] = uint8_t(rng());
        const int scale = type == 14 ? 208 : 0;
        b[scale] = uint8_t(rng());
        b[scale+1] = type == 6 ? 0x21 : type == 14 ? 0x08 : 0x10;
        if (type == 12) b[3] = 0x14;
    }
    Matrix w{data.p,type,cols,rows,pitch};
    mv(w,x.p,y.p,nullptr,batches,cols,rows);
    check(cudaDeviceSynchronize());
    for (int b = 0; b < batches; ++b) {
        w.data = data.p + b*rows*pitch;
        mv(w,x.p+b*cols,solo.p,nullptr);
        check(cudaDeviceSynchronize());
        for (int j = 0; j < rows; ++j) {
            double sum = 0;
            for (int c = 0; c < cols; c += block) {
                float decoded[256];
                const auto* src = w.data + j*pitch + c/block*bytes;
                if (type == 6) dequantize_q5_0(src,decoded);
                else if (type == 12) dequantize_q4_K(src,decoded);
                else dequantize_q6_K(src,decoded);
                for (int k = 0; k < block; ++k) sum += double(decoded[k])*x[b*cols+c+k];
            }
            e.compare(y[b*rows+j],sum);
            if (solo[j] != y[b*rows+j]) ++bad;
        }
    }
}

void routing() {
    Errors e("grouped routing");
    Buffer<float> logits(128), bias(128), w(8);
    Buffer<int> ids(8);
    for (int trial = 0; trial < 64; ++trial) {
        double raw[128], score[128];
        std::vector<std::pair<double,int>> groups, pool;
        for (int g = 0; g < 8; ++g) {
            std::vector<double> a;
            for (int i = g*16; i < g*16+16; ++i) {
                logits[i] = trial ? sample()*4 : 0;
                bias[i] = trial ? sample()*0.25f : 0;
                raw[i] = 1/(1+std::exp(-double(logits[i])));
                score[i] = raw[i]+bias[i];
                a.push_back(score[i]);
            }
            std::sort(a.rbegin(),a.rend());
            groups.emplace_back(-a[0]-a[1],g);
        }
        std::sort(groups.begin(),groups.end());
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 16; ++k) {
                const int i = 16*groups[j].second + k;
                pool.emplace_back(-score[i],i);
            }
        std::sort(pool.begin(),pool.end());
        double sum = 0;
        for (int j = 0; j < 8; ++j) sum += raw[pool[j].second];
        route<<<1,128>>>(logits.p,bias.p,ids.p,w.p);
        check(cudaDeviceSynchronize());
        for (int j = 0; j < 8; ++j) {
            e.compare(ids[j],pool[j].second,0);
            e.compare(w[j],2.5*raw[pool[j].second]/sum,1e-6);
        }
    }
}

void attention() {
    Errors e("latent attention");
    const int n = 269, pos = n-1;
    Buffer<float> q(kHeads*192), kv(kKv), query(kHeads*kKv), scores(n*kHeads), v(kHeads*512);
    Buffer<__half> cache(n*kKv);
    for (int j = 0; j < kHeads*192; ++j) q[j] = sample();
    for (int j = 0; j < kKv; ++j) kv[j] = sample();
    for (int j = 0; j < kHeads*kKv; ++j) query[j] = sample();
    for (int j = 0; j < pos*kKv; ++j) cache[j] = __float2half(sample());
    rope_cache<<<kHeads+1,32>>>(q.p,kv.p,query.p,cache.p+pos*kKv,pos);
    similarities<<<dim3(n,kHeads),256>>>(query.p,cache.p,scores.p,n);
    softmax<<<kHeads,256>>>(scores.p,n);
    attend<<<dim3(4,kHeads),128>>>(scores.p,cache.p,v.p,n);
    check(cudaDeviceSynchronize());
    for (int h = 0; h <= kHeads; ++h) {
        const float* x = h == kHeads ? kv.p+512 : q.p+h*192+128;
        for (int j = 0; j < 32; ++j) {
            const double a = pos*std::pow(6000000.,-j/32.);
            const double u = x[2*j]*std::cos(a)-x[2*j+1]*std::sin(a);
            const double z = x[2*j]*std::sin(a)+x[2*j+1]*std::cos(a);
            if (h == kHeads) {
                e.compare(__half2float(cache[pos*kKv+512+2*j]),u,5e-4);
                e.compare(__half2float(cache[pos*kKv+513+2*j]),z,5e-4);
            } else {
                e.compare(query[h*kKv+512+2*j],u);
                e.compare(query[h*kKv+513+2*j],z);
            }
        }
    }
    for (int j = 0; j < 512; ++j)
        e.compare(__half2float(cache[pos*kKv+j]),__half2float(__float2half(kv[j])),0);
    for (int h = 0; h < kHeads; ++h) {
        double p[n], denom = 0;
        for (int j = 0; j < n; ++j) {
            double dot = 0;
            for (int i = 0; i < kKv; ++i) dot += double(query[h*kKv+i])*__half2float(cache[j*kKv+i]);
            denom += p[j] = std::exp(dot/std::sqrt(192.));
        }
        for (int j = 0; j < n; ++j) e.compare(scores[h*n+j],p[j]/denom,1e-6);
        for (int i = 0; i < 512; ++i) {
            double sum = 0;
            for (int j = 0; j < n; ++j) sum += p[j]*__half2float(cache[j*kKv+i]);
            e.compare(v[h*512+i],sum/denom,1e-6);
        }
    }
}

void pointwise() {
    Errors e("normalization, gates, residual and history");
    Buffer<float> x(kWidth), w(kWidth), y(kWidth), z(kWidth), row(kConv), taps(kConv), neg(kHeads), a(kHeads);
    Buffer<float> experts(kWidth*kUsed), weights(kUsed), gate(kInner), up(kInner), scale(kHeads);
    Layer l{};
    l.conv = row.p;
    l.a = a.p;
    l.negative_a = neg.p;
    for (int i = 0; i < 3; ++i) l.taps[i] = taps.p + i*4*kInner;
    for (int i = 0; i < kConv; ++i) taps[i] = sample();
    for (int i = 0; i < kHeads; ++i) { a[i] = sample(); scale[i] = sample(); }
    for (int i = 0; i < kInner; ++i) { gate[i] = sample(); up[i] = sample(); }
    prepare_kda(l,nullptr);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < kHeads; ++i) e.compare(neg[i],-a[i],0);
    for (int i = 0; i < kConv; ++i) {
        e.compare(row[i],taps[(i/(4*kInner))*4*kInner+4*(i%kInner)+(i/kInner)%4],0);
        row[i] = taps[i];
    }
    for (int i = 0; i < kUsed; ++i) weights[i] = sample();
    for (int i = 0; i < kUsed*kWidth; ++i) experts[i] = sample();
    double sum = 0;
    for (int i = 0; i < kWidth; ++i) {
        x[i] = sample(); w[i] = sample(); z[i] = x[i];
        sum += double(x[i])*x[i];
    }
    std::vector<float> before(gate.p,gate.p+kInner);
    rms<<<1,256>>>(x.p,w.p,y.p,kWidth);
    swiglu<<<8,256>>>(gate.p,up.p);
    gate_heads<<<kHeads,128>>>(gate.p,scale.p);
    residual<<<6,256>>>(x.p,y.p,experts.p,weights.p);
    advance<<<24,256>>>(row.p);
    check(cudaDeviceSynchronize());
    for (int i = 0; i < kWidth; ++i) {
        const double norm = double(z[i])*w[i]/std::sqrt(sum/kWidth+1e-6);
        e.compare(y[i],norm,1e-6);
        double res = z[i] + norm;
        for (int j = 0; j < kUsed; ++j) res += double(weights[j])*experts[j*kWidth+i];
        e.compare(x[i],res,1e-6);
    }
    for (int i = 0; i < kInner; ++i) {
        double expected = double(before[i])*up[i]/(1+std::exp(-double(before[i])))/(1+std::exp(-double(scale[i/128])));
        e.compare(gate[i],expected,1e-6);
    }
    for (int i = 0; i < 9*kInner; ++i) e.compare(row[i],taps[3*kInner+i],0);
}

}  // namespace
}  // namespace basalt::models::bailingmoe3

int main() {
    using namespace basalt::models::bailingmoe3;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    projection(12,1536,2048,1,"Q4_K");
    projection(14,512,1536,8,"Q6_K");
    projection(6,128,512,16,"Q5_0");
    routing();
    attention();
    pointwise();
    std::printf("failures %d\n",bad);
    return bad ? 1 : 0;
}
