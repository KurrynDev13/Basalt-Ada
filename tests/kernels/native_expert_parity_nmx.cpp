#include "native_expert_parity.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <random>
#include "basalt/kernels/mxfp4_relu2.hpp"
#include <stdexcept>

namespace native_expert_parity_test {
namespace bk = basalt::kernels;
cudaError_t nmx_relu2_eval_gpu(const float*, float*, int, bool, cudaStream_t);
namespace {
// Check every CUDA operation before interpreting any numerical result.
void ck(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Own and release test-only device buffers.
struct Device {
    void* p = nullptr;
    explicit Device(size_t n) { ck(cudaMalloc(&p, n)); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template<class T> void put(const T* v, size_t n) {
        ck(cudaMemcpy(p, v, n * sizeof(T), cudaMemcpyHostToDevice));
    }
    template<class T> std::vector<T> get(size_t n, size_t offset = 0) {
        std::vector<T> v(n);
        ck(cudaMemcpy(v.data(), static_cast<uint8_t*>(p) + offset, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

// Transfer the scale and the integer codes unchanged, omitting Q8_1's auxiliary sum.
std::vector<uint8_t> as_q80(const std::vector<uint8_t>& q) {
    if (q.size() % 36) throw std::runtime_error("invalid Q8_1 size");
    std::vector<uint8_t> r(q.size() / 36 * 34);
    for (size_t b = 0; b < q.size() / 36; ++b) {
        std::memcpy(r.data() + 34*b, q.data() + 36*b, 2);
        std::memcpy(r.data() + 34*b + 2, q.data() + 36*b + 4, 32);
    }
    return r;
}

// Compare the scale bits and the signed codes independently.
void qdiff(const char* label, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size() || a.size() % 34) throw std::runtime_error("invalid Q8_0 comparison");
    size_t scales = 0, codes = 0;
    for (size_t i = 0; i < a.size(); i += 34) {
        scales += std::memcmp(a.data()+i, b.data()+i, 2) != 0;
        for (size_t j = 2; j < 34; ++j) codes += a[i+j] != b[i+j];
    }
    std::printf("Q %-32s scales_diff=%zu/%zu codes_diff=%zu/%zu\n", label, scales, a.size()/34, codes, a.size()/34*32);
}

// A strict float comparison: signed zero is not silently treated as identical.
bool fdiff(const char* label, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("invalid float comparison");
    size_t bits = 0;
    double ma = 0, sum = 0, norm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("nonfinite float");
        bits += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
        const double e = std::fabs(double(a[i]) - b[i]);
        ma = std::max(ma, e); sum += e; norm += std::fabs(double(b[i]));
    }
    std::printf("F %-32s bits_diff=%zu/%zu max_abs=%.9g rel_L1=%.9g\n", label, bits, a.size(), ma, sum/(norm+1e-30));
    return bits == 0;
}

// Decode the common Q8 activation to FP32 for the sparse CPU path.
std::vector<float> deq(const std::vector<uint8_t>& q) {
    std::vector<float> r(q.size()/34*32);
    for (size_t b = 0; b < q.size()/34; ++b) {
        uint16_t scale;
        std::memcpy(&scale, q.data()+b*34, 2);
        const float d = ggml_fp16_to_fp32(scale);
        for (size_t j = 0; j < 32; ++j) r[b*32+j] = d * static_cast<int8_t>(q[b*34+2+j]);
    }
    return r;
}

// Compare the canonical CUDA activation with the CPU and an independent FP64 oracle.
int check_relu2_impl(cudaStream_t s) {
    std::vector<float> x;
    for (int i = -65536; i <= 65536; ++i) x.push_back(i / 256.f);
    for (float v : {0.f, 16.f, 144.f}) {
        x.push_back(std::nextafter(v, -INFINITY));
        x.push_back(std::nextafter(v, INFINITY));
    }
    Device dx(x.size()*sizeof(float)), dy(x.size()*sizeof(float));
    dx.put(x.data(), x.size());
    ck(nmx_relu2_eval_gpu(static_cast<float*>(dx.p), static_cast<float*>(dy.p), int(x.size()), true, s));
    ck(cudaStreamSynchronize(s));
    const auto gpu = dy.get<float>(x.size());
    std::vector<float> host(x.size());
    double error = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        host[i] = bk::mxfp4_relu2(x[i]);
        const double v = std::max(16.0 * std::tanh(double(x[i])/16.0), 0.0);
        error = std::max(error, std::fabs(double(gpu[i]) - v*v));
    }
    std::printf("ReLU2 vs FP64 max_abs=%.9g\n", error);
    return fdiff("ReLU2 CPU/GPU", host, gpu) && error <= 2e-4 ? 0 : 1;
}

int expert(cudaStream_t s, const std::string& path, int layer, int id) {
    constexpr int H=768, F=4096, T=4;
    cpu::NativeFmt f, up;
    std::string err;
    if (!cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, F, f, err) ||
        !cpu::native_fmt(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, F, H, up, err)) throw std::runtime_error(err);
    cpu::native_fmt_gateless(f, 16.f);
    if (f.mxfp4_expert_parity) throw std::runtime_error("parity must default to off");
    f.mxfp4_expert_parity = true;
    up.down_off = f.up_off;
    if (f.gu_act != GGML_TYPE_Q8_0 || f.d_act != GGML_TYPE_Q8_0 ||
        f.act_bytes != H/32*34 || f.h_bytes != F/32*34 || !cpu::cpu_avx2_ok())
        throw std::runtime_error("unexpected native format or CPU ISA");
    // Read exactly one real expert, after checking the pack's layout.
    PackExpertLayout pl;
    PackExpertLayout::Layer ly;
    std::vector<uint8_t> w;
    if (!read_pack_expert_layout(path, pl) || !pl.base || !pl.find(layer, ly) ||
        ly.gu != GGML_TYPE_MXFP4 || ly.dn != GGML_TYPE_MXFP4 || ly.blob != f.bytes ||
        ly.offset < pl.base || id < 0 || uint64_t(id) >= pl.n_expert ||
        !read_pack_expert(path, layer, id, f, w)) throw std::runtime_error("invalid expert layout");
    std::printf("\nNMX layer=%d expert=%d bytes=%zu\n", layer, id, w.size());
    // Use real weights, three seeded random activations and one quantization-boundary case.
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(T*H);
    for (float& v : x) v=nd(rng);
    for (int j=0;j<32;++j) x[3*H+j] = (j%2 ? -1.f : 1.f)*(j+0.5f);
    x[3*H+31]=127.f;
    std::vector<uint8_t> xc(T*f.act_bytes), hc(T*f.h_bytes);
    for (int t=0;t<T;++t) cpu::native_quant_act(f, x.data()+t*H, xc.data()+t*f.act_bytes);
    // Construct the exact production column-major representation of W_down.
    auto cm=w;
    cpu::mxfp4_permute_down_colmajor(cm.data()+f.down_off, H, F);
    auto L=bk::native_expert_layout(GGML_TYPE_MXFP4, GGML_TYPE_MXFP4, H, F);
    bk::native_expert_gateless(L,16.f);
    if (L.mxfp4_expert_parity) throw std::runtime_error("device parity must default to off");
    L.mxfp4_expert_parity = true;
    if (L.bytes != f.bytes || L.down_off != f.down_off) throw std::runtime_error("CPU/GPU layout mismatch");
    auto Ls=L; Ls.colmajor_down=true;
    Device dw(w.size()), dc(cm.size()), dx(T*F*4), dq(T*F/32*36),
           scr(bk::native_expert_scratch_bytes(T,F)), out(T*H*4),
           ptr(8), start(8), ng(4), dst(T*4), tok(T*4);
    dw.put(w.data(),w.size()); dc.put(cm.data(),cm.size()); dx.put(x.data(),x.size());
    const int32_t span[2]={0,T}, one=1, ids[T]={0,1,2,3};
    start.put(span,2); ng.put(&one,1); dst.put(ids,T); tok.put(ids,T);
    // Use the main card's actual input quantizer, not the peer or a scalar emulation.
    bk::native_quantize_q8_1(static_cast<float*>(dx.p),dq.p,H,T,s);
    ck(cudaStreamSynchronize(s));
    const auto xg=as_q80(dq.get<uint8_t>(T*H/32*36));
    qdiff("input random CPU/GPU", {xc.begin(),xc.begin()+3*f.act_bytes}, {xg.begin(),xg.begin()+3*f.act_bytes});
    qdiff("input ties CPU/GPU", {xc.begin()+3*f.act_bytes,xc.end()}, {xg.begin()+3*f.act_bytes,xg.end()});
    const auto product=[&](const cpu::NativeFmt& shape,const std::vector<uint8_t>& q,int n) {
        std::vector<float> y(T*n);
        const void* a[T]; float* o[T];
        for (int t=0;t<T;++t) { a[t]=q.data()+t*(q.size()/T); o[t]=y.data()+t*n; }
        cpu::native_down_rows(shape,w.data(),a,T,o,0,n);
        return y;
    };
    // Keep the legacy result as a reference and test the new CPU reduction independently.
    const auto legacy=product(up,xg,F);
    using UpKernel=decltype(&cpu::mxfp4_256_cuda_order_up_rows);
    const auto candidate=[&](const std::vector<uint8_t>& q,int batch,UpKernel kernel=cpu::mxfp4_256_cuda_order_up_rows) {
        std::vector<float> y(T*F);
        for (int first=0;first<T;first+=batch) {
            const void* a[T]; float* o[T];
            const int count=std::min(batch,T-first);
            for (int t=0;t<count;++t) { a[t]=q.data()+(first+t)*f.act_bytes; o[t]=y.data()+(first+t)*F; }
            kernel(w.data()+f.up_off,f.up_row,a,count,o,0,F);
        }
        return y;
    };
    const auto uc=candidate(xc,T), uc_same=candidate(xg,T);
    // Run the real GPU grouped expert; unfold W_up for direct inspection.
    const auto run=[&](const bk::NativeExpertLayout& layout,Device& weights,bool fused) {
        const auto address=reinterpret_cast<unsigned long long>(weights.p);
        ptr.put(&address,1);
        const bool prev=bk::native_grouped_set_relu2_fused(fused);
        bk::native_expert_grouped(layout,static_cast<unsigned long long*>(ptr.p),static_cast<int32_t*>(start.p),
            static_cast<int32_t*>(ng.p),static_cast<int32_t*>(dst.p),static_cast<int32_t*>(tok.p),
            1,T,dq.p,scr.p,static_cast<float*>(out.p),s);
        bk::native_grouped_set_relu2_fused(prev);
        ck(cudaStreamSynchronize(s));
        return out.get<float>(T*H);
    };
    constexpr size_t FA=(T*F*4+255)&~size_t(255);
    const auto gd_unfused=run(L,dw,false);
    const auto gh0=scr.get<uint8_t>(T*F/32*36,3*FA);
    const auto g0=scr.get<float>(T*F/2), g1=scr.get<float>(T*F/2,FA);
    std::vector<float> ug(T*F);
    for (int t=0;t<T;++t) {
        std::copy_n(g0.data()+t*F/2,F/2,ug.data()+t*F);
        std::copy_n(g1.data()+t*F/2,F/2,ug.data()+t*F+F/2);
    }
    fdiff("up legacy CPU/GPU same Q8",legacy,ug);
    // Decode the original row-major weights and common Q8 activations independently of the kernels.
    const auto input_fp32 = deq(xg);
    std::vector<double> up_fp64(T*F);
    std::vector<float> up_weights(H);
    for (int r = 0; r < F; ++r) {
        ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(w.data()+f.up_off+r*f.up_row, up_weights.data(), H);
        for (int t = 0; t < T; ++t) {
            double sum = 0;
            for (int j = 0; j < H; ++j) sum += double(up_weights[j])*double(input_fp32[t*H+j]);
            up_fp64[t*F+r] = sum;
        }
    }
    // Report absolute and relative L1 errors against the same independent projection.
    const auto compare_up_fp64 = [&](const char* label, const std::vector<float>& values) {
        double max_abs = 0, error_sum = 0, reference_sum = 0;
        for (size_t i = 0; i < up_fp64.size(); ++i) {
            const double error = std::fabs(double(values[i])-up_fp64[i]);
            if (!std::isfinite(error)) throw std::runtime_error("nonfinite W_up reference comparison");
            max_abs = std::max(max_abs,error);
            error_sum += error;
            reference_sum += std::fabs(up_fp64[i]);
        }
        const double rel = error_sum/(reference_sum+1e-30);
        std::printf("W_up %s vs FP64: max_abs=%.9g rel_L1=%.9g\n", label, max_abs, rel);
        return rel;
    };
    compare_up_fp64("legacy CPU",legacy);
    const double up_cpu_error = compare_up_fp64("candidate CPU",uc_same);
    const double up_gpu_error = compare_up_fp64("GPU",ug);
    const bool up_fp64_ok = up_cpu_error <= 1e-5 && up_gpu_error <= 1e-5;
    const bool native_up_ok=fdiff("up corrected CPU/GPU native",uc,ug);
    const bool same_up_ok=fdiff("up corrected CPU/GPU same Q8",uc_same,ug);
    bool grouping_ok=true;
    for (int batch=1;batch<T;++batch) {
        const std::string label="up V2 T="+std::to_string(batch)+" vs T=4";
        grouping_ok=fdiff(label.c_str(),candidate(xg,batch),uc_same) && grouping_ok;
    }
    // Compare each optimized ISA to the unmodified V1 calculation and to the actual CUDA logits input.
    const auto ref=candidate(xg,T,cpu::mxfp4_256_cuda_order_up_rows_reference);
    const bool reference_ok=fdiff("up V2 vs V1",uc_same,ref);
    const bool avx2_ok=fdiff("up AVX2 V2 vs GPU",candidate(xg,T,cpu::mxfp4_256_cuda_order_up_rows_base),ug);
    const bool has_vnni=cpu::cpu_avxvnni_ok();
    bool vnni_ok=true;
    if (has_vnni) {
        vnni_ok=fdiff("up AVX-VNNI V2 vs GPU",candidate(xg,T,cpu::mxfp4_256_cuda_order_up_rows_vnni),ug);
        for (int batch=1;batch<T;++batch) {
            const std::string label="up AVX-VNNI T="+std::to_string(batch)+" vs T=4";
            vnni_ok=fdiff(label.c_str(),candidate(xg,batch,cpu::mxfp4_256_cuda_order_up_rows_vnni),ug) && vnni_ok;
        }
    }
    std::printf("W_up CPU dispatch: %s\n",has_vnni?"AVX-VNNI":"AVX2");
    // Interleave timings to reduce order/boost bias, with warm-up and no allocation inside the timed interval.
    for (int batch : {1,4}) {
        std::vector<float> y(T*F);
        const void* a[T]; float* o[T];
        for (int t=0;t<T;++t) { a[t]=xg.data()+t*f.act_bytes; o[t]=y.data()+t*F; }
        const auto call=[&](int k) {
            if (k==0) cpu::native_down_rows(up,w.data(),a,batch,o,0,F);
            else {
                const UpKernel kernels[]={cpu::mxfp4_256_cuda_order_up_rows_reference,
                                          cpu::mxfp4_256_cuda_order_up_rows_base,
                                          cpu::mxfp4_256_cuda_order_up_rows};
                kernels[k-1](w.data()+f.up_off,f.up_row,a,batch,o,0,F);
            }
        };
        std::vector<double> samples[4];
        for (int run=0;run<13;++run) {
            for (int j=0;j<4;++j) {
                const int k=(j+run)%4;
                const auto start=std::chrono::steady_clock::now();
                for (int i=0;i<8;++i) call(k);
                const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/8;
                if (run>=2) samples[k].push_back(ms);
            }
        }
        double med[4];
        for (int k=0;k<4;++k) {
            std::sort(samples[k].begin(),samples[k].end());
            med[k]=samples[k][samples[k].size()/2];
        }
        std::printf("W_up CPU median ms T=%d: legacy=%.3f V1=%.3f V2_AVX2=%.3f V2_dispatch=%.3f speedup_V1=%.2fx cost_vs_legacy=%.2fx\n",
                    batch,med[0],med[1],med[2],med[3],med[1]/med[3],med[3]/med[0]);
    }
    const auto gd=run(L,dw,true);
    const auto gh=as_q80(scr.get<uint8_t>(T*F/32*36,3*FA));
    const auto gs=run(Ls,dc,true);
    const auto ghs=as_q80(scr.get<uint8_t>(T*F/32*36,3*FA));
    const bool repeat_ok=fdiff("GPU sparse repeat",run(Ls,dc,true),gs);
    const bool fused_ok=fdiff("GPU fused vs unfused",gd,gd_unfused);
    qdiff("GPU fused vs unfused hidden",gh,as_q80(gh0));
    qdiff("GPU dense vs sparse hidden",gh,ghs);
    fdiff("GPU dense vs sparse output",gd,gs);
    // Generate the CPU's native FP32 ReLU2 activation and dense Q8 activation.
    std::vector<float> h(T*F);
    const void* a[T]; float* o[T];
    for (int t=0;t<T;++t) { a[t]=xc.data()+t*f.act_bytes; o[t]=h.data()+t*F; }
    cpu::native_gu_rows(f,w.data(),a,T,o,0,F);
    for (int t=0;t<T;++t) cpu::native_quant_h(f,h.data()+t*F,hc.data()+t*f.h_bytes);
    qdiff("hidden CPU vs GPU native",hc,gh);
    dx.put(h.data(),h.size());
    bk::quantize_q8_1_rows(static_cast<float*>(dx.p),T,F,dq.p,s);
    ck(cudaStreamSynchronize(s));
    qdiff("hidden same FP32 input",hc,as_q80(dq.get<uint8_t>(T*F/32*36)));
    // Isolate W_down with identical codes and scales, and compare the real Sparse paths as well.
    const auto sparse=[&](const std::vector<float>& v) {
        std::vector<float> y(T*H);
        const float* p[T]; float* r[T];
        for (int t=0;t<T;++t) { p[t]=v.data()+t*F; r[t]=y.data()+t*H; }
        if (cpu::cpu_avx512_novbmi_ok()) cpu::mxfp4_512_sparse_down_rows(cm.data()+f.down_off,H,F,p,T,r,0,H);
        else cpu::mxfp4_256_sparse_down_rows(cm.data()+f.down_off,H,F,p,T,r,0,H);
        return y;
    };
    fdiff("down dense CPU/GPU native",product(f,hc,H),gd);
    fdiff("down dense CPU/GPU same Q8",product(f,gh,H),gd);
    fdiff("down sparse CPU/GPU native",sparse(h),gs);
    fdiff("down sparse CPU/GPU same Q8",sparse(deq(ghs)),gs);
    // Quantize the sparse CPU intermediate using the production pool's quantizer.
    auto fs=f;
    fs.sparse_down=true;
    if (!cpu::native_mxfp4_sparse_q8(fs)) throw std::runtime_error("unexpected Sparse format");
    std::vector<uint8_t> hcs(T*f.h_bytes);
    for (int t=0;t<T;++t) cpu::native_quant_h(fs,h.data()+t*F,hcs.data()+t*f.h_bytes);
    qdiff("hidden sparse CPU/GPU",hcs,ghs);
    using DownKernel=decltype(&cpu::mxfp4_256_cuda_order_sparse_down_rows);
    const auto candidate_down=[&](const std::vector<uint8_t>& q,int batch,int cut,DownKernel kernel) {
        std::vector<float> y(T*H);
        for (int first=0;first<T;first+=batch) {
            const void* a[T]; float* o[T];
            const int count=std::min(batch,T-first);
            for (int t=0;t<count;++t) { a[t]=q.data()+(first+t)*f.h_bytes; o[t]=y.data()+(first+t)*H; }
            for (int r=0;r<H;r+=cut) kernel(cm.data()+f.down_off,a,count,o,r,std::min(r+cut,H));
        }
        return y;
    };
    const auto corrected=candidate_down(hcs,T,H,cpu::mxfp4_256_cuda_order_sparse_down_rows);
    // Independently decode the original row-major weights and common Q8 input, then accumulate in FP64.
    const auto hidden = deq(ghs);
    std::vector<float> weights(F);
    double error_sum = 0, reference_sum = 0, max_error = 0;
    for (int r = 0; r < H; ++r) {
        ggml_get_type_traits(GGML_TYPE_MXFP4)->to_float(w.data()+f.down_off+r*f.d_row, weights.data(), F);
        for (int t = 0; t < T; ++t) {
            double reference = 0;
            for (int j = 0; j < F; ++j) reference += double(weights[j])*double(hidden[t*F+j]);
            const double error = std::fabs(double(gs[t*H+r])-reference);
            if (!std::isfinite(error)) throw std::runtime_error("nonfinite W_down reference comparison");
            error_sum += error;
            reference_sum += std::fabs(reference);
            max_error = std::max(max_error,error);
        }
    }
    const double relative_error = error_sum/(reference_sum+1e-30);
    std::printf("W_down vs FP64: max_abs=%.9g rel_L1=%.9g\n", max_error, relative_error);
    const bool fp64_ok = relative_error <= 1e-5;
    const bool native_down_ok=fdiff("down V3 sparse CPU/GPU native",corrected,gs);
    const bool same_down_ok=fdiff("down V3 sparse CPU/GPU same Q8",candidate_down(ghs,T,H,cpu::mxfp4_256_cuda_order_sparse_down_rows),gs);
    bool down_grouping_ok=true;
    for (int batch=1;batch<=T;++batch) {
        const std::string label="down V3 AVX2 T="+std::to_string(batch)+" cut=128";
        down_grouping_ok=fdiff(label.c_str(),candidate_down(ghs,batch,128,cpu::mxfp4_256_cuda_order_sparse_down_rows_base),gs) && down_grouping_ok;
        if (has_vnni) {
            const std::string vlabel="down V3 VNNI T="+std::to_string(batch)+" cut=128";
            down_grouping_ok=fdiff(vlabel.c_str(),candidate_down(ghs,batch,128,cpu::mxfp4_256_cuda_order_sparse_down_rows_vnni),gs) && down_grouping_ok;
        }
    }
    // Exercise the real split worker pool, including W_up, activation quantization and W_down.
    bool pool_ok=true;
    {
        cpu::ExpertPool pool(2);
        for (int batch : {1,T}) {
            std::vector<float> y(T*H);
            for (int first=0;first<T;first+=batch) {
                cpu::ExpertJobMulti job{};
                job.blob=cm.data();
                job.nt=std::min(batch,T-first);
                for (int t=0;t<job.nt;++t) {
                    job.nact[t]=xc.data()+(first+t)*f.act_bytes;
                    job.out[t]=y.data()+(first+t)*H;
                }
                pool.run_split_multi_native(fs,&job,1);
            }
            const std::string label="down V3 worker pool T="+std::to_string(batch);
            pool_ok=fdiff(label.c_str(),y,gs) && pool_ok;
        }
    }
    // Compare the original Sparse kernel and the new Q8 calculation, including its quantizer.
    for (int batch : {1,T}) {
        std::vector<float> y(T*H);
        std::vector<uint8_t> q(T*f.h_bytes);
        const float* p[T]; const void* a[T]; float* o[T];
        for (int t=0;t<T;++t) { p[t]=h.data()+t*F; a[t]=q.data()+t*f.h_bytes; o[t]=y.data()+t*H; }
        const auto call=[&](bool v3) {
            if (v3) {
                for (int t=0;t<batch;++t) cpu::native_quant_h(fs,p[t],q.data()+t*f.h_bytes);
                cpu::mxfp4_256_cuda_order_sparse_down_rows(cm.data()+f.down_off,a,batch,o,0,H);
            } else if (cpu::cpu_avx512_novbmi_ok()) cpu::mxfp4_512_sparse_down_rows(cm.data()+f.down_off,H,F,p,batch,o,0,H);
            else cpu::mxfp4_256_sparse_down_rows(cm.data()+f.down_off,H,F,p,batch,o,0,H);
        };
        std::vector<double> samples[2];
        for (int run=0;run<13;++run) {
            for (int j=0;j<2;++j) {
                const int k=(j+run)%2;
                const auto start=std::chrono::steady_clock::now();
                for (int i=0;i<8;++i) call(k!=0);
                const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/8;
                if (run>=2) samples[k].push_back(ms);
            }
        }
        for (auto& sample:samples) std::sort(sample.begin(),sample.end());
        const double legacy_ms=samples[0][samples[0].size()/2], v3_ms=samples[1][samples[1].size()/2];
        std::printf("W_down CPU median ms T=%d: legacy=%.3f V3_quant_and_down=%.3f speedup=%.2fx\n",batch,legacy_ms,v3_ms,legacy_ms/v3_ms);
    }
    // A strict stage-three gate; dense W_down still uses a different reduction order.
    const bool phase1_ok=xc==xg && native_up_ok && same_up_ok && grouping_ok;
    const bool phase2_ok=phase1_ok && reference_ok && avx2_ok && vnni_ok && hc==gh;
    std::printf("NMX STAGE 1: %s\n",phase1_ok ? "PASS" : "FAIL");
    std::printf("NMX W_UP V2: %s\n",phase2_ok ? "PASS" : "FAIL");
    const bool phase3_ok=phase2_ok && hcs==ghs && native_down_ok && same_down_ok && down_grouping_ok && pool_ok;
    std::printf("NMX W_DOWN V3: %s\n",phase3_ok ? "PASS" : "FAIL");
    return up_fp64_ok && fp64_ok && phase3_ok && repeat_ok && fused_ok && gh==as_q80(gh0) && gh==ghs ? 0 : 1;
}
}

int check_relu2(cudaStream_t s) {
    try { return check_relu2_impl(s); }
    catch (const std::exception& e) { std::printf("ReLU2 ERROR: %s\n", e.what()); return 1; }
}

// Expected CPU/GPU discrepancies are measured, not suppressed or treated as CUDA failures.
int check_nmx_mxfp4(cudaStream_t s,const std::string& path) {
    try {
        int errors=check_relu2(s);
        for (const auto& [layer,id] : {std::pair<int,int>{0,0},{14,7},{27,511}}) errors+=expert(s,path,layer,id);
        return errors;
    } catch (const std::exception& e) {
        std::printf("NMX ERROR: %s\n",e.what());
        return 1;
    }
}
}
