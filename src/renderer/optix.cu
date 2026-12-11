#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "renderer/optix.h"

#define OPTIX_CK(call) do { \
    OptixResult _r = (call); \
    if (_r != OPTIX_SUCCESS) { \
        fprintf(stderr, "OptiX error %d at %s:%d: %s\n", (int)_r, __FILE__, __LINE__, #call); \
        return (int)_r; \
    } \
} while (0)

#define CUDA_CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorString(_e), __FILE__, __LINE__, #call); \
        return (int)_e; \
    } \
} while (0)

namespace {

template <typename T>
struct __align__(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data;
};
struct EmptyData {};

__global__ void expand_vis_tris_kernel(const float4* __restrict__ tris,
                                       const CS2VisTriAttr* __restrict__ attrs,
                                       int ntris,
                                       float3* __restrict__ out_verts,
                                       uint32_t* __restrict__ out_sbt_idx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntris) return;
    float4 g0 = tris[3 * i + 0];
    float4 g1 = tris[3 * i + 1];
    float4 g2 = tris[3 * i + 2];
    float3 v0 = make_float3(g0.x, g0.y, g0.z);
    float3 v1 = make_float3(g0.x + g1.x, g0.y + g1.y, g0.z + g1.z);
    float3 v2 = make_float3(g0.x + g2.x, g0.y + g2.y, g0.z + g2.z);
    out_verts[3 * i + 0] = v0;
    out_verts[3 * i + 1] = v1;
    out_verts[3 * i + 2] = v2;
    if (out_sbt_idx && attrs) {
        uint32_t fl = attrs[i].flags;
        out_sbt_idx[i] = (fl & (CS2_TRI_ALPHA_TEST | CS2_TRI_ALPHA_BLEND | CS2_TRI_SKY3D)) ? 1u : 0u;
    }
}

static void optix_log_cb(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 2) fprintf(stderr, "[OptiX %u][%s] %s\n", level, tag ? tag : "", msg ? msg : "");
}

struct OptixWorldState {
    bool                   ready = false;
    OptixDeviceContext     ctx = nullptr;
    OptixModule            mod = nullptr;
    OptixProgramGroup      pg_rg = nullptr;
    OptixProgramGroup      pg_ms = nullptr;
    OptixProgramGroup      pg_hg_opaque = nullptr;
    OptixProgramGroup      pg_hg_special = nullptr;
    OptixPipeline          pipe = nullptr;
    OptixShaderBindingTable sbt{};
    void*                  d_rg_rec = nullptr;
    void*                  d_ms_rec = nullptr;
    void*                  d_hg_recs = nullptr;
    void*                  d_gas_buf = nullptr;
    OptixTraversableHandle gas = 0;
    /* All 492 model GASes */
    std::vector<void*>     model_gas_bufs;
    uint64_t*              d_model_gas = nullptr;
    uint32_t*              d_model_tri_off = nullptr;
    float4*                d_model_bmin = nullptr;
    float4*                d_model_bmax = nullptr;
    CS2OptixLaunchParams*  d_params = nullptr;
    /* Single-pass full raytrace+shade pipeline (v11) */
    bool                   full_ready = false;
    OptixModule            full_mod = nullptr;
    OptixProgramGroup      full_rg = nullptr;
    OptixProgramGroup      full_ms = nullptr;
    OptixProgramGroup      full_hg0 = nullptr;
    OptixProgramGroup      full_hg1 = nullptr;
    OptixPipeline          full_pipe = nullptr;
    OptixShaderBindingTable full_sbt{};
    void*                  d_full_rg = nullptr;
    void*                  d_full_ms = nullptr;
    void*                  d_full_hg = nullptr;
    void*                  d_models_ref = nullptr;
    void*                  d_full_params = nullptr;
    size_t                 full_params_cap = 0;
    /* Cached dev_map pointers */
    const float4*          tris = nullptr;
    const CS2VisTriAttr*   attrs = nullptr;
    const CS2Material*     mats = nullptr;
    int32_t                num_mats = 0;
    int32_t                tex_size = 512;
    uint64_t               tex = 0;
};

static OptixWorldState g_ox;

}  // namespace

extern "C" void cs2_optix_world_shutdown(void) {
    if (g_ox.d_full_params) { cudaFree(g_ox.d_full_params); g_ox.d_full_params = nullptr; g_ox.full_params_cap = 0; }
    if (g_ox.d_models_ref) { cudaFree(g_ox.d_models_ref); g_ox.d_models_ref = nullptr; }
    if (g_ox.d_full_rg) { cudaFree(g_ox.d_full_rg); g_ox.d_full_rg = nullptr; }
    if (g_ox.d_full_ms) { cudaFree(g_ox.d_full_ms); g_ox.d_full_ms = nullptr; }
    if (g_ox.d_full_hg) { cudaFree(g_ox.d_full_hg); g_ox.d_full_hg = nullptr; }
    if (g_ox.full_pipe) { optixPipelineDestroy(g_ox.full_pipe); g_ox.full_pipe = nullptr; }
    if (g_ox.full_hg1) { optixProgramGroupDestroy(g_ox.full_hg1); g_ox.full_hg1 = nullptr; }
    if (g_ox.full_hg0) { optixProgramGroupDestroy(g_ox.full_hg0); g_ox.full_hg0 = nullptr; }
    if (g_ox.full_ms) { optixProgramGroupDestroy(g_ox.full_ms); g_ox.full_ms = nullptr; }
    if (g_ox.full_rg) { optixProgramGroupDestroy(g_ox.full_rg); g_ox.full_rg = nullptr; }
    if (g_ox.full_mod) { optixModuleDestroy(g_ox.full_mod); g_ox.full_mod = nullptr; }
    g_ox.full_ready = false;
    if (g_ox.d_params) { cudaFree(g_ox.d_params); g_ox.d_params = nullptr; }
    for (void* p : g_ox.model_gas_bufs) if (p) cudaFree(p);
    g_ox.model_gas_bufs.clear();
    if (g_ox.d_model_gas) { cudaFree(g_ox.d_model_gas); g_ox.d_model_gas = nullptr; }
    if (g_ox.d_model_tri_off) { cudaFree(g_ox.d_model_tri_off); g_ox.d_model_tri_off = nullptr; }
    if (g_ox.d_model_bmin) { cudaFree(g_ox.d_model_bmin); g_ox.d_model_bmin = nullptr; }
    if (g_ox.d_model_bmax) { cudaFree(g_ox.d_model_bmax); g_ox.d_model_bmax = nullptr; }
    if (g_ox.d_gas_buf) { cudaFree(g_ox.d_gas_buf); g_ox.d_gas_buf = nullptr; }
    if (g_ox.d_rg_rec) { cudaFree(g_ox.d_rg_rec); g_ox.d_rg_rec = nullptr; }
    if (g_ox.d_ms_rec) { cudaFree(g_ox.d_ms_rec); g_ox.d_ms_rec = nullptr; }
    if (g_ox.d_hg_recs) { cudaFree(g_ox.d_hg_recs); g_ox.d_hg_recs = nullptr; }
    if (g_ox.pipe) { optixPipelineDestroy(g_ox.pipe); g_ox.pipe = nullptr; }
    if (g_ox.pg_hg_special) { optixProgramGroupDestroy(g_ox.pg_hg_special); g_ox.pg_hg_special = nullptr; }
    if (g_ox.pg_hg_opaque) { optixProgramGroupDestroy(g_ox.pg_hg_opaque); g_ox.pg_hg_opaque = nullptr; }
    if (g_ox.pg_ms) { optixProgramGroupDestroy(g_ox.pg_ms); g_ox.pg_ms = nullptr; }
    if (g_ox.pg_rg) { optixProgramGroupDestroy(g_ox.pg_rg); g_ox.pg_rg = nullptr; }
    if (g_ox.mod) { optixModuleDestroy(g_ox.mod); g_ox.mod = nullptr; }
    if (g_ox.ctx) { optixDeviceContextDestroy(g_ox.ctx); g_ox.ctx = nullptr; }
    g_ox.gas = 0;
    g_ox.ready = false;
}

extern "C" int cs2_optix_world_init(const CS2Map* dev_map, const char* optixir_path) {
    if (!dev_map || !dev_map->vis_tris || dev_map->hdr.num_vis_tris == 0 || !optixir_path) return -1;
    cs2_optix_world_shutdown();

    CUDA_CK(cudaFree(0));
    OPTIX_CK(optixInit());

    OptixDeviceContextOptions opts{};
    opts.logCallbackFunction = &optix_log_cb;
    opts.logCallbackLevel = 2;
    OPTIX_CK(optixDeviceContextCreate(0, &opts, &g_ox.ctx));

    /* 1. Build compacted World GAS */
    const int ntris = (int)dev_map->hdr.num_vis_tris;
    float3* d_verts = nullptr;
    uint32_t* d_sbt_idx = nullptr;
    CUDA_CK(cudaMalloc(&d_verts, (size_t)ntris * 3 * sizeof(float3)));
    CUDA_CK(cudaMalloc(&d_sbt_idx, (size_t)ntris * sizeof(uint32_t)));
    expand_vis_tris_kernel<<<(ntris + 255) / 256, 256>>>(
        reinterpret_cast<const float4*>(dev_map->vis_tris), dev_map->vis_attrs, ntris, d_verts, d_sbt_idx);
    CUDA_CK(cudaDeviceSynchronize());

    uint32_t tri_flags[2] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT, OPTIX_GEOMETRY_FLAG_NONE};
    CUdeviceptr d_verts_ptr = reinterpret_cast<CUdeviceptr>(d_verts);
    OptixBuildInput bi{};
    bi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    bi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    bi.triangleArray.vertexStrideInBytes = sizeof(float3);
    bi.triangleArray.numVertices = (unsigned int)(ntris * 3);
    bi.triangleArray.vertexBuffers = &d_verts_ptr;
    bi.triangleArray.flags = tri_flags;
    bi.triangleArray.numSbtRecords = 2;
    bi.triangleArray.sbtIndexOffsetBuffer = reinterpret_cast<CUdeviceptr>(d_sbt_idx);
    bi.triangleArray.sbtIndexOffsetSizeInBytes = sizeof(uint32_t);
    bi.triangleArray.sbtIndexOffsetStrideInBytes = sizeof(uint32_t);

    OptixAccelBuildOptions abo{};
    abo.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    abo.operation = OPTIX_BUILD_OPERATION_BUILD;

    OptixAccelBufferSizes sizes{};
    OPTIX_CK(optixAccelComputeMemoryUsage(g_ox.ctx, &abo, &bi, 1, &sizes));

    void *d_temp = nullptr, *d_uncomp = nullptr;
    uint64_t* d_comp_sz = nullptr;
    CUDA_CK(cudaMalloc(&d_temp, sizes.tempSizeInBytes));
    CUDA_CK(cudaMalloc(&d_uncomp, sizes.outputSizeInBytes));
    CUDA_CK(cudaMalloc(&d_comp_sz, sizeof(uint64_t)));

    OptixAccelEmitDesc emit{};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = reinterpret_cast<CUdeviceptr>(d_comp_sz);

    OptixTraversableHandle uncomp_gas = 0;
    OPTIX_CK(optixAccelBuild(g_ox.ctx, 0, &abo, &bi, 1,
                             reinterpret_cast<CUdeviceptr>(d_temp), sizes.tempSizeInBytes,
                             reinterpret_cast<CUdeviceptr>(d_uncomp), sizes.outputSizeInBytes,
                             &uncomp_gas, &emit, 1));
    CUDA_CK(cudaDeviceSynchronize());

    uint64_t comp_sz = 0;
    CUDA_CK(cudaMemcpy(&comp_sz, d_comp_sz, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (comp_sz > 0 && comp_sz < sizes.outputSizeInBytes) {
        CUDA_CK(cudaMalloc(&g_ox.d_gas_buf, comp_sz));
        OPTIX_CK(optixAccelCompact(g_ox.ctx, 0, uncomp_gas, reinterpret_cast<CUdeviceptr>(g_ox.d_gas_buf), comp_sz, &g_ox.gas));
        CUDA_CK(cudaDeviceSynchronize());
        cudaFree(d_uncomp);
    } else {
        g_ox.d_gas_buf = d_uncomp;
        g_ox.gas = uncomp_gas;
    }
    cudaFree(d_temp);
    cudaFree(d_verts);
    cudaFree(d_sbt_idx);

    /* 2. Build compacted GAS for all 492 viewmodel / player / weapon models */
    std::vector<uint64_t> h_mgas(CS2_NUM_MODELS, 0);
    std::vector<uint32_t> h_moff(CS2_NUM_MODELS, 0);
    std::vector<float4>   h_mbmin(CS2_NUM_MODELS, make_float4(0, 0, 0, 0));
    std::vector<float4>   h_mbmax(CS2_NUM_MODELS, make_float4(0, 0, 0, 0));
    size_t total_mgas_bytes = 0;
    int num_mgas = 0;
    if (dev_map->models.descs && dev_map->models.tris && dev_map->models.hdr.total_tris > 0) {
        const int mtris_total = (int)dev_map->models.hdr.total_tris;
        float3* d_mverts = nullptr;
        CUDA_CK(cudaMalloc(&d_mverts, (size_t)mtris_total * 3 * sizeof(float3)));
        expand_vis_tris_kernel<<<(mtris_total + 255) / 256, 256>>>(
            reinterpret_cast<const float4*>(dev_map->models.tris), nullptr, mtris_total, d_mverts, nullptr);
        CUDA_CK(cudaDeviceSynchronize());

        void* d_mtemp = nullptr;
        void* d_muncomp = nullptr;
        size_t mtemp_cap = 0, muncomp_cap = 0;
        uint32_t opq_flag = OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
        int nm = (int)dev_map->models.hdr.num_models;
        if (nm > CS2_NUM_MODELS) nm = CS2_NUM_MODELS;

        for (int m = 0; m < nm; ++m) {
            const CS2ModelDesc& md = dev_map->models.descs[m];
            h_moff[m] = md.tri_offset;
            h_mbmin[m] = make_float4(md.bmin[0], md.bmin[1], md.bmin[2], 0.f);
            h_mbmax[m] = make_float4(md.bmax[0], md.bmax[1], md.bmax[2], 0.f);
            if (md.num_tris == 0) continue;

            CUdeviceptr vptr = reinterpret_cast<CUdeviceptr>(d_mverts + (size_t)md.tri_offset * 3);
            OptixBuildInput mbi{};
            mbi.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            mbi.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            mbi.triangleArray.vertexStrideInBytes = sizeof(float3);
            mbi.triangleArray.numVertices = md.num_tris * 3;
            mbi.triangleArray.vertexBuffers = &vptr;
            mbi.triangleArray.flags = &opq_flag;
            mbi.triangleArray.numSbtRecords = 1;

            OptixAccelBufferSizes ms{};
            OPTIX_CK(optixAccelComputeMemoryUsage(g_ox.ctx, &abo, &mbi, 1, &ms));
            if (ms.tempSizeInBytes > mtemp_cap) {
                if (d_mtemp) cudaFree(d_mtemp);
                CUDA_CK(cudaMalloc(&d_mtemp, ms.tempSizeInBytes));
                mtemp_cap = ms.tempSizeInBytes;
            }
            if (ms.outputSizeInBytes > muncomp_cap) {
                if (d_muncomp) cudaFree(d_muncomp);
                CUDA_CK(cudaMalloc(&d_muncomp, ms.outputSizeInBytes));
                muncomp_cap = ms.outputSizeInBytes;
            }
            OptixTraversableHandle ugas = 0;
            OPTIX_CK(optixAccelBuild(g_ox.ctx, 0, &abo, &mbi, 1,
                                     reinterpret_cast<CUdeviceptr>(d_mtemp), ms.tempSizeInBytes,
                                     reinterpret_cast<CUdeviceptr>(d_muncomp), ms.outputSizeInBytes,
                                     &ugas, &emit, 1));
            uint64_t csz = 0;
            CUDA_CK(cudaMemcpy(&csz, d_comp_sz, sizeof(uint64_t), cudaMemcpyDeviceToHost));
            void* mbuf = nullptr;
            OptixTraversableHandle cgas = 0;
            if (csz > 0 && csz < ms.outputSizeInBytes) {
                CUDA_CK(cudaMalloc(&mbuf, csz));
                OPTIX_CK(optixAccelCompact(g_ox.ctx, 0, ugas, reinterpret_cast<CUdeviceptr>(mbuf), csz, &cgas));
                total_mgas_bytes += csz;
            } else {
                CUDA_CK(cudaMalloc(&mbuf, ms.outputSizeInBytes));
                CUDA_CK(cudaMemcpy(mbuf, d_muncomp, ms.outputSizeInBytes, cudaMemcpyDeviceToDevice));
                cgas = ugas;
                total_mgas_bytes += ms.outputSizeInBytes;
            }
            g_ox.model_gas_bufs.push_back(mbuf);
            h_mgas[m] = (uint64_t)cgas;
            ++num_mgas;
        }
        CUDA_CK(cudaDeviceSynchronize());
        if (d_mtemp) cudaFree(d_mtemp);
        if (d_muncomp) cudaFree(d_muncomp);
        cudaFree(d_mverts);
    }
    cudaFree(d_comp_sz);

    CUDA_CK(cudaMalloc(&g_ox.d_model_gas, CS2_NUM_MODELS * sizeof(uint64_t)));
    CUDA_CK(cudaMalloc(&g_ox.d_model_tri_off, CS2_NUM_MODELS * sizeof(uint32_t)));
    CUDA_CK(cudaMalloc(&g_ox.d_model_bmin, CS2_NUM_MODELS * sizeof(float4)));
    CUDA_CK(cudaMalloc(&g_ox.d_model_bmax, CS2_NUM_MODELS * sizeof(float4)));
    CUDA_CK(cudaMemcpy(g_ox.d_model_gas, h_mgas.data(), CS2_NUM_MODELS * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_model_tri_off, h_moff.data(), CS2_NUM_MODELS * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_model_bmin, h_mbmin.data(), CS2_NUM_MODELS * sizeof(float4), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_model_bmax, h_mbmax.data(), CS2_NUM_MODELS * sizeof(float4), cudaMemcpyHostToDevice));

    /* 3. Load OptiX-IR module and create pipeline */
    FILE* f = fopen(optixir_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", optixir_path); return -1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> ir((size_t)fsz);
    if (fread(ir.data(), 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); return -1; }
    fclose(f);

    OptixModuleCompileOptions mco{};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 2;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.usesPrimitiveTypeFlags = (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log[4096];
    size_t log_sz = sizeof(log);
    OPTIX_CK(optixModuleCreate(g_ox.ctx, &mco, &pco, ir.data(), ir.size(), log, &log_sz, &g_ox.mod));

    OptixProgramGroupOptions pgo{};
    OptixProgramGroupDesc rg_d{};
    rg_d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_d.raygen.module = g_ox.mod;
    rg_d.raygen.entryFunctionName = "__raygen__rg";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &rg_d, 1, &pgo, log, &log_sz, &g_ox.pg_rg));

    OptixProgramGroupDesc ms_d{};
    ms_d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &ms_d, 1, &pgo, log, &log_sz, &g_ox.pg_ms));

    OptixProgramGroupDesc hg0_d{};
    hg0_d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg0_d.hitgroup.moduleCH = g_ox.mod;
    hg0_d.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &hg0_d, 1, &pgo, log, &log_sz, &g_ox.pg_hg_opaque));

    OptixProgramGroupDesc hg1_d{};
    hg1_d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg1_d.hitgroup.moduleCH = g_ox.mod;
    hg1_d.hitgroup.entryFunctionNameCH = "__closesthit__ch";
    hg1_d.hitgroup.moduleAH = g_ox.mod;
    hg1_d.hitgroup.entryFunctionNameAH = "__anyhit__ah";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &hg1_d, 1, &pgo, log, &log_sz, &g_ox.pg_hg_special));

    OptixProgramGroup pgs[4] = {g_ox.pg_rg, g_ox.pg_ms, g_ox.pg_hg_opaque, g_ox.pg_hg_special};
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;
    log_sz = sizeof(log);
    OPTIX_CK(optixPipelineCreate(g_ox.ctx, &pco, &plo, pgs, 4, log, &log_sz, &g_ox.pipe));

    OptixStackSizes ss{};
    for (int i = 0; i < 4; ++i) {
        OptixStackSizes s{};
        OPTIX_CK(optixProgramGroupGetStackSize(pgs[i], &s, g_ox.pipe));
        if (s.cssRG > ss.cssRG) ss.cssRG = s.cssRG;
        if (s.cssMS > ss.cssMS) ss.cssMS = s.cssMS;
        if (s.cssCH > ss.cssCH) ss.cssCH = s.cssCH;
        if (s.cssAH > ss.cssAH) ss.cssAH = s.cssAH;
    }
    OPTIX_CK(optixPipelineSetStackSize(g_ox.pipe, 0, 0, ss.cssRG + (ss.cssCH > ss.cssAH ? ss.cssCH : ss.cssAH), 1));

    /* 4. SBT */
    SbtRecord<EmptyData> rg_rec{}, ms_rec{}, hg_recs[2]{};
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.pg_rg, &rg_rec));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.pg_ms, &ms_rec));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.pg_hg_opaque, &hg_recs[0]));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.pg_hg_special, &hg_recs[1]));
    CUDA_CK(cudaMalloc(&g_ox.d_rg_rec, sizeof(rg_rec)));
    CUDA_CK(cudaMalloc(&g_ox.d_ms_rec, sizeof(ms_rec)));
    CUDA_CK(cudaMalloc(&g_ox.d_hg_recs, sizeof(hg_recs)));
    CUDA_CK(cudaMemcpy(g_ox.d_rg_rec, &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_ms_rec, &ms_rec, sizeof(ms_rec), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_hg_recs, hg_recs, sizeof(hg_recs), cudaMemcpyHostToDevice));

    g_ox.sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(g_ox.d_rg_rec);
    g_ox.sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(g_ox.d_ms_rec);
    g_ox.sbt.missRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    g_ox.sbt.missRecordCount = 1;
    g_ox.sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(g_ox.d_hg_recs);
    g_ox.sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    g_ox.sbt.hitgroupRecordCount = 2;

    CUDA_CK(cudaMalloc(&g_ox.d_params, sizeof(CS2OptixLaunchParams)));
    g_ox.tris = reinterpret_cast<const float4*>(dev_map->vis_tris);
    g_ox.attrs = dev_map->vis_attrs;
    g_ox.mats = dev_map->materials;
    g_ox.num_mats = (int32_t)dev_map->hdr.num_materials;
    g_ox.tex_size = (int32_t)(dev_map->hdr.tex_size > 0 ? dev_map->hdr.tex_size : 512);
    g_ox.tex = dev_map->tex_obj;
    g_ox.ready = true;
    printf("[OptiX] World GAS %d tris (%.1f MB) + %d model GASes (%.1f MB)\n",
           ntris, (double)comp_sz / 1e6, num_mgas, (double)total_mgas_bytes / 1e6);
    return 0;
}

extern "C" int cs2_optix_launch(int mode, const CS2OptixCam* d_cams, const CS2OptixPlayer* d_players,
                                const int32_t* d_any_player, int num_envs, int W, int H,
                                uint8_t* d_vm_hit_mask, CS2OptixVmHit* d_vm,
                                CS2OptixHit* d_hits, CS2OptixBlendRec* d_blends, uint8_t* d_blend_n,
                                CS2OptixPlayerHit* d_pl, cudaStream_t stream) {
    if (!g_ox.ready) return -1;
    CS2OptixLaunchParams lp{};
    lp.gas = (uint64_t)g_ox.gas;
    lp.model_gas = g_ox.d_model_gas;
    lp.model_tri_off = g_ox.d_model_tri_off;
    lp.model_bmin = g_ox.d_model_bmin;
    lp.model_bmax = g_ox.d_model_bmax;
    lp.cams = d_cams;
    lp.players = d_players;
    lp.any_player = d_any_player;
    lp.vm_hit_mask = d_vm_hit_mask;
    lp.W = W; lp.H = H; lp.num_envs = num_envs;
    lp.num_mats = g_ox.num_mats;
    lp.tex_size = g_ox.tex_size;
    lp.mode = mode;
    lp.tris = g_ox.tris;
    lp.attrs = g_ox.attrs;
    lp.mats = g_ox.mats;
    lp.tex = g_ox.tex;
    lp.out_hits = d_hits;
    lp.out_blends = d_blends;
    lp.out_blend_n = d_blend_n;
    lp.out_vm = d_vm;
    lp.out_pl = d_pl;
    CUDA_CK(cudaMemcpyAsync(g_ox.d_params, &lp, sizeof(lp), cudaMemcpyHostToDevice, stream));
    OPTIX_CK(optixLaunch(g_ox.pipe, stream, reinterpret_cast<CUdeviceptr>(g_ox.d_params),
                         sizeof(lp), &g_ox.sbt, (unsigned int)W, (unsigned int)H, (unsigned int)num_envs));
    return 0;
}

extern "C" int cs2_optix_world_trace(const CS2OptixCam* d_cams, int num_envs, int W, int H,
                                     const uint8_t* d_vm_hit_mask,
                                     CS2OptixHit* d_hits, CS2OptixBlendRec* d_blends, uint8_t* d_blend_n,
                                     cudaStream_t stream) {
    return cs2_optix_launch(0, d_cams, nullptr, nullptr, num_envs, W, H,
                            const_cast<uint8_t*>(d_vm_hit_mask), nullptr,
                            d_hits, d_blends, d_blend_n, nullptr, stream);
}

extern "C" int cs2_optix_full_init(const char* full_optixir_path, const void* host_models_ref, size_t models_ref_bytes) {
    if (!g_ox.ready || !full_optixir_path || !host_models_ref || models_ref_bytes == 0) return -1;
    if (g_ox.d_models_ref) cudaFree(g_ox.d_models_ref);
    CUDA_CK(cudaMalloc(&g_ox.d_models_ref, models_ref_bytes));
    CUDA_CK(cudaMemcpy(g_ox.d_models_ref, host_models_ref, models_ref_bytes, cudaMemcpyHostToDevice));

    FILE* f = fopen(full_optixir_path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", full_optixir_path); return -1; }
    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> ir((size_t)fsz);
    if (fread(ir.data(), 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); return -1; }
    fclose(f);

    OptixModuleCompileOptions mco{};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    pco.numPayloadValues = 2;
    pco.numAttributeValues = 2;
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "fparams";
    pco.usesPrimitiveTypeFlags = (unsigned int)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

    char log[4096];
    size_t log_sz = sizeof(log);
    OPTIX_CK(optixModuleCreate(g_ox.ctx, &mco, &pco, ir.data(), ir.size(), log, &log_sz, &g_ox.full_mod));

    OptixProgramGroupOptions pgo{};
    OptixProgramGroupDesc rg_d{};
    rg_d.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    rg_d.raygen.module = g_ox.full_mod;
    rg_d.raygen.entryFunctionName = "__raygen__full";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &rg_d, 1, &pgo, log, &log_sz, &g_ox.full_rg));

    OptixProgramGroupDesc ms_d{};
    ms_d.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &ms_d, 1, &pgo, log, &log_sz, &g_ox.full_ms));

    OptixProgramGroupDesc hg0_d{};
    hg0_d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg0_d.hitgroup.moduleCH = g_ox.full_mod;
    hg0_d.hitgroup.entryFunctionNameCH = "__closesthit__full";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &hg0_d, 1, &pgo, log, &log_sz, &g_ox.full_hg0));

    OptixProgramGroupDesc hg1_d{};
    hg1_d.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    hg1_d.hitgroup.moduleCH = g_ox.full_mod;
    hg1_d.hitgroup.entryFunctionNameCH = "__closesthit__full";
    hg1_d.hitgroup.moduleAH = g_ox.full_mod;
    hg1_d.hitgroup.entryFunctionNameAH = "__anyhit__full";
    log_sz = sizeof(log);
    OPTIX_CK(optixProgramGroupCreate(g_ox.ctx, &hg1_d, 1, &pgo, log, &log_sz, &g_ox.full_hg1));

    OptixProgramGroup pgs[4] = {g_ox.full_rg, g_ox.full_ms, g_ox.full_hg0, g_ox.full_hg1};
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;
    log_sz = sizeof(log);
    OPTIX_CK(optixPipelineCreate(g_ox.ctx, &pco, &plo, pgs, 4, log, &log_sz, &g_ox.full_pipe));

    OptixStackSizes ss{};
    for (int i = 0; i < 4; ++i) {
        OptixStackSizes s{};
        OPTIX_CK(optixProgramGroupGetStackSize(pgs[i], &s, g_ox.full_pipe));
        if (s.cssRG > ss.cssRG) ss.cssRG = s.cssRG;
        if (s.cssMS > ss.cssMS) ss.cssMS = s.cssMS;
        if (s.cssCH > ss.cssCH) ss.cssCH = s.cssCH;
        if (s.cssAH > ss.cssAH) ss.cssAH = s.cssAH;
    }
    OPTIX_CK(optixPipelineSetStackSize(g_ox.full_pipe, 0, 0, ss.cssRG + (ss.cssCH > ss.cssAH ? ss.cssCH : ss.cssAH), 1));

    SbtRecord<EmptyData> rg_rec{}, ms_rec{}, hg_recs[2]{};
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.full_rg, &rg_rec));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.full_ms, &ms_rec));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.full_hg0, &hg_recs[0]));
    OPTIX_CK(optixSbtRecordPackHeader(g_ox.full_hg1, &hg_recs[1]));
    CUDA_CK(cudaMalloc(&g_ox.d_full_rg, sizeof(rg_rec)));
    CUDA_CK(cudaMalloc(&g_ox.d_full_ms, sizeof(ms_rec)));
    CUDA_CK(cudaMalloc(&g_ox.d_full_hg, sizeof(hg_recs)));
    CUDA_CK(cudaMemcpy(g_ox.d_full_rg, &rg_rec, sizeof(rg_rec), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_full_ms, &ms_rec, sizeof(ms_rec), cudaMemcpyHostToDevice));
    CUDA_CK(cudaMemcpy(g_ox.d_full_hg, hg_recs, sizeof(hg_recs), cudaMemcpyHostToDevice));

    g_ox.full_sbt.raygenRecord = reinterpret_cast<CUdeviceptr>(g_ox.d_full_rg);
    g_ox.full_sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(g_ox.d_full_ms);
    g_ox.full_sbt.missRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    g_ox.full_sbt.missRecordCount = 1;
    g_ox.full_sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(g_ox.d_full_hg);
    g_ox.full_sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord<EmptyData>);
    g_ox.full_sbt.hitgroupRecordCount = 2;
    g_ox.full_ready = true;
    return 0;
}

extern "C" int cs2_optix_full_launch(void* fparams_host, size_t fparams_bytes, int W, int H, int num_envs, cudaStream_t stream) {
    if (!g_ox.full_ready || !fparams_host || fparams_bytes < 32) return -1;
    uint64_t* hdr = reinterpret_cast<uint64_t*>(fparams_host);
    hdr[0] = (uint64_t)g_ox.gas;
    hdr[1] = reinterpret_cast<uint64_t>(g_ox.d_model_gas);
    hdr[2] = reinterpret_cast<uint64_t>(g_ox.d_model_tri_off);
    hdr[3] = reinterpret_cast<uint64_t>(g_ox.d_models_ref);
    if (fparams_bytes > g_ox.full_params_cap) {
        if (g_ox.d_full_params) cudaFree(g_ox.d_full_params);
        CUDA_CK(cudaMalloc(&g_ox.d_full_params, fparams_bytes));
        g_ox.full_params_cap = fparams_bytes;
    }
    CUDA_CK(cudaMemcpyAsync(g_ox.d_full_params, fparams_host, fparams_bytes, cudaMemcpyHostToDevice, stream));
    OPTIX_CK(optixLaunch(g_ox.full_pipe, stream, reinterpret_cast<CUdeviceptr>(g_ox.d_full_params),
                         fparams_bytes, &g_ox.full_sbt, (unsigned int)W, (unsigned int)H, (unsigned int)num_envs));
    return 0;
}
