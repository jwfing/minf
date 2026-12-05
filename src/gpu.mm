#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#if !__has_feature(objc_arc)
#error "compile with -fobjc-arc"
#endif

#include "gpu.h"

#include "log.h"

#include <algorithm>
#include <cstring>
#include <climits>
#include <cstdlib>
#include <mach-o/dyld.h>
#include <unistd.h>

#define DEV ((__bridge id<MTLDevice>)dev)
#define QUEUE ((__bridge id<MTL4CommandQueue>)queue)
#define ALLOC ((__bridge id<MTL4CommandAllocator>)alloc)
#define CB ((__bridge id<MTL4CommandBuffer>)cb)
#define ENC ((__bridge id<MTL4ComputeCommandEncoder>)enc)
#define TABLE ((__bridge id<MTL4ArgumentTable>)table)
#define RS ((__bridge id<MTLResidencySet>)residency)
#define EVENT ((__bridge id<MTLSharedEvent>)event)

namespace {

const uint32_t kMaxBindings = 16;
const uint64_t kConstsBytes = 32 << 20;

void *keep(id o) { return (__bridge_retained void *)o; }

uint32_t gpu_cores() {
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS)
        MINF_FAIL("gpu: no AGXAccelerator in the IO registry");
    uint32_t cores = 0;
    for (io_object_t s; (s = IOIteratorNext(it));) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberSInt32Type, &cores);
        if (v) CFRelease(v);
        IOObjectRelease(s);
    }
    IOObjectRelease(it);
    if (!cores) MINF_FAIL("gpu: gpu-core-count not found in the IO registry");
    return cores;
}

Device probe(id<MTLDevice> d) {
    if (![d supportsFamily:MTLGPUFamilyMetal4]) MINF_FAIL("gpu: %s does not support Metal 4", d.name.UTF8String);
    Device v;
    v.name = d.name.UTF8String;
    for (auto [f, n] : {std::pair{MTLGPUFamilyApple7, 7u}, {MTLGPUFamilyApple8, 8u}, {MTLGPUFamilyApple9, 9u}, {MTLGPUFamilyApple10, 10u}})
        if ([d supportsFamily:f]) v.family = n;
    if (!v.family) MINF_FAIL("gpu: %s is not an Apple7+ GPU", d.name.UTF8String);
    v.neural = v.family >= 10;
    v.cores = gpu_cores();
    v.memory = NSProcessInfo.processInfo.physicalMemory;
    v.working_set = d.recommendedMaxWorkingSetSize;
    if (const char *e = getenv("MINF_NO_TENSOR")) {
        if (strcmp(e, "1")) MINF_FAIL("gpu: MINF_NO_TENSOR must be 1, got '%s'", e);
        v.tensor = false;
        v.overrides += " MINF_NO_TENSOR=1";
    }
    if (const char *e = getenv("MINF_WORKING_SET_GB")) {
        char *end = nullptr;
        const double gb = strtod(e, &end);
        if (end == e || *end || strspn(e, "0123456789.") != strlen(e) || !(gb > 0) || gb * 1e9 > v.memory) MINF_FAIL("gpu: bad MINF_WORKING_SET_GB '%s'", e);
        v.working_set = (uint64_t)(gb * 1e9);
        v.overrides += std::string(" MINF_WORKING_SET_GB=") + e;
    }
    return v;
}

}

std::string Device::describe() const {
    char b[160];
    snprintf(b, sizeof(b), "Apple%u, %u GPU cores, neural accelerators %s, memory %.1f GB, working set %.1f GB", family, cores, neural ? "yes" : "no",
             memory / 1e9, working_set / 1e9);
    return name + ", " + b + (overrides.empty() ? "" : ", overrides:" + overrides);
}

std::string minf_metallib() {
    char buf[PATH_MAX], real[PATH_MAX];
    uint32_t n = sizeof(buf);
    if (_NSGetExecutablePath(buf, &n) != 0 || !realpath(buf, real)) MINF_FAIL("gpu: cannot resolve the executable path");
    std::string p = real;
    return p.substr(0, p.rfind('/') + 1) + "minf.metallib";
}

Gpu::Gpu(const std::string &metallib) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        if (!d) MINF_FAIL("gpu: no Metal device");
        device = probe(d);
        dev = keep(d);
        queue = keep([d newMTL4CommandQueue]);
        alloc = keep([d newCommandAllocator]);
        cb = keep([d newCommandBuffer]);
        NSError *err = nil;
        MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = kMaxBindings;
        table = keep([d newArgumentTableWithDescriptor:atd error:&err]);
        if (!table) MINF_FAIL("gpu: argument table: %s", err.localizedDescription.UTF8String);
        residency = keep([d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err]);
        if (!residency) MINF_FAIL("gpu: residency set: %s", err.localizedDescription.UTF8String);
        event = keep([d newSharedEvent]);
        if (!queue || !alloc || !cb || !event) MINF_FAIL("gpu: Metal 4 queue setup failed");
        [QUEUE addResidencySet:RS];
        lib = keep([d newLibraryWithURL:[NSURL fileURLWithPath:@(metallib.c_str())] error:&err]);
        if (!lib) MINF_FAIL("gpu: load %s: %s", metallib.c_str(), err.localizedDescription.UTF8String);
        consts = alloc_buffer(kConstsBytes);
        MINF_LOG("gpu: %s; metallib %s", device.describe().c_str(), metallib.c_str());
    }
}

Gpu::~Gpu() {
    @autoreleasepool {
        for (auto &kv : pipelines) CFRelease(kv.second);
        for (void *b : owned) CFRelease(b);
        for (void *o : {lib, event, residency, table, cb, alloc, queue, dev}) CFRelease(o);
    }
}

uint64_t Gpu::allocated() const { return (uint64_t)DEV.currentAllocatedSize; }

void *Gpu::pipeline(const std::string &kernel, bool must) {
    auto it = pipelines.find(kernel);
    if (it != pipelines.end()) return it->second;
    id<MTLFunction> fn = [(__bridge id<MTLLibrary>)lib newFunctionWithName:@(kernel.c_str())];
    if (!fn) MINF_FAIL("gpu: kernel %s not in metallib", kernel.c_str());
    NSError *err = nil;
    id<MTLComputePipelineState> p = [DEV newComputePipelineStateWithFunction:fn error:&err];
    if (!p) {
        if (must) MINF_FAIL("gpu: pipeline %s: %s", kernel.c_str(), err.localizedDescription.UTF8String);
        MINF_LOG("gpu: pipeline %s unavailable: %s", kernel.c_str(), err.localizedDescription.UTF8String);
        return nullptr;
    }
    return pipelines.emplace(kernel, keep(p)).first->second;
}

bool Gpu::has_pipeline(const std::string &kernel) {
    @autoreleasepool {
        return pipeline(kernel, false) != nullptr;
    }
}

void Gpu::check_budget(const char *who) const {
    if (allocated() > device.working_set)
        MINF_FAIL("%s: GPU memory %.2f GB exceeds the working set %.2f GB; lower --ctx or use a machine with more memory", who, allocated() / 1e9,
                 device.working_set / 1e9);
}

GpuBuf Gpu::alloc_buffer(uint64_t bytes) {
    @autoreleasepool {
        if (enc) MINF_FAIL("gpu: alloc_buffer called while encoding; allocate before begin()");
        id<MTLBuffer> b = [DEV newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!b) MINF_FAIL("gpu: cannot allocate %llu bytes", (unsigned long long)bytes);
        [RS addAllocation:b];
        residency_dirty = true;
        owned.push_back(keep(b));
        return {b.gpuAddress, (uint8_t *)b.contents, bytes};
    }
}

void Gpu::map_weights(const WeightFile &w, uint64_t window) {
    @autoreleasepool {
        if (enc) MINF_FAIL("gpu: map_weights called while encoding");
        const uint64_t page = (uint64_t)getpagesize();
        window = std::min<uint64_t>(window, DEV.maxBufferLength) / page * page;
        for (const auto &mf : w.files) {
            uint64_t mapped = (mf->size + page - 1) / page * page, largest = 0;
            std::vector<const Tensor *> ts;
            for (const Tensor &t : w.tensors)
                if (t.data >= mf->base && t.data < mf->base + mf->size) {
                    ts.push_back(&t);
                    largest = std::max(largest, t.bytes);
                }
            uint64_t stride = mapped <= window ? mapped : (window - std::min(window, largest + page)) / page * page;
            if (stride == 0) MINF_FAIL("gpu: window %llu too small for tensor of %llu bytes", (unsigned long long)window,
                                      (unsigned long long)largest);
            uint64_t n = mapped <= window ? 1 : (mapped - window + stride - 1) / stride + 1;
            std::vector<id<MTLBuffer>> bufs;
            for (uint64_t k = 0; k < n; k++) {
                uint64_t off = k * stride, len = std::min(window, mapped - off);
                id<MTLBuffer> b = [DEV newBufferWithBytesNoCopy:(void *)(mf->base + off)
                                                         length:len
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
                if (!b) MINF_FAIL("gpu: no-copy buffer failed for %s at %llu+%llu", mf->path.c_str(), (unsigned long long)off,
                                 (unsigned long long)len);
                [RS addAllocation:b];
                owned.push_back(keep(b));
                bufs.push_back(b);
            }
            for (const Tensor *t : ts) {
                uint64_t o = (uint64_t)(t->data - mf->base), k = std::min<uint64_t>(o / stride, n - 1);
                if (o + t->bytes > k * stride + bufs[k].length)
                    MINF_FAIL("gpu: tensor %s does not fit in window %llu", t->name.c_str(), (unsigned long long)k);
                tensor_addr[t] = bufs[k].gpuAddress + (o - k * stride);
            }
            residency_dirty = true;
            MINF_LOG("gpu: mapped %s as %llu no-copy buffer(s), %zu tensors", mf->path.c_str(), (unsigned long long)n, ts.size());
        }
    }
}

uint64_t Gpu::addr(const Tensor &t) const {
    auto it = tensor_addr.find(&t);
    if (it == tensor_addr.end()) MINF_FAIL("gpu: tensor %s is not mapped", t.name.c_str());
    return it->second;
}

void Gpu::begin() {
    @autoreleasepool {
        if (enc) MINF_FAIL("gpu: begin() called twice without end_and_wait()");
        if (residency_dirty) {
            [RS commit];
            residency_dirty = false;
        }
        consts_used = 0;
        [ALLOC reset];
        [CB beginCommandBufferWithAllocator:ALLOC];
        enc = keep([CB computeCommandEncoder]);
        [ENC setArgumentTable:TABLE];
    }
}

void Gpu::dispatch(const std::string &kernel, uint32_t groups_x, uint32_t groups_y, uint32_t threads,
                   std::initializer_list<uint64_t> addrs, const void *params, uint32_t params_bytes) {
    @autoreleasepool {
        if (!enc) MINF_FAIL("gpu: dispatch %s outside begin()/end_and_wait()", kernel.c_str());
        if (addrs.size() + (params_bytes ? 1 : 0) > kMaxBindings)
            MINF_FAIL("gpu: kernel %s uses %zu bindings, max %u", kernel.c_str(), addrs.size() + (params_bytes ? 1 : 0),
                     kMaxBindings);
        id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipeline(kernel, true);
        if (threads == 0 || threads > pso.maxTotalThreadsPerThreadgroup)
            MINF_FAIL("gpu: kernel %s: %u threads per group, pipeline max %lu", kernel.c_str(), threads,
                     (unsigned long)pso.maxTotalThreadsPerThreadgroup);
        uint32_t slot = 0;
        for (uint64_t a : addrs) [TABLE setAddress:a atIndex:slot++];
        if (params_bytes) {
            uint64_t off = (consts_used + 255) / 256 * 256;
            if (off + params_bytes > consts.bytes) MINF_FAIL("gpu: constant buffer full");
            memcpy(consts.cpu + off, params, params_bytes);
            [TABLE setAddress:consts.addr + off atIndex:slot++];
            consts_used = off + params_bytes;
        }
        [ENC setComputePipelineState:pso];
        [ENC dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
}

void Gpu::barrier() {
    @autoreleasepool {
        if (!enc) MINF_FAIL("gpu: barrier outside begin()/end_and_wait()");
        [ENC barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }
}

double Gpu::end_and_wait() {
    @autoreleasepool {
        if (!enc) MINF_FAIL("gpu: end_and_wait() without begin()");
        [ENC endEncoding];
        CFRelease(enc);
        enc = nullptr;
        [CB endCommandBuffer];
        MTL4CommitOptions *opts = [MTL4CommitOptions new];
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block NSError *gpu_err = nil;
        __block double gpu_time = 0;
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
          gpu_err = fb.error;
          gpu_time = fb.GPUEndTime - fb.GPUStartTime;
          dispatch_semaphore_signal(done);
        }];
        id<MTL4CommandBuffer> cbs[1] = {CB};
        [QUEUE commit:cbs count:1 options:opts];
        [QUEUE signalEvent:EVENT value:++event_value];
        if (![EVENT waitUntilSignaledValue:event_value timeoutMS:60000]) MINF_FAIL("gpu: command buffer timed out");
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) != 0)
            MINF_FAIL("gpu: commit feedback timed out");
        if (gpu_err) MINF_FAIL("gpu: command buffer failed: %s", gpu_err.localizedDescription.UTF8String);
        gpu_seconds += gpu_time;
        return gpu_time;
    }
}
