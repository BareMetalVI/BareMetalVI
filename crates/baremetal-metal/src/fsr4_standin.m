// A stand-in for the player's runtime in the tests: the same functions and the same way in (it answers
// MetalFX's temporal scaler inside the process), with a plain bilinear filter in place of a model.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <objc/runtime.h>
#include <string.h>

static BOOL ours;
static IMP make, encode;
static id<MTLComputePipelineState> filter;

static void encode_ours(id<MTLFXTemporalScaler> self, SEL sel, id<MTLCommandBuffer> cb) {
    if (!ours) { ((void (*)(id, SEL, id))encode)(self, sel, cb); return; }
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:filter];
    [e setTexture:self.colorTexture atIndex:0];
    [e setTexture:self.outputTexture atIndex:1];
    [e dispatchThreads:MTLSizeMake(self.outputTexture.width, self.outputTexture.height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
}

static id make_ours(id self, SEL sel, id<MTLDevice> dev) {
    id scaler = ((id (*)(id, SEL, id))make)(self, sel, dev);
    static dispatch_once_t once;
    if (scaler) dispatch_once(&once, ^{
        NSString *source = @"#include <metal_stdlib>\nusing namespace metal;\n"
            "kernel void f(texture2d<half> c [[texture(0)]], texture2d<half, access::write> o [[texture(1)]],\n"
            "uint2 at [[thread_position_in_grid]]) { constexpr sampler s(filter::linear);\n"
            "o.write(c.sample(s, (float2(at) + 0.5) / float2(o.get_width(), o.get_height())), at); }";
        id<MTLLibrary> library = [dev newLibraryWithSource:source options:nil error:nil];
        filter = [dev newComputePipelineStateWithFunction:[library newFunctionWithName:@"f"] error:nil];
        Method m = class_getInstanceMethod(object_getClass(scaler), @selector(encodeToCommandBuffer:));
        encode = method_setImplementation(m, (IMP)encode_ours);
    });
    return scaler;
}

__attribute__((constructor)) static void start(void) {
    Method m = class_getInstanceMethod([MTLFXTemporalScalerDescriptor class], @selector(newTemporalScalerWithDevice:));
    make = method_setImplementation(m, (IMP)make_ours);
}

static int select_model(const void *context, const char *name) {
    if (strcmp(name, "system") && strcmp(name, "mfx.amd.fsr.4.1.2")) return 0;
#ifndef DECLINES
    ours = strcmp(name, "system") != 0;
#endif
    return 1;
}

__attribute__((visibility("default"))) const void *mfxswitch_get_api(uint32_t version) {
    static struct { uint32_t size, version; const void *count, *at; int (*select)(const void *, const char *); const void *mask; }
        api = { sizeof api, 1, 0, 0, select_model, 0 };
    return version == 1 ? &api : 0;
}
