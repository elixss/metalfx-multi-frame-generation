// MetalFX Multi Frame Generation. MIT License, see LICENSE.
#pragma once
#import <Metal/Metal.h>
#import <simd/simd.h>

typedef struct {
    // scale converts a motion texel to input pixels. It must point from the
    // current position to the previous one, like MetalFX expects it.
    vector_float2 scale;
    vector_float2 jitter; // Subpixel jitter of this frame in input pixels.
    float phase;          // 1/3 for 3x, 1/4 for 4x.
    uint32_t reversed;    // 1 if depth 1 is near.
} MFGProjection;

@interface MFGKernels : NSObject
@property(nonatomic, readonly) NSUInteger bytes;
// Largest estimated scratch set that configure accepts, 68 MiB by default.
// Per input pixel 20 bytes, per output pixel 14 (SDR) or 28 (HDR).
@property(nonatomic) NSUInteger budget;
// Off by default. Enable only if the app converts a linear BT.709 midpoint to
// HDR10 PQ after resolve. Applies to RGBA16Float pairs without a separate UI
// layer. Set it before configure.
@property(nonatomic) BOOL linearHDRToPQ;
@property(nonatomic, copy) void (^timing)(double seconds, BOOL projection);
@property(nonatomic, readonly) id<MTLTexture> early;
@property(nonatomic, readonly) id<MTLTexture> late;
- (instancetype)initWithDevice:(id<MTLDevice>)device source:(NSString *)source;
- (void)releaseScratch;
// Input size and the MetalFX output. Allocates on a change, NO if unsupported.
- (BOOL)configureWidth:(NSUInteger)w height:(NSUInteger)h output:(id<MTLTexture>)texture;
// Encode once per rendered frame, also while no pair is shown. The previous
// call supplies the history that resolve needs.
- (BOOL)project:(id<MTLCommandBuffer>)cb motion:(id<MTLTexture>)motion
          depth:(id<MTLTexture>)depth options:(MFGProjection)options;
// Also records the midpoint. Encode it after MetalFX, and before
// the app draws its HUD on the midpoint. ui may be nil.
- (BOOL)resolve:(id<MTLCommandBuffer>)cb previous:(id<MTLTexture>)old
        current:(id<MTLTexture>)now midpoint:(id<MTLTexture>)mid ui:(id<MTLTexture>)ui;
@end

// The generated frames of one pair. Present early, then midpoint (4x only),
// then late, then the real frame. Draw early first, it finishes late's HUD.
@interface MFGPair : NSObject
@property(nonatomic, readonly) id<MTLTexture> midpoint;
- (BOOL)draw:(id<MTLCommandBuffer>)cb target:(id<MTLTexture>)texture late:(BOOL)late;
@end

@interface MFGKernels (Presentation)
// Encodes nothing: mid must be the midpoint passed to the latest resolve.
- (MFGPair *)snapshot:(id<MTLCommandBuffer>)cb midpoint:(id<MTLTexture>)mid;
@end
