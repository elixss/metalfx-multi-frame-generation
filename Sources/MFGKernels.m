// MetalFX Multi Frame Generation. MIT License, see LICENSE.
#import "MFGKernels.h"

typedef struct {
    vector_float2 jitter, lastJitter;
    float phase;
    uint32_t ui;
} MFGResolve;

// A mode change or resize may release the current allocation before the GPU
// reaches a previously encoded pass. Keep the specific old resources, not the
// mutable kernel object, alive on queues that opt out of Metal retention.
static void keepUntilCompleted(id<MTLCommandBuffer> cb, id resources, id view) {
    if (cb.retainedReferences) return;
    [cb addCompletedHandler:^(__unused id<MTLCommandBuffer> done) {
        (void)resources;
        (void)view;
    }];
}

@interface MFGPair ()
@property(nonatomic, strong) id<MTLTexture> midpoint, clean, first, last;
@property(nonatomic, strong) id<MTLRenderPipelineState> pipeline;
@property(nonatomic) BOOL linearHDRToPQ;
@end

@implementation MFGPair
- (BOOL)draw:(id<MTLCommandBuffer>)cb target:(id<MTLTexture>)texture late:(BOOL)late {
    if (texture.width != _midpoint.width || texture.height != _midpoint.height ||
        texture.pixelFormat != _midpoint.pixelFormat || !(texture.usage & MTLTextureUsageRenderTarget)) return NO;
    keepUntilCompleted(cb,self,nil);
    if (late) {
        if (texture.framebufferOnly) return NO;
        id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
        if (!blit) return NO;
        [blit copyFromTexture:_last toTexture:texture];
        [blit endEncoding];
        return YES;
    }
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = texture;
    pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) return NO;
    enc.label = @"MFG restore HUD";
    [enc setRenderPipelineState:_pipeline];
    [enc setFragmentTexture:_first atIndex:0];
    [enc setFragmentTexture:_clean atIndex:1];
    [enc setFragmentTexture:_midpoint atIndex:2];
    [enc setFragmentTexture:_last atIndex:3];
    if (_linearHDRToPQ) {
        [enc setVertexTexture:_first atIndex:0];
        [enc setVertexTexture:_clean atIndex:1];
        [enc setVertexTexture:_midpoint atIndex:2];
    } else {
        uint32_t sdr = _midpoint.pixelFormat != MTLPixelFormatRGBA16Float;
        [enc setFragmentBytes:&sdr length:sizeof sdr atIndex:0];
    }
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    return YES;
}
@end

@implementation MFGKernels {
    id<MTLDevice> _device;
    id<MTLRenderPipelineState> _project, _projectDepth, _resolve, _composite, _hdrComposite;
    id<MTLBuffer> _owners;
    NSArray *_allocation;
    id<MTLTexture> _motion[2], _depth[2], _lateFrames[2];
    // The midpoint which the last resolve recorded in _clean and early alpha.
    __weak id<MTLTexture> _recorded;
    id<MTLTexture> _recordedRaw;
    id<MTLTexture> _clean, _rawEarly, _rawLate[2];
    id<MTLLibrary> _library;
    MTLPixelFormat _pairFormat;
    MFGResolve _params;
    unsigned _slot, _sample;
    id<MTLCounterSet> _timestamp;
    double _frequency;
}

- (instancetype)initWithDevice:(id<MTLDevice>)device source:(NSString *)source {
    if (!(self = [super init]) || !source) return nil;
    _device = device;
    _budget = 68<<20; // Fits an HDR pair at 1600x1200, 60.4 MiB plus padding.
    if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
        for (id<MTLCounterSet> set in device.counterSets)
            if ([set.name isEqual:MTLCommonCounterSetTimestamp]) _timestamp = set;
        _frequency = 1e9; // Resolved MTLCounterResultTimestamp is in nanoseconds.
    }
    NSError *error = nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.preprocessorMacros = @{@"MFG_SIMD_REDUCTIONS": @([device supportsFamily:MTLGPUFamilyApple7] ? 1 : 0)};
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
    _library = lib;
    if (lib) {
        MTLPixelFormat fields[] = {MTLPixelFormatRG16Float, MTLPixelFormatR16Float};
        _project = [self pipeline:@"project" formats:fields count:2 error:&error];
        _projectDepth = [self pipeline:@"projectDepth" formats:fields count:2 error:&error];
        // The most common output format. Others compile on their first configure.
        [self prepare:MTLPixelFormatRGBA8Unorm_sRGB raw:MTLPixelFormatRGBA8Unorm error:&error];
    }
    if (!_project || !_projectDepth || !_resolve || !_composite) {
        NSLog(@"[mfg] shader setup failed %@",error);
        return nil;
    }
    return self;
}

- (id<MTLRenderPipelineState>)pipeline:(NSString *)name formats:(const MTLPixelFormat *)formats
                                 count:(unsigned)count error:(NSError **)error {
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.label = name;
    pd.vertexFunction = [_library newFunctionWithName:[name isEqual:@"hdrComposite"] ? @"hdrTriangle" : @"triangle"];
    pd.fragmentFunction = [_library newFunctionWithName:name];
    for (unsigned i=0; i<count; ++i) pd.colorAttachments[i].pixelFormat = formats[i];
    return [_device newRenderPipelineStateWithDescriptor:pd error:error];
}

// Keep the pre-HUD reference at the precision of the output.
static MTLPixelFormat cleanFormat(MTLPixelFormat raw) {
    return raw == MTLPixelFormatRGBA16Float ? MTLPixelFormatRG16Float : MTLPixelFormatRG8Unorm;
}
- (BOOL)prepare:(MTLPixelFormat)format raw:(MTLPixelFormat)raw error:(NSError **)error {
    if (_pairFormat != format) {
        MTLPixelFormat pair[] = {format, format, cleanFormat(raw)};
        _resolve = [self pipeline:@"resolve" formats:pair count:3 error:error];
        _composite = [self pipeline:@"composite" formats:&raw count:1 error:error];
        _pairFormat = _resolve && _composite ? format : MTLPixelFormatInvalid;
    }
    return _pairFormat == format;
}

- (id<MTLTexture>)late { return _lateFrames[_slot]; }

- (void)releaseScratch {
    _allocation = nil;
    _owners = nil;
    _clean = _recordedRaw = _recorded = _rawEarly = _rawLate[0] = _rawLate[1] = nil;
    _early = _motion[0] = _motion[1] = _depth[0] = _depth[1] = _lateFrames[0] = _lateFrames[1] = nil;
    _bytes = 0;
    _params = (MFGResolve){0};
}

- (id<MTLTexture>)target:(MTLPixelFormat)format width:(NSUInteger)w height:(NSUInteger)h usage:(MTLTextureUsage)usage {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | usage;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> texture = [_device newTextureWithDescriptor:td];
    _bytes += texture.allocatedSize;
    return texture;
}

- (BOOL)configureWidth:(NSUInteger)w height:(NSUInteger)h output:(id<MTLTexture>)texture {
    NSUInteger x = texture.width, y = texture.height;
    MTLPixelFormat format = texture.pixelFormat, raw;
    if (format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatRGBA8Unorm_sRGB) raw = MTLPixelFormatRGBA8Unorm;
    else if (format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB) raw = MTLPixelFormatBGRA8Unorm;
    else if (format == MTLPixelFormatRGBA16Float) raw = format;
    else return NO;
    // Bytes per input pixel: 8 owners, 2x4 motion, 2x2 depth. Per output
    // pixel: 4 early, 2x4 late, 2 clean, or twice that for HDR. This is all
    // of it, HUD included.
    NSUInteger perPixel = raw == MTLPixelFormatRGBA16Float ? 28 : 14;
    if (!w || !h || !x || !y || w*h >= (1<<21) || w*h*20 + x*y*perPixel > _budget) return NO;
    if (_linearHDRToPQ && raw == MTLPixelFormatRGBA16Float && !_hdrComposite) {
        _hdrComposite = [self pipeline:@"hdrComposite" formats:&raw count:1 error:nil];
        if (!_hdrComposite) return NO;
    }
    if (_owners && _motion[0].width == w && _motion[0].height == h &&
        _early.width == x && _early.height == y && _early.pixelFormat == format) return YES;
    [self releaseScratch];
    BOOL ok = [self prepare:format raw:raw error:nil];
    // sRGB and UNorm views of each other need no PixelFormatView usage.
    _early = [self target:format width:x height:y usage:0];
    _clean = [self target:cleanFormat(raw) width:x height:y usage:0];
    _rawEarly = [_early newTextureViewWithPixelFormat:raw];
    ok = ok && _clean && _rawEarly;
    for (int i=0; i<2; ++i) {
        _motion[i] = [self target:MTLPixelFormatRG16Float width:w height:h usage:0];
        _depth[i] = [self target:MTLPixelFormatR16Float width:w height:h usage:0];
        // The first display pass patches late HUD pixels from its shader.
        _lateFrames[i] = [self target:format width:x height:y usage:MTLTextureUsageShaderWrite];
        _rawLate[i] = [_lateFrames[i] newTextureViewWithPixelFormat:raw];
        ok = ok && _motion[i] && _depth[i] && _rawLate[i];
    }
    _owners = [_device newBufferWithLength:8*w*h options:MTLResourceStorageModePrivate];
    _bytes += _owners.allocatedSize;
    if (ok && _owners) {
        _allocation = @[_owners, _motion[0], _motion[1], _depth[0], _depth[1], _early,
            _lateFrames[0], _lateFrames[1], _clean, _resolve, _project, _projectDepth];
        return YES;
    }
    [self releaseScratch];
    return NO;
}

// Sample 1 in 12 pairs. GPUStartTime on the surrounding command buffer
// includes other work and cannot be used to price either custom kernel.
- (id<MTLRenderCommandEncoder>)encoder:(id<MTLCommandBuffer>)cb targets:(NSArray<id<MTLTexture>> *)targets
                            projection:(BOOL)projection {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i=0; i<targets.count; ++i) {
        pass.colorAttachments[i].texture = targets[i];
        pass.colorAttachments[i].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[i].storeAction = MTLStoreActionStore;
    }
    if (!_timing || !_timestamp || !_frequency || _sample % 12) return [cb renderCommandEncoderWithDescriptor:pass];
    MTLCounterSampleBufferDescriptor *desc = [MTLCounterSampleBufferDescriptor new];
    desc.counterSet = _timestamp;
    desc.storageMode = MTLStorageModeShared;
    desc.sampleCount = 2;
    id<MTLCounterSampleBuffer> samples = [_device newCounterSampleBufferWithDescriptor:desc error:nil];
    if (!samples) return [cb renderCommandEncoderWithDescriptor:pass];
    // Leave the vertex stage out. It can run long before its fragments, while
    // the app's previous pass still occupies the fragment stage.
    pass.sampleBufferAttachments[0].sampleBuffer = samples;
    pass.sampleBufferAttachments[0].startOfVertexSampleIndex = MTLCounterDontSample;
    pass.sampleBufferAttachments[0].endOfVertexSampleIndex = MTLCounterDontSample;
    pass.sampleBufferAttachments[0].startOfFragmentSampleIndex = 0;
    pass.sampleBufferAttachments[0].endOfFragmentSampleIndex = 1;
    double frequency = _frequency;
    void (^record)(double,BOOL) = _timing;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        if (done.status != MTLCommandBufferStatusCompleted) return;
        NSData *data = [samples resolveCounterRange:NSMakeRange(0,2)];
        const MTLCounterResultTimestamp *t = data.bytes;
        if (data.length == 2*sizeof(*t) && t[1].timestamp > t[0].timestamp &&
            t[1].timestamp != MTLCounterErrorValue)
            record((t[1].timestamp - t[0].timestamp) / frequency, projection);
    }];
    return [cb renderCommandEncoderWithDescriptor:pass];
}

static void drawAll(id<MTLRenderCommandEncoder> enc) {
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

- (BOOL)project:(id<MTLCommandBuffer>)cb motion:(id<MTLTexture>)motion
          depth:(id<MTLTexture>)depth options:(MFGProjection)p {
    BOOL attachment = depth.pixelFormat == MTLPixelFormatDepth32Float ||
                      depth.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ||
                      depth.pixelFormat == MTLPixelFormatDepth16Unorm;
    if (!_owners || (!attachment && depth.pixelFormat != MTLPixelFormatR32Float &&
        depth.pixelFormat != MTLPixelFormatR16Float) ||
        (motion.pixelFormat != MTLPixelFormatRG16Float && motion.pixelFormat != MTLPixelFormatRG32Float &&
         motion.pixelFormat != MTLPixelFormatRGBA16Float && motion.pixelFormat != MTLPixelFormatRG16Snorm) ||
        motion.width < _motion[0].width || motion.height < _motion[0].height ||
        depth.width < _motion[0].width || depth.height < _motion[0].height) return NO;
    keepUntilCompleted(cb,_allocation,nil);
    id<MTLBlitCommandEncoder> blit = cb.blitCommandEncoder;
    if (!blit) return NO;
    [blit fillBuffer:_owners range:NSMakeRange(0,_owners.length) value:0];
    [blit endEncoding];
    ++_sample;
    unsigned slot = _slot^1;
    id<MTLRenderCommandEncoder> enc = [self encoder:cb targets:@[_motion[slot],_depth[slot]] projection:YES];
    if (!enc) return NO;
    _slot = slot;
    _params = (MFGResolve){p.jitter,_params.jitter,p.phase,0};
    vector_uint2 size = {(uint32_t)_motion[0].width,(uint32_t)_motion[0].height};
    enc.label = @"MFG project motion";
    [enc setRenderPipelineState:attachment ? _projectDepth : _project];
    [enc setFragmentTexture:motion atIndex:0];
    [enc setFragmentTexture:depth atIndex:1];
    [enc setFragmentBuffer:_owners offset:0 atIndex:0];
    [enc setFragmentBytes:&p length:sizeof p atIndex:1];
    [enc setFragmentBytes:&size length:sizeof size atIndex:2];
    drawAll(enc);
    return YES;
}

// Keep the exact slice and mip of the midpoint, without its sRGB decoding.
// An app may pass a 2D sRGB view into a one-slice UNorm array.
static id<MTLTexture> rawView(id<MTLTexture> mid) {
    id<MTLTexture> source = mid.parentTexture ?: mid;
    MTLPixelFormat format = source.pixelFormat;
    if (source.textureType == MTLTextureType2DArray && source.arrayLength == 1 &&
        ((format == MTLPixelFormatRGBA8Unorm && mid.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB) ||
         (format == MTLPixelFormatBGRA8Unorm && mid.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB)))
        source = [mid newTextureViewWithPixelFormat:format];
    if (source.textureType == MTLTextureType2DArray && source.arrayLength == 1 &&
        format == MTLPixelFormatRGBA16Float && mid.pixelFormat == format) source = mid;
    if ((format != MTLPixelFormatRGBA8Unorm && format != MTLPixelFormatBGRA8Unorm && format != MTLPixelFormatRGBA16Float) ||
        source.mipmapLevelCount != 1 || source.textureType != MTLTextureType2D ||
        (source.usage && !(source.usage & MTLTextureUsageShaderRead))) return nil;
    return source;
}

- (BOOL)resolve:(id<MTLCommandBuffer>)cb previous:(id<MTLTexture>)old
        current:(id<MTLTexture>)now midpoint:(id<MTLTexture>)mid ui:(id<MTLTexture>)ui {
    _recorded = _recordedRaw = nil;
    if (!_owners || !old || !now || !mid || mid.width != _early.width || mid.height != _early.height) return NO;
    id<MTLTexture> raw = rawView(mid);
    keepUntilCompleted(cb,_allocation,raw);
    id<MTLRenderCommandEncoder> enc = [self encoder:cb targets:@[_early,self.late,_clean] projection:NO];
    if (!enc) return NO;
    enc.label = @"MFG reconstruct pair";
    _params.ui = ui != nil;
    id<MTLTexture> inputs[] = {old,now,mid,raw ?: mid,ui ?: now,
        _motion[_slot],_depth[_slot],_motion[_slot^1],_depth[_slot^1]};
    [enc setRenderPipelineState:_resolve];
    [enc setFragmentTextures:inputs withRange:NSMakeRange(0,9)];
    [enc setFragmentBuffer:_owners offset:0 atIndex:0];
    [enc setFragmentBytes:&_params length:sizeof _params atIndex:1];
    drawAll(enc);
    _recorded = raw ? mid : nil;
    _recordedRaw = raw;
    return YES;
}
@end

@implementation MFGKernels (Presentation)
// The resolve pass has already recorded the clean midpoint.
- (MFGPair *)snapshot:(id<MTLCommandBuffer>)cb midpoint:(id<MTLTexture>)mid {
    // Reuse the exact view passed to the fragment shader. In the
    // array-backed case, constructing it twice creates a Metal object per pair.
    id<MTLTexture> source = _recordedRaw;
    if (!cb || !mid || _recorded != mid || !source || source.pixelFormat != _rawEarly.pixelFormat) return nil;
    MFGPair *pair = [MFGPair new];
    pair.linearHDRToPQ = _linearHDRToPQ && !_params.ui && source.pixelFormat == MTLPixelFormatRGBA16Float;
    pair.pipeline = pair.linearHDRToPQ ? _hdrComposite : _composite;
    if (!pair.pipeline) return nil;
    pair.midpoint = source;
    pair.clean = _clean;
    pair.first = _rawEarly;
    pair.last = _rawLate[_slot];
    return pair;
}
@end
