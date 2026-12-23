// Complete example: renders few real frames and fills the display with MetalFX
// and MFGKernels. Keys 1 to 4 select the factor, Q quits.
// "demo --check" renders without a window and compares every generated frame
// with the analytically rendered truth at the same point in time.
#import <AppKit/AppKit.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#import "../Sources/MFGKernels.h"

typedef struct { vector_float2 size; float time, step; } Scene;
static const MTLPixelFormat Format = MTLPixelFormatBGRA8Unorm;

@interface Generator : NSObject
@property(nonatomic, readonly) id<MTLDevice> device;
@property(nonatomic, readonly) id<MTLCommandQueue> queue;
@property(nonatomic, readonly) MFGPair *pair;
@property(nonatomic, readonly) id<MTLTexture> midpoint, real;
@end
@implementation Generator {
    int _w, _h;
    MFGKernels *_kernels;
    id<MTLFXFrameInterpolator> _fx;
    id<MTLTexture> _color[2], _depth, _motion;
    id<MTLRenderPipelineState> _drawColor, _drawGuides, _drawHUD;
    unsigned _frames;
}
- (id<MTLTexture>)texture:(MTLPixelFormat)format width:(int)w height:(int)h usage:(MTLTextureUsage)usage {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.usage = usage | MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    d.storageMode = MTLStorageModePrivate;
    return [_device newTextureWithDescriptor:d];
}
- (instancetype)initWithWidth:(int)w height:(int)h {
    self = [super init];
    _w = w; _h = h;
    _device = MTLCreateSystemDefaultDevice();
    if (![MTLFXFrameInterpolatorDescriptor supportsDevice:_device]) {
        fprintf(stderr,"MetalFX frame interpolation is not available on this GPU\n");
        return nil;
    }
    _queue = [_device newCommandQueue];
    NSError *error = nil;
    NSString *(^read)(NSString *) = ^(NSString *path) {
        return [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:nil];
    };
    _kernels = [[MFGKernels alloc] initWithDevice:_device source:read(@"Sources/MFG.metal")];
    _kernels.budget = MAX(_kernels.budget,(NSUInteger)w*h*19);
    id<MTLLibrary> library = [_device newLibraryWithSource:read(@"Demo/Scene.metal") ?: @"" options:nil error:&error];
    id<MTLRenderPipelineState> (^pipeline)(NSString *,MTLPixelFormat,MTLPixelFormat) = ^(NSString *name, MTLPixelFormat a, MTLPixelFormat b) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [library newFunctionWithName:@"fullscreen"];
        d.fragmentFunction = [library newFunctionWithName:name];
        d.colorAttachments[0].pixelFormat = a;
        d.colorAttachments[1].pixelFormat = b;
        return [self->_device newRenderPipelineStateWithDescriptor:d error:nil];
    };
    _drawColor = pipeline(@"color",Format,MTLPixelFormatInvalid);
    _drawGuides = pipeline(@"guides",MTLPixelFormatR32Float,MTLPixelFormatRG16Float);
    _drawHUD = pipeline(@"hud",Format,MTLPixelFormatInvalid);

    MTLFXFrameInterpolatorDescriptor *d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = d.outputTextureFormat = Format;
    d.depthTextureFormat = MTLPixelFormatR32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    d.inputWidth = w/2; d.inputHeight = h/2;
    d.outputWidth = w; d.outputHeight = h;
    _fx = [d newFrameInterpolatorWithDevice:_device];
    if (!_fx || !_kernels || !_drawColor || !_drawGuides || !_drawHUD) {
        fprintf(stderr,"Setup failed: %s\n",error.localizedDescription.UTF8String ?: "run it from the repository root");
        return nil;
    }
    for (int i=0; i<2; ++i) _color[i] = [self texture:Format width:w height:h usage:_fx.colorTextureUsage];
    _depth = [self texture:MTLPixelFormatR32Float width:w/2 height:h/2 usage:_fx.depthTextureUsage];
    _motion = [self texture:MTLPixelFormatRG16Float width:w/2 height:h/2 usage:_fx.motionTextureUsage];
    _midpoint = [self texture:Format width:w height:h usage:_fx.outputTextureUsage];
    _fx.depthTexture = _depth;
    _fx.motionTexture = _motion;
    _fx.outputTexture = _midpoint;
    _fx.motionVectorScaleX = _fx.motionVectorScaleY = 1;
    _fx.depthReversed = YES;
    _fx.nearPlane = .1; _fx.farPlane = 100; _fx.fieldOfView = 60; _fx.aspectRatio = (float)w/h;
    return [_kernels configureWidth:w/2 height:h/2 output:_midpoint] ? self : nil;
}
- (void)draw:(id<MTLRenderPipelineState>)pipeline to:(id<MTLTexture>)a and:(id<MTLTexture>)b
       bytes:(const void *)bytes length:(size_t)length load:(BOOL)load buffer:(id<MTLCommandBuffer>)cb {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = a;
    pass.colorAttachments[1].texture = b;
    pass.colorAttachments[0].loadAction = load ? MTLLoadActionLoad : MTLLoadActionDontCare;
    pass.colorAttachments[0].storeAction = pass.colorAttachments[1].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
    [enc setRenderPipelineState:pipeline];
    [enc setFragmentBytes:bytes length:length atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}
- (void)drawHUD:(unsigned)factor on:(id<MTLTexture>)texture buffer:(id<MTLCommandBuffer>)cb {
    [self draw:_drawHUD to:texture and:nil bytes:&factor length:sizeof factor load:YES buffer:cb];
}
- (void)drawTruth:(id<MTLTexture>)texture time:(double)time buffer:(id<MTLCommandBuffer>)cb {
    Scene s = {{_w,_h},time,0};
    [self draw:_drawColor to:texture and:nil bytes:&s length:sizeof s load:NO buffer:cb];
}
// One real frame, and the generated ones between it and the previous frame.
- (void)renderAt:(double)time step:(double)step factor:(unsigned)factor {
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    Scene s = {{_w,_h},time,step};
    id<MTLTexture> now = _color[_frames&1], old = _color[~_frames&1];
    [self draw:_drawColor to:now and:nil bytes:&s length:sizeof s load:NO buffer:cb];
    [self draw:_drawGuides to:_depth and:_motion bytes:&s length:sizeof s load:NO buffer:cb];

    // 1. MetalFX creates the frame in the middle.
    _fx.colorTexture = now;
    _fx.prevColorTexture = old;
    _fx.deltaTime = step;
    _fx.shouldResetHistory = _frames == 0;
    [_fx encodeToCommandBuffer:cb];

    // 2. MFG adds the frames before and after it.
    _pair = nil;
    MFGProjection p = {{1,1},{0,0},factor == 4 ? .25f : 1/3.f,1};
    if ([_kernels project:cb motion:_motion depth:_depth options:p] && _frames && factor > 2 &&
        [_kernels resolve:cb previous:old current:now midpoint:_midpoint ui:nil])
        _pair = [_kernels snapshot:cb midpoint:_midpoint];

    // 3. The HUD comes last. MFG finds its pixels and keeps them in place.
    [self drawHUD:factor on:_midpoint buffer:cb];
    [cb commit];
    _real = now;
    ++_frames;
}
// index counts the frames of a pair: 0 up to factor-2 are generated, then the real one.
- (void)show:(unsigned)index of:(unsigned)factor on:(id<MTLTexture>)target buffer:(id<MTLCommandBuffer>)cb {
    BOOL real = index == factor-1;
    if (!real && factor > 2 && !(factor == 4 && index == 1) &&
        [_pair draw:cb target:target late:index == factor-2]) return;
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:real || _frames < 2 ? _real : _midpoint toTexture:target];
    [blit endEncoding];
    if (real || _frames < 2) [self drawHUD:factor on:target buffer:cb];
}
@end

static int check(void) {
    enum { W = 1280, H = 720 };
    Generator *g = [[Generator alloc] initWithWidth:W height:H];
    if (!g) return 1;
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:Format width:W height:H mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> image[3];
    uint8_t *data[3];
    for (int i=0; i<3; ++i) { image[i] = [g.device newTextureWithDescriptor:d]; data[i] = malloc(W*H*4); }
    const double step = 1/30.;
    int result = 0;
    for (unsigned factor=2; factor<=4; ++factor) {
        g = [[Generator alloc] initWithWidth:W height:H];
        double error = 0, held = 0;
        int count = 0, hudErrors = 0;
        for (int n=0; n<24; ++n) {
            double t = 1+n*step;
            [g renderAt:t step:step factor:factor];
            if (n < 2) continue;
            for (unsigned i=0; i<factor-1; ++i) {
                id<MTLCommandBuffer> cb = [g.queue commandBuffer];
                [g show:i of:factor on:image[0] buffer:cb];
                [g drawTruth:image[1] time:t-step*(1-(i+1.)/factor) buffer:cb];
                [g drawHUD:factor on:image[1] buffer:cb];
                [g drawTruth:image[2] time:t-step buffer:cb];
                [cb commit];
                [cb waitUntilCompleted];
                for (int k=0; k<3; ++k) [image[k] getBytes:data[k] bytesPerRow:W*4 fromRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0];
                for (int y=0; y<H; ++y) for (int x=0; x<W; ++x) for (int c=0; c<3; ++c) {
                    int j = (y*W+x)*4+c;
                    BOOL onHUD = y>=24 && y<68 && x>=24 && x<200 && (x-24)%44<=34;
                    if (onHUD) { hudErrors += data[0][j] != data[1][j]; continue; }
                    error += abs(data[0][j]-data[1][j]);
                    held += abs(data[2][j]-data[1][j]);
                }
                ++count;
            }
        }
        double pixels = (double)count*W*H*3;
        printf("%ux: %d generated frames, mean error %.2f of 255, repeating the last frame %.2f, HUD errors %d\n",
               factor,count,error/pixels,held/pixels,hudErrors);
        if (error > held*.5 || hudErrors) result = 1;
    }
    puts(result ? "FAIL" : "PASS");
    return result;
}

@interface View : NSView @end
@implementation View {
    CAMetalLayer *_layer;
    CADisplayLink *_link;
    Generator *_generator;
    unsigned _factor, _tick;
    double _time;
}
- (void)start {
    CGSize z = [self convertSizeToBacking:self.bounds.size];
    int w = (int)z.width & ~1, h = (int)z.height & ~1;
    _generator = [[Generator alloc] initWithWidth:w height:h];
    if (!_generator) exit(1);
    _layer = [CAMetalLayer layer];
    _layer.device = _generator.device;
    _layer.pixelFormat = Format;
    _layer.framebufferOnly = NO; // The late frame is a plain copy.
    _layer.drawableSize = CGSizeMake(w,h);
    self.layer = _layer;
    self.wantsLayer = YES;
    _factor = 4;
    _link = [self displayLinkWithTarget:self selector:@selector(tick:)];
    [_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
}
// A real frame takes four refreshes, or three at 3x. An app with a changing
// frame rate needs a pacer such as MFGPacer.h instead of this fixed pattern.
- (void)tick:(CADisplayLink *)link {
    unsigned refreshes = _factor == 3 ? 3 : 4, slot = _tick++ % refreshes;
    double refresh = link.targetTimestamp-link.timestamp;
    if (slot == 0) {
        double step = refresh*refreshes;
        [_generator renderAt:_time += step step:step factor:_factor];
        self.window.title = [NSString stringWithFormat:@"%u×: %.0f rendered, %.0f displayed FPS (keys 1–4)",
            _factor,1/step,_factor/step];
    }
    unsigned index = slot*_factor/refreshes;
    if (slot && index == (slot-1)*_factor/refreshes) return; // Nothing new.
    id<CAMetalDrawable> drawable = [_layer nextDrawable];
    if (!drawable) return;
    id<MTLCommandBuffer> cb = [_generator.queue commandBuffer];
    [_generator show:index of:_factor on:drawable.texture buffer:cb];
    [cb presentDrawable:drawable];
    [cb commit];
}
- (BOOL)acceptsFirstResponder { return YES; }
- (void)keyDown:(NSEvent *)event {
    unichar key = [event.characters characterAtIndex:0];
    if (key >= '1' && key <= '4') { _factor = key-'0'; _tick = 0; }
    else if (key == 'q') [NSApp terminate:nil];
}
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc > 1 && !strcmp(argv[1],"--check")) return check();
        NSApplication *app = NSApplication.sharedApplication;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,960,540)
            styleMask:NSWindowStyleMaskTitled|NSWindowStyleMaskClosable backing:NSBackingStoreBuffered defer:NO];
        View *view = [[View alloc] initWithFrame:NSMakeRect(0,0,960,540)];
        window.contentView = view;
        [window center];
        [window makeKeyAndOrderFront:nil];
        [window makeFirstResponder:view];
        [view start];
        [NSNotificationCenter.defaultCenter addObserverForName:NSWindowWillCloseNotification object:window queue:nil
            usingBlock:^(__unused NSNotification *n) { [app terminate:nil]; }];
        [app activate];
        [app run];
    }
    return 0;
}
