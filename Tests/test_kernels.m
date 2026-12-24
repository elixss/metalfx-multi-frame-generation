// Device-independent MetalFX comparison. All images are generated.
#import <Foundation/Foundation.h>
#import <MetalFX/MetalFX.h>
#import "../Sources/MFGKernels.h"
#import "../Sources/MFGPacer.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); exit(1); } } while(0)
static int W=1600, H=1200, IW, IH, hudY; // test_framegen [width height]
typedef struct { uint8_t r,g,b,a; } Pixel;
typedef struct { __fp16 x,y; } Motion;
static Pixel *pixels, *presented, *hud;
static float *depth;
static Motion *motion;

static Pixel scene(int x, int y, float t, float *z, Motion *v) {
    // Layered pan with a moving box and a thin foreground post.
    int u = x - lroundf(36*t), a = x + lroundf(24*t), b = x + lroundf(12*t);
    if (a >= 774 && a < 780 && y >= 64 && y < H-34) {
        *z=.9f; *v=(Motion){24,0}; return (Pixel){250,208,59,255};
    }
    // Independent diagonal motion, subpixel displacement and a sloped
    // silhouette. It crosses both the post and the rear box.
    float dx=x-925.f+32.5f*t, dy=y-280.f-16.5f*t;
    if (fabsf(dx)+fabsf(dy)*1.6f < 212.f) {
        *z=.74f; *v=(Motion){32.5f,-16.5f};
        return (Pixel){45,175+((int)floorf(dx)&63),75+((int)floorf(dy)&63),255};
    }
    if (u >= 240 && u < 630 && y >= 300 && y < 840) {
        *z=.5f; *v=(Motion){-36,0}; return (Pixel){205,20+(u&63),64+(y&63),255};
    }
    *z=.1f; *v=(Motion){12,0};
    return (Pixel){30+(b&63),100+((b+y)&63),190+((b/16+y/16)&1)*48,255};
}

static id<MTLTexture> tex(id<MTLDevice> d, MTLPixelFormat format, BOOL priv) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
    if(format==MTLPixelFormatRG16Float || format==MTLPixelFormatR32Float) {td.width=IW; td.height=IH;}
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    td.storageMode = priv ? MTLStorageModePrivate : MTLStorageModeShared;
    id<MTLTexture> t = [d newTextureWithDescriptor:td];
    CHECK(t); return t;
}
static void finish(id<MTLCommandBuffer> cb) {
    [cb commit]; [cb waitUntilCompleted];
    if (cb.error) NSLog(@"%@",cb.error);
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
}

typedef struct { double error, edge, held, gpu; int n, edges, hudErrors, samples; } Metric;
static void measure(id<MTLCommandQueue> queue,id<MTLTexture> image,id<MTLTexture> readback,float t,Metric *m) {
    id<MTLCommandBuffer> cb = queue.commandBuffer;
    id<MTLBlitCommandEncoder> bl = cb.blitCommandEncoder;
    [bl copyFromTexture:image toTexture:readback]; [bl endEncoding]; finish(cb);
    [readback getBytes:presented bytesPerRow:4*W fromRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0];
    Metric *rows = calloc(H,sizeof *rows);
    dispatch_apply(H-16,DISPATCH_APPLY_AUTO,^(size_t row) {
    int y = (int)row+8;
    Metric *m = rows+y; // Integer-valued sums, so the order cannot matter.
    for (int x=8;x<W-8;x++) {
        int i = y*W+x;
        float z,z1,z2; Motion v;
        Pixel truth = scene(x,y,t,&z,&v), actual = presented[i], held = pixels[i];
        if (hud[i].a) { if (memcmp(&actual,&hud[i],3)) m->hudErrors++; continue; }
        scene(x-3,y,t,&z1,&v); scene(x+3,y,t,&z2,&v);
        int e = abs(actual.r-truth.r)+abs(actual.g-truth.g)+abs(actual.b-truth.b);
        m->error += e;
        m->held += abs(held.r-truth.r)+abs(held.g-truth.g)+abs(held.b-truth.b);
        m->n++;
        if (z1!=z2 || z1!=z) { m->edge += e; m->edges++; }
    }});
    for (int y=8;y<H-8;y++) {
        m->error+=rows[y].error; m->edge+=rows[y].edge; m->held+=rows[y].held;
        m->n+=rows[y].n; m->edges+=rows[y].edges; m->hudErrors+=rows[y].hudErrors;
    }
    free(rows);
}

static void cadenceTests(void) {
    CHECK(MFGHold(2,4,120,1./30,0)==0);
    CHECK(MFGHold(2,4,120,1./20,0)>1./120);
    CHECK(MFGHold(3,4,120,1./20,0)==0);
    CHECK(MFGHold(2,4,120,1./20,.020)==0);
    CHECK(MFGHold(4,4,120,1./15,0)==0);
    CHECK(MFGSpacing(2,120,.025,.060)==0);
    CHECK(MFGSpacing(4,120,.025,.090)>4./120);
    CHECK(MFGSpacing(3,120,.025,.035)<3./120);
    CHECK(MFGSpacing(4,60,.030,.110)==0);
    CHECK(MFGSpacing(5,120,.036,.088)<.030);
    for (int fps=30;fps<=60;fps+=2) {
        MFGPacer pacer={0};
        int total=0;
        for(int i=0;i<600;++i) {
            int k=MFGFactor(&pacer,5,120,1./fps,.028,.002);
            CHECK(k>=2 && k<=4);
            if(i>=100) total+=k;
        }
        CHECK(fabs(total/500.-120./fps)<.056);
        CHECK(MFGFactor(&pacer,4,120,.033,.100,.008)==4);
        CHECK(MFGFactor(&pacer,5,120,.025,.11,.050)==2);
        CHECK(MFGFactor(&pacer,4,120,.250,.014,0)==2);
        CHECK(MFGFactor(&pacer,4,120,.025,.014,0)==4);
        CHECK(MFGFactor(&pacer,3,120,.025,.014,0)==3);
    }
}

// Cover a one-slice array, sRGB MetalFX view, later UNorm HUD
// write and UNorm drawable. The overlay must be in the same place for
// both phases, even if those pixels came from moving foreground objects.
static void postHUD(id<MTLDevice> d,id<MTLCommandQueue> q,MFGKernels *k,id<MTLFXFrameInterpolator> fx) {
    MTLTextureDescriptor *td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
        width:W height:H mipmapped:NO];
    td.textureType=MTLTextureType2DArray;
    td.storageMode=MTLStorageModePrivate;
    td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget;
    id<MTLTexture> root=[d newTextureWithDescriptor:td];
    id<MTLTexture> mid=[root newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
        textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    CHECK(mid && [k configureWidth:IW height:IH output:mid]);
    id<MTLTexture> raw=[mid newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
    id<MTLTexture> target=tex(d,MTLPixelFormatRGBA8Unorm,NO);
    id<MTLTexture> patch=tex(d,MTLPixelFormatRGBA8Unorm,NO);
    MTLRegion r=MTLRegionMake2D(0,0,W,H);
    [patch replaceRegion:r mipmapLevel:0 withBytes:hud bytesPerRow:4*W];
    // A strip which differs from the clean midpoint by one step of one channel.
    enum { TX=700, TW=96, TH=24 };
    const int TY=MIN(640,H-42);
    Pixel faint[TW*TH];
    id<MTLTexture> strip=tex(d,MTLPixelFormatRGBA8Unorm,NO);
    MTLRegion tr=MTLRegionMake2D(0,0,TW,TH);
    [fx.colorTexture getBytes:faint bytesPerRow:4*TW fromRegion:MTLRegionMake2D(TX,TY,TW,TH) mipmapLevel:0];
    for (int i=0;i<TW*TH;i++) ((uint8_t *)&faint[i])[i%3]^=1;
    [strip replaceRegion:tr mipmapLevel:0 withBytes:faint bytesPerRow:4*TW];
    MFGProjection p={{1,1},{.25f,-.2f},.25f,1};
    id<MTLCommandBuffer> cb=q.commandBuffer;
    id<MTLBlitCommandEncoder> bl=cb.blitCommandEncoder;
    [bl copyFromTexture:fx.colorTexture toTexture:raw]; [bl endEncoding];
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k resolve:cb previous:fx.prevColorTexture current:fx.colorTexture midpoint:mid ui:nil]);
    MFGPair *frames=[k snapshot:cb midpoint:mid];
    CHECK(frames && k.bytes < k.budget+(4u<<20));
    bl=cb.blitCommandEncoder;
    [bl copyFromTexture:patch sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(568,hudY,0)
        sourceSize:MTLSizeMake(380,108,1) toTexture:raw destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(568,hudY,0)];
    [bl copyFromTexture:strip sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
        sourceSize:MTLSizeMake(TW,TH,1) toTexture:raw destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(TX,TY,0)];
    [bl endEncoding]; finish(cb);
    for(int i=0;i<2;++i) {
        cb=q.commandBuffer;
        CHECK([frames draw:cb target:target late:i!=0]); finish(cb);
        [target getBytes:presented bytesPerRow:W*4 fromRegion:r mipmapLevel:0];
        for(int y=hudY;y<hudY+108;y++)for(int x=568;x<948;x++)CHECK(!memcmp(&presented[y*W+x],&hud[y*W+x],3));
        CHECK(presented[500*W+500].r != 0);
        for(int j=0;j<TW*TH;j++) CHECK(!memcmp(&presented[(TY+j/TW)*W+TX+j%TW],&faint[j],3));
        // Early alpha carries reference data and must never reach the display.
        for(int j=0;j<W*H;j++) CHECK(presented[j].a==255 ||
            (j%W>=568 && j%W<948 && j/W>=hudY && j/W<hudY+108)); // The patch has its own alpha.
    }
    printf("Post-MetalFX UI verified, %.2f MiB scratch including HUD\n",k.bytes/1048576.);
    CHECK(![k snapshot:q.commandBuffer midpoint:fx.outputTexture]); // Not the recorded midpoint.
    CHECK(![k configureWidth:4096 height:4096 output:mid]);
    // With no valid vector at (120,120), the midpoint already contains
    // this 50% green overlay. The linear green value must remain 128/255.
    Pixel bg={0,0,0,255}, overlay={0,128,0,128};
    MTLRegion pixel=MTLRegionMake2D(120,120,1,1);
    [fx.colorTexture replaceRegion:pixel mipmapLevel:0 withBytes:&bg bytesPerRow:4];
    [fx.uiTexture replaceRegion:pixel mipmapLevel:0 withBytes:&overlay bytesPerRow:4];
    [patch replaceRegion:pixel mipmapLevel:0 withBytes:&overlay bytesPerRow:4];
    for (int i=0;i<IW*IH;i++) motion[i]=(Motion){4096,4096};
    [fx.motionTexture replaceRegion:MTLRegionMake2D(0,0,IW,IH) mipmapLevel:0 withBytes:motion bytesPerRow:4*IW];
    cb=q.commandBuffer;
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k resolve:cb previous:fx.prevColorTexture current:fx.colorTexture midpoint:patch ui:fx.uiTexture]);
    bl=cb.blitCommandEncoder;
    [bl copyFromTexture:[k.early newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm] toTexture:target];
    [bl endEncoding]; finish(cb);
    Pixel value;
    [target getBytes:&value bytesPerRow:4 fromRegion:pixel mipmapLevel:0];
    CHECK(abs(value.g-188)<=1); // 128 linear encoded in the sRGB output view.
    [k releaseScratch];
    CHECK(!k.early && !k.late && !k.bytes);
    CHECK([k configureWidth:IW height:IH output:mid]);
    // Simulate an immediate 4x -> Off transition while a buffer using
    // unretained references has not yet been submitted. No GPU wait before
    // releaseScratch is permitted in the real switch path.
    MTLCommandBufferDescriptor *options=[MTLCommandBufferDescriptor new];
    options.retainedReferences=NO;
    id<MTLCommandBuffer> pending=[q commandBufferWithDescriptor:options];
    __weak id<MTLTexture> previousEarly=k.early;
    @autoreleasepool {
        CHECK([k project:pending motion:fx.motionTexture depth:fx.depthTexture options:p]);
        CHECK([k project:pending motion:fx.motionTexture depth:fx.depthTexture options:p]);
        CHECK([k resolve:pending previous:fx.prevColorTexture current:fx.colorTexture midpoint:mid ui:nil]);
        MFGPair *pair=[k snapshot:pending midpoint:mid];
        CHECK([pair draw:pending target:target late:NO]);
        CHECK([pair draw:pending target:target late:YES]);
        [k releaseScratch];
    }
    CHECK(previousEarly && !k.early && !k.bytes);
    finish(pending);
    CHECK([k configureWidth:IW height:IH output:mid]);
    printf("In-flight mode change verified\n");
}

// A 16-pixel pan should advance four pixels per presentation at 4x.
// Add deterministic one-step dither after resolve, along with a fixed HUD line.
static Pixel panPixel(int x) {
    uint8_t c=40+((x&31)*5);
    return (Pixel){c,240-c,30+c,255};
}

static void ditheredPan(id<MTLDevice> d,id<MTLCommandQueue> q,MFGKernels *k,id<MTLFXFrameInterpolator> fx) {
    MTLPixelFormat raw=MTLPixelFormatRGBA8Unorm;
    id<MTLTexture> endpoints[]={tex(d,raw,NO),tex(d,raw,NO)};
    id<MTLTexture> mid=tex(d,raw,NO), final=tex(d,raw,NO), target=tex(d,raw,NO);
    MTLRegion r=MTLRegionMake2D(0,0,W,H);
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) pixels[y*W+x]=panPixel(x);
    [endpoints[0] replaceRegion:r mipmapLevel:0 withBytes:pixels bytesPerRow:4*W];
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) pixels[y*W+x]=panPixel(x-16);
    [endpoints[1] replaceRegion:r mipmapLevel:0 withBytes:pixels bytesPerRow:4*W];
    uint32_t seed=17;
    for (int y=0;y<H;y++) for (int x=0;x<W;x++) {
        int i=y*W+x;
        pixels[i]=hud[i]=panPixel(x-8);
        for (int c=0;c<3;c++) {
            seed=seed*1664525u+1013904223u;
            if ((seed>>30)==0) ((uint8_t *)&hud[i])[c]+=((seed>>29)&1) ? 1 : -1;
        }
        // A narrow HUD line must stay in the same place in both quarters.
        if (x==W/2) hud[i]=(Pixel){10,250,242,255};
    }
    [mid replaceRegion:r mipmapLevel:0 withBytes:pixels bytesPerRow:4*W];
    [final replaceRegion:r mipmapLevel:0 withBytes:hud bytesPerRow:4*W];
    for (int i=0;i<IW*IH;i++) { motion[i]=(Motion){-8,0}; depth[i]=.5f; }
    MTLRegion input=MTLRegionMake2D(0,0,IW,IH);
    [fx.motionTexture replaceRegion:input mipmapLevel:0 withBytes:motion bytesPerRow:4*IW];
    [fx.depthTexture replaceRegion:input mipmapLevel:0 withBytes:depth bytesPerRow:4*IW];
    CHECK([k configureWidth:IW height:IH output:mid]);
    MFGProjection p={{1,1},{0,0},.25f,1};
    id<MTLCommandBuffer> cb=q.commandBuffer;
    for (int i=0;i<2;i++) CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k resolve:cb previous:endpoints[0] current:endpoints[1] midpoint:mid ui:nil]);
    MFGPair *frames=[k snapshot:cb midpoint:mid];
    CHECK(frames);
    id<MTLBlitCommandEncoder> bl=cb.blitCommandEncoder;
    [bl copyFromTexture:final toTexture:mid]; [bl endEncoding]; finish(cb);
    for (int late=0;late<=1;late++) {
        cb=q.commandBuffer;
        CHECK([frames draw:cb target:target late:late]); finish(cb);
        [target getBytes:presented bytesPerRow:4*W fromRegion:r mipmapLevel:0];
        int wrong=0, total=0;
        for (int y=8;y<H-8;y++) for (int x=24;x<W-24;x++) {
            int i=y*W+x;
            if (x==W/2) { CHECK(!memcmp(&presented[i],&hud[i],4)); continue; }
            Pixel want=panPixel(x-(late ? 12 : 4));
            Pixel got=presented[i];
            wrong+=abs(got.r-want.r)>1 || abs(got.g-want.g)>1 || abs(got.b-want.b)>1;
            total++;
        }
        printf("SDR pan %s: %.2f%% missed the quarter position\n",late?"late":"early",100.*wrong/total);
        CHECK(wrong<total/50); // At least 98% of the scene must follow the pan.
    }
    [k releaseScratch];
}

// The app feeds linear RGB to MetalFX and encodes the midpoint for HDR10
// afterwards. Precomputed BT.2020/PQ values exercise an independent reference,
// including saturated colours, deep shadows and highlights above linear 1.
typedef struct { __fp16 r,g,b,a; } HDRPixel;
static void hdrPan(id<MTLDevice> d,id<MTLCommandQueue> q,MFGKernels *k,id<MTLFXFrameInterpolator> fx) {
    const HDRPixel linear[]={
        {0,0,0,1},{1,1,1,1},{.125,.25,.5,1},{1,0,0,1},{0,1,0,1},
        {0,0,1,1},{2,4,8,1},{.001,.002,.003,1},{4,.01,.4,1},{10,10,10,1}
    };
    const HDRPixel pq120[]={
        {0,0,0,1},{.5263672,.5263672,.5263672,1},{.3647461,.3908691,.4521484,1},
        {.4799805,.2851562,.1872559,1},{.4182129,.5180664,.3039551,1},
        {.2504883,.1663818,.5151367,1},{.6381836,.6694336,.7412109,1},
        {.0775757,.0880127,.102417,1},{.6230469,.4064941,.4421387,1},{.7714844,.7714844,.7714844,1}
    };
    const HDRPixel pq300[]={
        {0,0,0,1},{.6220703,.6220703,.6220703,1},{.4489746,.4772949,.543457,1},
        {.5727539,.3601074,.2467041,1},{.5068359,.612793,.3813477,1},
        {.3208008,.2216797,.6103516,1},{.7373047,.769043,.8408203,1},
        {.1106567,.1241455,.1425781,1},{.7216797,.4941406,.5327148,1},{.871582,.871582,.871582,1}
    };
    enum { Count=sizeof linear/sizeof *linear };
    const HDRPixel line={.6,.25,.1,1};
    MTLPixelFormat format=MTLPixelFormatRGBA16Float;
    id<MTLTexture> old=tex(d,format,NO), now=tex(d,format,NO), mid=tex(d,format,NO);
    id<MTLTexture> final=tex(d,format,NO), out=tex(d,format,NO);
    HDRPixel *image=calloc(W*H,sizeof *image);
    MTLRegion r=MTLRegionMake2D(0,0,W,H);
    // 24 pixels of travel gives integral positions in both 3x and 4x.
    for (int step=0;step<2;step++) {
        for (int y=0;y<H;y++) for (int x=0;x<W;x++)
            image[y*W+x]=linear[(x+3*Count-24*step)%Count];
        id<MTLTexture> endpoint=step ? now : old;
        [endpoint replaceRegion:r mipmapLevel:0 withBytes:image bytesPerRow:sizeof(*image)*W];
    }
    for (int i=0;i<IW*IH;i++) { motion[i]=(Motion){-12,0}; depth[i]=.5f; }
    MTLRegion input=MTLRegionMake2D(0,0,IW,IH);
    [fx.motionTexture replaceRegion:input mipmapLevel:0 withBytes:motion bytesPerRow:4*IW];
    [fx.depthTexture replaceRegion:input mipmapLevel:0 withBytes:depth bytesPerRow:4*IW];
    NSUInteger budget=k.budget;
    k.budget=W*H*28+IW*IH*20;
    k.linearHDRToPQ=YES;
    CHECK([k configureWidth:IW height:IH output:mid]);
    for (int factor=3;factor<=4;factor++) {
        const HDRPixel *pq=factor==3 ? pq120 : pq300;
        for (int y=0;y<H;y++) for (int x=0;x<W;x++) image[y*W+x]=linear[(x+2*Count-12)%Count];
        [mid replaceRegion:r mipmapLevel:0 withBytes:image bytesPerRow:sizeof(*image)*W];
        for (int y=0;y<H;y++) for (int x=0;x<W;x++) image[y*W+x]=x==W/2 ? line : pq[(x+2*Count-12)%Count];
        [final replaceRegion:r mipmapLevel:0 withBytes:image bytesPerRow:sizeof(*image)*W];
        MFGProjection p={{1,1},{0,0},1.f/factor,1};
        id<MTLCommandBuffer> cb=q.commandBuffer;
        for (int i=0;i<2;i++) CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
        CHECK([k resolve:cb previous:old current:now midpoint:mid ui:nil]);
        MFGPair *pair=[k snapshot:cb midpoint:mid];
        CHECK(pair);
        id<MTLBlitCommandEncoder> bl=cb.blitCommandEncoder;
        [bl copyFromTexture:final toTexture:mid]; [bl endEncoding]; finish(cb);
        for (int late=0;late<=1;late++) {
            cb=q.commandBuffer;
            CHECK([pair draw:cb target:out late:late]); finish(cb);
            [out getBytes:image bytesPerRow:sizeof(*image)*W fromRegion:r mipmapLevel:0];
            int shift=late ? 24-24/factor : 24/factor;
            for (int y=8;y<H-8;y++) for (int x=32;x<W-32;x++) {
                HDRPixel got=image[y*W+x], want=pq[(x-shift)%Count];
                if (x==W/2) { CHECK(!memcmp(&got,&line,sizeof line)); continue; }
                CHECK(fabsf(got.r-want.r)<.001f && fabsf(got.g-want.g)<.001f && fabsf(got.b-want.b)<.001f && got.a==1);
            }
        }
        printf("%dx linear HDR pan, PQ values and fixed HUD verified\n",factor);
    }
    [k releaseScratch];
    k.linearHDRToPQ=NO;
    k.budget=budget;
    free(image);
}

// HDR output: PQ values in half floats, in a one-slice array. Pixels
// the app changed after the midpoint must survive bit by bit in both phases,
// everything else must come from the reconstruction, also above 1.0.
static void hdr(id<MTLDevice> d,id<MTLCommandQueue> q,MFGKernels *k,id<MTLFXFrameInterpolator> fx) {
    MTLTextureDescriptor *td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
        width:W height:H mipmapped:NO];
    td.usage=MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite|MTLTextureUsageRenderTarget;
    id<MTLTexture> color=[d newTextureWithDescriptor:td], final=[d newTextureWithDescriptor:td], out=[d newTextureWithDescriptor:td];
    td.textureType=MTLTextureType2DArray;
    td.storageMode=MTLStorageModePrivate;
    id<MTLTexture> root=[d newTextureWithDescriptor:td];
    id<MTLTexture> mid=[root newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float
        textureType:MTLTextureType2D levels:NSMakeRange(0,1) slices:NSMakeRange(0,1)];
    typedef __fp16 Half[4];
    Half *a=calloc(W*H,sizeof(Half)), *b=calloc(W*H,sizeof(Half));
    for (int i=0;i<W*H;i++) {
        a[i][0]=.1f+(i%W)*.7f/W; a[i][1]=.2f+(i/W)*.7f/H; a[i][2]=i%97 ? .58f : 1.25f; a[i][3]=1;
        memcpy(b[i],a[i],sizeof(Half));
        if (i%5==0) ((uint16_t *)b[i])[i%3]^=1; // The smallest possible change.
    }
    MTLRegion r=MTLRegionMake2D(0,0,W,H);
    [color replaceRegion:r mipmapLevel:0 withBytes:a bytesPerRow:8*W];
    [final replaceRegion:r mipmapLevel:0 withBytes:b bytesPerRow:8*W];
    NSUInteger budget=k.budget;
    k.budget=W*H*28+IW*IH*20;
    CHECK([k configureWidth:IW height:IH output:mid]);
    CHECK(k.late.pixelFormat==MTLPixelFormatRGBA16Float && k.bytes < k.budget+(6u<<20));
    for (int i=0;i<IW*IH;i++) motion[i]=(Motion){0,0};
    [fx.motionTexture replaceRegion:MTLRegionMake2D(0,0,IW,IH) mipmapLevel:0 withBytes:motion bytesPerRow:4*IW];
    MFGProjection p={{1,1},{0,0},.25f,1};
    id<MTLCommandBuffer> cb=q.commandBuffer;
    id<MTLBlitCommandEncoder> bl=cb.blitCommandEncoder;
    [bl copyFromTexture:color toTexture:mid]; [bl endEncoding];
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
    CHECK([k resolve:cb previous:color current:color midpoint:mid ui:nil]);
    MFGPair *pair=[k snapshot:cb midpoint:mid];
    CHECK(pair);
    bl=cb.blitCommandEncoder;
    [bl copyFromTexture:final toTexture:mid]; [bl endEncoding]; finish(cb);
    for (int phase=0;phase<2;phase++) {
        cb=q.commandBuffer;
        CHECK([pair draw:cb target:out late:phase!=0]); finish(cb);
        Half *got=calloc(W*H,sizeof(Half));
        [out getBytes:got bytesPerRow:8*W fromRegion:r mipmapLevel:0];
        for (int i=0;i<W*H;i++) for (int c=0;c<3;c++) {
            if (i%5==0) CHECK(!memcmp(&got[i][c],&b[i][c],2));
            else if (i%W>8 && i%W<W-8 && i%97>2 && i%97<95) CHECK(fabsf((float)got[i][c]-(float)a[i][c])<.003f);
        }
        free(got);
    }
    printf("HDR pair verified, %.2f MiB scratch\n",k.bytes/1048576.);
    k.budget=budget;
    CHECK([k configureWidth:IW height:IH output:fx.outputTexture]); // Back to SDR.
    free(a); free(b);
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc==3) { W=atoi(argv[1]); H=atoi(argv[2]); }
    CHECK((argc==1 || argc==3) && W>=1024 && H>=540 && W<=3000 && H<=1440 && !(W&1) && !(H&1));
    hudY=MIN(510,H-180);
    IW=W/2; IH=H/2;
    pixels=calloc(W*H,sizeof(Pixel)); presented=calloc(W*H,sizeof(Pixel)); hud=calloc(W*H,sizeof(Pixel));
    depth=calloc(W*H,sizeof(float)); motion=calloc(W*H,sizeof(Motion));
    cadenceTests();
    id<MTLDevice> d=MTLCreateSystemDefaultDevice();
    CHECK([MTLFXFrameInterpolatorDescriptor supportsDevice:d]);
    id<MTLCommandQueue> q=d.newCommandQueue;
    NSString *source=[NSString stringWithContentsOfFile:@"Sources/MFG.metal" encoding:NSUTF8StringEncoding error:nil];
    MFGKernels *k=[[MFGKernels alloc] initWithDevice:d source:source];
    CHECK(k);
    if ((size_t)W*H*19 > k.budget) k.budget=72u<<20;
    __block double stageMilliseconds = 0;
    k.timing = ^(double seconds, BOOL projection) {
        printf("%s time %.4f ms\n",projection ? "projection" : "resolve",seconds*1e3);
        stageMilliseconds += seconds*1e3;
    };
    MTLFXFrameInterpolatorDescriptor *desc=[MTLFXFrameInterpolatorDescriptor new];
    desc.inputWidth=IW; desc.outputWidth=W; desc.inputHeight=IH; desc.outputHeight=H;
    desc.colorTextureFormat=desc.outputTextureFormat=desc.uiTextureFormat=MTLPixelFormatRGBA8Unorm;
    desc.depthTextureFormat=MTLPixelFormatR32Float; desc.motionTextureFormat=MTLPixelFormatRG16Float;
    id<MTLFXFrameInterpolator> fx=[desc newFrameInterpolatorWithDevice:d];
    CHECK(fx);
    fx.colorTexture=tex(d,desc.colorTextureFormat,NO); fx.prevColorTexture=tex(d,desc.colorTextureFormat,NO);
    fx.outputTexture=tex(d,desc.outputTextureFormat,YES); fx.depthTexture=tex(d,desc.depthTextureFormat,NO);
    fx.motionTexture=tex(d,desc.motionTextureFormat,NO); fx.uiTexture=tex(d,desc.uiTextureFormat,NO);
    fx.nearPlane=.1f; fx.farPlane=500; fx.aspectRatio=(float)W/H; fx.deltaTime=1.f/30; fx.fieldOfView=60;
    fx.depthReversed=YES; fx.motionVectorScaleX=fx.motionVectorScaleY=1;
    id<MTLTexture> readback=tex(d,desc.outputTextureFormat,NO);
    CHECK([k configureWidth:IW height:IH output:fx.outputTexture]);
    CHECK(k.bytes < k.budget+(4u<<20)); // Budget estimates exclude row/tile padding.
    printf("%s %dx%d %.2f MiB scratch thermal=%ld\n",d.name.UTF8String,W,H,k.bytes/1048576.,(long)NSProcessInfo.processInfo.thermalState);
    MTLRegion r=MTLRegionMake2D(0,0,W,H);
    for (int y=hudY;y<hudY+108;y++) for(int x=568;x<948;x++) if ((x/3+y/7)%3) hud[y*W+x]=(Pixel){31,255,170,255};
    [fx.uiTexture replaceRegion:r mipmapLevel:0 withBytes:hud bytesPerRow:W*4];
    Metric metrics[5]={0};
    for (int factor=3;factor<=4;factor++)
    for (int n=0;n<12;n++) @autoreleasepool {
        stageMilliseconds=0;
        id<MTLTexture> tmp=fx.colorTexture; fx.colorTexture=fx.prevColorTexture; fx.prevColorTexture=tmp;
        dispatch_apply(H,DISPATCH_APPLY_AUTO,^(size_t y) { for(int x=0;x<W;x++){
            size_t i=y*W+x;
            pixels[i]=scene(x,(int)y,n,&depth[i],&motion[i]);
        }});
        [fx.colorTexture replaceRegion:r mipmapLevel:0 withBytes:pixels bytesPerRow:W*4];
        for(int y=0;y<IH;y++) for(int x=0;x<IW;x++){
            int i=y*IW+x, j=y*2*W+2*x;
            motion[i]=(Motion){motion[j].x/2,motion[j].y/2}; depth[i]=depth[j];
        }
        MTLRegion input=MTLRegionMake2D(0,0,IW,IH);
        [fx.motionTexture replaceRegion:input mipmapLevel:0 withBytes:motion bytesPerRow:IW*4];
        [fx.depthTexture replaceRegion:input mipmapLevel:0 withBytes:depth bytesPerRow:IW*4];
        fx.shouldResetHistory=n==0;
        id<MTLCommandBuffer> base=q.commandBuffer;
        [fx encodeToCommandBuffer:base]; finish(base);
        id<MTLCommandBuffer> cb=q.commandBuffer;
        MFGProjection p={{1,1},{0,0},1.f/factor,1};
        CHECK([k project:cb motion:fx.motionTexture depth:fx.depthTexture options:p]);
        if(n) CHECK([k resolve:cb previous:fx.prevColorTexture current:fx.colorTexture midpoint:fx.outputTexture ui:fx.uiTexture]);
        finish(cb);
        if(n==11 && stageMilliseconds) {
            double elapsed = (cb.GPUEndTime-cb.GPUStartTime)*1e3;
            printf("Counter sum %.3f ms vs command buffer %.3f ms\n",stageMilliseconds,elapsed);
            CHECK(stageMilliseconds > 0 && stageMilliseconds < elapsed*1.1 + .01);
        }
        if(n<2) continue;
        if (factor==3) {
            metrics[2].gpu += base.GPUEndTime-base.GPUStartTime;
            metrics[2].samples++;
            measure(q,fx.outputTexture,readback,n-.5f,&metrics[2]);
        }
        metrics[factor].gpu += cb.GPUEndTime-cb.GPUStartTime; metrics[factor].samples++;
        measure(q,k.early,readback,n-1+p.phase,&metrics[factor]);
        measure(q,k.late,readback,n-p.phase,&metrics[factor]);
    }
    for(int f=2;f<=4;f++){
        Metric m=metrics[f];
        printf("%dx %d pairs RGB MAE %.3f edges %.3f hold %.3f HUD errors %d GPU ms/pair %.3f\n",
               f,m.samples,m.error/(3*m.n),m.edge/(3*m.edges),m.held/(3*m.n),m.hudErrors,1e3*m.gpu/m.samples);
        CHECK(m.n && m.edges && m.error<m.held && !m.hudErrors);
    }
    printf("4x including midpoint MAE %.3f\n",
        (metrics[2].error+metrics[4].error)/(3*(metrics[2].n+metrics[4].n)));
    postHUD(d,q,k,fx);
    ditheredPan(d,q,k,fx);
    if ([d supportsFamily:MTLGPUFamilyApple7]) {
        // Exercise the older GPU path even when this Mac supports SIMD reductions.
        NSString *quadSource=[@"#undef MFG_SIMD_REDUCTIONS\n#define MFG_SIMD_REDUCTIONS 0\n"
                              stringByAppendingString:source];
        MFGKernels *quad=[[MFGKernels alloc] initWithDevice:d source:quadSource];
        CHECK(quad);
        quad.budget=k.budget;
        puts("Quad shuffle path");
        ditheredPan(d,q,quad,fx);
    }
    hdrPan(d,q,k,fx);
    hdr(d,q,k,fx);
    return 0;
}}
