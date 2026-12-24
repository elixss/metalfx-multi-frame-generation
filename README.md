# MetalFX Multi Frame Generation

3x and 4x frame generation for iPhone, iPad and Mac, built on top of Apple's MetalFX.

MetalFX frame interpolation creates **one** frame between two rendered ones. This project runs MetalFX once per frame pair and adds the missing frames with its own Metal shaders. 30 rendered FPS become up to 120 displayed FPS.

> [!WARNING]
> **This is a proof of concept.** Pull requests and issues are not reviewed, and there is no support.
>
> Provided as is, without warranty. Use at your own risk. Forks are welcome.

## Hardware you need

| | Requirement |
|---|---|
| **GPU** | Apple5 family or newer: **A12 or newer, any M-series chip**. This is Apple's minimum for MetalFX frame interpolation. |
| **System** | **iOS 26, iPadOS 26 or macOS 26** or newer. The device also has to be able to run that version. |
| **Display** | **120 Hz for 3x and 4x** (ProMotion iPhones and iPads, MacBook Pro, or a 120 Hz monitor). At 60 Hz only 2x makes sense, and MetalFX does that on its own. |
| **Speed** | At least 30 rendered FPS, which is also Apple's recommendation. |
| **Memory** | About 36 MiB extra at 1600×1200, 62 MiB in HDR. |

- Not supported: Intel Macs and the iOS Simulator.
- Many apps combine this with MetalFX **temporal upscaling**. That needs more: Apple7, so **A14 or M1** and newer.
- The SDR dither filter uses SIMD reductions on Apple7 and newer, and quad shuffles on Apple5 and Apple6. Both paths were tested on an M4 Pro.
- On iPhone, set `CADisableMinimumFrameDurationOnPhone` to `true` in Info.plist, or iOS stays at 60 Hz. Low Power Mode and heat can also force 60 Hz.
- Always ask the device: `[MTLFXFrameInterpolatorDescriptor supportsDevice:device]`.

Source: Apple's [Metal Feature Set Tables](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf) (October 23, 2026).

**It has run successfully on 120 Hz displays with M4, A19 Pro and A20 Pro**, integrated in my own apps. The demo and tests in this repository were run on an M4 Pro Mac. Other chips meet Apple's minimum but are untested.

## How it works

| Position | 2x | 3x | 4x |
|---|---|---|---|
| 0% | rendered | rendered | rendered |
| 25% | | | **MFG shader** |
| 33% | | **MFG shader** | |
| 50% | MetalFX | | MetalFX |
| 67% | | **MFG shader** | |
| 75% | | | **MFG shader** |
| 100% | rendered | rendered | rendered |

1. **Project** moves each depth and motion sample to both target positions. The nearest surface wins.
2. **Resolve** follows the motion vector to sample the previous and current frames. Depth decides which frame shows that surface. Where neither does, the MetalFX midpoint fills in.
3. **HUD detection** compares the MetalFX midpoint before and after the app draws its overlay. MFG keeps detected HUD pixels in place on both generated frames. In SDR it filters out widespread changes of one 8-bit level that look like dithering. HDR uses the exact RGB comparison, unless you enable [`linearHDRToPQ`](#hdr).

Generated frames look smoother but do not reduce input lag. Controls still react at the rendered frame rate, plus some delay.

## Try it

You need an Apple silicon Mac with macOS 26 and Xcode 26 or newer.

```sh
./build.sh demo   # window, keys 1 to 4 select the factor, Q quits
./build.sh test   # all tests, no window
```

On an M4 Pro at 1600×1200, one pair costs about 0.35 ms of GPU time on top of MetalFX. The demo check compares every generated frame with the exact image for that moment:

| 1280×720, 30 rendered FPS | Mean error (0–255) | Repeating the last frame instead |
|---|---:|---:|
| 2x | 0.83 | 5.11 |
| 3x | 0.64 | 5.02 |
| 4x | 0.61 | 5.02 |

### Why 120 FPS can look like 60

An FPS counter counts presentations. If the HUD pass mistakes dithering for an overlay, it copies parts of the midpoint into both extra frames. A camera pan then appears to pause halfway through each step.

The [4x pan test](Tests/test_kernels.m) moves a pattern 16 pixels between rendered frames and adds dithering to the midpoint after `resolve`. It checks that the two extra frames show 4 and 12 pixels of movement while a thin HUD line stays fixed. On an M4 Pro at 1600×1200, the share of scene pixels that missed the first position fell from 57.88% to 0.22% in this synthetic test.

## Use it in your app

Copy the files in `Sources`. `MFGPacer.h` is optional. See [Demo/main.m](Demo/main.m) for a complete example.

**Upgrading an existing integration?** Update [MFG.metal](Sources/MFG.metal) and [MFGKernels.m](Sources/MFGKernels.m) together. The composite shader reads an SDR flag from fragment buffer 0, and HDR has a shader of its own. The only new API is the optional `linearHDRToPQ`, off by default.

```objc
MFGKernels *mfg = [[MFGKernels alloc] initWithDevice:device source:contentsOfMFGmetal];
[mfg configureWidth:inputWidth height:inputHeight output:midpoint];

// Once per rendered frame, after encoding the MetalFX frame interpolator:
MFGProjection p = {motionScale, jitter, factor == 4 ? .25f : 1/3.f, depthReversed};
[mfg project:cb motion:motion depth:depth options:p];
[mfg resolve:cb previous:previousColor current:color midpoint:midpoint ui:nil];
MFGPair *pair = [mfg snapshot:cb midpoint:midpoint];
// Now draw your HUD on the midpoint.

// Present in this order, one drawable each:
[pair draw:cb1 target:drawable1 late:NO];
// 4x only: copy the midpoint to a drawable of its own
[pair draw:cb2 target:drawable2 late:YES];
// then the real frame
```

Your renderer has to provide:

- the previous and current color image
- depth (`R32Float`, `R16Float`, `Depth32Float`, `Depth32Float_Stencil8` or `Depth16Unorm`)
- motion vectors from the current to the previous position (`RG16Float`, `RG32Float`, `RGBA16Float` or `RG16Snorm`)
- a MetalFX output in RGBA8, BGRA8 or, for HDR, RGBA16Float
- a `CAMetalLayer` with `framebufferOnly = NO` and three drawables

The methods return `NO` or `nil` if something doesn't fit. Fall back to the plain MetalFX frame then. That is also the case for the first frame and after a camera cut.

### HDR

There are two cases for an RGBA16Float midpoint:

- **MetalFX already gets PQ colors:** nothing to do.
- **MetalFX gets linear BT.709 colors and your app converts the finished frame to HDR10 (BT.2020, PQ) afterwards:** turn on the option below, before `configure`.

```objc
mfg.linearHDRToPQ = YES;
```

Without it, the conversion changes every pixel, the HUD detection takes the whole image for an overlay, and 3x and 4x repeat the midpoint. The motion then looks like 60 FPS or less. With it, MFG converts its own two frames and compares the HUD against the converted image.

It reads the paper white from the image itself, in 10-nit steps from 100 to 500 nits, where linear 1.0 is paper white. Your conversion must be exactly that, without extra tone mapping or dithering. If it isn't, the image stays correct but the generated frames repeat the midpoint again. The option has no effect in SDR or with a separate `uiTexture`.

**Presenting the frames evenly is the hard part.** The demo uses a fixed pattern. `MFGPacer.h` holds the logic I use for changing frame rates, but it can't replace tuning in your own app.

## Known limits

- Artifacts remain, mostly at fine edges, in areas that were just uncovered, and on transparent objects without motion vectors.
- Very faint SDR overlay details can blend into the dither pattern and escape HUD detection.
- `linearHDRToPQ` only knows the plain BT.709 to HDR10 conversion described under [HDR](#hdr).
- 4x is the maximum.
- Metal 3 command buffers only, no Metal 4 path.

## Credits

Idea by elixss. Code written by OpenAI's GPT Astra and Anthropic's Claude.

Not affiliated with Apple. MetalFX and Metal are trademarks of Apple Inc. [MIT license](LICENSE).
