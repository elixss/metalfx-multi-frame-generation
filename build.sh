#!/bin/bash
# ./build.sh demo   build and open the demo window
# ./build.sh test   run all tests, no window
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
flags=(-O2 -Wall -Wextra -Werror -fobjc-arc -mmacosx-version-min=26.0 -framework Foundation -framework Metal -framework MetalFX)
cc() { xcrun --sdk macosx clang "$@"; }
cc "${flags[@]}" Demo/main.m Sources/MFGKernels.m -framework AppKit -framework QuartzCore -o build/demo
case "${1:-demo}" in
    demo) build/demo ;;
    test)
        cc -O2 -Wall -Wextra -Werror Tests/test_pacing.c -o build/test_pacing
        cc "${flags[@]}" Tests/test_kernels.m Sources/MFGKernels.m -o build/test_kernels
        # The library itself also has to compile for iPhone and iPad.
        xcrun --sdk iphoneos clang -target arm64-apple-ios26.0 -fobjc-arc -Wall -Wextra -Werror \
            -c Sources/MFGKernels.m -o build/MFGKernels-ios.o
        build/test_pacing
        build/test_kernels
        build/demo --check ;;
    *) echo "Usage: $0 [demo|test]"; exit 2 ;;
esac
