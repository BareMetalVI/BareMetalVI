// Compile with launcher_settings.m, -DBAREMETAL_EMBEDDED_SETTINGS -fobjc-arc,
// and the AppKit, GameController, ImageIO and UniformTypeIdentifiers frameworks.
#import <AppKit/AppKit.h>
#import <assert.h>
#import <math.h>

extern void bm_game_lock_content_aspect(NSWindow *window, NSSize aspect);

static void checkWindow(NSSize savedSize, NSSize expectedSize) {
    NSWindow *window = [[NSWindow alloc] initWithContentRect:(NSRect){NSMakePoint(40, 100), savedSize}
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskResizable
        backing:NSBackingStoreBuffered defer:NO];
    NSRect oldFrame = window.frame;

    bm_game_lock_content_aspect(window, NSMakeSize(16, 9));

    assert(NSEqualSizes(window.contentAspectRatio, NSMakeSize(16, 9)));
    NSSize actual = [window contentRectForFrameRect:window.frame].size;
    assert(fabs(actual.width - expectedSize.width) < 1);
    assert(fabs(actual.height - expectedSize.height) < 1);
    assert(fabs(NSMinX(window.frame) - NSMinX(oldFrame)) < 1);
    assert(fabs(NSMaxY(window.frame) - NSMaxY(oldFrame)) < 1);
    [window orderOut:nil];
}

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        checkWindow(NSMakeSize(960, 540), NSMakeSize(960, 540));
        checkWindow(NSMakeSize(960, 700), NSMakeSize(960, 540));
        checkWindow(NSMakeSize(1000, 450), NSMakeSize(800, 450));
        puts("PASS: AppKit uses 16:9 and fits restored tall and wide frames in place");
    }
}
