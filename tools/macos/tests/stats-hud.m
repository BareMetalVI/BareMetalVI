// Compile with stats_hud.m and -fobjc-arc -framework AppKit -framework QuartzCore.
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <assert.h>

extern void *bm_stats_attach(NSWindow *window);
extern void bm_stats_update(void *hud, double fps);

int main(void) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 800, 600)
            styleMask:NSWindowStyleMaskBorderless backing:NSBackingStoreBuffered defer:NO];
        NSView *content = window.contentView;
        content.layer = [CAMetalLayer layer];
        content.wantsLayer = YES;
        NSView *hud = (__bridge NSView *)bm_stats_attach(window);
        NSButton *corner = hud.subviews.firstObject;
        NSArray *expected = @[@"— FPS", @"4.7 FPS", @"0.0 FPS"];
        for (NSUInteger i = 0; i < 3; ++i) {
            bm_stats_update((__bridge void *)hud, i == 0 ? -1 : i == 1 ? 4.73 : 0);
            NSAttributedString *frames = [hud valueForKey:@"frames"];
            assert([corner.accessibilityLabel isEqualToString:i == 1 ? @"Expand statistics" : @"Collapse statistics"]);
            NSAttributedString *ram = [hud valueForKey:@"ram"];
            assert([ram.string hasSuffix:@" GB"]);
            assert([frames.string isEqualToString:expected[i]]);
            bm_stats_update((__bridge void *)hud, i == 0 ? -1 : i == 1 ? 4.74 : 0);
            assert(frames == [hud valueForKey:@"frames"]);
            [content layoutSubtreeIfNeeded];
            assert(NSMinX(hud.frame) == 10 && NSMaxY(hud.frame) == NSHeight(content.bounds)-10);
            assert((NSHeight(hud.frame) < 50) == (i == 1));
            NSPoint buttonPoint = [corner convertPoint:NSMakePoint(25, 25) toView:content];
            assert([hud hitTest:buttonPoint] == corner);
            assert([hud hitTest:[hud convertPoint:NSMakePoint(5, 5) toView:content]] == nil);
            NSBitmapImageRep *bitmap = [hud bitmapImageRepForCachingDisplayInRect:hud.bounds];
            [hud cacheDisplayInRect:hud.bounds toBitmapImageRep:bitmap];
            assert(bitmap.pixelsWide > 0);
            [corner performClick:nil];
            [window setContentSize:NSMakeSize(640, 480)];
        }
    }
    return 0;
}
