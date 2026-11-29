// Optional AppKit overlay. All methods run on the window's main thread.
#import <AppKit/AppKit.h>
#import <mach/mach.h>
#import <sys/resource.h>
#import <sys/sysctl.h>

static NSString *hardware(const char *key) {
    char value[256] = {0};
    size_t length = sizeof(value);
    if (sysctlbyname(key, value, &length, NULL, 0) || !length) return @"—";
    return [NSString stringWithUTF8String:value] ?: @"—";
}

static NSString *architecture(void) {
    int translated = 0;
    size_t size = sizeof(translated);
    if (sysctlbyname("sysctl.proc_translated", &translated, &size, NULL, 0) == 0) {
        if (translated) return @"Rosetta 2 (x86_64)";
    } else if (errno != ENOENT) {
        return @"—";
    }
#if defined(__arm64__)
    return @"arm64";
#else
    return @"x86_64 natif";
#endif
}

static double cpuSeconds(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) return NAN;
    return usage.ru_utime.tv_sec + usage.ru_stime.tv_sec +
        (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) * 1e-6;
}

static double footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS ||
        count < TASK_VM_INFO_REV1_COUNT) return NAN;
    return info.phys_footprint / 1e9;
}

static NSColor *rgb(unsigned hex, CGFloat alpha) {
    return [NSColor colorWithSRGBRed:(hex >> 16) / 255.0 green:((hex >> 8) & 255) / 255.0
                                blue:(hex & 255) / 255.0 alpha:alpha];
}

static NSAttributedString *label(NSString *text, CGFloat size, NSColor *color, BOOL bold) {
    NSFont *font = [NSFont monospacedDigitSystemFontOfSize:size
                           weight:bold ? NSFontWeightSemibold : NSFontWeightRegular];
    return [[NSAttributedString alloc] initWithString:text attributes:@{
        NSFontAttributeName:font, NSForegroundColorAttributeName:color
    }];
}

static NSString *number(double value, int precision) {
    if (!isfinite(value)) return @"—";
    NSString *text = [NSString stringWithFormat:@"%.*f", precision, value];
    return [text stringByReplacingOccurrencesOfString:@"." withString:@","];
}

@interface BMCornerButton : NSButton
@end
@implementation BMCornerButton
- (BOOL)acceptsFirstResponder { return NO; }
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirty {
    CGFloat w = NSWidth(self.bounds), h = NSHeight(self.bounds);
    NSBezierPath *corner = [NSBezierPath bezierPath];
    [corner moveToPoint:NSMakePoint(w, h-20)];
    [corner lineToPoint:NSMakePoint(w, h)];
    [corner lineToPoint:NSMakePoint(w-20, h)];
    [corner closePath];
    [rgb(0xf6c2bb, 1) setFill];
    [corner fill];
    NSBezierPath *arrow = [NSBezierPath bezierPath];
    [arrow moveToPoint:NSMakePoint(w-5, h-11)];
    [arrow lineToPoint:NSMakePoint(w-5, h-5)];
    [arrow lineToPoint:NSMakePoint(w-11, h-5)];
    [rgb(0x44374e, 1) setStroke];
    arrow.lineWidth = 1.5;
    [arrow stroke];
}
@end

@interface BMStatsHUD : NSView {
    BMCornerButton *_corner;
    NSAttributedString *_machine, *_runtime;
    NSGradient *_accent;
    NSAttributedString *_frames, *_cpu, *_ram, *_cpuLabel, *_ramLabel;
    double _load, _used, _total, _previousTime, _previousCPU;
    BOOL _compact;
}
- (void)sample:(double)fps;
@end

@implementation BMStatsHUD
- (BOOL)isFlipped { return YES; }
- (NSView *)hitTest:(NSPoint)point {
    NSView *hit = [super hitTest:point];
    return hit == _corner ? hit : nil;
}
- (instancetype)initWithFrame:(NSRect)rect {
    if (!(self = [super initWithFrame:rect])) return nil;
    NSProcessInfo *process = NSProcessInfo.processInfo;
    NSOperatingSystemVersion os = process.operatingSystemVersion;
    NSString *machine = [NSString stringWithFormat:@"%@ · %@ · macOS %ld.%ld.%ld",
        hardware("machdep.cpu.brand_string"), hardware("hw.model"),
        (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion];
    _machine = label(machine, 13, NSColor.whiteColor, NO);
    _runtime = label([@"Hôte natif · " stringByAppendingString:architecture()], 13, rgb(0xf0e7f2,1), NO);
    _accent = [[NSGradient alloc] initWithColors:@[rgb(0x77ffe2,1),rgb(0xffa3ae,1),rgb(0xffcc9a,1)]];
    _total = process.physicalMemory / 1e9;
    _previousTime = process.systemUptime;
    _previousCPU = cpuSeconds();
    _load = NAN;
    [self setFrameRate:NAN];
    _used = footprint();
    self.wantsLayer = YES;
    self.layer.cornerRadius = 8;
    self.layer.masksToBounds = YES;
    _corner = [[BMCornerButton alloc] initWithFrame:NSZeroRect];
    _corner.bordered = NO;
    _corner.target = self;
    _corner.action = @selector(toggle:);
    [self addSubview:_corner];
    _cpuLabel = label(@"CPU du jeu", 13, rgb(0xffe0db, 1), NO);
    _ramLabel = label(@"RAM du jeu", 13, rgb(0xffe0db, 1), NO);
    [self refresh];
    return self;
}
- (void)toggle:(id)sender {
    _compact = !_compact;
    [self refresh];
}
- (void)sample:(double)fps {
    NSProcessInfo *process = NSProcessInfo.processInfo;
    double now = process.systemUptime;
    BOOL framesChanged = [self setFrameRate:fps];
    if (now - _previousTime < 1.0) {
        if (framesChanged) self.needsDisplay = YES;
        return;
    }
    double cpu = cpuSeconds();
    double capacity = (now - _previousTime) * process.activeProcessorCount;
    _load = capacity > 0 ? 100 * (cpu - _previousCPU) / capacity : NAN;
    _previousTime = now;
    _previousCPU = cpu;
    _used = footprint();
    [self refresh];
}
- (BOOL)setFrameRate:(double)fps {
    if (fps < 0) fps = NAN;
    NSColor *color = rgb(fps < 15 ? 0xffada4 : fps < 30 ? 0xffdc92 : 0x93ffe7, 1);
    NSString *digits = number(fps, 1);
    if (_frames && [_frames.string isEqualToString:[digits stringByAppendingString:@" FPS"]] &&
        [[_frames attribute:NSForegroundColorAttributeName atIndex:0 effectiveRange:NULL] isEqual:color]) {
        return NO;
    }
    NSMutableAttributedString *frames = [label(digits, 24, color, YES) mutableCopy];
    [frames appendAttributedString:label(@" FPS", 13, color, YES)];
    if (frames.size.width != _frames.size.width) [self invalidateIntrinsicContentSize];
    _frames = frames;
    return YES;
}
- (void)refresh {
    double fraction = _used / _total;
    NSColor *cpuColor = rgb(_load >= 90 ? 0xff9c9c : _load >= 75 ? 0xffd295 : 0xaad8ff, 1);
    NSColor *ramColor = rgb(fraction >= .9 ? 0xffacd1 : fraction >= .75 ? 0xffe6a3 : 0xeac2ff, 1);
    _cpu = label([number(_load, 0) stringByAppendingString:@" %"], _compact ? 22 : 13, cpuColor, YES);
    NSString *ram = _compact ? number(_used, 1) :
        [NSString stringWithFormat:@"%@ / %@", number(_used, 1), number(_total, 1)];
    _ram = label([ram stringByAppendingString:@" Go"], _compact ? 22 : 13, ramColor, YES);
    [_corner setAccessibilityLabel:_compact ? @"Afficher les statistiques" : @"Réduire les statistiques"];
    [self invalidateIntrinsicContentSize];
    self.needsDisplay = YES;
}
- (NSSize)intrinsicContentSize {
    CGFloat width;
    if (_compact) {
        width = _frames.size.width + _cpu.size.width + _ram.size.width + 24;
    } else {
        CGFloat metrics = _frames.size.width + 20 + MAX(_cpuLabel.size.width, _ramLabel.size.width)
            + 10 + MAX(_ram.size.width, _cpu.size.width);
        width = MAX(metrics, _machine.size.width);
    }
    return NSMakeSize(ceil(width) + (_compact ? 42 : 32), _compact ? 46 : 102);
}
- (void)layout {
    [super layout];
    _corner.frame = NSMakeRect(NSWidth(self.bounds)-32, NSHeight(self.bounds)-32, 32, 32);
}
- (void)drawRect:(NSRect)dirty {
    [rgb(0x453e53, .86) setFill];
    NSRectFillUsingOperation(self.bounds, NSCompositingOperationSourceOver);
    [_accent drawInRect:NSMakeRect(10, 0, NSWidth(self.bounds)-20, 2) angle:0];
    [_frames drawAtPoint:NSMakePoint(12, 8)];
    CGFloat x = 12 + _frames.size.width + (_compact ? 12 : 20);
    if (_compact) {
        [_cpu drawAtPoint:NSMakePoint(x, 10)];
        [_ram drawAtPoint:NSMakePoint(x + _cpu.size.width + 12, 10)];
        return;
    }
    [_cpuLabel drawAtPoint:NSMakePoint(x, 7)];
    [_ramLabel drawAtPoint:NSMakePoint(x, 25)];
    CGFloat right = NSWidth(self.bounds)-15;
    [_cpu drawAtPoint:NSMakePoint(right-_cpu.size.width, 7)];
    [_ram drawAtPoint:NSMakePoint(right-_ram.size.width, 25)];
    [rgb(0xae95a5, .7) setFill];
    NSRectFill(NSMakeRect(12, 48, NSWidth(self.bounds)-24, 1));
    [_machine drawAtPoint:NSMakePoint(12, 55)];
    [_runtime drawAtPoint:NSMakePoint(12, 74)];
}
@end

void *bm_stats_attach(NSWindow *window) {
    NSView *content = window.contentView;
    BMStatsHUD *hud = [[BMStatsHUD alloc] initWithFrame:NSZeroRect];
    hud.translatesAutoresizingMaskIntoConstraints = NO;
    [content addSubview:hud];
    [NSLayoutConstraint activateConstraints:@[
        [hud.leadingAnchor constraintEqualToAnchor:content.leadingAnchor constant:10],
        [hud.topAnchor constraintEqualToAnchor:content.topAnchor constant:10]
    ]];
    return (__bridge void *)hud;
}

void bm_stats_update(void *hud, double fps) {
    [(__bridge BMStatsHUD *)hud sample:fps];
}
