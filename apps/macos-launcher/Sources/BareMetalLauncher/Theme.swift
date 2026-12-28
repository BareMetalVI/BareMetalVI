import AppKit
import SwiftUI

/// Visual tokens for the launcher. Every surface is built in SwiftUI using system typography
/// and calibrated tonal palettes; no game assets are bundled.
struct Theme: Identifiable, Equatable {
    var id: String
    var name: String
    var subtitle: String

    // Main hero backdrop gradient + atmospheric horizon glow
    var canvasTop: Color
    var canvasMid: Color
    var canvasBottom: Color
    var horizonGlow: Color
    var scrimTint: Color

    // Stage surfaces & typography (always on dark canvas)
    var inkPrimary: Color
    var inkSecondary: Color

    // Settings / Inspector dark-mode harmonized surfaces
    var sheetDark: Color
    var sidebarDark: Color

    // Interactive accents
    var accent: Color
    var accentSoft: Color
    var playTop: Color
    var playBottom: Color
    var playInk: Color
    var stopTop: Color
    var stopBottom: Color

    // Swatch preview stops
    var swatchStops: [Color]
    /// Bundled original key-art backdrop image name (without extension) in `Resources/`.
    var heroAssetName: String

    static let dusk = Theme(
        id: "neonSunset",
        name: "Dusk",
        subtitle: "Vice twilight plum and coral rose",
        canvasTop: Color(hex: 0x7A2756),
        canvasMid: Color(hex: 0x35163D),
        canvasBottom: Color(hex: 0x0F0A1A),
        horizonGlow: Color(hex: 0xF06880),
        scrimTint: Color(hex: 0x45183E),
        inkPrimary: Color(hex: 0xFAF6F4),
        inkSecondary: Color(hex: 0xD2C4DC),
        sheetDark: Color(hex: 0x161320),
        sidebarDark: Color(hex: 0x110E19),
        accent: Color(hex: 0xE44D74),
        accentSoft: Color(hex: 0xF79BB2),
        playTop: Color(hex: 0xE85178),
        playBottom: Color(hex: 0xC1335A),
        playInk: Color(hex: 0xFFF9FA),
        stopTop: Color(hex: 0xD24248),
        stopBottom: Color(hex: 0xA82E34),
        swatchStops: [Color(hex: 0x993468), Color(hex: 0x3D1842), Color(hex: 0x0E0918)],
        heroAssetName: "dusk-hero"
    )

    static let oceanDrive = Theme(
        id: "oceanDrive",
        name: "Ocean Drive",
        subtitle: "Atlantic dusk slate and sea-glass",
        canvasTop: Color(hex: 0x177280),
        canvasMid: Color(hex: 0x0D384A),
        canvasBottom: Color(hex: 0x061119),
        horizonGlow: Color(hex: 0x44CFCB),
        scrimTint: Color(hex: 0x0B404E),
        inkPrimary: Color(hex: 0xF2F8F9),
        inkSecondary: Color(hex: 0xB2CCD6),
        sheetDark: Color(hex: 0x101A21),
        sidebarDark: Color(hex: 0x0C141A),
        accent: Color(hex: 0x26A19B),
        accentSoft: Color(hex: 0x7AE3DC),
        playTop: Color(hex: 0x2AB0AA),
        playBottom: Color(hex: 0x1D8681),
        playInk: Color(hex: 0xF5FDFC),
        stopTop: Color(hex: 0xD24248),
        stopBottom: Color(hex: 0xA82E34),
        swatchStops: [Color(hex: 0x1F8A94), Color(hex: 0x104455), Color(hex: 0x061118)],
        heroAssetName: "dusk-hero"
    )

    static let titanium = Theme(
        id: "midnightChrome",
        name: "Titanium",
        subtitle: "Anodized graphite and satin aluminum",
        canvasTop: Color(hex: 0x434F66),
        canvasMid: Color(hex: 0x202736),
        canvasBottom: Color(hex: 0x0C0F16),
        horizonGlow: Color(hex: 0x92B2D8),
        scrimTint: Color(hex: 0x252D3D),
        inkPrimary: Color(hex: 0xF5F6F8),
        inkSecondary: Color(hex: 0xB6BDCB),
        sheetDark: Color(hex: 0x16191F),
        sidebarDark: Color(hex: 0x111419),
        accent: Color(hex: 0x5E8EC0),
        accentSoft: Color(hex: 0xA4C8EC),
        playTop: Color(hex: 0xF2F4F7),
        playBottom: Color(hex: 0xD8DCE4),
        playInk: Color(hex: 0x121418),
        stopTop: Color(hex: 0xD24248),
        stopBottom: Color(hex: 0xA82E34),
        swatchStops: [Color(hex: 0x505D75), Color(hex: 0x242B3A), Color(hex: 0x0C0E14)],
        heroAssetName: "dusk-hero"
    )

    static let all = [dusk, oceanDrive, titanium]

    static func named(_ id: String) -> Theme {
        switch id.lowercased() {
        case "dusk", "neonsunset": return dusk
        case "oceandrive", "ocean": return oceanDrive
        case "titanium", "midnightchrome", "graphite": return titanium
        default: return all.first { $0.id == id } ?? dusk
        }
    }
}

extension Color {
    init(hex: UInt32, opacity: Double = 1.0) {
        self.init(
            .sRGB,
            red: Double((hex >> 16) & 0xFF) / 255.0,
            green: Double((hex >> 8) & 0xFF) / 255.0,
            blue: Double(hex & 0xFF) / 255.0,
            opacity: opacity
        )
    }
}

private struct ThemeKey: EnvironmentKey { static let defaultValue = Theme.dusk }

extension EnvironmentValues {
    var theme: Theme {
        get { self[ThemeKey.self] }
        set { self[ThemeKey.self] = newValue }
    }
}

// MARK: - Native macOS 26 Liquid Glass Helpers (macOS 14–15 fallbacks)

enum LauncherGlassVariant {
    case regular
    case clear
}

private struct NativeGlassModifier<S: InsettableShape>: ViewModifier {
    var shape: S
    var variant: LauncherGlassVariant
    var tint: Color?
    var interactive: Bool
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.colorScheme) private var colorScheme

    func body(content: Content) -> some View {
        if reduceTransparency {
            content
                .background(opaqueFallback, in: shape)
                .overlay(shape.strokeBorder(borderColor, lineWidth: contrast == .increased ? 1.5 : 1))
        } else if #available(macOS 26, *) {
            content.glassEffect(resolvedGlass, in: shape)
        } else {
            content
                .background(variant == .clear ? .ultraThinMaterial : .regularMaterial, in: shape)
                .background(tint?.opacity(0.18) ?? .clear, in: shape)
                .overlay(shape.strokeBorder(borderColor, lineWidth: contrast == .increased ? 1.5 : 1))
        }
    }

    @available(macOS 26, *)
    private var resolvedGlass: Glass {
        var base: Glass = variant == .clear ? .clear : .regular
        if let tint { base = base.tint(tint) }
        if interactive { base = base.interactive() }
        return base
    }

    private var opaqueFallback: Color {
        if let tint { return tint.opacity(0.92) }
        return colorScheme == .dark ? Color(hex: 0x1A1824) : Color(nsColor: .controlBackgroundColor)
    }

    private var borderColor: Color {
        if contrast == .increased {
            return colorScheme == .dark ? Color.white.opacity(0.35) : Color.black.opacity(0.35)
        }
        return colorScheme == .dark ? Color.white.opacity(0.14) : Color.black.opacity(0.10)
    }
}

extension View {
    func launcherGlass<S: InsettableShape>(
        in shape: S,
        variant: LauncherGlassVariant = .regular,
        tint: Color? = nil,
        interactive: Bool = false
    ) -> some View {
        modifier(NativeGlassModifier(shape: shape, variant: variant, tint: tint, interactive: interactive))
    }

    @ViewBuilder
    func launcherBackgroundExtension() -> some View {
        if #available(macOS 26, *) {
            self.backgroundExtensionEffect()
        } else {
            self
        }
    }

    @ViewBuilder
    func launcherHiddenToolbarBackground() -> some View {
        if #available(macOS 15, *) {
            self.toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        } else {
            self
        }
    }
}

// MARK: - Hero Backdrop & Wordmark

/// Full-bleed static backdrop for the launcher stage: either the tester's custom picture
/// or the bundled Dusk skyline key art (falling back to a rich gradient).
/// Zero per-frame timers or idle GPU cost.
struct SceneBackground: View {
    var theme: Theme
    var art: NSImage?

    @MainActor private static var cachedThemeArt: [String: NSImage] = [:]

    private var resolvedArt: NSImage? {
        if let art { return art }
        return Self.bundledImage(named: theme.heroAssetName)
    }

    @MainActor
    static func bundledImage(named name: String) -> NSImage? {
        if let cached = cachedThemeArt[name] { return cached }
        guard let url = Bundle.module.url(forResource: name, withExtension: "jpg")
                ?? Bundle.main.url(forResource: name, withExtension: "jpg"),
              let image = NSImage(contentsOf: url) else { return nil }
        cachedThemeArt[name] = image
        return image
    }

    var body: some View {
        ZStack {
            LinearGradient(
                stops: [
                    .init(color: theme.canvasTop, location: 0.0),
                    .init(color: theme.canvasMid, location: 0.50),
                    .init(color: theme.canvasBottom, location: 1.0)
                ],
                startPoint: .top,
                endPoint: .bottom
            )

            if let backdrop = resolvedArt {
                Color.clear
                    .overlay {
                        Image(nsImage: backdrop)
                            .resizable()
                            .scaledToFill()
                    }
                    .clipped()

                // Calibrated cinematic readability scrim: lets skyline stay vivid while guaranteeing
                // crisp contrast under the left wordmark and right card.
                LinearGradient(
                    stops: [
                        .init(color: theme.canvasBottom.opacity(0.38), location: 0.0),
                        .init(color: theme.scrimTint.opacity(0.12), location: 0.25),
                        .init(color: theme.canvasMid.opacity(0.32), location: 0.65),
                        .init(color: theme.canvasBottom.opacity(0.76), location: 1.0)
                    ],
                    startPoint: .top,
                    endPoint: .bottom
                )

                RadialGradient(
                    colors: [theme.canvasBottom.opacity(0.58), .clear],
                    center: UnitPoint(x: 0.16, y: 0.56),
                    startRadius: 30,
                    endRadius: 480
                )
            } else {
                RadialGradient(
                    colors: [theme.horizonGlow.opacity(0.42), theme.canvasTop.opacity(0.14), .clear],
                    center: UnitPoint(x: 0.72, y: 0.24),
                    startRadius: 16,
                    endRadius: 540
                )
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

/// Iconic BareMetal VI emblem loaded from bundled transparent artwork with typographic fallback.
struct Wordmark: View {
    var theme: Theme
    var size: CGFloat = 190

    @MainActor private static let cachedLogo: NSImage? = {
        guard let url = Bundle.module.url(forResource: "baremetal-logo", withExtension: "png")
                ?? Bundle.main.url(forResource: "baremetal-logo", withExtension: "png") else { return nil }
        return NSImage(contentsOf: url)
    }()

    var body: some View {
        if let logo = Self.cachedLogo {
            Image(nsImage: logo)
                .resizable()
                .aspectRatio(contentMode: .fit)
                .frame(height: size)
                .shadow(color: .black.opacity(0.45), radius: 22, y: 8)
                .accessibilityLabel("BareMetal VI")
        } else {
            HStack(alignment: .firstTextBaseline, spacing: 0) {
                Text("BareMetal")
                    .font(.system(size: 54, weight: .bold, design: .default))
                    .tracking(-1.9)
                    .foregroundStyle(theme.inkPrimary)
                Text("VI")
                    .font(.system(size: 54, weight: .heavy, design: .default))
                    .foregroundStyle(
                        LinearGradient(
                            colors: [theme.accentSoft, theme.accent],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            }
            .fixedSize()
            .shadow(color: .black.opacity(0.35), radius: 16, y: 5)
            .accessibilityElement(children: .ignore)
            .accessibilityLabel("BareMetal VI")
        }
    }
}

/// Weighted, tactile primary button style for Play and primary hero actions.
struct LaunchButtonStyle: ButtonStyle {
    var top: Color
    var bottom: Color
    var ink: Color
    var hovering: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        let pressed = configuration.isPressed
        let shape = RoundedRectangle(cornerRadius: 14, style: .continuous)
        configuration.label
            .foregroundStyle(ink)
            .background {
                shape
                    .fill(LinearGradient(colors: [top, bottom], startPoint: .top, endPoint: .bottom))
                    .brightness(pressed ? -0.07 : (hovering ? 0.06 : 0))
            }
            .overlay {
                shape
                    .strokeBorder(
                        LinearGradient(
                            colors: [.white.opacity(pressed ? 0.18 : 0.38), .white.opacity(0.06)],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 1
                    )
            }
            .shadow(color: top.opacity(pressed ? 0.20 : 0.42), radius: pressed ? 5 : 18, y: pressed ? 2 : 7)
            .scaleEffect(pressed && !reduceMotion ? 0.985 : (hovering && !reduceMotion ? 1.012 : 1.0))
            .animation(reduceMotion ? nil : .snappy(duration: 0.16), value: pressed)
            .animation(reduceMotion ? nil : .snappy(duration: 0.18), value: hovering)
    }
}

/// Adaptive grouped container modeled on native macOS Settings sections.
struct SettingsSection<HeaderAccessory: View, Content: View>: View {
    @Environment(\.colorScheme) private var colorScheme
    var title: String?
    var footer: String?
    var padding: CGFloat = 14
    @ViewBuilder var headerAccessory: HeaderAccessory
    @ViewBuilder var content: Content

    init(
        _ title: String? = nil,
        footer: String? = nil,
        padding: CGFloat = 14,
        @ViewBuilder headerAccessory: () -> HeaderAccessory,
        @ViewBuilder content: () -> Content
    ) {
        self.title = title
        self.footer = footer
        self.padding = padding
        self.headerAccessory = headerAccessory()
        self.content = content()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            if title != nil || !(HeaderAccessory.self == EmptyView.self) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    if let title {
                        Text(title)
                            .font(.system(size: 12.5, weight: .semibold))
                            .foregroundStyle(.primary.opacity(0.88))
                    }
                    Spacer(minLength: 8)
                    headerAccessory
                }
                .padding(.horizontal, 2)
            }
            VStack(alignment: .leading, spacing: 10) {
                content
            }
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(sectionFill, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 12, style: .continuous)
                    .strokeBorder(sectionBorder, lineWidth: 1)
            )
            if let footer {
                Text(footer)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 2)
            }
        }
    }

    private var sectionFill: Color {
        colorScheme == .dark ? Color.white.opacity(0.045) : Color(nsColor: .controlBackgroundColor)
    }

    private var sectionBorder: Color {
        colorScheme == .dark ? Color.white.opacity(0.085) : Color.black.opacity(0.08)
    }
}

extension SettingsSection where HeaderAccessory == EmptyView {
    init(
        _ title: String? = nil,
        footer: String? = nil,
        padding: CGFloat = 14,
        @ViewBuilder content: () -> Content
    ) {
        self.init(title, footer: footer, padding: padding, headerAccessory: { EmptyView() }, content: content)
    }
}

/// Quiet 1pt hairline divider that adapts cleanly on dark stage and Settings surfaces.
struct Hairline: View {
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        Rectangle()
            .fill(colorScheme == .dark ? Color.white.opacity(0.08) : Color.black.opacity(0.08))
            .frame(height: 1)
    }
}

/// Recessed monospace badge for genuine technical tokens (commits, counts, flags).
struct MonoBadge: View {
    var text: String
    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        let isDark = colorScheme == .dark
        let ink: Color = Color.primary.opacity(0.84)
        let surface: Color = isDark ? Color.white.opacity(0.09) : Color.black.opacity(0.06)
        let shape = RoundedRectangle(cornerRadius: 5, style: .continuous)
        Text(text)
            .font(.system(size: 11, weight: .medium, design: .monospaced))
            .foregroundStyle(ink)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(surface, in: shape)
            .overlay(shape.strokeBorder(surface, lineWidth: 1))
    }
}
