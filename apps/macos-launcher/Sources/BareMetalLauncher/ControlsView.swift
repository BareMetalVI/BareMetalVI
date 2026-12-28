import SwiftUI

/// A button of a game controller: its sign and name on both kinds of pad.
enum PadButton: String, CaseIterable {
    case south, east, west, north, leftBumper, rightBumper, leftTrigger, rightTrigger
    case leftStick, rightStick, leftClick, rightClick, up, down, left, right, menu, view

    /// Symbol and spoken name.
    func sign(playStation: Bool) -> (symbol: String, name: String) {
        switch self {
        case .south: playStation ? ("xmark.circle", "Cross") : ("a.circle", "A")
        case .east: playStation ? ("circle.circle", "Circle") : ("b.circle", "B")
        case .west: playStation ? ("square.circle", "Square") : ("x.circle", "X")
        case .north: playStation ? ("triangle.circle", "Triangle") : ("y.circle", "Y")
        case .leftBumper: playStation ? ("l1.button.roundedbottom.horizontal", "L1") : ("lb.button.roundedbottom.horizontal", "LB")
        case .rightBumper: playStation ? ("r1.button.roundedbottom.horizontal", "R1") : ("rb.button.roundedbottom.horizontal", "RB")
        case .leftTrigger: playStation ? ("l2.button.roundedtop.horizontal", "L2") : ("lt.button.roundedtop.horizontal", "LT")
        case .rightTrigger: playStation ? ("r2.button.roundedtop.horizontal", "R2") : ("rt.button.roundedtop.horizontal", "RT")
        case .leftStick: ("l.joystick", "Left stick")
        case .rightStick: ("r.joystick", "Right stick")
        case .leftClick: ("l.joystick.press.down", playStation ? "L3" : "Press left stick")
        case .rightClick: ("r.joystick.press.down", playStation ? "R3" : "Press right stick")
        case .up: ("dpad.up.filled", "Up")
        case .down: ("dpad.down.filled", "Down")
        case .left: ("dpad.left.filled", "Left")
        case .right: ("dpad.right.filled", "Right")
        case .menu: playStation ? ("line.3.horizontal", "Options") : ("line.3.horizontal.circle", "Menu")
        case .view: playStation ? ("hand.tap", "Touchpad") : ("rectangle.on.rectangle.circle", "View")
        }
    }
}

struct Control: Identifiable {
    var what: String
    /// Its names in the version's own key map; none for the mouse's movement.
    var actions: [String]
    var pad: [PadButton]
    var id: String { what }

    static let table: [(title: String, controls: [Control])] = [
        ("On foot", [
            Control(what: "Walk", actions: ["forward", "left", "back", "right"], pad: [.leftStick]),
            Control(what: "Look around", actions: [], pad: [.rightStick]),
            Control(what: "Run", actions: ["sprint"], pad: [.leftClick]),
            Control(what: "Jump or climb", actions: ["jump"], pad: [.south]),
            Control(what: "Crouch", actions: ["crouch"], pad: [.east]),
            Control(what: "Get in or out of a car", actions: ["vehicle"], pad: [.north]),
            Control(what: "Talk or use", actions: ["interact"], pad: [.right]),
            Control(what: "Aim", actions: ["aim"], pad: [.leftTrigger]),
            Control(what: "Shoot", actions: ["shoot"], pad: [.rightTrigger]),
            Control(what: "Reload", actions: ["reload"], pad: [.east]),
            Control(what: "Hit", actions: ["melee"], pad: [.west]),
            Control(what: "Take cover", actions: ["cover"], pad: [.rightBumper]),
            Control(what: "Choose a weapon (hold)", actions: ["weapon_wheel"], pad: [.leftBumper]),
            Control(what: "Look behind you", actions: ["look_behind"], pad: [.rightClick]),
        ]),
        ("In a car or boat", [
            Control(what: "Drive", actions: ["drive_gas"], pad: [.rightTrigger]),
            Control(what: "Brake or go back", actions: ["drive_brake"], pad: [.leftTrigger]),
            Control(what: "Steer", actions: ["drive_left", "drive_right"], pad: [.leftStick]),
            Control(what: "Handbrake", actions: ["drive_handbrake"], pad: [.south]),
            Control(what: "Horn", actions: ["drive_horn"], pad: [.leftClick]),
            Control(what: "Radio", actions: ["drive_radio"], pad: [.left]),
            Control(what: "Lights", actions: ["drive_headlights"], pad: [.west]),
            Control(what: "Shoot from the car", actions: ["drive_shoot"], pad: [.rightBumper]),
        ]),
        ("Phone, map and menus", [
            Control(what: "Phone", actions: ["phone"], pad: [.up]),
            Control(what: "Map", actions: ["map"], pad: [.view]),
            Control(what: "Pause", actions: ["menu"], pad: [.menu]),
            Control(what: "Choose", actions: ["confirm"], pad: [.south]),
            Control(what: "Back", actions: ["cancel"], pad: [.east]),
        ]),
    ]
}

/// What to press, for the keyboard and both kinds of controller, side by side.
struct ControlsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                Label(model.controllers.name.map { "\($0) is connected. Just press Play." }
                      ?? "To use a controller, connect it by cable, or in System Settings under Bluetooth. The game finds it by itself.",
                      systemImage: "gamecontroller.fill")
                ForEach(Control.table, id: \.title) { section in
                    VStack(alignment: .leading, spacing: 8) {
                        Text(section.title).font(.title2.weight(.semibold)).accessibilityAddTraits(.isHeader)
                        Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 9) {
                            GridRow {
                                Text("What").frame(maxWidth: .infinity, alignment: .leading)
                                Label("Keyboard and mouse", systemImage: "keyboard")
                                Label("PlayStation", systemImage: "playstation.logo")
                                Label("Xbox", systemImage: "xbox.logo")
                            }
                            .font(.callout.weight(.medium))
                            .foregroundStyle(.secondary)
                            .accessibilityHidden(true)
                            ForEach(section.controls) { row($0) }
                        }
                        .padding(14)
                        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                    }
                }
                switch model.keyMap {
                case nil: Text("The keys appear here when the game is set up.").foregroundStyle(.secondary)
                case .pad: Text("In this version the keyboard and mouse press the buttons of a controller, so some keys may surprise you. Click once in the game so that it takes the mouse. Esc gives it back.").foregroundStyle(.secondary)
                case .actions: Text("Click once in the game so that it takes the mouse. F12 gives it back.").foregroundStyle(.secondary)
                }
            }
            .padding(24)
        }
        // The player may have changed controls.txt meanwhile.
        .onAppear { model.loadKeys() }
    }

    @ViewBuilder
    private func row(_ control: Control) -> some View {
        let keys = model.keyMap?.keys(for: control) ?? "–"
        Divider()
        GridRow {
            Text(control.what)
            Text(keys).fontWeight(.medium)
            signs(control.pad, playStation: true)
            signs(control.pad, playStation: false)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(control.what). Keyboard and mouse: \(keys). PlayStation: \(names(control.pad, true)). Xbox: \(names(control.pad, false)).")
    }

    private func names(_ pad: [PadButton], _ playStation: Bool) -> String {
        pad.map { $0.sign(playStation: playStation).name }.joined(separator: " and ")
    }

    private func signs(_ pad: [PadButton], playStation: Bool) -> some View {
        HStack(spacing: 6) {
            ForEach(pad, id: \.self) { Image(systemName: $0.sign(playStation: playStation).symbol).font(.title2) }
            Text(names(pad, playStation)).font(.callout).foregroundStyle(.secondary)
        }
        .frame(minWidth: 120, alignment: .leading)
    }
}
