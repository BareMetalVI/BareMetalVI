import Foundation

/// The keys of the chosen version, read from its own source: a list written down here would be wrong for one of them.
enum KeyMap: Equatable {
    /// Keys by what they do (`gameinput_bind.rs`), with the player's controls.txt over them.
    case actions([String: String])
    /// The keyboard stands in for a controller (`gameinput.rs`): keys by the button they press.
    case pad([PadButton: String])

    static func read(checkout: URL, controls: URL?, switches: [String: String] = [:]) -> KeyMap? {
        let folder = checkout.appendingPathComponent("crates/baremetal-hle/src/modules")
        func text(_ name: String) -> String? { try? String(contentsOf: folder.appendingPathComponent(name), encoding: .utf8) }
        if switches["BAREMETAL_KEYMAP"] != "pad", let source = text("gameinput_bind.rs") {
            let file = switches["BAREMETAL_CONTROLS_FILE"].map { URL(fileURLWithPath: $0) } ?? controls
            let actions = actions(source, own: file.flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? "")
            if !actions.isEmpty { return .actions(actions) }
        }
        guard let source = text("gameinput.rs") else { return nil }
        let pad = pad(source, mouse: switches["BAREMETAL_MOUSE_LOOK"] == "0" ? nil : text("gameinput_mouse_look.rs"))
        return pad.isEmpty ? nil : .pad(pad)
    }

    static func actions(_ source: String, own: String) -> [String: String] {
        var keys: [String: String] = [:]
        for match in source.matches(of: /\("([a-z_]+)", "([A-Z0-9, ]+)"\)/) { keys[String(match.1)] = String(match.2) }
        for line in own.split(whereSeparator: \.isNewline) {
            let parts = line.prefix { $0 != "#" && $0 != ";" }.split(separator: "=", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            if parts.count == 2, keys[parts[0].lowercased()] != nil { keys[parts[0].lowercased()] = parts[1].uppercased() }
        }
        return keys.mapValues { list in
            list == "NONE" ? "No key" : list.split(separator: ",").map { name($0.trimmingCharacters(in: .whitespaces)) }.joined(separator: " or ")
        }
    }

    static func pad(_ source: String, mouse: String?) -> [PadButton: String] {
        let buttons: [String: PadButton] = ["MENU": .menu, "VIEW": .view, "A": .south, "B": .east, "X": .west, "Y": .north, "UP": .up, "DOWN": .down,
                                            "LEFT": .left, "RIGHT": .right, "LEFT_SHOULDER": .leftBumper, "RIGHT_SHOULDER": .rightBumper,
                                            "LEFT_STICK": .leftClick, "RIGHT_STICK": .rightClick]
        let codes = ["0x09": "TAB", "0x0D": "ENTER", "0x20": "SPACE", "0x1B": "ESC", "0x08": "BACKSPACE",
                     "0x25": "LEFT", "0x26": "UP", "0x27": "RIGHT", "0x28": "DOWN"]
        var keys: [PadButton: [String]] = [:]
        // Only the table: other pairs of a number and a word may stand in the file.
        if let start = source.range(of: "FALLBACK_BUTTONS: [") {
            let table = source[start.upperBound...]
            for match in table[..<(table.range(of: "];")?.lowerBound ?? table.endIndex)].matches(of: /\((0x[0-9A-F]{2}|b'[A-Z0-9]'), ([A-Z_]+)\)/) {
                guard let button = buttons[String(match.2)] else { continue }
                let code = String(match.1)
                keys[button, default: []].append(name(codes[code] ?? String(code.dropFirst(2).prefix(1))))
            }
        }
        for (button, field) in [(PadButton.leftTrigger, "left_trigger"), (.rightTrigger, "right_trigger")] {
            if let mouse, let match = mouse.firstMatch(of: try! Regex("\(field): .*MOUSE_(LEFT|RIGHT)", as: (Substring, Substring).self)) {
                keys[button, default: []].append(match.1 == "LEFT" ? "Left click" : "Right click")
            }
            if let match = source.firstMatch(of: try! Regex("\(field): on\\(b'([A-Z])'\\)", as: (Substring, Substring).self)) {
                keys[button, default: []].append(String(match.1))
            }
        }
        // Up, left, down, right, as the keys lie.
        func stick(_ side: String) -> String? {
            func axis(_ name: String) -> (Substring, Substring)? {
                source.firstMatch(of: try! Regex("\(side)_\(name): on\\(b'([A-Z])'\\) - on\\(b'([A-Z])'\\)", as: (Substring, Substring, Substring).self)).map { ($0.1, $0.2) }
            }
            guard let x = axis("x"), let y = axis("y") else { return nil }
            return "\(y.0) \(x.1) \(y.1) \(x.0)"
        }
        var all = keys.mapValues { $0.joined(separator: " or ") }
        all[.leftStick] = stick("left")
        all[.rightStick] = mouse == nil ? stick("right") : "Mouse"
        return all
    }

    /// A key as it is called on the keyboard of a Mac.
    static func name(_ key: String) -> String {
        let names = ["MOUSE1": "Left click", "MOUSE2": "Right click", "MOUSE3": "Middle click", "MOUSE4": "Mouse button 4", "MOUSE5": "Mouse button 5",
                     "SHIFT": "Shift", "CTRL": "Control", "ALT": "Option", "TAB": "Tab", "SPACE": "Space", "ESC": "Esc", "ENTER": "Return",
                     "BACKSPACE": "Delete", "CAPSLOCK": "Caps Lock", "UP": "Arrow up", "DOWN": "Arrow down", "LEFT": "Arrow left", "RIGHT": "Arrow right"]
        return names[key] ?? (key.hasPrefix("NUM") ? "Keypad \(key.dropFirst(3))" : key)
    }

    /// nil when the version has no key for it.
    func keys(for control: Control) -> String? {
        switch self {
        case .pad(let keys): return control.pad.compactMap { keys[$0] }.joined(separator: " and ").nonEmpty
        case .actions(let keys):
            if control.actions.isEmpty { return "Mouse" }
            let found = control.actions.compactMap { keys[$0] }
            // Four keys that lie together are read as one.
            return found.joined(separator: found.allSatisfy { $0.count == 1 } && found.count > 2 ? " " : " and ").nonEmpty
        }
    }
}

private extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}
