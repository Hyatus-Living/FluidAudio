import CoreML
import Foundation

/// Words the v3 TDT decoder leans toward while it decodes: names and terms a
/// user dictates often, which the model alone writes as other words
/// ("Zandesk" for "Zendesk", "Fizer" for "Faiza").
///
/// At each non-blank decision the decoder compares the joint's top-K
/// candidates. A candidate that spells more of a boosted word gains
/// `weightPerCharacter` logits per character it adds; one that leaves a word
/// half spelled loses what that word had gained. A blank decision is never
/// changed, so boosting replaces tokens but never adds or drops one.
///
/// A boosted change must pay off by the end of its word: when the word ends
/// without spelling a boosted word ("one" pushed toward "Mansoor" ends as
/// "man"), the decoder goes back to where the change began and decodes that
/// word without boosting.
///
/// Matching ignores case and anything but letters and digits; words shorter
/// than three characters are ignored.
public struct TdtWordBoost: Sendable {
    /// Normalized words (lowercase letters and digits).
    let words: Set<String>
    /// Every start of every normalized word.
    let prefixes: Set<String>
    /// Logits gained per character of a boosted word.
    public let weightPerCharacter: Float
    /// A word gains nothing until this much of it is spelled.
    public let minimumPrefix: Int

    /// - Parameters:
    ///   - words: Words or phrases to lean toward; phrases are split into words.
    ///   - weightPerCharacter: Logits gained per character of a boosted word.
    ///   - minimumPrefix: Characters a word needs before it gains anything.
    public init(words: [String], weightPerCharacter: Float = 2.5, minimumPrefix: Int = 2) {
        var normalized = Set<String>()
        for phrase in words {
            for word in phrase.split(whereSeparator: { $0.isWhitespace || $0 == "-" || $0 == "/" }) {
                let key = Self.normalize(word)
                if key.count >= 3 { normalized.insert(key) }
            }
        }
        var prefixes = Set<String>()
        for word in normalized {
            var prefix = ""
            for character in word {
                prefix.append(character)
                prefixes.insert(prefix)
            }
        }
        self.words = normalized
        self.prefixes = prefixes
        self.weightPerCharacter = weightPerCharacter
        self.minimumPrefix = max(1, minimumPrefix)
    }

    public var isEmpty: Bool { words.isEmpty }

    static func normalize<S: StringProtocol>(_ text: S) -> String {
        String(text.lowercased().filter { $0.isLetter || $0.isNumber })
    }

    /// The word being spelled after `piece` follows `word`, and whether `piece` began a new one.
    /// A piece without letters or digits ends the word.
    static func advance(_ word: String, piece: String) -> (word: String, startsWord: Bool) {
        let key = normalize(piece)
        if key.isEmpty { return ("", true) }
        if piece.hasPrefix(" ") || piece.hasPrefix("\u{2581}") { return (key, true) }
        return (word + key, false)
    }

    /// What a partly spelled word has gained so far.
    func gain(_ word: String) -> Float {
        guard word.count >= minimumPrefix, prefixes.contains(word) else { return 0 }
        return weightPerCharacter * Float(word.count)
    }

    /// The logits `piece` gains (or loses) when it follows `word`.
    func bonus(after word: String, piece: String) -> Float {
        let next = Self.advance(word, piece: piece)
        // A finished word keeps what it gained: it may end, or go on ("Zendesk's"), freely.
        let finished = words.contains(word)
        if next.startsWord { return gain(next.word) - (finished ? 0 : gain(word)) }
        // Going on into a longer boosted word gains only the characters added ("Hyatus" to "HyatusOS").
        if prefixes.contains(next.word) { return gain(next.word) - gain(word) }
        return finished ? 0 : -gain(word)
    }

    /// Replace a non-blank `label` with the top-K candidate that scores best once boosted.
    /// Returns whether the label changed.
    @discardableResult
    func apply(
        label: inout Int,
        score: inout Float,
        topKIds: [Int]?,
        topKLogits: [Float]?,
        vocabulary: [Int: String]?,
        blankId: Int,
        word: String
    ) -> Bool {
        guard label != blankId, !words.isEmpty,
            let topKIds, let topKLogits, let vocabulary
        else { return false }
        let count = min(topKIds.count, topKLogits.count)
        var best = -1
        var bestValue = -Float.infinity
        var hasLabel = false
        for index in 0..<count {
            let id = topKIds[index]
            guard id != blankId, let piece = vocabulary[id] else { continue }
            if id == label { hasLabel = true }
            let value = topKLogits[index] + bonus(after: word, piece: piece)
            if value > bestValue {
                bestValue = value
                best = index
            }
        }
        guard hasLabel, best >= 0, topKIds[best] != label else { return false }
        label = topKIds[best]

        var maxLogit = -Float.infinity
        for index in 0..<count where topKLogits[index] > maxLogit { maxLogit = topKLogits[index] }
        var sum: Float = 0
        for index in 0..<count { sum += expf(topKLogits[index] - maxLogit) }
        score = sum > 0 ? expf(topKLogits[best] - maxLogit) / sum : 0
        return true
    }
}

extension TdtDecoderState {
    /// A copy sharing no arrays with this state; the decoder writes its LSTM state in place.
    func independentCopy() throws -> TdtDecoderState {
        var copy = try TdtDecoderState(from: self)
        if let output = predictorOutput {
            let array = try MLMultiArray(shape: output.shape, dataType: output.dataType)
            array.copyData(from: output)
            copy.predictorOutput = array
        }
        return copy
    }
}
