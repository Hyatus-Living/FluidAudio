import XCTest

@testable import FluidAudio

final class TdtWordBoostTests: XCTestCase {

    private let vocab: [Int: String] = [
        1: " Za",
        2: " Ze",
        3: "nd",
        4: " the",
        5: ",",
        8192: "<blank>",
    ]
    private let blankId = 8192

    func testShortWordsAreIgnored() {
        XCTAssertTrue(TdtWordBoost(words: ["Al", "PL"]).isEmpty)
        XCTAssertFalse(TdtWordBoost(words: ["Zendesk"]).isEmpty)
    }

    func testAdvanceTracksTheWordBeingSpelled() {
        XCTAssertEqual(TdtWordBoost.advance("", piece: " Ze").word, "ze")
        XCTAssertTrue(TdtWordBoost.advance("", piece: " Ze").startsWord)
        XCTAssertEqual(TdtWordBoost.advance("ze", piece: "nd").word, "zend")
        XCTAssertFalse(TdtWordBoost.advance("ze", piece: "nd").startsWord)
        XCTAssertEqual(TdtWordBoost.advance("zend", piece: ",").word, "")
        XCTAssertTrue(TdtWordBoost.advance("zend", piece: ",").startsWord)
    }

    func testBonusPerCharacterAndBackoff() {
        let boost = TdtWordBoost(words: ["Zendesk", "Hyatus", "HyatusOS"], weightPerCharacter: 1, minimumPrefix: 2)
        XCTAssertEqual(boost.bonus(after: "", piece: " Ze"), 2)
        XCTAssertEqual(boost.bonus(after: "ze", piece: "nd"), 2)
        // Leaving a half-spelled word gives back what it gained.
        XCTAssertEqual(boost.bonus(after: "zend", piece: " the"), -4)
        XCTAssertEqual(boost.bonus(after: "zend", piece: "ing"), -4)
        // A finished word ends freely, and a longer boosted word gains only its added characters.
        XCTAssertEqual(boost.bonus(after: "hyatus", piece: " the"), 0)
        XCTAssertEqual(boost.bonus(after: "hyatus", piece: "O"), 1)
        XCTAssertEqual(boost.bonus(after: "hyatus", piece: "'s"), 0)
        // One letter is below the minimum prefix.
        XCTAssertEqual(boost.bonus(after: "", piece: " Z"), 0)
    }

    func testApplyPicksTheBoostedCandidate() {
        let boost = TdtWordBoost(words: ["Zendesk"], weightPerCharacter: 1.5)
        var label = 1
        var score: Float = 0.9
        let changed = boost.apply(
            label: &label, score: &score, topKIds: [1, 2, 4], topKLogits: [5.0, 3.0, 1.0],
            vocabulary: vocab, blankId: blankId, word: "")
        XCTAssertTrue(changed)
        XCTAssertEqual(label, 2)
        XCTAssertLessThan(score, 0.5)
    }

    func testApplyKeepsAClearWinnerAndNeverTouchesBlank() {
        let boost = TdtWordBoost(words: ["Zendesk"], weightPerCharacter: 1.5)
        var label = 1
        var score: Float = 0.9
        XCTAssertFalse(
            boost.apply(
                label: &label, score: &score, topKIds: [1, 2], topKLogits: [9.0, 3.0],
                vocabulary: vocab, blankId: blankId, word: ""))
        XCTAssertEqual(label, 1)

        var blank = blankId
        XCTAssertFalse(
            boost.apply(
                label: &blank, score: &score, topKIds: [blankId, 2], topKLogits: [3.0, 2.9],
                vocabulary: vocab, blankId: blankId, word: ""))
        XCTAssertEqual(blank, blankId)
    }
}
