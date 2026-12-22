import Testing
import MLX
@testable import KokoroSwift

@Test func packageConfigurationLoadsFromModuleBundle() {
  let config = KokoroConfig.loadConfig()
  #expect(config.nToken > 0)
}

@Test func alignmentValuesExpandDurationsIntoContiguousOneHotRows() {
  let alignment = KokoroTTS.alignmentValues(durations: [2, 1, 3], rowCount: 3)

  #expect(alignment.totalFrames == 6)
  #expect(alignment.values == [
    1, 1, 0, 0, 0, 0,
    0, 0, 1, 0, 0, 0,
    0, 0, 0, 1, 1, 1,
  ])
}

@Test func alignmentValuesPreserveUnusedRowsAndMinimumDurations() {
  let alignment = KokoroTTS.alignmentValues(durations: [1, 1, 1], rowCount: 5)

  #expect(alignment.totalFrames == 3)
  #expect(alignment.values == [
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    0, 0, 0,
    0, 0, 0,
  ])
}

@Test func alignmentValuesHandleVariedDurationsDeterministically() {
  let durations: [Int32] = [4, 2, 7, 1, 3, 5, 2]
  let first = KokoroTTS.alignmentValues(durations: durations, rowCount: durations.count)
  let second = KokoroTTS.alignmentValues(durations: durations, rowCount: durations.count)

  #expect(first.totalFrames == 24)
  #expect(first.values == second.values)
  #expect(first.values.filter { $0 == 1 }.count == 24)
  #expect(first.values.allSatisfy { $0 == 0 || $0 == 1 })
}

@Test func durationBudgetAcceptsBoundary() throws {
  try KokoroTTS.validateDurationBudget(totalFrames: 700, maximumFrames: 700)
}

@Test func durationBudgetRejectsFirstFrameOverBoundary() {
  #expect(throws: KokoroTTS.KokoroTTSError.durationLimitExceeded(
    totalFrames: 701,
    maximumFrames: 700
  )) {
    try KokoroTTS.validateDurationBudget(totalFrames: 701, maximumFrames: 700)
  }
}

@Test func durationBudgetRejectsInvalidMaximum() {
  #expect(throws: KokoroTTS.KokoroTTSError.durationLimitExceeded(
    totalFrames: 0,
    maximumFrames: 0
  )) {
    try KokoroTTS.validateDurationBudget(totalFrames: 0, maximumFrames: 0)
  }
}

@Test func lstmHandlesZeroLengthSequenceWithoutTrappingUnderWithError() throws {
  let inputSize = 4
  let hiddenSize = 2
  let lstm = LSTM(
    inputSize: inputSize,
    hiddenSize: hiddenSize,
    wxForward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whForward: MLXArray.zeros([4 * hiddenSize, hiddenSize]),
    wxBackward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whBackward: MLXArray.zeros([4 * hiddenSize, hiddenSize])
  )

  // Calling LSTM directly on a 0-frame tensor under MLX.withError previously
  // called MLX.stacked([]) -> null MLXArray -> SIGTRAP in MLXArray+Indexing.
  let output = try MLX.withError {
    let alignedEncoding = MLXArray.zeros([1, inputSize, 0])
    let (result, states) = lstm(alignedEncoding.transposed(0, 2, 1))
    #expect(states.0.0.shape == [1, hiddenSize])
    #expect(states.1.0.shape == [1, hiddenSize])
    return result
  }
  #expect(output.shape == [1, 0, hiddenSize * 2])
}

@Test func lstmDoesNotTrapOnErroredInputUnderWithError() {
  let inputSize = 4
  let hiddenSize = 2
  let lstm = LSTM(
    inputSize: inputSize,
    hiddenSize: hiddenSize,
    wxForward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whForward: MLXArray.zeros([4 * hiddenSize, hiddenSize]),
    wxBackward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whBackward: MLXArray.zeros([4 * hiddenSize, hiddenSize])
  )

  #expect(throws: MLXError.self) {
    _ = try MLX.withError {
      // Trigger an MLX error that leaves `errored` as an empty/null MLXArray (ndim == 0).
      let errored = MLXArray([Float](repeating: 0, count: 6), [2, 3]) + MLXArray([Float](repeating: 0, count: 10), [2, 5])
      return lstm(errored).0
    }
  }
}

@Test func validateDurationsRejectsZeroNegativeEmptyAndOversizedRowCount() {
  #expect(throws: KokoroTTS.KokoroTTSError.invalidDurations) {
    _ = try KokoroTTS.validateDurations([0, 0, 0], rowCount: 3, maximumFrames: 700)
  }
  #expect(throws: KokoroTTS.KokoroTTSError.invalidDurations) {
    _ = try KokoroTTS.validateDurations([2, -1, 3], rowCount: 3, maximumFrames: 700)
  }
  #expect(throws: KokoroTTS.KokoroTTSError.invalidDurations) {
    _ = try KokoroTTS.validateDurations([], rowCount: 3, maximumFrames: 700)
  }
  #expect(throws: KokoroTTS.KokoroTTSError.invalidDurations) {
    _ = try KokoroTTS.validateDurations([1, 1, 1, 1], rowCount: 3, maximumFrames: 700)
  }
  #expect(throws: KokoroTTS.KokoroTTSError.durationLimitExceeded(totalFrames: 701, maximumFrames: 700)) {
    _ = try KokoroTTS.validateDurations([701], rowCount: 1, maximumFrames: 700)
  }
}

@Test func createAlignmentTargetRejectsZeroDurationsBeforeZeroFrameGraph() {
  #expect(throws: KokoroTTS.KokoroTTSError.invalidDurations) {
    _ = try KokoroTTS.createAlignmentTarget(
      durations: MLXArray([Int32(0), 0, 0]),
      batchSize: 3,
      maximumDurationFrames: 700
    )
  }
}

@Test func createAlignmentTargetSurfacesDeferredMLXErrorBeforeInspectingDurations() {
  for candidate: [Int32] in [[0, 0, 0], [-1, -2, -3], [500, 500, 500]] {
    #expect(throws: MLXError.self) {
      _ = try MLX.withError { errorBox in
        // Simulate an upstream MLX failure recorded in the scoped ErrorBox
        // (such as a rejected Metal command buffer on iOS backgrounding).
        _ = MLXArray([Float](repeating: 0, count: 6), [2, 3]) + MLXArray([Float](repeating: 0, count: 10), [2, 5])
        return try KokoroTTS.createAlignmentTarget(
          durations: MLXArray(candidate),
          batchSize: 3,
          maximumDurationFrames: 700,
          errorBox: errorBox
        )
      }
    }
  }
}

@Test func lstmProducesExpectedShapeForNonEmptySequence() throws {
  let inputSize = 4
  let hiddenSize = 3
  let lstm = LSTM(
    inputSize: inputSize,
    hiddenSize: hiddenSize,
    wxForward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whForward: MLXArray.zeros([4 * hiddenSize, hiddenSize]),
    wxBackward: MLXArray.zeros([4 * hiddenSize, inputSize]),
    whBackward: MLXArray.zeros([4 * hiddenSize, hiddenSize])
  )

  let (output, states) = lstm(MLXArray.zeros([1, 5, inputSize]))
  #expect(output.shape == [1, 5, hiddenSize * 2])
  #expect(states.0.0.shape == [1, hiddenSize])
  #expect(states.0.1.shape == [1, hiddenSize])
  #expect(states.1.0.shape == [1, hiddenSize])
  #expect(states.1.1.shape == [1, hiddenSize])
}
