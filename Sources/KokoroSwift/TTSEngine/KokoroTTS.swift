//
//  Kokoro-tts-lib
//
import Foundation
import MLX
import MLXNN
import MLXUtilsLibrary

/// Main class that encapsulates the complete Kokoro text-to-speech pipeline.
///
/// KokoroTTS converts text input into audio output by:
/// 1. Processing text through grapheme-to-phoneme (G2P) conversion
/// 2. Encoding the phonemes using BERT-based embeddings
/// 3. Predicting duration and prosody for natural speech
/// 4. Generating audio through a decoder network
///
/// Example usage:
/// ```swift
/// let tts = KokoroTTS(modelPath: modelURL, g2p: .misaki)
/// let audioData = try tts.generateAudio(voice: voiceEmbedding,
///                                       language: .english,
///                                       text: "Hello world",
///                                       speed: 1.0)
/// ```
public final class KokoroTTS {
  /// Errors from the TTS side
  public enum KokoroTTSError: Error, Equatable {
    /// Thrown when input text exceeds maximum token count
    case tooManyTokens
    /// Thrown before alignment and decoder graph construction when a voice's
    /// predicted duration would exceed the caller's memory-safe frame budget.
    case durationLimitExceeded(totalFrames: Int, maximumFrames: Int)
    /// Thrown when predicted phoneme durations are empty, negative, overflow,
    /// or sum to zero frames (for example after an aborted GPU evaluation or
    /// non-positive speed).
    case invalidDurations
  }
  
  /// BERT model for encoding phoneme sequences
  private let bert: CustomAlbert!
  
  /// Linear layer to project BERT embeddings
  private let bertEncoder: Linear!
  
  /// Encoder for duration prediction features
  private let durationEncoder: DurationEncoder!
  
  /// Bidirectional LSTM for duration prediction
  private let predictorLSTM: LSTM!
  
  /// Projection layer for final duration values
  private let durationProj: Linear!
  
  /// Predictor for prosodic features (F0, pitch)
  private let prosodyPredictor: ProsodyPredictor!
  
  /// Text encoder that processes phoneme sequences
  private let textEncoder: TextEncoder!
  
  /// Decoder that generates audio from encoded features
  private let decoder: Decoder!
  
  /// Grapheme-to-phoneme processor for text conversion
  private let g2pProcessor: G2PProcessor?
  
  /// Currently active language (cached to avoid reinitializing G2P)
  private var chosenLanguage: Language = .none

  /// OOV BART fallback lookups/hits from the most recent `generateAudio` call.
  public private(set) var lastG2PFallbackLookups = 0
  public private(set) var lastG2PFallbackHits = 0
  
  /// Initializes the Kokoro TTS engine with model weights and G2P processor.
  /// - Parameters:
  ///   - modelPath: URL to the directory containing model weights
  ///   - g2p: Grapheme-to-phoneme processor type (default: Misaki)
  public init(modelPath: URL, g2p: G2P = .misaki) {
    // Load and sanitize model weights
    let sanitizedWeights = WeightLoader.loadWeights(modelPath: modelPath)
    let config = KokoroConfig.loadConfig()
    
    // Initialize BERT model for phoneme encoding
    bert = CustomAlbert(
      weights: sanitizedWeights,
      config: AlbertModelArgs(
        numHiddenLayers: config.plbert.numHiddenLayers,
        numAttentionHeads: config.plbert.numAttentionHeads,
        hiddenSize: config.plbert.hiddenSize,
        intermediateSize: config.plbert.intermediateSize,
        vocabSize: config.nToken
      )
    )
    
    // Initialize BERT output encoder
    bertEncoder = Linear(
      weight: sanitizedWeights["bert_encoder.weight"]!,
      bias: sanitizedWeights["bert_encoder.bias"]!
    )
    
    // Initialize duration prediction components
    durationEncoder = DurationEncoder(
      weights: sanitizedWeights,
      dModel: config.hiddenDim,
      styDim: config.styleDim,
      nlayers: config.nLayer
    )

    // Initialize bidirectional LSTM for duration prediction
    predictorLSTM = LSTM(
      inputSize: config.hiddenDim + config.styleDim,
      hiddenSize: config.hiddenDim / 2,
      wxForward: sanitizedWeights["predictor.lstm.weight_ih_l0"]!,
      whForward: sanitizedWeights["predictor.lstm.weight_hh_l0"]!,
      biasIhForward: sanitizedWeights["predictor.lstm.bias_ih_l0"]!,
      biasHhForward: sanitizedWeights["predictor.lstm.bias_hh_l0"]!,
      wxBackward: sanitizedWeights["predictor.lstm.weight_ih_l0_reverse"]!,
      whBackward: sanitizedWeights["predictor.lstm.weight_hh_l0_reverse"]!,
      biasIhBackward: sanitizedWeights["predictor.lstm.bias_ih_l0_reverse"]!,
      biasHhBackward: sanitizedWeights["predictor.lstm.bias_hh_l0_reverse"]!
    )

    // Initialize duration projection layer
    durationProj = Linear(
      weight: sanitizedWeights["predictor.duration_proj.linear_layer.weight"]!,
      bias: sanitizedWeights["predictor.duration_proj.linear_layer.bias"]!
    )

    // Initialize prosody predictor (F0, pitch, etc.)
    prosodyPredictor = ProsodyPredictor(
      weights: sanitizedWeights,
      styleDim: config.styleDim,
      dHid: config.hiddenDim
    )

    // Initialize text encoder
    textEncoder = TextEncoder(
      weights: sanitizedWeights,
      channels: config.hiddenDim,
      kernelSize: config.textEncoderKernelSize,
      depth: config.nLayer,
      nSymbols: config.nToken
    )

    // Initialize audio decoder
    decoder = Decoder(
      weights: sanitizedWeights,
      dimIn: config.hiddenDim,
      styleDim: config.styleDim,
      dimOut: config.nMels,
      resblockKernelSizes: config.istftNet.resblockKernelSizes,
      upsampleRates: config.istftNet.upsampleRates,
      upsampleInitialChannel: config.istftNet.upsampleInitialChannel,
      resblockDilationSizes: config.istftNet.resblockDilationSizes,
      upsampleKernelSizes: config.istftNet.upsampleKernelSizes,
      genIstftNFft: config.istftNet.genIstftNFFT,
      genIstftHopSize: config.istftNet.genIstftHopSize
    )

    // Initialize G2P processor for text-to-phoneme conversion
    g2pProcessor = try? G2PFactory.createG2PProcessor(engine: g2p)
  }
  
  /// Generates audio from text using the specified voice and parameters.
  ///
  /// This method performs the complete TTS pipeline:
  /// 1. Converts text to phonemes (G2P)
  /// 2. Tokenizes and encodes phonemes
  /// 3. Predicts duration and prosody
  /// 4. Generates audio waveform
  ///
  /// - Parameters:
  ///   - voice: Voice embedding array (contains speaker characteristics)
  ///   - language: Target language for pronunciation
  ///   - text: Input text to synthesize
  ///   - speed: Speech speed multiplier (1.0 = normal, >1.0 = faster, <1.0 = slower)
  ///   - predictTimestamps: Whether to mutate returned tokens with predicted timestamps.
  ///     Defaults to `true` for source and behavior compatibility. Disable this when
  ///     the caller only needs audio to avoid unnecessary host synchronization.
  ///   - maximumDurationFrames: Largest decoder graph to construct. Each frame is
  ///     25 ms of output audio. Defaults to the on-device memory-safe budget.
  /// - Returns: Array of audio samples as Float values
  /// - Throws: `KokoroTTSError.tooManyTokens` if text is too long,
  ///           `KokoroTTSError.durationLimitExceeded` if the selected voice predicts
  ///           an unsafe graph, or `G2PProcessorError` if G2P processing fails
  public func generateAudio(
    voice: MLXArray,
    language: Language,
    text: String,
    speed: Float = 1.0,
    predictTimestamps: Bool = true,
    maximumDurationFrames: Int = Constants.maxDurationFrames
  ) throws -> ([Float], [MToken]?) {
    guard speed.isFinite, speed > 0 else {
      throw KokoroTTSError.invalidDurations
    }

    // Update language if it has changed
    try updateLanguageIfNeeded(language)

    // Start performance timing
    BenchmarkTimer.reset()
    BenchmarkTimer.startTimer(Constants.bm_TTS)
    defer { BenchmarkTimer.stopTimer(Constants.bm_TTS) }

    // Step 1: Convert text to phonemes
    let (phonemizedText, tokenArray) = try phonemizeText(text)

    // Scope MLX error collection here so host-synchronization boundaries
    // (especially duration evaluation) fail immediately on a rejected Metal
    // command buffer instead of feeding zeroed/stale GPU memory into downstream
    // Swift indexing or preconditions.
    return try MLX.withError { errorBox in
      // Step 2: Tokenize and prepare input
      let (paddedInputIds, attentionMask, inputLengths, textMask, inputIds) = try prepareInputTensors(phonemizedText)
      try errorBox.check()

      // Step 3: Extract style embeddings from voice
      let (globalStyle, acousticStyle) = try extractStyleEmbeddings(from: voice, tokenCount: inputIds.count)
      try errorBox.check()

      // Step 4: Encode text with BERT and predict duration
      let durationFeatures = encodeBERTAndDuration(
        inputIds: paddedInputIds,
        attentionMask: attentionMask,
        inputLengths: inputLengths,
        textMask: textMask,
        style: globalStyle
      )
      try errorBox.check()

      // Step 5: Predict phoneme durations
      let (predictedDurations, alignmentTarget) = try predictDurations(
        features: durationFeatures,
        batchSize: paddedInputIds.shape[1],
        speed: speed,
        maximumDurationFrames: maximumDurationFrames,
        errorBox: errorBox
      )
      try errorBox.check()

      // Step 6: Generate aligned encodings
      let alignedEncoding = durationFeatures.transposed(0, 2, 1).matmul(alignmentTarget)
      try errorBox.check()

      // Step 7: Predict prosody (F0, pitch)
      let (f0Prediction, nPrediction) = prosodyPredictor.F0NTrain(x: alignedEncoding, s: globalStyle)
      try errorBox.check()

      // Step 8: Encode text for decoder
      let textEncoding = textEncoder(paddedInputIds, inputLengths: inputLengths, m: textMask)
      let asrFeatures = MLX.matmul(textEncoding, alignmentTarget)
      try errorBox.check()

      // Step 9: Generate audio
      let decoded = decoder(
        asr: asrFeatures,
        F0Curve: f0Prediction,
        N: nPrediction,
        s: acousticStyle
      )
      try errorBox.check()
      guard decoded.ndim >= 1, decoded.dim(0) > 0 else {
        throw KokoroTTSError.invalidDurations
      }
      let audio = decoded[0]
      try errorBox.check()

      // Try to predict timestamp of each token if G2P processor returns tokens
      if predictTimestamps, let tokenArray {
        TimestampPredictor.preditTimestamps(tokens: tokenArray, predictionDuration: predictedDurations)
        try errorBox.check()
      }

      guard audio.ndim >= 1, audio.dim(0) > 0 else {
        throw KokoroTTSError.invalidDurations
      }
      let monoAudio = audio[0]
      let floatAudio = monoAudio.dtype == .float32 ? monoAudio : monoAudio.asType(.float32)
      floatAudio.eval()
      try errorBox.check()
      let samples = floatAudio.asArray(Float.self)
      try errorBox.check()

      return (samples, tokenArray)
    }
  }
  
  /// Updates the G2P language if it differs from the current language.
  private func updateLanguageIfNeeded(_ language: Language) throws {
    guard chosenLanguage != language else { return }
    
    guard let g2pProcessor else {
      throw G2PProcessorError.processorNotInitialized
    }
    
    try g2pProcessor.setLanguage(language)
    chosenLanguage = language
  }
  
  /// Converts input text to phonemes using the G2P processor.
  private func phonemizeText(_ text: String) throws -> (String, [MToken]?) {
    guard let g2pProcessor else {
      throw G2PProcessorError.processorNotInitialized
    }
    let phonemizedOutput = try g2pProcessor.process(input: text)
    let (lookups, hits) = g2pProcessor.consumeFallbackStats()
    lastG2PFallbackLookups = lookups
    lastG2PFallbackHits = hits
    return phonemizedOutput
  }
  
  /// Prepares input tensors for the model from phonemized text.
  /// - Returns: Tuple containing:
  ///   - paddedInputIds: Tokenized and padded input sequence
  ///   - attentionMask: Mask for attention mechanism
  ///   - inputLengths: Length of input sequence
  ///   - textMask: Mask for text padding
  ///   - inputIds: Original token IDs before padding
  private func prepareInputTensors(_ phonemizedText: String) throws -> (MLXArray, MLXArray, MLXArray, MLXArray, [Int]) {
    // Tokenize phonemized text
    let inputIds = Tokenizer.tokenize(phonemizedText: phonemizedText)
    
    // Check token count limit
    guard inputIds.count <= Constants.maxTokenCount else {
      throw KokoroTTSError.tooManyTokens
    }

    // Add padding tokens at start and end
    let paddedInputIdsArray = [0] + inputIds + [0]
    let paddedInputIds = MLXArray(paddedInputIdsArray).expandedDimensions(axes: [0])

    // Create input length tensor
    let inputLength = paddedInputIdsArray.count
    let inputLengths = MLXArray(inputLength)
    
    // Each invocation contains one unpadded sequence, so every position is valid.
    // Construct both masks directly instead of evaluating an MLX comparison on the
    // host and converting its result back into another MLX array.
    let textMask = MLXArray([Bool](repeating: false, count: inputLength))
      .reshaped([1, inputLength])
    
    let attentionMask = MLXArray([Int](repeating: 1, count: inputLength))
      .reshaped([1, inputLength])

    return (paddedInputIds, attentionMask, inputLengths, textMask, inputIds)
  }
  
  /// Extracts style embeddings from the voice array.
  /// - Parameters:
  ///   - voice: Voice embedding array
  ///   - tokenCount: Number of tokens in the input
  /// - Returns: Tuple of (globalStyle, acousticStyle)
  ///   - globalStyle: Style embedding for prosody/duration (indices 128+)
  ///   - acousticStyle: Style embedding for acoustic features (indices 0-127)
  private func extractStyleEmbeddings(from voice: MLXArray, tokenCount: Int) throws -> (MLXArray, MLXArray) {
    guard voice.ndim >= 3, voice.dim(0) > 0, voice.dim(1) > 0, voice.dim(2) >= 129 else {
      throw KokoroTTSError.invalidDurations
    }
    // Extract reference style from voice embedding
    let styleIndex = min(max(0, tokenCount - 1), voice.dim(0) - 1)
    let referenceStyle = voice[styleIndex, 0 ... 1, 0...]
    
    // Split into global style (for prosody/duration) and acoustic style
    let globalStyle = referenceStyle[0 ... 1, 128...]
    let acousticStyle = referenceStyle[0 ... 1, 0 ... 127]
    
    return (globalStyle, acousticStyle)
  }
  
  /// Encodes text with BERT and generates duration prediction features.
  private func encodeBERTAndDuration(
    inputIds: MLXArray,
    attentionMask: MLXArray,
    inputLengths: MLXArray,
    textMask: MLXArray,
    style: MLXArray
  ) -> MLXArray {
    // Pass through BERT model
    let (bertOutput, _) = bert(inputIds, attentionMask: attentionMask)
    
    // Project BERT output and transpose for duration encoder
    let bertEncoded = bertEncoder(bertOutput).transposed(0, 2, 1)
    
    // Generate duration features with style conditioning
    let durationFeatures = durationEncoder(
      bertEncoded,
      style: style,
      textLengths: inputLengths,
      m: textMask
    )
    
    return durationFeatures
  }
  
  /// Predicts phoneme durations and creates alignment target matrix.
  /// - Parameters:
  ///   - features: Duration prediction features from encoder
  ///   - batchSize: Size of the input batch
  ///   - speed: Speech speed multiplier
  /// - Returns: Predicted durations and alignment target matrix for duration expansion
  private func predictDurations(
    features: MLXArray,
    batchSize: Int,
    speed: Float,
    maximumDurationFrames: Int,
    errorBox: ErrorBox
  ) throws -> (MLXArray, MLXArray) {
    // Pass through LSTM
    let (lstmOutput, _) = predictorLSTM(features)
    
    // Project to duration values
    let durationLogits = durationProj(lstmOutput)
    
    // Convert to actual durations (clamped to minimum of 1 frame)
    let durationSigmoid = MLX.sigmoid(durationLogits).sum(axis: -1) / speed
    let clippedDurations = MLX.clip(durationSigmoid.round(), min: 1).asType(.int32)
    try errorBox.check()
    guard clippedDurations.ndim >= 1, clippedDurations.dim(0) > 0 else {
      throw KokoroTTSError.invalidDurations
    }
    let predictedDurations = clippedDurations[0]
    try errorBox.check()
    
    // Create alignment matrix
    return (
      predictedDurations,
      try Self.createAlignmentTarget(
        durations: predictedDurations,
        batchSize: batchSize,
        maximumDurationFrames: maximumDurationFrames,
        errorBox: errorBox
      )
    )
  }
  
  /// Creates an alignment target matrix from predicted durations. Maps each phoneme to multiple frames based on duration.
  /// Each row corresponds to a phoneme, and columns represent frames.
  /// - Parameters:
  ///   - durations: Predicted duration for each phoneme
  ///   - batchSize: Size of the input batch
  /// - Returns: Alignment matrix [batchSize × totalFrames]
  static func createAlignmentTarget(
    durations: MLXArray,
    batchSize: Int,
    maximumDurationFrames: Int,
    errorBox: ErrorBox? = nil
  ) throws -> MLXArray {
    // A single bulk read evaluates predicted durations once. The old implementation
    // read each duration separately, created an intermediate MLX indices array, then
    // evaluated one indexed scalar per output frame before filling this same Swift
    // matrix. Keeping the expansion in Swift removes those synchronization points.
    let swiftDurations: [Int32]
    if let errorBox {
      try errorBox.check()
      let int32Durations = durations.dtype == .int32 ? durations : durations.asType(.int32)
      int32Durations.eval()
      try errorBox.check()
      swiftDurations = int32Durations.asArray(Int32.self)
      try errorBox.check()
    } else {
      swiftDurations = try MLX.withError { box in
        let int32Durations = durations.dtype == .int32 ? durations : durations.asType(.int32)
        int32Durations.eval()
        try box.check()
        let values = int32Durations.asArray(Int32.self)
        try box.check()
        return values
      }
    }
    _ = try Self.validateDurations(
      swiftDurations,
      rowCount: batchSize,
      maximumFrames: maximumDurationFrames
    )
    let alignment = Self.alignmentValues(durations: swiftDurations, rowCount: batchSize)
    
    let alignmentTarget = MLXArray(alignment.values).reshaped([batchSize, alignment.totalFrames])
    if let errorBox {
      try errorBox.check()
    }
    return alignmentTarget.expandedDimensions(axis: 0)
  }

  /// Validates evaluated phoneme durations before constructing an alignment matrix.
  /// Rejects empty, negative, overflowing, or zero-frame duration arrays so a
  /// failed GPU read or degenerate prediction can never trap downstream in
  /// `alignmentValues` or the prosody `LSTM`.
  static func validateDurations(
    _ durations: [Int32],
    rowCount: Int,
    maximumFrames: Int
  ) throws -> Int {
    guard rowCount >= durations.count, !durations.isEmpty else {
      throw KokoroTTSError.invalidDurations
    }
    var totalFrames = 0
    for duration in durations {
      guard duration >= 0 else {
        throw KokoroTTSError.invalidDurations
      }
      let (next, overflow) = totalFrames.addingReportingOverflow(Int(duration))
      guard !overflow else {
        throw KokoroTTSError.invalidDurations
      }
      totalFrames = next
    }
    guard maximumFrames > 0 else {
      throw KokoroTTSError.durationLimitExceeded(
        totalFrames: totalFrames,
        maximumFrames: maximumFrames
      )
    }
    guard totalFrames > 0 else {
      throw KokoroTTSError.invalidDurations
    }
    try validateDurationBudget(totalFrames: totalFrames, maximumFrames: maximumFrames)
    return totalFrames
  }

  /// Pure-Swift one-hot construction kept internal for exact, GPU-independent tests.
  static func alignmentValues(
    durations: [Int32],
    rowCount: Int
  ) -> (values: [Float], totalFrames: Int) {
    precondition(rowCount >= durations.count)
    precondition(durations.allSatisfy { $0 >= 0 })

    let totalFrames = durations.reduce(into: 0) { total, duration in
      total += Int(duration)
    }
    var values = [Float](repeating: 0, count: rowCount * totalFrames)
    var firstFrame = 0

    for (phonemeIndex, duration) in durations.enumerated() {
      let nextFrame = firstFrame + Int(duration)
      for frame in firstFrame ..< nextFrame {
        values[phonemeIndex * totalFrames + frame] = 1
      }
      firstFrame = nextFrame
    }

    return (values, totalFrames)
  }

  /// Pure validation kept internal for exact, model-independent tests.
  static func validateDurationBudget(totalFrames: Int, maximumFrames: Int) throws {
    guard maximumFrames > 0, totalFrames <= maximumFrames else {
      throw KokoroTTSError.durationLimitExceeded(
        totalFrames: totalFrames,
        maximumFrames: maximumFrames
      )
    }
  }
  
  /// Constants used throughout the TTS engine.
  public struct Constants {
    /// Maximum number of tokens allowed in input
    public static let maxTokenCount = 510

    /// Maximum duration expansion allowed before constructing the high-memory
    /// prosody and decoder graph. Kokoro produces 40 duration frames per second.
    public static let maxDurationFrames = 700
    
    /// Audio sampling rate in Hz
    public static let samplingRate = 24000
    
    // Benchmark timer identifiers
    public static let bm_TTS = "TTSAudio"
    static let bm_Phonemize = "Phonemize"
    static let bm_bert = "BERT"
    static let bm_duration = "Duration"
    static let bm_prosody = "Prosody"
    static let bm_decoder = "Decoder"
  }
}
