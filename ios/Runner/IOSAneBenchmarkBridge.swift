@preconcurrency import CoreML
import FluidAudio
import Flutter
import Foundation

final class IOSAneBenchmarkBridge {
  static let shared = IOSAneBenchmarkBridge()

  private let engine = IOSAneBenchmarkEngine()

  private init() {}

  func run(wavPath: String) async throws -> String {
    let payload = try await engine.run(wavPath: wavPath)
    let data = try JSONSerialization.data(withJSONObject: payload, options: [])
    guard let json = String(data: data, encoding: .utf8) else {
      throw IOSAneBenchmarkError.jsonEncodingFailed
    }
    return json
  }
}

private actor IOSAneBenchmarkEngine {
  private static let sampleRate = 16_000
  private static let primaryWindowSamples = sampleRate * 20
  private static let overlapSamples = sampleRate * 2

  private var manager: AsrManager?
  private var modelLoadMs = 0
  private var modelDirectory = ""
  private var modelSizeBytes: Int64 = 0
  private var modelComputeUnits: [String: String] = [:]
  private var modelLoadBreakdownMs: [String: Int] = [:]

  func run(wavPath: String) async throws -> [String: Any] {
    let sequenceStart = ContinuousClock.now
    let asrManager = try await loadManagerIfNeeded()
    let samples = try Self.readMonoPcm16Wave(at: URL(fileURLWithPath: wavPath))
    guard !samples.isEmpty else {
      throw IOSAneBenchmarkError.emptyAudio
    }

    var allTokens: [String] = []
    var allTimestamps: [Double] = []
    var windows: [[String: Any]] = []
    var primaryStart = 0
    var segmentIndex = 1

    while primaryStart < samples.count {
      let primaryEnd = min(samples.count, primaryStart + Self.primaryWindowSamples)
      let windowStart = primaryStart == 0
        ? 0
        : max(0, primaryStart - Self.overlapSamples)
      let windowEnd = primaryEnd
      let windowSamples = Array(samples[windowStart..<windowEnd])
      let windowStartSeconds = Double(windowStart) / Double(Self.sampleRate)
      let windowEndSeconds = Double(windowEnd) / Double(Self.sampleRate)
      let primaryStartSeconds = Double(primaryStart) / Double(Self.sampleRate)

      var decoderState = TdtDecoderState.make(
        decoderLayers: await asrManager.decoderLayerCount
      )
      let windowStartTime = ContinuousClock.now
      let result = try await asrManager.transcribe(
        windowSamples,
        decoderState: &decoderState
      )
      let elapsedMs = Self.milliseconds(from: windowStartTime, to: .now)

      // The 2-second left overlap is inference context only. Emit the first
      // window in full, then commit tokens from the 20-second primary region.
      // This avoids duplicate boundary words without throwing away acoustic
      // context used by the encoder.
      let timings = (result.tokenTimings ?? []).filter { timing in
        segmentIndex == 1
          || windowStartSeconds + max(0, timing.startTime) >= primaryStartSeconds
      }
      let windowTokens = timings.map(\.token)
      let windowTimestamps = timings.map {
        windowStartSeconds + max(0, $0.startTime)
      }
      let committedText = Self.renderTokenText(windowTokens)
      allTokens.append(contentsOf: windowTokens)
      allTimestamps.append(contentsOf: windowTimestamps)

      windows.append([
        "segmentIndex": segmentIndex,
        "windowStart": windowStartSeconds,
        "windowEnd": windowEndSeconds,
        "primaryStart": primaryStartSeconds,
        "elapsedMs": elapsedMs,
        "completedAtMs": Self.milliseconds(from: sequenceStart, to: .now),
        "text": committedText,
        "tokens": windowTokens,
        "timestamps": windowTimestamps,
        "confidence": result.confidence,
        "fluidAudioProcessingMs": Int((result.processingTime * 1000).rounded()),
      ])

      primaryStart = primaryEnd
      segmentIndex += 1
    }

    return [
      "text": windows.compactMap { $0["text"] as? String }.joined(separator: " "),
      "tokens": allTokens,
      "timestamps": allTimestamps,
      "windows": windows,
      "aneConfigurationConfirmed": true,
      "gpuExcluded": true,
      "computeProvider": "Apple Core ML / Neural Engine (CPU preprocessor)",
      "modelComputeUnits": modelComputeUnits,
      "modelDirectory": modelDirectory,
      "modelSizeBytes": modelSizeBytes,
      "modelLoadMs": modelLoadMs,
      "modelLoadBreakdownMs": modelLoadBreakdownMs,
      "modelLoadingStrategy": "two-lane parallel: Encoder + sequential auxiliary models",
      "modelRepository": "local/parakeet-tdt-0.6b-v2-coreml-4bit-group8",
      "encoderQuantization": "Core ML grouped-channel palettization, 4-bit, group size 8",
      "minimumModelOS": "iOS 18.0",
      "fluidAudioVersion": "0.15.5",
      "windowSeconds": 20,
      "leftOverlapSeconds": 2,
    ]
  }

  private func loadManagerIfNeeded() async throws -> AsrManager {
    if let manager {
      return manager
    }

    let loadStart = ContinuousClock.now
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuAndNeuralEngine
    let directory = AsrModels.defaultCacheDirectory(for: .v2)
    let loadResult = try await Self.loadModelsInParallel(
      from: directory,
      configuration: configuration
    )
    let models = loadResult.models
    modelLoadBreakdownMs = loadResult.breakdownMs
    let config = ASRConfig(
      parallelChunkConcurrency: 1,
      streamingEnabled: false
    )
    let loadedManager = AsrManager(config: config, models: models)

    modelLoadMs = Self.milliseconds(from: loadStart, to: .now)
    modelLoadBreakdownMs["parallelWall"] = modelLoadMs
    modelDirectory = directory.path
    modelSizeBytes = Self.recursiveFileSize(at: directory)
    modelComputeUnits = [
      "preprocessor": Self.computeUnitsName(models.preprocessor.configuration.computeUnits),
      "encoder": models.encoder.map {
        Self.computeUnitsName($0.configuration.computeUnits)
      } ?? "not_present",
      "decoder": Self.computeUnitsName(models.decoder.configuration.computeUnits),
      "joint": Self.computeUnitsName(models.joint.configuration.computeUnits),
    ]
    manager = loadedManager
    return loadedManager
  }

  private static func loadModelsInParallel(
    from directory: URL,
    configuration: MLModelConfiguration
  ) async throws -> ParallelModelLoadResult {
    let preprocessorURL = directory.appendingPathComponent(
      ModelNames.ASR.preprocessorFile
    )
    let encoderURL = directory.appendingPathComponent(ModelNames.ASR.encoderFile)
    let decoderURL = directory.appendingPathComponent(ModelNames.ASR.decoderFile)
    let jointURL = directory.appendingPathComponent(ModelNames.ASR.jointFile)
    let vocabularyURL = directory.appendingPathComponent(
      ModelNames.ASR.vocabularyFile
    )

    for url in [preprocessorURL, encoderURL, decoderURL, jointURL, vocabularyURL]
    where !FileManager.default.fileExists(atPath: url.path) {
      throw IOSAneBenchmarkError.missingModelFile(url.lastPathComponent)
    }

    let vocabulary = try loadVocabulary(from: vocabularyURL)

    // Limit cold-load concurrency to two lanes. The 299 MiB Encoder loads in
    // parallel with the three much smaller auxiliary models, which avoids the
    // memory spike of compiling four Core ML graphs concurrently.
    async let encoderResult = Task.detached(priority: .userInitiated) {
      try loadCoreMLModel(
        at: encoderURL,
        computeUnits: .cpuAndNeuralEngine
      )
    }.value
    async let auxiliaryResult = Task.detached(priority: .userInitiated) {
      let preprocessor = try loadCoreMLModel(
        at: preprocessorURL,
        computeUnits: .cpuOnly
      )
      let decoder = try loadCoreMLModel(
        at: decoderURL,
        computeUnits: .cpuAndNeuralEngine
      )
      let joint = try loadCoreMLModel(
        at: jointURL,
        computeUnits: .cpuAndNeuralEngine
      )
      return LoadedAuxiliaryModels(
        preprocessor: preprocessor,
        decoder: decoder,
        joint: joint
      )
    }.value

    let (encoder, auxiliary) = try await (encoderResult, auxiliaryResult)
    let breakdownMs = [
      "preprocessor": auxiliary.preprocessor.elapsedMs,
      "encoder": encoder.elapsedMs,
      "decoder": auxiliary.decoder.elapsedMs,
      "joint": auxiliary.joint.elapsedMs,
    ]

    return ParallelModelLoadResult(
      models: AsrModels(
        encoder: encoder.model,
        preprocessor: auxiliary.preprocessor.model,
        decoder: auxiliary.decoder.model,
        joint: auxiliary.joint.model,
        configuration: configuration,
        vocabulary: vocabulary,
        version: .v2
      ),
      breakdownMs: breakdownMs
    )
  }

  private static func loadCoreMLModel(
    at url: URL,
    computeUnits: MLComputeUnits
  ) throws -> LoadedCoreMLModel {
    let started = ContinuousClock.now
    let configuration = MLModelConfiguration()
    configuration.computeUnits = computeUnits
    let model = try MLModel(contentsOf: url, configuration: configuration)
    return LoadedCoreMLModel(
      model: model,
      elapsedMs: milliseconds(from: started, to: .now)
    )
  }

  private static func loadVocabulary(from url: URL) throws -> [Int: String] {
    let data = try Data(contentsOf: url, options: [.mappedIfSafe])
    let object = try JSONSerialization.jsonObject(with: data)
    guard let dictionary = object as? [String: String] else {
      throw IOSAneBenchmarkError.invalidVocabulary
    }
    return Dictionary(
      uniqueKeysWithValues: dictionary.compactMap { key, value in
        Int(key).map { ($0, value) }
      }
    )
  }

  private static func readMonoPcm16Wave(at url: URL) throws -> [Float] {
    let data = try Data(contentsOf: url, options: [.mappedIfSafe])
    guard data.count >= 44,
          ascii(data, 0, 4) == "RIFF",
          ascii(data, 8, 4) == "WAVE" else {
      throw IOSAneBenchmarkError.invalidWave("Missing RIFF/WAVE header")
    }

    var cursor = 12
    var audioFormat: Int?
    var channels: Int?
    var sampleRate: Int?
    var bitsPerSample: Int?
    var pcmRange: Range<Int>?

    while cursor + 8 <= data.count {
      let chunkId = ascii(data, cursor, 4)
      let chunkSize = littleEndianUInt32(data, cursor + 4)
      let contentStart = cursor + 8
      let contentEnd = min(data.count, contentStart + chunkSize)
      guard contentStart <= contentEnd else { break }

      if chunkId == "fmt ", contentEnd - contentStart >= 16 {
        audioFormat = littleEndianUInt16(data, contentStart)
        channels = littleEndianUInt16(data, contentStart + 2)
        sampleRate = littleEndianUInt32(data, contentStart + 4)
        bitsPerSample = littleEndianUInt16(data, contentStart + 14)
      } else if chunkId == "data" {
        pcmRange = contentStart..<contentEnd
      }

      cursor = contentStart + chunkSize + (chunkSize.isMultiple(of: 2) ? 0 : 1)
    }

    guard audioFormat == 1,
          channels == 1,
          sampleRate == Self.sampleRate,
          bitsPerSample == 16,
          let pcmRange else {
      throw IOSAneBenchmarkError.invalidWave("Expected 16 kHz mono PCM16")
    }

    let sampleCount = pcmRange.count / 2
    var samples = [Float](repeating: 0, count: sampleCount)
    for index in 0..<sampleCount {
      let offset = pcmRange.lowerBound + index * 2
      let raw = UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
      samples[index] = Float(Int16(bitPattern: raw)) / 32_768.0
    }
    return samples
  }

  private static func ascii(_ data: Data, _ offset: Int, _ length: Int) -> String {
    guard offset >= 0, length >= 0, offset + length <= data.count else { return "" }
    return String(data: data[offset..<(offset + length)], encoding: .ascii) ?? ""
  }

  private static func littleEndianUInt16(_ data: Data, _ offset: Int) -> Int {
    guard offset + 2 <= data.count else { return 0 }
    return Int(data[offset]) | (Int(data[offset + 1]) << 8)
  }

  private static func littleEndianUInt32(_ data: Data, _ offset: Int) -> Int {
    guard offset + 4 <= data.count else { return 0 }
    return Int(data[offset])
      | (Int(data[offset + 1]) << 8)
      | (Int(data[offset + 2]) << 16)
      | (Int(data[offset + 3]) << 24)
  }

  private static func recursiveFileSize(at url: URL) -> Int64 {
    guard let enumerator = FileManager.default.enumerator(
      at: url,
      includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey]
    ) else { return 0 }

    var total: Int64 = 0
    for case let fileURL as URL in enumerator {
      guard let values = try? fileURL.resourceValues(
        forKeys: [.isRegularFileKey, .fileSizeKey]
      ), values.isRegularFile == true else { continue }
      total += Int64(values.fileSize ?? 0)
    }
    return total
  }

  private static func renderTokenText(_ tokens: [String]) -> String {
    tokens.joined()
      .replacingOccurrences(of: "▁", with: " ")
      .replacingOccurrences(of: "<blank>", with: "")
      .replacingOccurrences(of: "<blk>", with: "")
      .replacingOccurrences(of: "<s>", with: "")
      .replacingOccurrences(of: "</s>", with: "")
      .trimmingCharacters(in: .whitespacesAndNewlines)
  }

  private static func computeUnitsName(_ units: MLComputeUnits) -> String {
    switch units {
    case .cpuOnly: return "cpuOnly"
    case .cpuAndGPU: return "cpuAndGPU"
    case .cpuAndNeuralEngine: return "cpuAndNeuralEngine"
    case .all: return "all"
    @unknown default: return "unknown(\(units.rawValue))"
    }
  }

  private static func milliseconds(
    from start: ContinuousClock.Instant,
    to end: ContinuousClock.Instant
  ) -> Int {
    let duration = start.duration(to: end)
    return Int(duration.components.seconds * 1000)
      + Int(duration.components.attoseconds / 1_000_000_000_000_000)
  }
}

private struct LoadedCoreMLModel: @unchecked Sendable {
  let model: MLModel
  let elapsedMs: Int
}

private struct LoadedAuxiliaryModels: @unchecked Sendable {
  let preprocessor: LoadedCoreMLModel
  let decoder: LoadedCoreMLModel
  let joint: LoadedCoreMLModel
}

private struct ParallelModelLoadResult: Sendable {
  let models: AsrModels
  let breakdownMs: [String: Int]
}

private enum IOSAneBenchmarkError: LocalizedError {
  case emptyAudio
  case invalidWave(String)
  case invalidVocabulary
  case jsonEncodingFailed
  case missingModelFile(String)

  var errorDescription: String? {
    switch self {
    case .emptyAudio:
      return "The benchmark WAV contains no samples."
    case .invalidWave(let reason):
      return "Invalid benchmark WAV: \(reason)."
    case .invalidVocabulary:
      return "The Parakeet vocabulary has an unexpected format."
    case .jsonEncodingFailed:
      return "Failed to encode the iOS ANE benchmark result."
    case .missingModelFile(let name):
      return "Required preloaded Core ML model file is missing: \(name)."
    }
  }
}
