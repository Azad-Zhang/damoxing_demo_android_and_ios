import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;

import 'package:crispasr/crispasr.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:path_provider/path_provider.dart';

import 'learning_subtitle_segmenter.dart';
import 'subtitle_tools.dart';

const _asrLogPrefix = '[ParakeetASR]';
const _benchmarkChannel = MethodChannel('parakeet_asr/benchmark');
const _qnnProgressChannel = EventChannel('parakeet_asr/qnn_progress');

typedef MemoryPressureProgress = void Function(MemoryPressureSample sample);
typedef ExtractionProgress = void Function(ParakeetExtractionProgress progress);

@visibleForTesting
({String name, String quantization, String sha256, String assetPath})
resolveParakeetModelForTesting(bool isAndroid) {
  if (isAndroid) {
    return (
      name: 'NVIDIA Parakeet TDT 0.6B v2 Q4_K',
      quantization: 'Q4_K GGUF + runtime Q4_0/CPU_REPACK',
      sha256:
          '287f8a46b64e7785bbd634c2d17fe178145b70266c33f7e7aa8acbf7854d8518',
      assetPath: 'assets/parakeet_tdt_q4/parakeet-tdt-0.6b-v2-q4_k.gguf',
    );
  }
  return (
    name: 'Moonshine Tiny 27M Q4_K',
    quantization: 'Int4 Q4_K',
    sha256: '333bb4a7df0c51da04fa2694fdc944936e75e79e57745c7ac3fd11f3176a8368',
    assetPath: 'assets/moonshine_tiny_q4/moonshine-tiny-q4_k.gguf',
  );
}

@visibleForTesting
({bool useGpu, String? gpuBackend, String computeProvider})
resolveParakeetRuntimeForTesting(bool isAndroid, int decodeThreads) {
  if (isAndroid) {
    return (
      useGpu: false,
      gpuBackend: null,
      computeProvider:
          'ARM64 CPU ($decodeThreads threads, dotprod + CPU_REPACK)',
    );
  }
  return (
    useGpu: false,
    gpuBackend: null,
    computeProvider:
        'ARM64 CPU ($decodeThreads thread${decodeThreads == 1 ? '' : 's'})',
  );
}

class ParakeetExtractionProgress {
  const ParakeetExtractionProgress({
    required this.text,
    required this.decodedDuration,
    required this.audioDuration,
    required this.words,
    required this.chunkIndex,
  });

  final String text;
  final Duration decodedDuration;
  final Duration audioDuration;
  final List<TimedWord> words;
  final int chunkIndex;
}

class MemoryPressureSample {
  const MemoryPressureSample({
    required this.label,
    required this.elapsed,
    required this.currentRssBytes,
    required this.maxRssBytes,
    this.audioOffset,
    this.chunkIndex,
  });

  final String label;
  final Duration elapsed;
  final int currentRssBytes;
  final int maxRssBytes;
  final Duration? audioOffset;
  final int? chunkIndex;

  factory MemoryPressureSample.capture({
    required String label,
    required Duration elapsed,
    Duration? audioOffset,
    int? chunkIndex,
  }) {
    return MemoryPressureSample(
      label: label,
      elapsed: elapsed,
      currentRssBytes: ProcessInfo.currentRss,
      maxRssBytes: ProcessInfo.maxRss,
      audioOffset: audioOffset,
      chunkIndex: chunkIndex,
    );
  }

  Map<String, Object?> toJson() {
    return {
      'label': label,
      'elapsed_ms': elapsed.inMilliseconds,
      'current_rss_bytes': currentRssBytes,
      'max_rss_bytes': maxRssBytes,
      'audio_offset_ms': audioOffset?.inMilliseconds,
      'chunk_index': chunkIndex,
    };
  }

  factory MemoryPressureSample.fromJson(Map<Object?, Object?> json) {
    return MemoryPressureSample(
      label: json['label'] as String,
      elapsed: Duration(milliseconds: json['elapsed_ms'] as int),
      currentRssBytes: json['current_rss_bytes'] as int,
      maxRssBytes: json['max_rss_bytes'] as int,
      audioOffset: json['audio_offset_ms'] == null
          ? null
          : Duration(milliseconds: json['audio_offset_ms'] as int),
      chunkIndex: json['chunk_index'] as int?,
    );
  }
}

class MemoryPressureSummary {
  MemoryPressureSummary(List<MemoryPressureSample> samples)
    : samples = List.unmodifiable(samples);

  final List<MemoryPressureSample> samples;

  MemoryPressureSample? get baseline => samples.isEmpty ? null : samples.first;
  MemoryPressureSample? get latest => samples.isEmpty ? null : samples.last;

  MemoryPressureSample? get peakCurrentRss {
    MemoryPressureSample? peak;
    for (final sample in samples) {
      if (peak == null || sample.currentRssBytes > peak.currentRssBytes) {
        peak = sample;
      }
    }
    return peak;
  }

  int get peakIncreaseBytes {
    final start = baseline;
    final peak = peakCurrentRss;
    if (start == null || peak == null) {
      return 0;
    }
    return peak.currentRssBytes - start.currentRssBytes;
  }

  int get averageCurrentRssBytes => samples.isEmpty
      ? 0
      : samples
                .map((sample) => sample.currentRssBytes)
                .reduce((left, right) => left + right) ~/
            samples.length;

  Map<String, Object?> toJson() {
    return {
      'baseline_current_rss_bytes': baseline?.currentRssBytes,
      'latest_current_rss_bytes': latest?.currentRssBytes,
      'peak_current_rss_bytes': peakCurrentRss?.currentRssBytes,
      'peak_increase_bytes': peakIncreaseBytes,
      'average_current_rss_bytes': averageCurrentRssBytes,
      'sample_count': samples.length,
      'samples': samples.map((sample) => sample.toJson()).toList(),
    };
  }
}

class MissingModelAssetException implements Exception {
  MissingModelAssetException(this.assetPath);

  final String assetPath;

  @override
  String toString() => 'Missing model asset: $assetPath';
}

class MissingBenchmarkAssetException implements Exception {
  MissingBenchmarkAssetException(this.assetPath);

  final String assetPath;

  @override
  String toString() => 'Missing benchmark asset: $assetPath';
}

class ParakeetBenchmarkResult {
  const ParakeetBenchmarkResult({
    required this.text,
    required this.audioDuration,
    required this.extractionDuration,
    required this.inferenceDuration,
    required this.realtimeFactor,
    required this.memoryPressure,
    required this.outputDirectory,
    required this.metricsPath,
    required this.rawAsrPath,
    required this.screenPath,
    required this.roughScreenPath,
    required this.boundaryMergesPath,
    required this.ctcAlignmentPath,
    required this.extractionTimingPath,
    required this.srtPath,
    required this.vttPath,
    required this.words,
    required this.batchTimings,
    this.firstSegmentLatency,
    this.averageWindowInterval,
    this.averageWindowDecodeDuration = Duration.zero,
    this.wordErrorRate,
    this.wordErrorCount,
    this.referenceWordCount,
    this.summaryPath = '',
    this.platform = '',
    this.deviceName = '',
    this.modelName = '',
    this.modelParameterCount = '',
    this.modelQuantization = '',
    this.computeProvider = '',
    this.modelSizeBytes = 0,
    this.decodeThreadCount = 1,
    this.cpuCountUsed = 1,
    this.logicalProcessorCount = 1,
  });

  final String text;
  final Duration audioDuration;
  final Duration extractionDuration;
  final Duration inferenceDuration;
  final double realtimeFactor;
  final MemoryPressureSummary memoryPressure;
  final String outputDirectory;
  final String metricsPath;
  final String rawAsrPath;
  final String screenPath;
  final String roughScreenPath;
  final String boundaryMergesPath;
  final String ctcAlignmentPath;
  final String extractionTimingPath;
  final String srtPath;
  final String vttPath;
  final List<TimedWord> words;
  final List<ParakeetBatchTiming> batchTimings;
  final Duration? firstSegmentLatency;
  final Duration? averageWindowInterval;
  final Duration averageWindowDecodeDuration;
  final double? wordErrorRate;
  final int? wordErrorCount;
  final int? referenceWordCount;
  final String summaryPath;
  final String platform;
  final String deviceName;
  final String modelName;
  final String modelParameterCount;
  final String modelQuantization;
  final String computeProvider;
  final int modelSizeBytes;
  final int decodeThreadCount;
  final int cpuCountUsed;
  final int logicalProcessorCount;
}

class ParakeetBatchTiming {
  const ParakeetBatchTiming({
    required this.segmentIndex,
    required this.windowStartSeconds,
    required this.windowEndSeconds,
    required this.elapsed,
  });

  final int segmentIndex;
  final double windowStartSeconds;
  final double windowEndSeconds;
  final Duration elapsed;

  double get audioSeconds => windowEndSeconds - windowStartSeconds;
}

List<String> _formatBatchTimingLogLines(List<ParakeetBatchTiming> timings) {
  if (timings.isEmpty) {
    return const ['  no segment batch timings recorded'];
  }

  return [
    for (final timing in timings)
      '  第 ${timing.segmentIndex} 批: '
          '${_formatSeconds(timing.windowStartSeconds)}s-'
          '${_formatSeconds(timing.windowEndSeconds)}s '
          '(${_formatSeconds(timing.audioSeconds)}s audio) -> '
          '${_formatPreciseDuration(timing.elapsed)} '
          '(${timing.elapsed.inMilliseconds}ms)',
  ];
}

String _formatPreciseDuration(Duration value) {
  final seconds = value.inMilliseconds / 1000;
  return '${seconds.toStringAsFixed(seconds >= 10 ? 1 : 2)}s';
}

String _formatSeconds(double value) {
  return value.toStringAsFixed(value.abs() >= 100 ? 1 : 2);
}

class _DecodedWaveResult {
  const _DecodedWaveResult({
    required this.text,
    required this.tokens,
    required this.timestamps,
    required this.windows,
  });

  final String text;
  final List<String> tokens;
  final List<double> timestamps;
  final List<_DecodedWindowResult> windows;

  Map<String, Object?> toJson() {
    return {
      'text': text,
      'tokens': tokens,
      'timestamps': timestamps,
      'lang': '',
      'emotion': '',
      'event': '',
      'windows': windows.map((window) => window.toJson()).toList(),
    };
  }
}

class _DecodedWindowResult {
  const _DecodedWindowResult({
    required this.segmentIndex,
    required this.windowStartSeconds,
    required this.windowEndSeconds,
    required this.primaryStartSeconds,
    required this.elapsedMs,
    required this.completedAtMs,
    required this.text,
    required this.tokens,
    required this.timestamps,
    this.inputAudioSeconds,
  });

  final int segmentIndex;
  final double windowStartSeconds;
  final double windowEndSeconds;
  final double primaryStartSeconds;
  final int elapsedMs;
  final int completedAtMs;
  final String text;
  final List<String> tokens;
  final List<double> timestamps;
  final double? inputAudioSeconds;

  int get rawSegmentCount => text.trim().isEmpty ? 0 : 1;

  Map<String, Object?> toJson() {
    return {
      'segmentIndex': segmentIndex,
      'windowStart': windowStartSeconds,
      'windowEnd': windowEndSeconds,
      'primaryStart': primaryStartSeconds,
      'inputAudioSeconds':
          inputAudioSeconds ?? windowEndSeconds - windowStartSeconds,
      'elapsedMs': elapsedMs,
      'completedAtMs': completedAtMs,
      'rawSegmentCount': rawSegmentCount,
      'tokenCount': tokens.length,
      'text': text,
      'tokens': tokens,
      'timestamps': timestamps,
      'segments': text.trim().isEmpty
          ? const <Object>[]
          : [
              {
                'start': timestamps.isEmpty
                    ? windowStartSeconds
                    : timestamps.first,
                'end': timestamps.isEmpty ? windowEndSeconds : timestamps.last,
                'text': text.trim(),
                'words': _wordsJson(
                  buildTimedWords(
                    tokens: tokens,
                    timestamps: timestamps,
                    audioSeconds: windowEndSeconds,
                  ),
                ),
              },
            ],
    };
  }
}

class _MergedDecodeResult {
  const _MergedDecodeResult({
    required this.text,
    required this.tokens,
    required this.timestamps,
    required this.words,
    required this.screenSegments,
    required this.boundaryMerges,
  });

  final String text;
  final List<String> tokens;
  final List<double> timestamps;
  final List<TimedWord> words;
  final List<List<TimedWord>> screenSegments;
  final List<Map<String, Object?>> boundaryMerges;
}

class _WindowSubtitle {
  const _WindowSubtitle({
    required this.start,
    required this.end,
    required this.text,
    required this.words,
  });

  final double start;
  final double end;
  final String text;
  final List<TimedWord> words;

  _WindowSubtitle copyWith({
    double? start,
    double? end,
    String? text,
    List<TimedWord>? words,
  }) {
    return _WindowSubtitle(
      start: start ?? this.start,
      end: end ?? this.end,
      text: text ?? this.text,
      words: words ?? this.words,
    );
  }

  Map<String, Object?> toJson() {
    return {
      'start': start,
      'end': end,
      'text': text,
      'words': _wordsJson(words),
    };
  }
}

class _BoundaryWordSplit {
  const _BoundaryWordSplit({required this.merged, required this.remaining});

  final List<TimedWord> merged;
  final List<TimedWord> remaining;
}

@visibleForTesting
List<List<TimedWord>> mergeWindowWordSegmentsForTesting({
  required List<List<TimedWord>> windowWords,
  required List<double> primaryStartSeconds,
  required Duration audioDuration,
}) {
  final windows = <_DecodedWindowResult>[];
  for (var i = 0; i < windowWords.length; i++) {
    final words = windowWords[i];
    windows.add(
      _DecodedWindowResult(
        segmentIndex: i + 1,
        windowStartSeconds: words.isEmpty
            ? 0
            : _secondsValue(words.first.start),
        windowEndSeconds: words.isEmpty ? 0 : _secondsValue(words.last.end),
        primaryStartSeconds: i < primaryStartSeconds.length
            ? primaryStartSeconds[i]
            : 0,
        elapsedMs: 0,
        completedAtMs: 0,
        text: _wordsText(words),
        tokens: [for (final word in words) ' ${word.text}'],
        timestamps: [for (final word in words) _secondsValue(word.start)],
      ),
    );
  }
  return _mergeDecodedWindows(
    windows,
    audioDuration: audioDuration,
  ).screenSegments;
}

@visibleForTesting
List<Map<String, double>> planDecodeWindowsForTesting({
  required Duration audioDuration,
  Duration chunkDuration = ParakeetAsrService.offlineChunkDuration,
  Duration bufferDuration = ParakeetAsrService.offlineChunkBuffer,
  int sampleRate = ParakeetAsrService.sampleRate,
}) {
  final totalSamples =
      sampleRate *
      audioDuration.inMilliseconds ~/
      Duration.millisecondsPerSecond;
  final chunkSamples = math.max(
    1,
    sampleRate * chunkDuration.inMilliseconds ~/ Duration.millisecondsPerSecond,
  );
  final bufferSamples =
      sampleRate *
      bufferDuration.inMilliseconds ~/
      Duration.millisecondsPerSecond;
  return [
    for (final window in _planDecodeWindows(
      totalSamples: totalSamples,
      chunkSamples: chunkSamples,
      bufferSamples: bufferSamples,
    ))
      {
        'primaryStart': window.primaryStartSamples / sampleRate,
        'primaryEnd': window.primaryEndSamples / sampleRate,
        'windowStart': window.windowStartSamples / sampleRate,
        'windowEnd': window.windowEndSamples / sampleRate,
      },
  ];
}

class _DecodeWindowPlan {
  const _DecodeWindowPlan({
    required this.primaryStartSamples,
    required this.primaryEndSamples,
    required this.windowStartSamples,
    required this.windowEndSamples,
  });

  final int primaryStartSamples;
  final int primaryEndSamples;
  final int windowStartSamples;
  final int windowEndSamples;
}

List<_DecodeWindowPlan> _planDecodeWindows({
  required int totalSamples,
  required int chunkSamples,
  required int bufferSamples,
}) {
  final windows = <_DecodeWindowPlan>[];
  var primaryStartSamples = 0;
  while (primaryStartSamples < totalSamples) {
    final primaryEndSamples = math.min(
      totalSamples,
      primaryStartSamples + chunkSamples,
    );
    final windowStartSamples = primaryStartSamples == 0
        ? 0
        : math.max(0, primaryStartSamples - bufferSamples);
    final windowEndSamples = primaryEndSamples;
    if (windowEndSamples <= windowStartSamples) {
      break;
    }
    windows.add(
      _DecodeWindowPlan(
        primaryStartSamples: primaryStartSamples,
        primaryEndSamples: primaryEndSamples,
        windowStartSamples: windowStartSamples,
        windowEndSamples: windowEndSamples,
      ),
    );
    primaryStartSamples = primaryEndSamples;
  }
  return windows;
}

_DecodedWindowResult _decodedWindowFromJson(Map<Object?, Object?> json) {
  return _DecodedWindowResult(
    segmentIndex: json['segmentIndex'] as int,
    windowStartSeconds: (json['windowStart'] as num).toDouble(),
    windowEndSeconds: (json['windowEnd'] as num).toDouble(),
    primaryStartSeconds: (json['primaryStart'] as num).toDouble(),
    elapsedMs: (json['elapsedMs'] as num).round(),
    completedAtMs: (json['completedAtMs'] as num? ?? json['elapsedMs'] as num)
        .round(),
    text: json['text'] as String? ?? '',
    tokens: ((json['tokens'] as List<Object?>?) ?? const <Object?>[])
        .cast<String>(),
    timestamps: ((json['timestamps'] as List<Object?>?) ?? const <Object?>[])
        .map((value) => (value as num).toDouble())
        .toList(),
    inputAudioSeconds: (json['inputAudioSeconds'] as num?)?.toDouble(),
  );
}

Map<String, Object?> _screenSegmentJson(List<TimedWord> segment) {
  return {
    'start': _secondsValue(segment.first.start),
    'end': _secondsValue(segment.last.end),
    'text': _wordsText(segment),
    'words': _wordsJson(segment),
  };
}

List<Map<String, Object?>> _wordsJson(List<TimedWord> words) {
  return [
    for (final word in words)
      {
        'word': word.text,
        'start': _secondsValue(word.start),
        'end': _secondsValue(word.end),
        'word_index': word.index,
      },
  ];
}

double _secondsValue(Duration duration) {
  return duration.inMicroseconds / Duration.microsecondsPerSecond;
}

String _safeEvaluationId(String assetPath) {
  final fileName = assetPath.split('/').last;
  final dot = fileName.lastIndexOf('.');
  final base = dot <= 0 ? fileName : fileName.substring(0, dot);
  final safe = base.replaceAll(RegExp(r'[^A-Za-z0-9_.-]+'), '_');
  return safe.isEmpty ? 'benchmark' : safe;
}

_MergedDecodeResult _mergeDecodedWindows(
  List<_DecodedWindowResult> windows, {
  required Duration audioDuration,
}) {
  final accumulatedSubtitles = <_WindowSubtitle>[];
  final boundaryMerges = <Map<String, Object?>>[];
  final segmenter = LearningSubtitleSegmenter();

  for (final window in windows) {
    final rawWords = buildTimedWords(
      tokens: window.tokens,
      timestamps: window.timestamps,
      audioSeconds: window.windowEndSeconds,
    );
    if (rawWords.isEmpty) {
      continue;
    }

    final nextSubtitles = segmenter
        .segmentWords(rawWords)
        .where((segment) => segment.isNotEmpty)
        .map(_windowSubtitleFromWords)
        .toList();
    if (nextSubtitles.isEmpty) {
      continue;
    }

    if (accumulatedSubtitles.isNotEmpty) {
      final boundary = window.primaryStartSeconds;
      final overlapLog = _replaceAccumulatedOverlap(
        accumulatedSubtitles,
        nextSubtitles,
        boundarySeconds: boundary,
      );
      if (overlapLog != null) {
        boundaryMerges.add({
          'segmentIndex': window.segmentIndex,
          'boundary': boundary,
          ...overlapLog,
        });
      }

      if (nextSubtitles.isNotEmpty) {
        final previous = accumulatedSubtitles.last;
        final next = nextSubtitles.first;
        final trimmedPrevious =
            _removeDuplicateTailSentence(previous: previous, next: next) ??
            _removeEllipsisTailBeforeOverlap(previous: previous, next: next);
        if (trimmedPrevious != null) {
          accumulatedSubtitles[accumulatedSubtitles.length - 1] =
              trimmedPrevious;
          boundaryMerges.add({
            'segmentIndex': window.segmentIndex,
            'boundary': boundary,
            'action': _endsWithEllipsis(previous.text)
                ? 'drop_ellipsis_tail'
                : 'drop_false_period_tail',
            'previousSubtitle': previous.toJson(),
            'trimmedSubtitle': trimmedPrevious.toJson(),
            'nextSubtitle': next.toJson(),
          });
        }
      }

      final mergeLog = _mergeBoundarySubtitles(
        accumulatedSubtitles,
        nextSubtitles,
        boundarySeconds: boundary,
      );
      if (mergeLog != null) {
        boundaryMerges.add({
          'segmentIndex': window.segmentIndex,
          'boundary': boundary,
          ...mergeLog,
        });
      }
    }

    accumulatedSubtitles.addAll(nextSubtitles);
  }

  final mergedWords = [
    for (final subtitle in accumulatedSubtitles) ...subtitle.words,
  ];
  final repairedWords = _repairWordTimeline(mergedWords, audioDuration);
  // Window-local segment lengths become stale after overlap replacement and
  // boundary completion. Segment the repaired final timeline once so every
  // consumer observes the same committed screen subtitles.
  final screenSegments = segmenter.segmentWords(repairedWords);
  final tokens = <String>[];
  final timestamps = <double>[];
  final text = StringBuffer();
  for (final word in repairedWords) {
    tokens.add(' ${word.text}');
    timestamps.add(_secondsValue(word.start));
    if (text.isNotEmpty) {
      text.write(' ');
    }
    text.write(word.text);
  }

  return _MergedDecodeResult(
    text: text.toString(),
    tokens: tokens,
    timestamps: timestamps,
    words: repairedWords,
    screenSegments: screenSegments,
    boundaryMerges: boundaryMerges,
  );
}

_WindowSubtitle? _removeDuplicateTailSentence({
  required _WindowSubtitle previous,
  required _WindowSubtitle next,
}) {
  final previousSentences = _splitSentences(previous.text);
  if (previousSentences.length < 2) return null;

  final tailTokens = _boundaryTokens(previousSentences.last);
  final nextTokens = _boundaryTokens(next.text);
  if (tailTokens.isEmpty ||
      tailTokens.length > 3 ||
      nextTokens.length <= tailTokens.length ||
      !_stringListsEqual(
        tailTokens,
        nextTokens.take(tailTokens.length).toList(),
      )) {
    return null;
  }

  final keptWords = _dropTrailingTokens(previous.words, tailTokens.length);
  if (keptWords.isEmpty) return null;
  return previous.copyWith(
    end: _secondsValue(keptWords.last.end),
    text: previousSentences.take(previousSentences.length - 1).join(' '),
    words: keptWords,
  );
}

_WindowSubtitle? _removeEllipsisTailBeforeOverlap({
  required _WindowSubtitle previous,
  required _WindowSubtitle next,
}) {
  if (!_endsWithEllipsis(previous.text)) return null;
  final previousTokens = _boundaryTokens(previous.text);
  final nextTokens = _boundaryTokens(next.text);

  for (
    var dropped = 1;
    dropped <= 2 && dropped < previousTokens.length;
    dropped++
  ) {
    final keptTokens = previousTokens
        .take(previousTokens.length - dropped)
        .toList();
    final maxOverlap = math.min(keptTokens.length, nextTokens.length);
    for (var count = maxOverlap; count >= 2; count--) {
      if (!_stringListsEqual(
        keptTokens.sublist(keptTokens.length - count),
        nextTokens.sublist(0, count),
      )) {
        continue;
      }
      final keptWords = _dropTrailingTokens(previous.words, dropped);
      if (keptWords.isEmpty) return null;
      return previous.copyWith(
        end: _secondsValue(keptWords.last.end),
        text: _wordsText(keptWords),
        words: keptWords,
      );
    }
  }
  return null;
}

List<TimedWord> _dropTrailingTokens(List<TimedWord> words, int tokenCount) {
  final kept = List<TimedWord>.of(words);
  var removed = 0;
  while (kept.isNotEmpty && removed < tokenCount) {
    removed += _boundaryTokens(kept.removeLast().text).length;
  }
  return _renumberWords(kept);
}

_WindowSubtitle _windowSubtitleFromWords(List<TimedWord> words) {
  return _WindowSubtitle(
    start: _secondsValue(words.first.start),
    end: _secondsValue(words.last.end),
    text: _wordsText(words),
    words: _renumberWords(words),
  );
}

const int _maxMergedSentenceWordCount = 20;
const Duration _boundaryMergeTolerance = Duration(seconds: 3);
const int _fuzzyOverlapMaxWords = 5;
const int _fuzzyOverlapMinChars = 5;
const double _fuzzyOverlapThreshold = 0.8;
const Set<String> _abbreviationExceptions = {
  'u.s.a.',
  'u.s.a',
  'u.s.',
  'dr.',
  'mr.',
  'ms.',
  'mrs.',
  'etc.',
  'inc.',
  'corp.',
  'vs.',
};

Map<String, Object?>? _replaceAccumulatedOverlap(
  List<_WindowSubtitle> accumulated,
  List<_WindowSubtitle> nextSegment, {
  required double boundarySeconds,
}) {
  if (accumulated.isEmpty || nextSegment.isEmpty) {
    return null;
  }

  final nextFirst = nextSegment.first;
  final nextStartsBeforeBoundary = nextFirst.start <= boundarySeconds;
  final nextOverlapsAccumulatedTail = accumulated.last.end > nextFirst.start;
  final nextSegmentCrossesBoundary = nextSegment.any(
    (subtitle) => subtitle.end > boundarySeconds,
  );
  if ((!nextStartsBeforeBoundary && !nextOverlapsAccumulatedTail) ||
      !nextSegmentCrossesBoundary) {
    return null;
  }

  final previous = accumulated.last;
  final overlap = _findBoundaryWordOverlap(previous.words, nextFirst.words);
  if (overlap > 0) {
    accumulated[accumulated.length - 1] = previous.copyWith(
      end: previous.end > nextFirst.end ? previous.end : nextFirst.end,
      text:
          _mergeOverlappingSubtitleText(previous.text, nextFirst.text) ??
          _normalizeSubtitleText('${previous.text} ${nextFirst.text}'),
      words: _renumberWords([
        ...previous.words,
        ...nextFirst.words.skip(overlap),
      ]),
    );
    nextSegment.removeAt(0);
    return {
      'action': 'overlap_dedup',
      'strategy': 'word_tail_head_overlap',
      'droppedByText': overlap,
      'previousTail': _wordsText(previous.words.takeLast(12).toList()),
      'nextRawHead': _wordsText(nextFirst.words.take(12).toList()),
    };
  }

  var droppedCovered = 0;
  while (nextSegment.isNotEmpty &&
      nextSegment.first.end <= accumulated.last.end) {
    nextSegment.removeAt(0);
    droppedCovered++;
  }
  if (droppedCovered > 0) {
    return {
      'action': 'overlap_dedup',
      'strategy': 'drop_next_covered_by_accumulated',
      'droppedCoveredSubtitles': droppedCovered,
      'previousTail': previous.text,
    };
  }

  return null;
}

Map<String, Object?>? _mergeBoundarySubtitles(
  List<_WindowSubtitle> accumulated,
  List<_WindowSubtitle> nextSegment, {
  required double boundarySeconds,
}) {
  if (accumulated.isEmpty || nextSegment.isEmpty) {
    return null;
  }

  final previous = accumulated.last;
  final next = nextSegment.first;
  if (!_isBoundaryMergeCandidate(previous, next, boundarySeconds)) {
    return null;
  }
  if (_endsWithSentenceTerminator(previous.text)) {
    return null;
  }

  final combinedText = _combineBoundaryText(previous.text, next.text);
  final combinedSentences = _splitSentences(combinedText);
  if (combinedSentences.isEmpty) {
    return null;
  }

  final mergedSentence = combinedSentences.first;
  if (_wordCount(mergedSentence) > _maxMergedSentenceWordCount) {
    return null;
  }

  final wordSplit = _splitBoundarySubtitleWords(
    previous: previous,
    next: next,
    mergedSentence: mergedSentence,
  );
  final estimatedEnd = _estimateConsumedBoundaryEnd(
    previous: previous,
    next: next,
    mergedSentence: mergedSentence,
  );
  final mergedEnd = wordSplit.merged.isNotEmpty
      ? _secondsValue(wordSplit.merged.last.end)
      : estimatedEnd;
  final remainingStart = wordSplit.remaining.isNotEmpty
      ? _secondsValue(wordSplit.remaining.first.start)
      : estimatedEnd;
  final previousJson = previous.toJson();
  final nextJson = next.toJson();

  accumulated[accumulated.length - 1] = previous.copyWith(
    end: mergedEnd > previous.end ? mergedEnd : previous.end,
    text: mergedSentence,
    words: wordSplit.merged,
  );

  final remainingSentences = combinedSentences.skip(1).toList();
  if (remainingSentences.isEmpty) {
    nextSegment.removeAt(0);
  } else {
    nextSegment[0] = next.copyWith(
      start: remainingStart,
      text: remainingSentences.join(' '),
      words: wordSplit.remaining,
    );
  }

  return {
    'action': 'boundary_sentence_merge',
    'previousSubtitle': previousJson,
    'nextSubtitle': nextJson,
    'mergedSubtitle': accumulated.last.toJson(),
    if (remainingSentences.isNotEmpty)
      'remainingNextSubtitle': nextSegment.first.toJson(),
  };
}

bool _isBoundaryMergeCandidate(
  _WindowSubtitle previous,
  _WindowSubtitle next,
  double boundarySeconds,
) {
  final toleranceSeconds =
      _boundaryMergeTolerance.inMilliseconds / Duration.millisecondsPerSecond;
  final previousNearBoundary =
      (previous.end - boundarySeconds).abs() <= toleranceSeconds;
  final nextNearBoundary =
      (next.start - boundarySeconds).abs() <= toleranceSeconds;
  final boundaryGap = (next.start - previous.end).abs();
  return previousNearBoundary &&
      nextNearBoundary &&
      boundaryGap <= toleranceSeconds;
}

_BoundaryWordSplit _splitBoundarySubtitleWords({
  required _WindowSubtitle previous,
  required _WindowSubtitle next,
  required String mergedSentence,
}) {
  if (previous.words.isEmpty || next.words.isEmpty) {
    return const _BoundaryWordSplit(merged: [], remaining: []);
  }

  final overlap = _findBoundaryWordOverlap(previous.words, next.words);
  final nextWordsForMerged = next.words.skip(overlap).toList();
  final nextTokenCountForMerged = next.words.length - overlap;
  final consumedFromNext =
      (_wordCount(mergedSentence) - _wordCount(previous.text))
          .clamp(0, nextTokenCountForMerged)
          .toInt();
  final consumedOriginalNext = consumedFromNext + overlap;

  return _BoundaryWordSplit(
    merged: _renumberWords([
      ...previous.words,
      ...nextWordsForMerged.take(consumedFromNext),
    ]),
    remaining: _renumberWords(next.words.skip(consumedOriginalNext).toList()),
  );
}

double _estimateConsumedBoundaryEnd({
  required _WindowSubtitle previous,
  required _WindowSubtitle next,
  required String mergedSentence,
}) {
  final nextWordCount = _wordCount(next.text);
  if (nextWordCount == 0 || next.end <= next.start) {
    return next.end;
  }
  final consumedRaw = _wordCount(mergedSentence) - _wordCount(previous.text);
  final consumedNextWords = consumedRaw < 0
      ? 0
      : consumedRaw > nextWordCount
      ? nextWordCount
      : consumedRaw;
  final fraction = consumedNextWords / nextWordCount;
  return next.start + (next.end - next.start) * fraction;
}

String _combineBoundaryText(String previousText, String nextText) {
  final merged = _mergeOverlappingSubtitleText(previousText, nextText);
  if (merged != null) {
    return merged;
  }
  return _normalizeSubtitleText('$previousText $nextText');
}

String? _mergeOverlappingSubtitleText(String previousText, String nextText) {
  final previousTokens = _boundaryTokens(previousText);
  final nextTokens = _boundaryTokens(nextText);
  if (previousTokens.isEmpty || nextTokens.isEmpty) {
    return null;
  }
  final maxOverlap = math.min(previousTokens.length, nextTokens.length);
  for (var count = maxOverlap; count >= 1; count--) {
    if (_stringListsEqual(
      previousTokens.sublist(previousTokens.length - count),
      nextTokens.sublist(0, count),
    )) {
      return _normalizeSubtitleText(
        [
          previousText,
          _dropLeadingWords(nextText, count),
        ].where((part) => part.trim().isNotEmpty).join(' '),
      );
    }
  }

  for (
    var count = math.min(maxOverlap, _fuzzyOverlapMaxWords);
    count >= 1;
    count--
  ) {
    final left = previousTokens.sublist(previousTokens.length - count).join();
    final right = nextTokens.sublist(0, count).join();
    if (left.length >= _fuzzyOverlapMinChars &&
        right.length >= _fuzzyOverlapMinChars &&
        _levenshteinSimilarity(left, right) >= _fuzzyOverlapThreshold) {
      return _normalizeSubtitleText(
        [
          previousText,
          _dropLeadingWords(nextText, count),
        ].where((part) => part.trim().isNotEmpty).join(' '),
      );
    }
  }

  return null;
}

List<String> _boundaryTokens(String text) {
  return text
      .split(RegExp(r'\s+'))
      .map(_canonicalBoundaryToken)
      .where((token) => token.isNotEmpty)
      .toList();
}

String _dropLeadingWords(String text, int count) {
  final parts = text.trim().split(RegExp(r'\s+'));
  if (count >= parts.length) {
    return '';
  }
  return parts.skip(count).join(' ');
}

List<String> _splitSentences(String text) {
  final normalized = _normalizeSubtitleText(text);
  if (normalized.isEmpty) {
    return const [];
  }

  final sentences = <String>[];
  var start = 0;
  for (var i = 0; i < normalized.length; i++) {
    final char = normalized[i];
    if (char != '.' && char != '!' && char != '?') {
      continue;
    }
    var end = i + 1;
    while (end < normalized.length &&
        RegExp(r'''["'”’]''').hasMatch(normalized[end])) {
      end++;
    }
    final sentence = normalized.substring(start, end).trim();
    if (sentence.isNotEmpty) {
      sentences.add(sentence);
    }
    start = end;
    while (start < normalized.length && normalized[start].trim().isEmpty) {
      start++;
    }
  }

  final tail = normalized.substring(start).trim();
  if (tail.isNotEmpty) {
    sentences.add(tail);
  }
  return sentences;
}

String _normalizeSubtitleText(String text) {
  return text.replaceAll(RegExp(r'\s+'), ' ').trim();
}

int _wordCount(String text) {
  return _boundaryTokens(text).length;
}

List<TimedWord> _renumberWords(List<TimedWord> words) {
  final deduped = <TimedWord>[];
  for (final word in words) {
    final text = word.text.trim();
    final isPunctuation = RegExp(r'^[,.;:!?，。！？、；：)]$').hasMatch(text);
    if (isPunctuation &&
        deduped.isNotEmpty &&
        deduped.last.text.trimRight().endsWith(text)) {
      continue;
    }
    deduped.add(word);
  }
  return [
    for (var i = 0; i < deduped.length; i++)
      TimedWord(
        index: i,
        text: deduped[i].text,
        start: deduped[i].start,
        end: deduped[i].end,
      ),
  ];
}

int _findBoundaryWordOverlap(List<TimedWord> previous, List<TimedWord> next) {
  if (previous.isEmpty || next.isEmpty) {
    return 0;
  }
  final previousTokens = previous
      .skip(math.max(0, previous.length - 12))
      .map((word) => _canonicalBoundaryToken(word.text))
      .where((word) => word.isNotEmpty)
      .toList();
  final nextTokens = next
      .take(12)
      .map((word) => _canonicalBoundaryToken(word.text))
      .where((word) => word.isNotEmpty)
      .toList();
  final maxOverlap = math.min(previousTokens.length, nextTokens.length);

  for (var count = maxOverlap; count >= 2; count--) {
    final previousTail = previousTokens.sublist(previousTokens.length - count);
    final nextHead = nextTokens.sublist(0, count);
    if (_stringListsEqual(previousTail, nextHead)) {
      return count;
    }
  }

  for (
    var count = math.min(maxOverlap, _fuzzyOverlapMaxWords);
    count >= 1;
    count--
  ) {
    final previousTail = previousTokens.sublist(previousTokens.length - count);
    final nextHead = nextTokens.sublist(0, count);
    final left = previousTail.join();
    final right = nextHead.join();
    if (left.length >= _fuzzyOverlapMinChars &&
        right.length >= _fuzzyOverlapMinChars) {
      final similarity = _levenshteinSimilarity(left, right);
      if (similarity >= _fuzzyOverlapThreshold) {
        return count;
      }
    }
  }

  return 0;
}

List<TimedWord> _repairWordTimeline(
  List<TimedWord> words,
  Duration audioDuration,
) {
  if (words.isEmpty) {
    return const [];
  }

  final repaired = <TimedWord>[];
  for (var i = 0; i < words.length; i++) {
    final word = words[i];
    var start = word.start;
    var end = word.end;
    if (repaired.isNotEmpty && start < repaired.last.end) {
      start = repaired.last.end;
    }
    final nextStart = i + 1 < words.length ? words[i + 1].start : null;
    final maxEnd = nextStart == null || nextStart <= start
        ? start + const Duration(milliseconds: 1200)
        : nextStart;
    if (end < start) {
      end = start + const Duration(milliseconds: 250);
    }
    if (end - start > const Duration(milliseconds: 1500)) {
      final cappedEnd = start + const Duration(milliseconds: 800);
      end = cappedEnd < maxEnd ? cappedEnd : maxEnd;
    }
    if (end > audioDuration) {
      end = audioDuration;
    }
    if (end <= start) {
      end = start + const Duration(milliseconds: 120);
    }
    repaired.add(
      TimedWord(
        index: repaired.length,
        text: word.text,
        start: start,
        end: end,
      ),
    );
  }
  return repaired;
}

bool _endsWithSentenceTerminator(String text) {
  if (_hasAbbreviationExceptionTail(text)) {
    return false;
  }
  return RegExp(r'''[.!?。！？]\s*["”’']?$''').hasMatch(text.trim());
}

bool _endsWithEllipsis(String text) =>
    RegExp(r'''(?:\.\.\.|…)["”’']?$''').hasMatch(text.trim());

bool _hasAbbreviationExceptionTail(String text) {
  final normalized = text
      .toLowerCase()
      .trimRight()
      .replaceFirst(RegExp(r'''["'”’]+$'''), '')
      .trimRight();
  final matches = RegExp(r'[a-z](?:[a-z]|\.)*\.?').allMatches(normalized);
  if (matches.isEmpty) {
    return false;
  }
  return _abbreviationExceptions.contains(matches.last.group(0));
}

String _wordsText(List<TimedWord> words) {
  final buffer = StringBuffer();
  for (final word in words) {
    final text = word.text.trim();
    if (text.isEmpty) {
      continue;
    }
    final isPunctuation = RegExp(r'^[,.;:!?，。！？、；：)]$').hasMatch(text);
    if (isPunctuation) {
      if (!buffer.toString().endsWith(text)) {
        buffer.write(text);
      }
    } else {
      if (buffer.isNotEmpty) {
        buffer.write(' ');
      }
      buffer.write(text);
    }
  }
  return buffer.toString();
}

String _canonicalBoundaryToken(String text) {
  final normalized = text.toLowerCase().replaceAll(
    RegExp(r'^[^a-z0-9]+|[^a-z0-9]+$'),
    '',
  );
  return const {
        'one': '1',
        'two': '2',
        'three': '3',
        'four': '4',
        'five': '5',
        'six': '6',
        'seven': '7',
        'eight': '8',
        'nine': '9',
        'ten': '10',
      }[normalized] ??
      normalized;
}

bool _stringListsEqual(List<String> left, List<String> right) {
  if (left.length != right.length) {
    return false;
  }
  for (var i = 0; i < left.length; i++) {
    if (left[i] != right[i]) {
      return false;
    }
  }
  return true;
}

double _levenshteinSimilarity(String left, String right) {
  final longest = math.max(left.length, right.length);
  if (longest == 0) {
    return 1;
  }
  return 1 - _levenshteinDistance(left, right) / longest;
}

int _levenshteinDistance(String left, String right) {
  if (left == right) {
    return 0;
  }
  if (left.isEmpty) {
    return right.length;
  }
  if (right.isEmpty) {
    return left.length;
  }

  var previous = List<int>.generate(right.length + 1, (index) => index);
  for (var i = 0; i < left.length; i++) {
    final current = List<int>.filled(right.length + 1, 0);
    current[0] = i + 1;
    for (var j = 0; j < right.length; j++) {
      final substitutionCost = left.codeUnitAt(i) == right.codeUnitAt(j)
          ? 0
          : 1;
      final deletion = previous[j + 1] + 1;
      final insertion = current[j] + 1;
      final substitution = previous[j] + substitutionCost;
      current[j + 1] = math.min(math.min(deletion, insertion), substitution);
    }
    previous = current;
  }
  return previous.last;
}

extension _TakeLastTimedWord on Iterable<TimedWord> {
  Iterable<TimedWord> takeLast(int count) {
    final values = toList();
    return values.skip(math.max(0, values.length - count));
  }
}

class _Pcm16WaveInfo {
  const _Pcm16WaveInfo({
    required this.sampleRate,
    required this.channels,
    required this.bitsPerSample,
    required this.blockAlign,
    required this.dataStart,
    required this.dataLength,
  });

  final int sampleRate;
  final int channels;
  final int bitsPerSample;
  final int blockAlign;
  final int dataStart;
  final int dataLength;

  int get sampleCount => dataLength ~/ blockAlign;
}

class _MemoryPressureMonitor {
  // Flutter OHOS SDK 自带 Dart 3.11.5，不支持 3.12 的私有命名参数语法，
  // 这里用显式字段赋值保持 3.10 兼容。
  _MemoryPressureMonitor({MemoryPressureProgress? onSample})
    // ignore: prefer_initializing_formals
    : _onSample = onSample;

  final MemoryPressureProgress? _onSample;
  final Stopwatch _watch = Stopwatch()..start();
  final List<MemoryPressureSample> _samples = [];

  MemoryPressureSample capture({
    required String label,
    Duration? audioOffset,
    int? chunkIndex,
  }) {
    final sample = MemoryPressureSample.capture(
      label: label,
      elapsed: _watch.elapsed,
      audioOffset: audioOffset,
      chunkIndex: chunkIndex,
    );
    add(sample);
    return sample;
  }

  void add(MemoryPressureSample sample) {
    _samples.add(sample);
    _onSample?.call(sample);
  }

  MemoryPressureSummary get summary => MemoryPressureSummary(_samples);
}

class _IsolateMemoryPressureMonitor {
  _IsolateMemoryPressureMonitor(this._sendPort);

  final SendPort _sendPort;
  final Stopwatch _watch = Stopwatch()..start();

  void capture({
    required String label,
    Duration? audioOffset,
    int? chunkIndex,
  }) {
    final sample = MemoryPressureSample.capture(
      label: label,
      elapsed: _watch.elapsed,
      audioOffset: audioOffset,
      chunkIndex: chunkIndex,
    );
    _sendPort.send({'type': 'memory', 'sample': sample.toJson()});
  }
}

class _Pcm16ToFloatConverter {
  int? _pendingByte;

  Float32List convert(Uint8List bytes) {
    final sampleCount = (bytes.length + (_pendingByte == null ? 0 : 1)) ~/ 2;
    final samples = Float32List(sampleCount);
    var sampleIndex = 0;
    var byteIndex = 0;

    if (_pendingByte != null && bytes.isNotEmpty) {
      final raw = _decodeInt16(_pendingByte!, bytes[0]);
      samples[sampleIndex++] = raw / 32768.0;
      _pendingByte = null;
      byteIndex = 1;
    }

    while (byteIndex + 1 < bytes.length) {
      final raw = _decodeInt16(bytes[byteIndex], bytes[byteIndex + 1]);
      samples[sampleIndex++] = raw / 32768.0;
      byteIndex += 2;
    }

    if (byteIndex < bytes.length) {
      _pendingByte = bytes[byteIndex];
    }

    return sampleIndex == samples.length
        ? samples
        : Float32List.sublistView(samples, 0, sampleIndex);
  }

  int _decodeInt16(int low, int high) {
    final unsigned = low | (high << 8);
    return unsigned >= 0x8000 ? unsigned - 0x10000 : unsigned;
  }
}

class _BenchmarkDeviceInfo {
  const _BenchmarkDeviceInfo({
    required this.platform,
    required this.deviceName,
  });

  final String platform;
  final String deviceName;
}

class _WordErrorRateSummary {
  const _WordErrorRateSummary({
    required this.referenceWordCount,
    required this.candidateWordCount,
    required this.wordErrorCount,
  });

  final int referenceWordCount;
  final int candidateWordCount;
  final int wordErrorCount;

  double get rate =>
      referenceWordCount == 0 ? 0 : wordErrorCount / referenceWordCount;

  Map<String, Object> toJson() => {
    'metric': 'WER',
    'referenceWordCount': referenceWordCount,
    'candidateWordCount': candidateWordCount,
    'wordErrorCount': wordErrorCount,
    'rate': rate,
    'percent': rate * 100,
  };
}

@visibleForTesting
Map<String, Object> calculateWordErrorRateForTesting({
  required String reference,
  required String candidate,
}) => _calculateWordErrorRate(reference, candidate).toJson();

List<String> _crispasrWordTokens(String word) {
  final text = word.trim();
  if (text.isEmpty) return const [];
  final separated = text
      .replaceAllMapped(
        RegExp(r'([A-Za-z])([0-9])'),
        (match) => '${match[1]} ${match[2]}',
      )
      .replaceAllMapped(
        RegExp(r'([0-9])([A-Za-z])'),
        (match) => '${match[1]} ${match[2]}',
      );
  return [
    for (final part in separated.split(RegExp(r'\s+')))
      if (part.isNotEmpty) ' $part',
  ];
}

@visibleForTesting
List<String> crispasrWordTokensForTesting(String word) =>
    _crispasrWordTokens(word);

bool _shouldCommitDecodedWord({
  required int chunkIndex,
  required double wordStartSeconds,
  required double primaryStartSeconds,
}) {
  return chunkIndex == 0 || wordStartSeconds >= primaryStartSeconds;
}

@visibleForTesting
bool shouldCommitDecodedWordForTesting({
  required int chunkIndex,
  required double wordStartSeconds,
  required double primaryStartSeconds,
}) => _shouldCommitDecodedWord(
  chunkIndex: chunkIndex,
  wordStartSeconds: wordStartSeconds,
  primaryStartSeconds: primaryStartSeconds,
);

_WordErrorRateSummary _calculateWordErrorRate(
  String reference,
  String candidate,
) {
  final referenceWords = _werWords(reference);
  final candidateWords = _werWords(candidate);
  return _WordErrorRateSummary(
    referenceWordCount: referenceWords.length,
    candidateWordCount: candidateWords.length,
    wordErrorCount: _editDistance(referenceWords, candidateWords),
  );
}

List<String> _werWords(String text) {
  final normalized = text
      .toLowerCase()
      .replaceAll('’', "'")
      .replaceAll(RegExp(r"[^a-z0-9']+"), ' ')
      .trim();
  return normalized.isEmpty ? const [] : normalized.split(RegExp(r'\s+'));
}

int _editDistance(List<String> left, List<String> right) {
  var previous = List<int>.generate(right.length + 1, (index) => index);
  for (var i = 0; i < left.length; i++) {
    final current = List<int>.filled(right.length + 1, 0)..[0] = i + 1;
    for (var j = 0; j < right.length; j++) {
      current[j + 1] = math.min(
        math.min(current[j] + 1, previous[j + 1] + 1),
        previous[j] + (left[i] == right[j] ? 0 : 1),
      );
    }
    previous = current;
  }
  return previous.last;
}

Future<_BenchmarkDeviceInfo> _loadBenchmarkDeviceInfo() async {
  try {
    final value = await _benchmarkChannel.invokeMapMethod<String, Object?>(
      'getBenchmarkContext',
    );
    if (value != null) {
      return _BenchmarkDeviceInfo(
        platform: value['platform'] as String? ?? _platformLabel(),
        deviceName: value['deviceName'] as String? ?? Platform.localHostname,
      );
    }
  } catch (_) {
    // Desktop tests and older app builds have no native metadata channel.
  }
  return _BenchmarkDeviceInfo(
    platform: _platformLabel(),
    deviceName: Platform.localHostname,
  );
}

@visibleForTesting
Map<String, Object?> summarizeWindowAppearanceTimesForTesting(
  List<int> completedAtMs,
) {
  final intervals = <int>[
    for (var i = 1; i < completedAtMs.length; i++)
      completedAtMs[i] - completedAtMs[i - 1],
  ];
  return {
    'window_completed_at_ms': completedAtMs,
    'next_window_intervals_ms': intervals,
    'average_next_window_interval_ms': intervals.isEmpty
        ? null
        : intervals.reduce((left, right) => left + right) / intervals.length,
  };
}

String _platformLabel() {
  if (Platform.isAndroid) return 'Android';
  if (Platform.isIOS) return 'iOS';
  if (Platform.operatingSystem == 'ohos') return 'HarmonyOS';
  return Platform.operatingSystem;
}

class ParakeetAsrService {
  ParakeetAsrService();

  static final _model = resolveParakeetModelForTesting(Platform.isAndroid);
  static const int sampleRate = 16000;
  static final int _decodeThreads = math.min(4, Platform.numberOfProcessors);
  static final _runtime = resolveParakeetRuntimeForTesting(
    Platform.isAndroid,
    _decodeThreads,
  );
  static const Duration offlineChunkDuration = Duration(seconds: 20);
  static const Duration offlineChunkBuffer = Duration(seconds: 2);
  static String get modelName => _model.name;
  static String get modelParameterCount => Platform.isAndroid ? '0.6B' : '27M';
  static String get modelQuantization => _model.quantization;
  static String get computeProvider => _runtime.computeProvider;
  static String get modelSha256 => _model.sha256;
  static const String _configuredDeviceName = String.fromEnvironment(
    'BENCHMARK_DEVICE_NAME',
  );

  Future<_BenchmarkDeviceInfo>? _deviceInfoFuture;
  ({
    String assetPath,
    String modelPath,
    String vocabPath,
    int modelSizeBytes,
    String wavPath,
    _Pcm16WaveInfo waveInfo,
  })?
  _preparedBenchmark;

  Future<void> prepareBenchmarkAssets({
    String assetPath = 'assets/benchmark/input_16k_mono.wav',
  }) async {
    await (_deviceInfoFuture ??= _loadBenchmarkDeviceInfo());
    final modelPath = await _copyModelAssetToSupportDirectory();
    final vocabPath = Platform.isAndroid
        ? ''
        : '${File(modelPath).parent.path}/tokenizer.bin';
    final modelSizeBytes =
        await File(modelPath).length() +
        (vocabPath.isEmpty ? 0 : await File(vocabPath).length());
    final wavPath = await _copyBenchmarkAsset(assetPath);
    final waveInfo = await _readPcm16WaveInfo(wavPath);
    _preparedBenchmark = (
      assetPath: assetPath,
      modelPath: modelPath,
      vocabPath: vocabPath,
      modelSizeBytes: modelSizeBytes,
      wavPath: wavPath,
      waveInfo: waveInfo,
    );
  }

  Future<ParakeetBenchmarkResult> runWaveAssetBenchmark({
    String assetPath = 'assets/benchmark/input_16k_mono.wav',
    String? referenceAssetPath,
    MemoryPressureProgress? onMemoryPressure,
    ExtractionProgress? onProgress,
  }) async {
    final extractionWatch = Stopwatch()..start();
    final memoryMonitor = _MemoryPressureMonitor(onSample: onMemoryPressure);
    memoryMonitor.capture(label: 'benchmark:start');
    final deviceInfo = await (_deviceInfoFuture ??= _loadBenchmarkDeviceInfo());
    final logicalProcessorCount = Platform.numberOfProcessors;
    final cpuCountUsed = math
        .min(_decodeThreads, logicalProcessorCount)
        .toInt();

    final prepared = _preparedBenchmark;
    final usePrepared = prepared != null && prepared.assetPath == assetPath;
    final modelPath = usePrepared
        ? prepared.modelPath
        : await _copyModelAssetToSupportDirectory();
    final vocabPath = usePrepared
        ? prepared.vocabPath
        : Platform.isAndroid
        ? ''
        : '${File(modelPath).parent.path}/tokenizer.bin';
    final modelSizeBytes = usePrepared
        ? prepared.modelSizeBytes
        : await File(modelPath).length() +
              (vocabPath.isEmpty ? 0 : await File(vocabPath).length());
    memoryMonitor.capture(label: 'model:files:ready');

    final wavPath = usePrepared
        ? prepared.wavPath
        : await _copyBenchmarkAsset(assetPath);
    memoryMonitor.capture(label: 'asset:copied');

    final waveInfo = usePrepared
        ? prepared.waveInfo
        : await _readPcm16WaveInfo(wavPath);
    memoryMonitor.capture(label: 'wav:header:read');
    if (waveInfo.sampleCount == 0 || waveInfo.sampleRate != sampleRate) {
      throw StateError('Benchmark WAV must be ${sampleRate}Hz mono audio.');
    }

    final audioDuration = _durationFromSamples(waveInfo.sampleCount);
    final decodeWatch = Stopwatch()..start();
    int? firstSegmentElapsedMs;
    void handleProgress(ParakeetExtractionProgress progress) {
      if (firstSegmentElapsedMs == null && progress.text.trim().isNotEmpty) {
        firstSegmentElapsedMs = extractionWatch.elapsedMilliseconds;
      }
      onProgress?.call(progress);
    }

    final result = await _runWaveDecodeInBackground(
      modelPath: modelPath,
      wavPath: wavPath,
      waveInfo: waveInfo,
      audioDuration: audioDuration,
      memoryMonitor: memoryMonitor,
      onProgress: handleProgress,
    );
    decodeWatch.stop();
    memoryMonitor.capture(label: 'decode:complete');

    final realtimeFactor = audioDuration.inMilliseconds == 0
        ? 0.0
        : decodeWatch.elapsedMilliseconds / audioDuration.inMilliseconds;
    final batchTimings = result.windows
        .map(
          (window) => ParakeetBatchTiming(
            segmentIndex: window.segmentIndex,
            windowStartSeconds: window.windowStartSeconds,
            windowEndSeconds: window.windowEndSeconds,
            elapsed: Duration(milliseconds: window.elapsedMs),
          ),
        )
        .toList(growable: false);
    final merged = _mergeDecodedWindows(
      result.windows,
      audioDuration: audioDuration,
    );
    final cues = buildSubtitleCuesFromSegments(merged.screenSegments);
    final words = merged.words;
    final screenSegments = merged.screenSegments;
    memoryMonitor.capture(label: 'final:ready');
    extractionWatch.stop();
    final extractionDuration = extractionWatch.elapsed;
    final averageWindowDecodeMs = result.windows.isEmpty
        ? 0
        : result.windows
                  .map((window) => window.elapsedMs)
                  .reduce((left, right) => left + right) ~/
              result.windows.length;
    final windowAppearance = summarizeWindowAppearanceTimesForTesting([
      for (final window in result.windows) window.completedAtMs,
    ]);
    final averageWindowIntervalMs =
        (windowAppearance['average_next_window_interval_ms'] as num?)?.round();
    final outputDir = await _createBenchmarkOutputDirectory();
    debugPrint('$_asrLogPrefix benchmark output directory: ${outputDir.path}');
    final videoId = _safeEvaluationId(assetPath);
    final deviceName = _configuredDeviceName.trim().isEmpty
        ? deviceInfo.deviceName
        : _configuredDeviceName.trim();
    final referenceText = referenceAssetPath == null
        ? null
        : await rootBundle.loadString(referenceAssetPath);
    final errorRate = referenceText == null
        ? null
        : _calculateWordErrorRate(referenceText, merged.text);

    final transcriptPath = '${outputDir.path}/transcript.txt';
    final srtPath = '${outputDir.path}/subtitles.srt';
    final vttPath = '${outputDir.path}/subtitles.vtt';
    final tokensPath = '${outputDir.path}/tokens.tsv';
    final rawResultPath = '${outputDir.path}/raw_result.json';
    final metricsPath = '${outputDir.path}/metrics.json';
    final rawAsrPath = '${outputDir.path}/$videoId.raw_asr.json';
    final screenPath = '${outputDir.path}/$videoId.screen.json';
    final roughScreenPath = '${outputDir.path}/$videoId.rough_screen.json';
    final boundaryMergesPath =
        '${outputDir.path}/$videoId.boundary_merges.json';
    final ctcAlignmentPath = '${outputDir.path}/$videoId.ctc_alignment.json';
    final extractionTimingPath =
        '${outputDir.path}/$videoId.extraction_timing.json';
    final referencePath = referenceText == null
        ? null
        : '${outputDir.path}/reference_subtitles.txt';
    final summaryPath = '${outputDir.path}/benchmark_summary.json';

    await File(transcriptPath).writeAsString('${merged.text.trim()}\n');
    if (referencePath != null) {
      await File(referencePath).writeAsString('${referenceText!.trim()}\n');
    }
    await File(srtPath).writeAsString(formatSrt(cues));
    await File(vttPath).writeAsString(formatVtt(cues));
    await File(
      tokensPath,
    ).writeAsString(formatTokens(result.tokens, result.timestamps));
    await File(rawResultPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert(result.toJson()),
    );
    await File(rawAsrPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        'videoId': videoId,
        'sourceAsset': assetPath,
        'schema': 'parakeet_raw_asr_v1',
        'windows': result.windows.map((window) => window.toJson()).toList(),
      }),
    );
    final screenJson = {
      'videoId': videoId,
      'sourceAsset': assetPath,
      'schema': 'parakeet_screen_v1',
      'subtitlesEn': screenSegments.map(_screenSegmentJson).toList(),
    };
    await File(
      screenPath,
    ).writeAsString(const JsonEncoder.withIndent('  ').convert(screenJson));
    await File(roughScreenPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        ...screenJson,
        'schema': 'parakeet_rough_screen_v1',
        'note':
            'No CTC alignment pass is available in this project; rough_screen equals screen.',
      }),
    );
    await File(boundaryMergesPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        'videoId': videoId,
        'sourceAsset': assetPath,
        'schema': 'parakeet_boundary_merges_v1',
        'merges': merged.boundaryMerges,
        'note':
            'Window overlap text de-duplication is applied before final screen segmentation.',
      }),
    );
    await File(ctcAlignmentPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        'videoId': videoId,
        'sourceAsset': assetPath,
        'schema': 'parakeet_ctc_alignment_v1',
        'summary': {
          'status': 'not_available',
          'alignedWordCount': 0,
          'failedSubtitleCount': null,
          'partialSubtitleCount': null,
        },
        'events': const <Object>[],
        'note': Platform.isAndroid
            ? 'Parakeet TDT native encoder timestamps are preserved through window merge and subtitle segmentation.'
            : 'Moonshine has no native word timestamps; words are distributed inside each 20 second window before overlap repair.',
      }),
    );
    await File(extractionTimingPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        'videoId': videoId,
        'sourceAsset': assetPath,
        'createdAt': DateTime.now().toIso8601String(),
        'schema': 'parakeet_extraction_timing_v1',
        'model': {
          'name': modelName,
          'parameterCount': modelParameterCount,
          'quantization': modelQuantization,
          'engine': Platform.isAndroid
              ? 'crispasr_parakeet_optimized_cpu'
              : 'crispasr_moonshine_cpu',
          'provider': computeProvider,
          'decodeThreads': _decodeThreads,
          'cpuCountUsed': cpuCountUsed,
          'logicalProcessorCount': logicalProcessorCount,
        },
        'audio': {
          'durationSeconds': audioDuration.inMilliseconds / 1000,
          'sampleRate': waveInfo.sampleRate,
          'channels': waveInfo.channels,
          'wavBytes': waveInfo.dataLength,
        },
        'summary': {
          'status': 'completed',
          'totalElapsedMs': extractionDuration.inMilliseconds,
          'asrElapsedMs': decodeWatch.elapsedMilliseconds,
          'decodeElapsedMs': decodeWatch.elapsedMilliseconds,
          'realTimeFactor': realtimeFactor,
          'firstSegmentAppearanceMs': firstSegmentElapsedMs,
          'firstCueStartSeconds': screenSegments.isEmpty
              ? null
              : screenSegments.first.first.start.inMilliseconds / 1000,
          'averageWindowDecodeMs': averageWindowDecodeMs,
          ...windowAppearance,
          'rawWindowCount': result.windows.length,
          'rawSegmentCount': result.windows.fold<int>(
            0,
            (total, window) => total + window.rawSegmentCount,
          ),
          'screenSubtitleCount': screenSegments.length,
          'boundaryMergeCount': merged.boundaryMerges.length,
        },
        'windows': result.windows
            .map(
              (window) => {
                'segmentIndex': window.segmentIndex,
                'windowStart': window.windowStartSeconds,
                'windowEnd': window.windowEndSeconds,
                'audioSeconds':
                    window.windowEndSeconds - window.windowStartSeconds,
                'elapsedMs': window.elapsedMs,
                'completedAtMs': window.completedAtMs,
                'rawSegmentCount': window.rawSegmentCount,
                'screenSubtitleCountAfterRebuild': screenSegments.length,
                'boundaryMergeCountAfterWindow': merged.boundaryMerges
                    .where(
                      (merge) =>
                          (merge['segmentIndex'] as int) <= window.segmentIndex,
                    )
                    .length,
                'status': 'completed',
              },
            )
            .toList(),
      }),
    );
    memoryMonitor.capture(label: 'outputs:ready');
    final quality = errorRate == null
        ? <String, Object?>{
            'status': 'pending_export_evaluation',
            'metric': 'WER/CER',
            'wer': null,
            'cer': null,
            'reason':
                'Calculated on the host after pull when a reference is supplied.',
          }
        : <String, Object?>{
            'status': 'measured',
            ...errorRate.toJson(),
            'referenceAsset': referenceAssetPath,
          };
    final files = {
      'transcript': transcriptPath,
      'rawResult': rawResultPath,
      'rawAsr': rawAsrPath,
      'finalScreen': screenPath,
      'roughScreen': roughScreenPath,
      'srt': srtPath,
      'vtt': vttPath,
      'tokens': tokensPath,
      'boundaryMerges': boundaryMergesPath,
      'ctcAlignment': ctcAlignmentPath,
      'extractionTiming': extractionTimingPath,
      'referenceSubtitles': referencePath,
      'metrics': metricsPath,
      'summary': summaryPath,
    };
    final benchmarkSummary = {
      'schema': 'mobile_asr_benchmark_summary_v1',
      'createdAt': DateTime.now().toIso8601String(),
      'platform': {
        'name': deviceInfo.platform,
        'deviceName': deviceName,
        'osVersion': Platform.operatingSystemVersion,
        'logicalProcessorCount': logicalProcessorCount,
      },
      'model': {
        'name': modelName,
        'parameterCount': modelParameterCount,
        'quantization': modelQuantization,
        'sizeBytes': modelSizeBytes,
        'sha256': modelSha256,
        'asset': _model.assetPath,
        'engine': Platform.isAndroid
            ? 'CrispASR 0.8.25 Parakeet optimized CPU'
            : 'CrispASR 0.8.25 Moonshine CPU',
        'computeProvider': computeProvider,
        'decodeThreads': _decodeThreads,
        'cpuCountUsed': cpuCountUsed,
      },
      'timing': {
        'firstSegmentAppearanceMs': firstSegmentElapsedMs,
        'firstCueStartSeconds': screenSegments.isEmpty
            ? null
            : screenSegments.first.first.start.inMilliseconds / 1000,
        'averageWindowDecodeMs': averageWindowDecodeMs,
        'averageNextWindowIntervalMs':
            windowAppearance['average_next_window_interval_ms'],
        ...windowAppearance,
        'totalExtractionMs': extractionDuration.inMilliseconds,
        'inferenceMs': decodeWatch.elapsedMilliseconds,
        'realTimeFactor': realtimeFactor,
      },
      'memoryPressure': memoryMonitor.summary.toJson(),
      'quality': quality,
      'files': files,
    };
    await File(summaryPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert(benchmarkSummary),
    );
    await File(metricsPath).writeAsString(
      const JsonEncoder.withIndent('  ').convert({
        'asset': assetPath,
        'audio_seconds': audioDuration.inMilliseconds / 1000,
        'extraction_ms': extractionDuration.inMilliseconds,
        'inference_ms': decodeWatch.elapsedMilliseconds,
        'realtime_factor': realtimeFactor,
        'text_chars': merged.text.trim().length,
        'token_count': merged.tokens.length,
        'decode_strategy': 'background_isolate_primary_window_overlap',
        'decode_threads': _decodeThreads,
        'compute_provider': computeProvider,
        'cpu_count_used': cpuCountUsed,
        'logical_processor_count': logicalProcessorCount,
        'chunk_seconds': offlineChunkDuration.inMilliseconds / 1000,
        'chunk_buffer_seconds': offlineChunkBuffer.inMilliseconds / 1000,
        'chunk_overlap_seconds': offlineChunkBuffer.inMilliseconds / 1000,
        'cue_count': cues.length,
        'word_count': words.length,
        'first_segment_appearance_ms': firstSegmentElapsedMs,
        'first_cue_start_seconds': screenSegments.isEmpty
            ? null
            : screenSegments.first.first.start.inMilliseconds / 1000,
        'average_window_decode_ms': averageWindowDecodeMs,
        ...windowAppearance,
        'srt_path': srtPath,
        'vtt_path': vttPath,
        'raw_asr_path': rawAsrPath,
        'screen_path': screenPath,
        'rough_screen_path': roughScreenPath,
        'boundary_merges_path': boundaryMergesPath,
        'ctc_alignment_path': ctcAlignmentPath,
        'extraction_timing_path': extractionTimingPath,
        'summary_path': summaryPath,
        'memory_pressure': memoryMonitor.summary.toJson(),
        'quality': quality,
      }),
    );
    final batchTimingLogLines = _formatBatchTimingLogLines(batchTimings);
    debugPrint(
      [
        '$_asrLogPrefix subtitle extraction outputs written',
        'source asset: $assetPath',
        '总提取时间: ${_formatPreciseDuration(extractionDuration)} '
            '(${extractionDuration.inMilliseconds}ms)',
        '每个分段批次时间:',
        ...batchTimingLogLines,
        'output directory: ${outputDir.path}',
        'transcript: $transcriptPath',
        'SRT subtitles: $srtPath',
        'VTT subtitles: $vttPath',
        'screen subtitles JSON: $screenPath',
        'raw ASR JSON: $rawAsrPath',
        'metrics JSON: $metricsPath',
        'benchmark summary JSON: $summaryPath',
        'extraction timing JSON: $extractionTimingPath',
      ].join('\n'),
    );

    return ParakeetBenchmarkResult(
      text: merged.text.trim(),
      audioDuration: audioDuration,
      extractionDuration: extractionDuration,
      inferenceDuration: decodeWatch.elapsed,
      realtimeFactor: realtimeFactor,
      memoryPressure: memoryMonitor.summary,
      outputDirectory: outputDir.path,
      metricsPath: metricsPath,
      rawAsrPath: rawAsrPath,
      screenPath: screenPath,
      roughScreenPath: roughScreenPath,
      boundaryMergesPath: boundaryMergesPath,
      ctcAlignmentPath: ctcAlignmentPath,
      extractionTimingPath: extractionTimingPath,
      srtPath: srtPath,
      vttPath: vttPath,
      words: words,
      batchTimings: batchTimings,
      firstSegmentLatency: firstSegmentElapsedMs == null
          ? null
          : Duration(milliseconds: firstSegmentElapsedMs!),
      averageWindowInterval: averageWindowIntervalMs == null
          ? null
          : Duration(milliseconds: averageWindowIntervalMs),
      averageWindowDecodeDuration: Duration(
        milliseconds: averageWindowDecodeMs,
      ),
      wordErrorRate: errorRate?.rate,
      wordErrorCount: errorRate?.wordErrorCount,
      referenceWordCount: errorRate?.referenceWordCount,
      summaryPath: summaryPath,
      platform: deviceInfo.platform,
      deviceName: deviceName,
      modelName: modelName,
      modelParameterCount: modelParameterCount,
      modelQuantization: modelQuantization,
      computeProvider: computeProvider,
      modelSizeBytes: modelSizeBytes,
      decodeThreadCount: _decodeThreads,
      cpuCountUsed: cpuCountUsed,
      logicalProcessorCount: logicalProcessorCount,
    );
  }

  // Retained for explicit MediaTek Neuron/Vulkan comparison probes.
  // ignore: unused_element
  Future<Map<String, Object?>> _loadAndroidMediaTekDeployment() async {
    final deployment = await _benchmarkChannel.invokeMapMethod<String, Object?>(
      'getMediaTekHybridDeploymentInfo',
    );
    if (deployment == null ||
        deployment['ready'] != true ||
        deployment['directory'] is! String ||
        deployment['vocabPath'] is! String ||
        deployment['modelBytes'] is! num) {
      throw StateError(
        'MediaTek hybrid deployment is incomplete: ${jsonEncode(deployment)}',
      );
    }
    return deployment;
  }

  // ignore: unused_element
  Future<_DecodedWaveResult> _runAndroidMediaTekWaveDecode({
    required String modelDirectory,
    required String vocabPath,
    required String wavPath,
    required Duration audioDuration,
    ExtractionProgress? onProgress,
  }) async {
    final requestId = '${DateTime.now().microsecondsSinceEpoch}';
    var lastProgressChunkIndex = -1;
    var expectedLastProgressChunkIndex = -1;
    final lastProgressCompleter = Completer<void>();
    final progressSubscription = _qnnProgressChannel
        .receiveBroadcastStream(requestId)
        .listen(
          (event) {
            if (event is! String || event.isEmpty) return;
            try {
              final progress = jsonDecode(event) as Map<String, Object?>;
              if (progress['status'] != 'window_completed') return;
              final tokens = (progress['tokens'] as List<Object?>)
                  .cast<String>();
              final timestamps = (progress['timestamps'] as List<Object?>)
                  .map((value) => (value as num).toDouble())
                  .toList(growable: false);
              final chunkIndex = math.max(
                0,
                (progress['segmentIndex'] as num).toInt() - 1,
              );
              final decodedMilliseconds = math.min(
                audioDuration.inMilliseconds,
                ((progress['windowEnd'] as num).toDouble() * 1000).round(),
              );
              lastProgressChunkIndex = math.max(
                lastProgressChunkIndex,
                chunkIndex,
              );
              if (expectedLastProgressChunkIndex >= 0 &&
                  lastProgressChunkIndex >= expectedLastProgressChunkIndex &&
                  !lastProgressCompleter.isCompleted) {
                lastProgressCompleter.complete();
              }
              _emitExtractionProgress(
                text: progress['text'] as String? ?? '',
                tokens: tokens,
                timestamps: timestamps,
                decodedDuration: Duration(milliseconds: decodedMilliseconds),
                audioDuration: audioDuration,
                chunkIndex: chunkIndex,
                onProgress: onProgress,
              );
            } catch (error, stackTrace) {
              debugPrintStack(
                label: '$_asrLogPrefix invalid MediaTek progress event: $error',
                stackTrace: stackTrace,
              );
            }
          },
          onError: (Object error, StackTrace stackTrace) {
            debugPrintStack(
              label: '$_asrLogPrefix MediaTek progress stream failed: $error',
              stackTrace: stackTrace,
            );
          },
        );
    try {
      // Let the EventChannel listener reach Android before native inference starts.
      await Future<void>.delayed(Duration.zero);
      final encoded = await _benchmarkChannel
          .invokeMethod<String>('runMediaTekHybridWaveBenchmark', {
            'modelDirectory': modelDirectory,
            'vocabPath': vocabPath,
            'wavPath': wavPath,
            'requestId': requestId,
          });
      if (encoded == null || encoded.isEmpty) {
        throw StateError('MediaTek hybrid benchmark returned no result.');
      }
      final json = jsonDecode(encoded) as Map<String, Object?>;
      if (json['status'] != 'completed' ||
          json['streamingMode'] != true ||
          json['encoderBatchMode'] != true ||
          json['executionMode'] != 'layer-batched' ||
          json['npuBackendConfirmed'] != true ||
          json['vulkanBackendConfirmed'] != true ||
          json['cpuFallbackExcluded'] != true) {
        throw StateError(
          'MediaTek result did not confirm the strict layer-batched hybrid backend: '
          '$encoded',
        );
      }
      final tokens = (json['tokens'] as List<Object?>).cast<String>();
      final timestamps = (json['timestamps'] as List<Object?>)
          .map((value) => (value as num).toDouble())
          .toList(growable: false);
      final windows = (json['windows'] as List<Object?>)
          .cast<Map<String, Object?>>()
          .map(_decodedWindowFromJson)
          .toList(growable: false);
      final text = json['text'] as String? ?? '';
      expectedLastProgressChunkIndex = windows.length - 1;
      if (lastProgressChunkIndex < expectedLastProgressChunkIndex) {
        await Future.any<void>([
          lastProgressCompleter.future,
          Future<void>.delayed(const Duration(seconds: 1)),
        ]);
      }
      if (lastProgressChunkIndex < expectedLastProgressChunkIndex) {
        _emitExtractionProgress(
          text: text,
          tokens: tokens,
          timestamps: timestamps,
          decodedDuration: audioDuration,
          audioDuration: audioDuration,
          chunkIndex: windows.isEmpty ? 0 : windows.length - 1,
          onProgress: onProgress,
        );
      }
      debugPrint('$_asrLogPrefix Android MediaTek result: $encoded');
      return _DecodedWaveResult(
        text: text,
        tokens: tokens,
        timestamps: timestamps,
        windows: windows,
      );
    } finally {
      await progressSubscription.cancel();
    }
  }

  // Retained for explicit Snapdragon comparison probes.
  // ignore: unused_element
  Future<Map<String, Object?>> _loadAndroidQnnDeployment() async {
    final probe = await _benchmarkChannel.invokeMapMethod<String, Object?>(
      'probeQnnHtp',
    );
    final deployment = await _benchmarkChannel.invokeMapMethod<String, Object?>(
      'getQnnDeploymentInfo',
    );
    if (deployment == null ||
        deployment['nativeBridgeLoaded'] != true ||
        deployment['contextExists'] != true ||
        deployment['vocabExists'] != true) {
      throw StateError(
        'Android QNN deployment is incomplete. Push the converted context and '
        'vocab.txt into ${deployment?['directory'] ?? 'the app QNN model directory'}. '
        'Probe: ${jsonEncode(probe)}; deployment: ${jsonEncode(deployment)}',
      );
    }
    return deployment;
  }

  // ignore: unused_element
  Future<_DecodedWaveResult> _runAndroidQnnWaveDecode({
    required String contextPath,
    required String vocabPath,
    required String wavPath,
    required Duration audioDuration,
    ExtractionProgress? onProgress,
  }) async {
    final requestId = '${DateTime.now().microsecondsSinceEpoch}';
    var lastProgressChunkIndex = -1;
    var expectedLastProgressChunkIndex = -1;
    final lastProgressCompleter = Completer<void>();
    final progressSubscription = _qnnProgressChannel
        .receiveBroadcastStream(requestId)
        .listen(
          (event) {
            if (event is! String || event.isEmpty) return;
            try {
              final progress = jsonDecode(event) as Map<String, Object?>;
              if (progress['status'] != 'window_completed') return;
              final tokens = (progress['tokens'] as List<Object?>)
                  .cast<String>();
              final timestamps = (progress['timestamps'] as List<Object?>)
                  .map((value) => (value as num).toDouble())
                  .toList(growable: false);
              final chunkIndex = math.max(
                0,
                (progress['segmentIndex'] as num).toInt() - 1,
              );
              final decodedMilliseconds = math.min(
                audioDuration.inMilliseconds,
                ((progress['windowEnd'] as num).toDouble() * 1000).round(),
              );
              lastProgressChunkIndex = math.max(
                lastProgressChunkIndex,
                chunkIndex,
              );
              if (expectedLastProgressChunkIndex >= 0 &&
                  lastProgressChunkIndex >= expectedLastProgressChunkIndex &&
                  !lastProgressCompleter.isCompleted) {
                lastProgressCompleter.complete();
              }
              _emitExtractionProgress(
                text: progress['text'] as String? ?? '',
                tokens: tokens,
                timestamps: timestamps,
                decodedDuration: Duration(milliseconds: decodedMilliseconds),
                audioDuration: audioDuration,
                chunkIndex: chunkIndex,
                onProgress: onProgress,
              );
            } catch (error, stackTrace) {
              debugPrintStack(
                label: '$_asrLogPrefix invalid QNN progress event: $error',
                stackTrace: stackTrace,
              );
            }
          },
          onError: (Object error, StackTrace stackTrace) {
            debugPrintStack(
              label: '$_asrLogPrefix QNN progress stream failed: $error',
              stackTrace: stackTrace,
            );
          },
        );
    try {
      // Let the EventChannel listener reach Android before native inference starts.
      await Future<void>.delayed(Duration.zero);
      final encoded = await _benchmarkChannel
          .invokeMethod<String>('runQnnWaveBenchmark', {
            'contextPath': contextPath,
            'vocabPath': vocabPath,
            'wavPath': wavPath,
            'requestId': requestId,
          });
      if (encoded == null || encoded.isEmpty) {
        throw StateError('Android QNN benchmark returned no result.');
      }
      final json = jsonDecode(encoded) as Map<String, Object?>;
      if (json['htpBackendConfirmed'] != true ||
          json['cpuFallbackExcluded'] != true) {
        throw StateError('QNN result did not confirm HTP execution: $encoded');
      }
      final tokens = (json['tokens'] as List<Object?>).cast<String>();
      final timestamps = (json['timestamps'] as List<Object?>)
          .map((value) => (value as num).toDouble())
          .toList(growable: false);
      final windows = (json['windows'] as List<Object?>)
          .cast<Map<String, Object?>>()
          .map((window) => _decodedWindowFromJson(window))
          .toList(growable: false);
      final text = json['text'] as String? ?? '';
      expectedLastProgressChunkIndex = windows.length - 1;
      if (lastProgressChunkIndex < expectedLastProgressChunkIndex) {
        await Future.any<void>([
          lastProgressCompleter.future,
          Future<void>.delayed(const Duration(seconds: 1)),
        ]);
      }
      if (lastProgressChunkIndex < expectedLastProgressChunkIndex) {
        _emitExtractionProgress(
          text: text,
          tokens: tokens,
          timestamps: timestamps,
          decodedDuration: audioDuration,
          audioDuration: audioDuration,
          chunkIndex: windows.isEmpty ? 0 : windows.length - 1,
          onProgress: onProgress,
        );
      }
      debugPrint('$_asrLogPrefix Android QNN result: $encoded');
      return _DecodedWaveResult(
        text: text,
        tokens: tokens,
        timestamps: timestamps,
        windows: windows,
      );
    } finally {
      await progressSubscription.cancel();
    }
  }

  Future<_DecodedWaveResult> _runWaveDecodeInBackground({
    required String modelPath,
    required String wavPath,
    required _Pcm16WaveInfo waveInfo,
    required Duration audioDuration,
    required _MemoryPressureMonitor memoryMonitor,
    ExtractionProgress? onProgress,
  }) async {
    final receivePort = ReceivePort();
    final errorPort = ReceivePort();
    final exitPort = ReceivePort();
    final completer = Completer<_DecodedWaveResult>();
    late final StreamSubscription<dynamic> messageSubscription;
    late final StreamSubscription<dynamic> errorSubscription;
    late final StreamSubscription<dynamic> exitSubscription;

    void closePorts() {
      receivePort.close();
      errorPort.close();
      exitPort.close();
    }

    messageSubscription = receivePort.listen((message) {
      if (message is! Map<Object?, Object?>) {
        return;
      }

      final type = message['type'];
      if (type == 'memory') {
        final sample = MemoryPressureSample.fromJson(
          message['sample'] as Map<Object?, Object?>,
        );
        memoryMonitor.add(sample);
      } else if (type == 'progress') {
        final text = message['text'] as String;
        final tokens = (message['tokens'] as List<Object?>).cast<String>();
        final timestamps = (message['timestamps'] as List<Object?>)
            .map((value) => (value as num).toDouble())
            .toList();
        _emitExtractionProgress(
          text: text,
          tokens: tokens,
          timestamps: timestamps,
          decodedDuration: Duration(milliseconds: message['decoded_ms'] as int),
          audioDuration: audioDuration,
          chunkIndex: message['chunk_index'] as int,
          onProgress: onProgress,
        );
      } else if (type == 'done') {
        final tokens = (message['tokens'] as List<Object?>).cast<String>();
        final timestamps = (message['timestamps'] as List<Object?>)
            .map((value) => (value as num).toDouble())
            .toList();
        final windows = (message['windows'] as List<Object?>)
            .cast<Map<Object?, Object?>>()
            .map(_decodedWindowFromJson)
            .toList();
        if (!completer.isCompleted) {
          completer.complete(
            _DecodedWaveResult(
              text: message['text'] as String,
              tokens: tokens,
              timestamps: timestamps,
              windows: windows,
            ),
          );
        }
      } else if (type == 'error') {
        if (!completer.isCompleted) {
          completer.completeError(
            StateError(message['message'] as String),
            StackTrace.fromString((message['stack'] as String?) ?? ''),
          );
        }
      }
    });

    errorSubscription = errorPort.listen((message) {
      if (!completer.isCompleted) {
        completer.completeError(StateError('ASR isolate failed: $message'));
      }
    });

    exitSubscription = exitPort.listen((_) {
      if (!completer.isCompleted) {
        completer.completeError(StateError('ASR isolate exited early.'));
      }
    });

    final isolate = await Isolate.spawn<Map<String, Object?>>(
      _decodeWaveIsolateMain,
      {
        'send_port': receivePort.sendPort,
        'model_path': modelPath,
        'wav_path': wavPath,
        'sample_rate': waveInfo.sampleRate,
        'data_start': waveInfo.dataStart,
        'data_length': waveInfo.dataLength,
        'block_align': waveInfo.blockAlign,
        'audio_duration_ms': audioDuration.inMilliseconds,
        'chunk_ms': offlineChunkDuration.inMilliseconds,
        'overlap_ms': offlineChunkBuffer.inMilliseconds,
        'decode_threads': _decodeThreads,
        'use_gpu': _runtime.useGpu,
        'gpu_backend': _runtime.gpuBackend,
        'model_backend': Platform.isAndroid ? 'parakeet' : 'moonshine',
      },
      debugName: 'parakeet-asr-decode',
      onError: errorPort.sendPort,
      onExit: exitPort.sendPort,
    );

    try {
      return await completer.future;
    } finally {
      isolate.kill(priority: Isolate.immediate);
      await messageSubscription.cancel();
      await errorSubscription.cancel();
      await exitSubscription.cancel();
      closePorts();
    }
  }

  void _emitExtractionProgress({
    required String text,
    required List<String> tokens,
    required List<double> timestamps,
    required Duration decodedDuration,
    required Duration audioDuration,
    required int chunkIndex,
    required ExtractionProgress? onProgress,
  }) {
    if (onProgress == null) {
      return;
    }

    final decodedSeconds = decodedDuration.inMilliseconds / 1000;
    onProgress(
      ParakeetExtractionProgress(
        text: text.trim(),
        decodedDuration: decodedDuration,
        audioDuration: audioDuration,
        words: buildTimedWords(
          tokens: tokens,
          timestamps: timestamps,
          audioSeconds: decodedSeconds,
        ),
        chunkIndex: chunkIndex,
      ),
    );
  }

  static Future<void> _decodeWaveIsolateMain(
    Map<String, Object?> message,
  ) async {
    final sendPort = message['send_port']! as SendPort;
    final memoryMonitor = _IsolateMemoryPressureMonitor(sendPort);

    try {
      memoryMonitor.capture(label: 'isolate:start');
      final session = CrispasrSession.openWithParams(
        message['model_path']! as String,
        backend: message['model_backend']! as String,
        nThreads: message['decode_threads']! as int,
        useGpu: message['use_gpu']! as bool,
        gpuBackend: message['gpu_backend'] as String?,
        verbosity: 1,
      );
      memoryMonitor.capture(label: 'isolate:model:ready');

      try {
        final result = await _decodeWaveInChunksOnIsolate(
          session: session,
          wavPath: message['wav_path']! as String,
          sampleRate: message['sample_rate']! as int,
          dataStart: message['data_start']! as int,
          dataLength: message['data_length']! as int,
          blockAlign: message['block_align']! as int,
          audioDuration: Duration(
            milliseconds: message['audio_duration_ms']! as int,
          ),
          chunkDuration: Duration(milliseconds: message['chunk_ms']! as int),
          overlapDuration: Duration(
            milliseconds: message['overlap_ms']! as int,
          ),
          memoryMonitor: memoryMonitor,
          sendPort: sendPort,
        );
        memoryMonitor.capture(label: 'isolate:decode:complete');
        sendPort.send({
          'type': 'done',
          'text': result.text,
          'tokens': result.tokens,
          'timestamps': result.timestamps,
          'windows': result.windows.map((window) => window.toJson()).toList(),
        });
      } finally {
        session.close();
        memoryMonitor.capture(label: 'isolate:model:freed');
      }
    } catch (error, stackTrace) {
      sendPort.send({
        'type': 'error',
        'message': error.toString(),
        'stack': stackTrace.toString(),
      });
    }
  }

  static Future<_DecodedWaveResult> _decodeWaveInChunksOnIsolate({
    required CrispasrSession session,
    required String wavPath,
    required int sampleRate,
    required int dataStart,
    required int dataLength,
    required int blockAlign,
    required Duration audioDuration,
    required Duration chunkDuration,
    required Duration overlapDuration,
    required _IsolateMemoryPressureMonitor memoryMonitor,
    required SendPort sendPort,
  }) async {
    final chunkSamples = math.max(
      1,
      sampleRate * chunkDuration.inMilliseconds ~/ 1000,
    );
    final overlapSamples = sampleRate * overlapDuration.inMilliseconds ~/ 1000;
    final totalSamples = dataLength ~/ blockAlign;
    final text = StringBuffer();
    final tokens = <String>[];
    final timestamps = <double>[];
    final windows = <_DecodedWindowResult>[];

    final converter = _Pcm16ToFloatConverter();
    final file = File(wavPath);
    final raf = await file.open();

    try {
      final plannedWindows = _planDecodeWindows(
        totalSamples: totalSamples,
        chunkSamples: chunkSamples,
        bufferSamples: overlapSamples,
      );
      final windowSequenceWatch = Stopwatch()..start();
      for (
        var chunkIndex = 0;
        chunkIndex < plannedWindows.length;
        chunkIndex++
      ) {
        final plannedWindow = plannedWindows[chunkIndex];
        final primaryStartSamples = plannedWindow.primaryStartSamples;
        final primaryEndSamples = plannedWindow.primaryEndSamples;
        final windowStartSamples = plannedWindow.windowStartSamples;
        final windowEndSamples = plannedWindow.windowEndSamples;
        final readLength = (windowEndSamples - windowStartSamples) * blockAlign;
        if (readLength <= 0) {
          break;
        }

        final chunkStartSamples = windowStartSamples;
        final chunkStart = _durationFromSamplesStatic(
          chunkStartSamples,
          sampleRate,
        );
        final windowWatch = Stopwatch()..start();
        memoryMonitor.capture(
          label: 'decode:chunk:read',
          audioOffset: chunkStart,
          chunkIndex: chunkIndex,
        );

        await raf.setPosition(dataStart + windowStartSamples * blockAlign);
        final bytes = await raf.read(readLength);
        if (bytes.isEmpty) {
          break;
        }

        final samples = converter.convert(bytes);
        final windowTokens = <String>[];
        final windowTimestamps = <double>[];
        final windowText = StringBuffer();

        final chunkResult = session.transcribe(samples);
        final chunkStartSeconds = chunkStartSamples / sampleRate;
        final primaryStartSeconds = primaryStartSamples / sampleRate;
        final windowEndSeconds = windowEndSamples / sampleRate;
        for (final segment in chunkResult) {
          final segmentWords = <({String text, double start, double end})>[
            for (final word in segment.words)
              if (word.text.trim().isNotEmpty)
                (text: word.text, start: word.start, end: word.end),
          ];
          if (segmentWords.isEmpty) {
            segmentWords.addAll(
              segment.text
                  .trim()
                  .split(RegExp(r'\s+'))
                  .where((word) => word.isNotEmpty)
                  .map((word) => (text: word, start: -1.0, end: -1.0)),
            );
          }
          final windowSeconds =
              (windowEndSamples - windowStartSamples) / sampleRate;
          for (
            var wordIndex = 0;
            wordIndex < segmentWords.length;
            wordIndex++
          ) {
            final word = segmentWords[wordIndex];
            final hasNativeTimestamp =
                word.start.isFinite && word.start >= 0 && word.end > word.start;
            final localTimestamp = hasNativeTimestamp
                ? word.start
                : windowSeconds * wordIndex / segmentWords.length;
            final globalTimestamp = localTimestamp + chunkStartSeconds;
            if (globalTimestamp > windowEndSeconds + 0.02) continue;
            if (!_shouldCommitDecodedWord(
              chunkIndex: chunkIndex,
              wordStartSeconds: globalTimestamp,
              primaryStartSeconds: primaryStartSeconds,
            )) {
              continue;
            }
            final wordTokens = _crispasrWordTokens(word.text);
            if (wordTokens.isEmpty) continue;
            final wordDuration = hasNativeTimestamp
                ? math.max(0.0, word.end - word.start)
                : 0.0;
            for (
              var tokenIndex = 0;
              tokenIndex < wordTokens.length;
              tokenIndex++
            ) {
              final token = wordTokens[tokenIndex];
              final tokenTimestamp =
                  globalTimestamp +
                  wordDuration * tokenIndex / wordTokens.length;
              tokens.add(token);
              timestamps.add(tokenTimestamp);
              windowTokens.add(token);
              windowTimestamps.add(tokenTimestamp);
              _appendTokenToTranscript(text, token);
              _appendTokenToTranscript(windowText, token);
            }
          }
        }

        windowWatch.stop();
        final decodedDuration = _durationFromSamplesStatic(
          primaryEndSamples,
          sampleRate,
        );
        windows.add(
          _DecodedWindowResult(
            segmentIndex: chunkIndex + 1,
            windowStartSeconds: windowStartSamples / sampleRate,
            windowEndSeconds: windowEndSamples / sampleRate,
            primaryStartSeconds: primaryStartSamples / sampleRate,
            elapsedMs: windowWatch.elapsedMilliseconds,
            completedAtMs: windowSequenceWatch.elapsedMilliseconds,
            text: windowText.toString(),
            tokens: List<String>.of(windowTokens),
            timestamps: List<double>.of(windowTimestamps),
            inputAudioSeconds: samples.length / sampleRate,
          ),
        );
        memoryMonitor.capture(
          label: 'decode:chunk:done',
          audioOffset: decodedDuration,
          chunkIndex: chunkIndex,
        );
        sendPort.send({
          'type': 'progress',
          'text': text.toString(),
          'tokens': List<String>.of(tokens),
          'timestamps': List<double>.of(timestamps),
          'decoded_ms': decodedDuration.inMilliseconds,
          'audio_duration_ms': audioDuration.inMilliseconds,
          'chunk_index': chunkIndex,
        });

        await Future<void>.delayed(Duration.zero);
      }
    } finally {
      await raf.close();
    }

    return _DecodedWaveResult(
      text: text.toString(),
      tokens: tokens,
      timestamps: timestamps,
      windows: windows,
    );
  }

  static void _appendTokenToTranscript(StringBuffer buffer, String token) {
    final piece = normalizeToken(token);
    if (piece.isEmpty) {
      return;
    }
    appendToken(buffer, piece);
  }

  Future<_Pcm16WaveInfo> _readPcm16WaveInfo(String wavPath) async {
    final raf = await File(wavPath).open();

    try {
      final fileLength = await raf.length();
      final header = await raf.read(12);
      if (header.length < 12 ||
          _ascii(header, 0, 4) != 'RIFF' ||
          _ascii(header, 8, 12) != 'WAVE') {
        throw StateError('Benchmark input must be a RIFF/WAVE file.');
      }

      int? audioFormat;
      int? channels;
      int? waveSampleRate;
      int? blockAlign;
      int? bitsPerSample;
      int? dataStart;
      int? dataLength;

      while (await raf.position() + 8 <= fileLength) {
        final chunkHeader = await raf.read(8);
        if (chunkHeader.length < 8) {
          break;
        }

        final chunkId = _ascii(chunkHeader, 0, 4);
        final chunkSize = _uint32(chunkHeader, 4);
        final chunkStart = await raf.position();
        final nextChunk = chunkStart + chunkSize + (chunkSize.isOdd ? 1 : 0);

        if (chunkId == 'fmt ') {
          final formatBytes = await raf.read(chunkSize);
          if (formatBytes.length < 16) {
            throw StateError('WAV fmt chunk is too short.');
          }

          audioFormat = _uint16(formatBytes, 0);
          channels = _uint16(formatBytes, 2);
          waveSampleRate = _uint32(formatBytes, 4);
          blockAlign = _uint16(formatBytes, 12);
          bitsPerSample = _uint16(formatBytes, 14);
        } else if (chunkId == 'data') {
          dataStart = chunkStart;
          dataLength = chunkSize;
        }

        await raf.setPosition(nextChunk);

        if (audioFormat != null && dataStart != null) {
          break;
        }
      }

      if (audioFormat != 1 ||
          channels != 1 ||
          waveSampleRate != sampleRate ||
          bitsPerSample != 16 ||
          blockAlign == null ||
          dataStart == null ||
          dataLength == null) {
        throw StateError('Benchmark WAV must be ${sampleRate}Hz mono PCM16.');
      }

      return _Pcm16WaveInfo(
        sampleRate: waveSampleRate!,
        channels: channels!,
        bitsPerSample: bitsPerSample!,
        blockAlign: blockAlign,
        dataStart: dataStart,
        dataLength: dataLength,
      );
    } finally {
      await raf.close();
    }
  }

  Future<String> _copyModelAssetToSupportDirectory() async {
    final supportDir = await getApplicationSupportDirectory();
    final modelDir = Directory(
      '${supportDir.path}/${Platform.isAndroid ? 'parakeet_tdt_q4' : 'moonshine_tiny_q4'}',
    );
    if (!modelDir.existsSync()) {
      modelDir.createSync(recursive: true);
    }

    final deployments = <({String assetPath, File file})>[
      (
        assetPath: _model.assetPath,
        file: File('${modelDir.path}/${_model.assetPath.split('/').last}'),
      ),
      if (!Platform.isAndroid)
        (
          assetPath: 'assets/moonshine_tiny_q4/tokenizer.bin',
          file: File('${modelDir.path}/tokenizer.bin'),
        ),
    ];
    for (final deployment in deployments) {
      if (deployment.file.existsSync() && deployment.file.lengthSync() > 0) {
        continue;
      }
      if (Platform.isAndroid) {
        final copiedPath = await _benchmarkChannel.invokeMethod<String>(
          'copyAssetToFile',
          {
            'assetPath': deployment.assetPath,
            'outputPath': deployment.file.path,
          },
        );
        if (copiedPath == null || copiedPath.isEmpty) {
          throw StateError(
            'Android model asset copy did not produce ${deployment.file.path}.',
          );
        }
      } else {
        final data = await _loadRequiredAsset(deployment.assetPath);
        await deployment.file.writeAsBytes(
          data.buffer.asUint8List(),
          flush: true,
        );
      }
    }
    return deployments.first.file.path;
  }

  Future<ByteData> _loadRequiredAsset(String assetPath) async {
    try {
      return await rootBundle.load(assetPath);
    } on FlutterError {
      throw MissingModelAssetException(assetPath);
    }
  }

  Future<String> _copyBenchmarkAsset(String assetPath) async {
    final supportDir = await getApplicationSupportDirectory();
    final benchmarkDir = Directory('${supportDir.path}/benchmark_inputs');
    if (!benchmarkDir.existsSync()) {
      benchmarkDir.createSync(recursive: true);
    }

    final file = File('${benchmarkDir.path}/input_16k_mono.wav');
    if (file.existsSync() && file.lengthSync() > 0) {
      return file.path;
    }
    final data = await _loadBenchmarkAsset(assetPath);
    await file.writeAsBytes(data.buffer.asUint8List(), flush: true);
    return file.path;
  }

  Future<ByteData> _loadBenchmarkAsset(String assetPath) async {
    try {
      return await rootBundle.load(assetPath);
    } on FlutterError {
      throw MissingBenchmarkAssetException(assetPath);
    }
  }

  Future<Directory> _createBenchmarkOutputDirectory() async {
    final supportDir = await getApplicationSupportDirectory();
    final dir = Directory(
      '${supportDir.path}/benchmark_outputs/${_timestampSlug()}',
    );
    if (!dir.existsSync()) {
      dir.createSync(recursive: true);
    }
    debugPrint(
      '$_asrLogPrefix application support directory: ${supportDir.path}',
    );
    return dir;
  }

  Duration _durationFromSamples(int samples) {
    return _durationFromSamplesStatic(samples, sampleRate);
  }

  static Duration _durationFromSamplesStatic(int samples, int sampleRate) {
    return Duration(milliseconds: samples * 1000 ~/ sampleRate);
  }

  String _ascii(Uint8List bytes, int start, int end) {
    return ascii.decode(bytes.sublist(start, end), allowInvalid: true);
  }

  int _uint16(Uint8List bytes, int offset) {
    return ByteData.sublistView(bytes).getUint16(offset, Endian.little);
  }

  int _uint32(Uint8List bytes, int offset) {
    return ByteData.sublistView(bytes).getUint32(offset, Endian.little);
  }

  String _timestampSlug() {
    final now = DateTime.now();
    String two(int value) => value.toString().padLeft(2, '0');
    return '${now.year}${two(now.month)}${two(now.day)}_${two(now.hour)}${two(now.minute)}${two(now.second)}';
  }
}
