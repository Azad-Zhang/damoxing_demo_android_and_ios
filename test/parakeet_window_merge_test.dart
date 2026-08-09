import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:parakeet_int4_benchmark/services/learning_subtitle_segmenter.dart';
import 'package:parakeet_int4_benchmark/services/parakeet_asr_service.dart';
import 'package:parakeet_int4_benchmark/services/subtitle_tools.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  group('Parakeet decode windows', () {
    test('uses optimized Parakeet CPU on Android and Moonshine elsewhere', () {
      expect(resolveParakeetModelForTesting(true), (
        name: 'NVIDIA Parakeet TDT 0.6B v2 Q4_K',
        quantization: 'Q4_K GGUF + runtime Q4_0/CPU_REPACK',
        sha256:
            '287f8a46b64e7785bbd634c2d17fe178145b70266c33f7e7aa8acbf7854d8518',
        assetPath: 'assets/parakeet_tdt_q4/parakeet-tdt-0.6b-v2-q4_k.gguf',
      ));
      expect(resolveParakeetModelForTesting(false).name, contains('Moonshine'));
    });

    test('uses four-thread dotprod CPU path on MediaTek', () {
      expect(resolveParakeetRuntimeForTesting(true, 8), (
        useGpu: false,
        gpuBackend: null,
        computeProvider: 'ARM64 CPU (8 threads, dotprod + CPU_REPACK)',
      ));
      expect(resolveParakeetRuntimeForTesting(false, 1), (
        useGpu: false,
        gpuBackend: null,
        computeProvider: 'ARM64 CPU (1 thread)',
      ));
    });

    test('summarizes average sampled RSS', () {
      final summary = MemoryPressureSummary([
        const MemoryPressureSample(
          label: 'a',
          elapsed: Duration.zero,
          currentRssBytes: 100,
          maxRssBytes: 200,
        ),
        const MemoryPressureSample(
          label: 'b',
          elapsed: Duration(milliseconds: 1),
          currentRssBytes: 300,
          maxRssBytes: 400,
        ),
      ]);

      expect(summary.averageCurrentRssBytes, 200);
      expect(summary.toJson()['average_current_rss_bytes'], 200);
    });

    test('preserves spaces between CrispASR word-level tokens', () {
      final tokens = [
        for (final word in ['How', 'do', 'you', 'get', 'them?'])
          ...crispasrWordTokensForTesting(word),
      ];
      final timestamps = [0.0, 0.2, 0.4, 0.6, 0.8];

      final words = buildTimedWords(
        tokens: tokens,
        timestamps: timestamps,
        audioSeconds: 1.0,
      );
      final cues = buildSubtitleCues(
        text: '',
        tokens: tokens,
        timestamps: timestamps,
        audioSeconds: 1.0,
      );

      expect(words.map((word) => word.text), [
        'How',
        'do',
        'you',
        'get',
        'them?',
      ]);
      expect(cues.single.text, 'How do you get them?');
    });

    test('splits fused alpha-numeric CrispASR words', () {
      expect(crispasrWordTokensForTesting('plus25'), [' plus', ' 25']);
      expect(crispasrWordTokensForTesting('a50-point'), [' a', ' 50-point']);
      expect(crispasrWordTokensForTesting('2026'), [' 2026']);
    });

    test('commits only the primary region after the first window', () {
      expect(
        shouldCommitDecodedWordForTesting(
          chunkIndex: 0,
          wordStartSeconds: 18.0,
          primaryStartSeconds: 20.0,
        ),
        isTrue,
      );
      expect(
        shouldCommitDecodedWordForTesting(
          chunkIndex: 1,
          wordStartSeconds: 19.99,
          primaryStartSeconds: 20.0,
        ),
        isFalse,
      );
      expect(
        shouldCommitDecodedWordForTesting(
          chunkIndex: 1,
          wordStartSeconds: 20.0,
          primaryStartSeconds: 20.0,
        ),
        isTrue,
      );
    });

    test('preserves TDT words emitted at the same encoder timestamp', () {
      final words = buildTimedWords(
        tokens: const ['▁L', 'o', 'ok', '▁at', '▁this', '.', '▁B', 'ar', 'ack'],
        timestamps: const [0, 0.08, 0.08, 0.08, 0.16, 0.24, 0.32, 0.4, 0.48],
        audioSeconds: 0.6,
      );
      final segments = LearningSubtitleSegmenter().segmentWords(words);

      expect(segments.expand((segment) => segment).map((word) => word.text), [
        'Look',
        'at',
        'this.',
        'Barack',
      ]);
    });

    test('summarizes the delay before each next window appears', () {
      final summary = summarizeWindowAppearanceTimesForTesting([
        1200,
        2100,
        3300,
      ]);

      expect(summary['window_completed_at_ms'], [1200, 2100, 3300]);
      expect(summary['next_window_intervals_ms'], [900, 1200]);
      expect(summary['average_next_window_interval_ms'], 1050.0);
    });

    test('uses 20 second chunks with 2 second left overlap', () {
      final windows = planDecodeWindowsForTesting(
        audioDuration: const Duration(seconds: 45),
      );

      expect(windows, [
        {
          'primaryStart': 0.0,
          'primaryEnd': 20.0,
          'windowStart': 0.0,
          'windowEnd': 20.0,
        },
        {
          'primaryStart': 20.0,
          'primaryEnd': 40.0,
          'windowStart': 18.0,
          'windowEnd': 40.0,
        },
        {
          'primaryStart': 40.0,
          'primaryEnd': 45.0,
          'windowStart': 38.0,
          'windowEnd': 45.0,
        },
      ]);
    });

    test('keeps the required 20 second plus 2 second window policy', () {
      final windows = planDecodeWindowsForTesting(
        audioDuration: const Duration(seconds: 50),
      );

      expect(windows, [
        {
          'primaryStart': 0.0,
          'primaryEnd': 20.0,
          'windowStart': 0.0,
          'windowEnd': 20.0,
        },
        {
          'primaryStart': 20.0,
          'primaryEnd': 40.0,
          'windowStart': 18.0,
          'windowEnd': 40.0,
        },
        {
          'primaryStart': 40.0,
          'primaryEnd': 50.0,
          'windowStart': 38.0,
          'windowEnd': 50.0,
        },
      ]);
    });

    test('clips the buffer for audio shorter than one chunk', () {
      final windows = planDecodeWindowsForTesting(
        audioDuration: const Duration(seconds: 15),
      );

      expect(windows, [
        {
          'primaryStart': 0.0,
          'primaryEnd': 15.0,
          'windowStart': 0.0,
          'windowEnd': 15.0,
        },
      ]);
    });
  });

  group('Parakeet window merge', () {
    test('keeps overlap lead words when they complete a boundary sentence', () {
      final segments = mergeWindowWordSegmentsForTesting(
        windowWords: [
          _words(['Okay,', 'now', "let's", 'practice'], startMs: 56600),
          _words([
            'a',
            'real',
            'small',
            'talk',
            'conversation.',
          ], startMs: 58600),
        ],
        primaryStartSeconds: const [0, 60],
        audioDuration: const Duration(seconds: 70),
      );

      expect(_texts(segments), [
        "Okay, now let's practice a real small talk conversation.",
      ]);
    });

    test(
      'deduplicates repeated overlap text before rebuilding screen lines',
      () {
        final segments = mergeWindowWordSegmentsForTesting(
          windowWords: [
            _words(['I', 'understood', 'that.'], startMs: 56600),
            _words([
              'I',
              'understood',
              'that.',
              "Let's",
              'continue.',
            ], startMs: 58600),
          ],
          primaryStartSeconds: const [0, 60],
          audioDuration: const Duration(seconds: 70),
        );

        expect(_texts(segments), ["I understood that. Let's continue."]);
      },
    );

    test('does not duplicate standalone punctuation at a window boundary', () {
      final segments = mergeWindowWordSegmentsForTesting(
        windowWords: [
          _words(['schools,', 'hospitals,'], startMs: 118000),
          _words([',', 'stagnated', 'wages.'], startMs: 119320),
        ],
        primaryStartSeconds: const [0, 120],
        audioDuration: const Duration(seconds: 130),
      );

      expect(_texts(segments).join(' '), isNot(contains(',,')));
      expect(_texts(segments).join(' '), contains('hospitals, stagnated'));
    });

    test('resegments the committed timeline after a boundary merge', () {
      final segments = mergeWindowWordSegmentsForTesting(
        windowWords: [
          _words([
            'This',
            'boundary',
            'sentence',
            'contains',
            'enough',
            'words',
            'to',
            'be',
            'readable',
            'but',
            'continues',
          ], startMs: 56600),
          _words([
            'continues',
            'with',
            'another',
            'long',
            'portion',
            'that',
            'must',
            'be',
            'split',
            'cleanly',
            'for',
            'the',
            'final',
            'screen.',
          ], startMs: 59600),
        ],
        primaryStartSeconds: const [0, 60],
        audioDuration: const Duration(seconds: 70),
      );

      expect(segments.every((segment) => segment.length <= 26), isTrue);
      expect(_texts(segments).join(' '), contains('continues with'));
      expect(_texts(segments).join(' ').split('continues').length - 1, 1);
    });

    test('replaces an ellipsis tail with the repeated complete phrase', () {
      final segments = mergeWindowWordSegmentsForTesting(
        windowWords: [
          _words([
            'real',
            'phrases,',
            'and',
            "we'll",
            'prep...',
          ], startMs: 58110),
          _words(['and', "we'll", 'practice', 'together.'], startMs: 59450),
        ],
        primaryStartSeconds: const [0, 60],
        audioDuration: const Duration(seconds: 65),
      );

      expect(_texts(segments), ["real phrases, and we'll practice together."]);
    });

    test(
      'replaces a false-period short tail after covered text is removed',
      () {
        final segments = mergeWindowWordSegmentsForTesting(
          windowWords: [
            _words([
              'He',
              'was',
              'nominated',
              'five',
              'times',
              'for',
              'the',
              'Nobel',
              'Peace',
              'Prize.',
              'The',
              'Castro.',
            ], startMs: 296320),
            _words([
              'Peace',
              'Prize.',
              'The',
              'Castro',
              'regime',
              'assassinated',
              'him',
              'in2012.',
            ], startMs: 298240),
          ],
          primaryStartSeconds: const [0, 300],
          audioDuration: const Duration(seconds: 305),
        );

        expect(_texts(segments), [
          'He was nominated five times for the Nobel Peace Prize.',
          'The Castro regime assassinated him in2012.',
        ]);
      },
    );
  });

  test('calculates WER with insertion deletion and substitution', () {
    final metrics = calculateWordErrorRateForTesting(
      reference: 'The quick brown fox jumps',
      candidate: 'The fast fox jumps now',
    );

    expect(metrics['referenceWordCount'], 5);
    expect(metrics['candidateWordCount'], 5);
    expect(metrics['wordErrorCount'], 3);
    expect(metrics['rate'], 0.6);
  });

  test('bundles the 2293-token PUA0 WER reference', () async {
    final reference = await rootBundle.loadString(
      'assets/benchmark/pua0_reference.txt',
    );
    final metrics = calculateWordErrorRateForTesting(
      reference: reference,
      candidate: reference,
    );

    expect(metrics['referenceWordCount'], 2293);
    expect(metrics['wordErrorCount'], 0);
    expect(metrics['rate'], 0.0);
  });
}

List<TimedWord> _words(List<String> text, {required int startMs}) {
  return [
    for (var i = 0; i < text.length; i++)
      TimedWord(
        index: i,
        text: text[i],
        start: Duration(milliseconds: startMs + i * 350),
        end: Duration(milliseconds: startMs + i * 350 + 280),
      ),
  ];
}

List<String> _texts(List<List<TimedWord>> segments) {
  return [for (final segment in segments) _segmentText(segment)];
}

String _segmentText(List<TimedWord> segment) {
  final buffer = StringBuffer();
  for (final word in segment) {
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
