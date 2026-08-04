import 'package:flutter_test/flutter_test.dart';
import 'package:parakeet_int4_benchmark/services/learning_subtitle_segmenter.dart';
import 'package:parakeet_int4_benchmark/services/subtitle_tools.dart';

void main() {
  group('LearningSubtitleSegmenter', () {
    final segmenter = LearningSubtitleSegmenter();

    test('segments long scene setup into shadowing-friendly lines', () {
      final segments = segmenter.segmentWords(
        _words([
          'Imagine',
          'this.',
          "You're",
          'standing',
          'next',
          'to',
          'someone,',
          'maybe',
          'at',
          'work,',
          'maybe',
          'at',
          'a',
          'party,',
          'maybe',
          'waiting',
          'for',
          'a',
          'bus,',
          'and',
          'they',
          'say,',
          '"Nice',
          'weather',
          'today."',
        ]),
      );

      expect(_texts(segments), [
        "Imagine this. You're standing next to someone,",
        'maybe at work, maybe at a party,',
        'maybe waiting for a bus, and they say,',
        '"Nice weather today."',
      ]);
    });

    test('keeps dialogue question and short answer separate', () {
      final segments = segmenter.segmentWords(
        _words(['How', 'about', 'you?', "I'm", 'great.']),
      );

      expect(_texts(segments), ['How about you?', "I'm great."]);
    });

    test('splits reporting clause from direct quote', () {
      final segments = segmenter.segmentWords(
        _words([
          'And',
          'the',
          'woman',
          'next',
          'to',
          'me',
          'said,"This',
          'line',
          'is',
          'so',
          'long',
          'today."',
        ]),
      );

      expect(_texts(segments), [
        'And the woman next to me said,',
        '"This line is so long today."',
      ]);
    });

    test('keeps numbered and acronym headings standalone', () {
      final segments = segmenter.segmentWords(
        _words([
          'Lesson',
          'one.',
          'Small',
          'talk',
          'feels',
          'hard.',
          'Tool',
          'two.',
          'F-O-R-D.',
          'Family.',
          'Occupation.',
          'Recreation.',
          'Dreams.',
        ]),
      );

      expect(_texts(segments), [
        'Lesson one.',
        'Small talk feels hard.',
        'Tool two.',
        'F-O-R-D.',
        'Family. Occupation. Recreation. Dreams.',
      ]);
    });

    test('does not split bracketed stage direction in half', () {
      final segments = segmenter.segmentWords(
        _words([
          '[MUSIC',
          'PLAYING]',
          '[MUSIC',
          'PLAYING]',
          '[MUSIC',
          'PLAYING]',
          'There',
          'was',
          'a',
          'magma',
          'chamber',
          'of',
          'anger',
          'underneath',
          'British',
          'society',
          'right',
          'now.',
        ]),
      );

      expect(_texts(segments), isNot(anyElement(endsWith('[MUSIC'))));
      expect(_texts(segments), isNot(anyElement(startsWith('PLAYING]'))));
    });

    test('forces long unpunctuated speech into bounded learning chunks', () {
      final segments = segmenter.segmentWords(
        _words([
          'but',
          'I',
          "don't",
          'think',
          "it's",
          'gonna',
          'get',
          'to',
          'that',
          'Those',
          'discussions',
          'though',
          'have',
          'not',
          'yet',
          'started',
          'and',
          'people',
          'are',
          'still',
          'waiting',
          'for',
          'a',
          'clear',
          'answer',
        ]),
      );

      expect(segments.length, greaterThan(1));
      expect(segments.every((segment) => segment.length <= 20), isTrue);
      expect(_texts(segments), isNot(contains('I think that')));
    });

    test('hard limits bound a long unpunctuated screen timeline', () {
      final segments = segmenter.segmentWords(
        _words([
          for (var index = 0; index < 74; index++) 'word$index',
        ], stepMs: 400),
      );

      expect(segments.length, greaterThan(1));
      expect(segments.every((segment) => segment.length <= 20), isTrue);
      expect(
        segments.every(
          (segment) =>
              segment.last.end - segment.first.start <=
              const Duration(seconds: 10),
        ),
        isTrue,
      );
    });

    test('weak merges cannot recreate a screen cue over 20 words', () {
      final segments = segmenter.segmentWords(
        _words(
          ('to listen to a song that would make me feel sad versus a song that '
                  "would make me feel happy. I understand. But there's some,")
              .split(' '),
          stepMs: 250,
        ),
      );

      expect(segments.every((segment) => segment.length <= 20), isTrue);
    });

    test('does not cut fixed phrase small talk apart', () {
      final segments = segmenter.segmentWords(
        _words([
          '(upbeat',
          'music)',
          'Emily,',
          'why',
          'does',
          'small',
          'talk',
          'feel',
          'harder',
          'than',
          'a',
          'real',
          'conversation?',
        ]),
      );

      expect(_texts(segments), [
        '(upbeat music) Emily, why does small talk feel harder than a real conversation?',
      ]);
    });

    test('does not merge an orphan tail past the 20 word screen limit', () {
      final segments = segmenter.segmentWords(
        _words([
          'This',
          'is',
          'a',
          'deliberately',
          'long',
          'sentence',
          'with',
          'many',
          'words',
          'that',
          'should',
          'remain',
          'comfortable',
          'to',
          'read',
          'on',
          'the',
          'screen',
          'right',
          'now.',
          'Because.',
        ]),
      );

      expect(segments.length, greaterThan(1));
      expect(segments.every((segment) => segment.length <= 20), isTrue);
      expect(segments.map((segment) => segment.length), [20, 1]);
    });

    test('keeps a short final utterance separate after a real pause', () {
      final words = _words(['That', 'is', 'the', 'complete', 'answer.']);
      final tail = TimedWord(
        index: words.length,
        text: 'Okay.',
        start: words.last.end + const Duration(seconds: 2),
        end: words.last.end + const Duration(milliseconds: 2400),
      );

      expect(_texts(segmenter.segmentWords([...words, tail])), [
        'That is the complete answer.',
        'Okay.',
      ]);
    });
  });
}

List<TimedWord> _words(List<String> text, {int stepMs = 420}) {
  return [
    for (var i = 0; i < text.length; i++)
      TimedWord(
        index: i,
        text: text[i],
        start: Duration(milliseconds: i * stepMs),
        end: Duration(milliseconds: i * stepMs + stepMs - 40),
      ),
  ];
}

List<String> _texts(List<List<TimedWord>> segments) {
  return [
    for (final segment in segments)
      segment.map((word) => word.text.trim()).join(' '),
  ];
}
