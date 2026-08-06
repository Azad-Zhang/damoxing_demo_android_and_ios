import 'package:flutter/foundation.dart';

class FluencySubtitleWord {
  const FluencySubtitleWord({
    required this.word,
    required this.start,
    required this.end,
    required this.wordIndex,
    this.dtwCenter,
  });

  final String word;
  final double start;
  final double end;
  final int wordIndex;
  final double? dtwCenter;

  FluencySubtitleWord copyWith({
    String? word,
    double? start,
    double? end,
    int? wordIndex,
    double? dtwCenter,
  }) {
    return FluencySubtitleWord(
      word: word ?? this.word,
      start: start ?? this.start,
      end: end ?? this.end,
      wordIndex: wordIndex ?? this.wordIndex,
      dtwCenter: dtwCenter ?? this.dtwCenter,
    );
  }
}

class FluencyWindowSubtitle {
  const FluencyWindowSubtitle({
    required this.start,
    required this.end,
    required this.text,
    required this.words,
  });

  final double start;
  final double end;
  final String text;
  final List<FluencySubtitleWord> words;

  FluencyWindowSubtitle copyWith({
    double? start,
    double? end,
    String? text,
    List<FluencySubtitleWord>? words,
  }) {
    return FluencyWindowSubtitle(
      start: start ?? this.start,
      end: end ?? this.end,
      text: text ?? this.text,
      words: words ?? this.words,
    );
  }
}

/// 合并相邻 ASR 窗口的重叠字幕，并修复被窗口边界切断的句子。
class FluencyBoundaryMerger {
  static const _segmentOverlap = Duration(seconds: 2);
  static const _maxMergedSentenceWordCount = 20;
  static const _boundaryMergeTolerance = Duration(seconds: 3);
  static const _fuzzyOverlapMaxWords = 5;
  static const _fuzzyOverlapMinChars = 5;
  static const _fuzzyOverlapThreshold = 0.8;
  static const _internalTailOverlapMinWords = 4;
  static const _internalTailOverlapMaxUnmatchedTailWords = 2;
  static const _fuzzyInternalTailOverlapMaxWords = 12;
  static const _fuzzyInternalTailOverlapMinChars = 24;
  static const _abbreviationExceptions = {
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

  /// 测试入口：验证相邻分段首尾字幕的断句合并规则。
  @visibleForTesting
  static List<FluencyWindowSubtitle> mergeSegmentBoundaryForTesting({
    required List<FluencyWindowSubtitle> accumulated,
    required List<FluencyWindowSubtitle> nextSegment,
    required Duration boundary,
    Duration overlap = Duration.zero,
  }) {
    return mergeSegmentBoundary(
      accumulated: accumulated,
      nextSegment: nextSegment,
      boundary: boundary,
      overlap: overlap,
    );
  }

  /// Moonshine does not expose native word timestamps. Its uniformly projected
  /// timeline can place two lexically overlapping subtitles just outside one
  /// another, so run Fluency's own lexical matcher before the time-gated path.
  static bool mergeProjectedTimestampOverlap(
    List<FluencyWindowSubtitle> accumulated,
    List<FluencyWindowSubtitle> nextSegment,
  ) {
    if (accumulated.isEmpty || nextSegment.isEmpty) return false;
    final previous = accumulated.last;
    final next = nextSegment.first;
    final mergedText = _mergeOverlappingSubtitleText(previous.text, next.text);
    if (mergedText == null) return false;
    final mergedWords = _mergeOverlappingSubtitleWords(previous, next);
    if (mergedWords.isEmpty) return false;
    accumulated[accumulated.length - 1] = previous.copyWith(
      end: next.end > previous.end ? next.end : previous.end,
      text: mergedText,
      words: mergedWords,
    );
    nextSegment.removeAt(0);
    return true;
  }

  static List<FluencyWindowSubtitle> mergeSegmentBoundary({
    required List<FluencyWindowSubtitle> accumulated,
    required List<FluencyWindowSubtitle> nextSegment,
    required Duration boundary,
    Duration overlap = Duration.zero,
  }) {
    final mergedAccumulated = List<FluencyWindowSubtitle>.of(accumulated);
    final mergedNextSegment = List<FluencyWindowSubtitle>.of(nextSegment);
    if (overlap > Duration.zero) {
      replaceAccumulatedOverlap(
        mergedAccumulated,
        mergedNextSegment,
        boundary: boundary,
      );
    }
    mergeBoundarySubtitles(
      mergedAccumulated,
      mergedNextSegment,
      boundary: boundary,
    );
    return <FluencyWindowSubtitle>[...mergedAccumulated, ...mergedNextSegment];
  }

  static void replaceAccumulatedOverlap(
    List<FluencyWindowSubtitle> accumulated,
    List<FluencyWindowSubtitle> nextSegment, {
    required Duration boundary,
    bool useOverlapCandidateRange = false,
  }) {
    if (accumulated.isEmpty || nextSegment.isEmpty) return;

    final boundarySeconds =
        boundary.inMilliseconds / Duration.millisecondsPerSecond;
    final overlapStartSeconds =
        (boundary - _segmentOverlap).inMilliseconds /
        Duration.millisecondsPerSecond;
    if (useOverlapCandidateRange &&
        _replaceOverlapCandidateRange(
          accumulated,
          nextSegment,
          overlapStartSeconds: overlapStartSeconds,
          boundarySeconds: boundarySeconds,
        )) {
      return;
    }

    final nextFirst = nextSegment.first;
    final nextStartsBeforeBoundary = nextFirst.start <= boundarySeconds;
    final nextOverlapsAccumulatedTail = accumulated.last.end > nextFirst.start;
    final nextSegmentCrossesBoundary = nextSegment.any(
      (subtitle) => subtitle.end > boundarySeconds,
    );
    if ((!nextStartsBeforeBoundary && !nextOverlapsAccumulatedTail) ||
        !nextSegmentCrossesBoundary) {
      return;
    }

    // 重叠窗口用于让 Whisper 重新听到边界前上下文；先在副本上试算，避免下窗噪声
    // 无法合并时误删上一窗口已经完整识别的字幕。
    final trialAccumulated = List<FluencyWindowSubtitle>.of(accumulated);
    final removedTail = <FluencyWindowSubtitle>[];
    var removedCoveredTail = false;
    while (trialAccumulated.isNotEmpty &&
        trialAccumulated.last.end > nextFirst.start) {
      final previous = trialAccumulated.last;
      if (previous.start >= nextFirst.start) {
        removedTail.insert(0, trialAccumulated.removeLast());
        removedCoveredTail = true;
        continue;
      }

      final trailingReplacement = _replaceTrailingSentencesWithNextSuffix(
        previous: previous,
        next: nextFirst,
      );
      if (trailingReplacement != null) {
        trialAccumulated[trialAccumulated.length - 1] =
            trailingReplacement.previous;
        nextSegment[0] = trailingReplacement.next;
        accumulated
          ..clear()
          ..addAll(trialAccumulated);
        return;
      }

      final trimmedPrevious = _removeDuplicateTailSentence(
        previous: previous,
        next: nextFirst,
      );
      if (trimmedPrevious != null) {
        trialAccumulated[trialAccumulated.length - 1] = trimmedPrevious;
        accumulated
          ..clear()
          ..addAll(trialAccumulated);
        return;
      }

      final internalTailMerge = _mergeInternalTailOverlapWithNextExtension(
        previous: previous,
        next: nextFirst,
      );
      if (internalTailMerge != null) {
        trialAccumulated[trialAccumulated.length - 1] = internalTailMerge;
        accumulated
          ..clear()
          ..addAll(trialAccumulated);
        nextSegment.removeAt(0);
        return;
      }

      final merged = _mergeOverlappingSubtitleText(
        previous.text,
        nextFirst.text,
      );
      if (merged == null) {
        if (removedCoveredTail &&
            _nextSegmentReplacesRemovedTail(removedTail, nextSegment)) {
          accumulated
            ..clear()
            ..addAll(trialAccumulated);
          return;
        }
        _dropNextSubtitlesCoveredByAccumulated(accumulated, nextSegment);
        return;
      }
      trialAccumulated[trialAccumulated.length - 1] = previous.copyWith(
        end: nextFirst.end > previous.end ? nextFirst.end : previous.end,
        text: merged,
        words: _mergeOverlappingSubtitleWords(previous, nextFirst),
      );
      accumulated
        ..clear()
        ..addAll(trialAccumulated);
      nextSegment.removeAt(0);
      return;
    }

    if (removedCoveredTail) {
      if (_dropCoveredNoiseBeforeRemovedTailReplacement(
        removedTail: removedTail,
        nextSegment: nextSegment,
      )) {
        accumulated
          ..clear()
          ..addAll(trialAccumulated);
        return;
      }
      accumulated
        ..clear()
        ..addAll(trialAccumulated);
    }
  }

  static bool _replaceOverlapCandidateRange(
    List<FluencyWindowSubtitle> accumulated,
    List<FluencyWindowSubtitle> nextSegment, {
    required double overlapStartSeconds,
    required double boundarySeconds,
  }) {
    final previousTailStart = accumulated.indexWhere(
      (subtitle) => subtitle.end > overlapStartSeconds,
    );
    if (previousTailStart < 0) return false;

    var nextHeadEnd = 0;
    while (nextHeadEnd < nextSegment.length &&
        nextSegment[nextHeadEnd].start < boundarySeconds) {
      nextHeadEnd++;
    }
    if (nextHeadEnd <= 0) return false;
    if (!nextSegment.any((subtitle) => subtitle.end > boundarySeconds)) {
      return false;
    }

    final previousTail = accumulated.sublist(previousTailStart);
    final nextHead = nextSegment.sublist(0, nextHeadEnd);
    if (previousTail.length == 1 && nextHead.length == 1) return false;

    final hasWordTimeline =
        previousTail.any((subtitle) => subtitle.words.isNotEmpty) ||
        nextHead.any((subtitle) => subtitle.words.isNotEmpty);
    if (hasWordTimeline) return false;

    final previousText = previousTail
        .map((subtitle) => subtitle.text)
        .join(' ');
    final nextText = nextHead.map((subtitle) => subtitle.text).join(' ');
    final mergedText = _mergeOverlappingSubtitleText(previousText, nextText);
    if (mergedText == null) return false;

    // 多条字幕同时落在重叠区时，先合并候选文本，避免只用单条 anchor 丢掉上窗前缀。
    final previousEnd = previousTail.last.end;
    final nextEnd = nextHead.last.end;
    final mergedSubtitle = previousTail.first.copyWith(
      end: nextEnd > previousEnd ? nextEnd : previousEnd,
      text: mergedText,
      words: const [],
    );
    accumulated
      ..removeRange(previousTailStart, accumulated.length)
      ..add(mergedSubtitle);
    nextSegment.removeRange(0, nextHeadEnd);
    return true;
  }

  static bool _dropCoveredNoiseBeforeRemovedTailReplacement({
    required List<FluencyWindowSubtitle> removedTail,
    required List<FluencyWindowSubtitle> nextSegment,
  }) {
    if (removedTail.isEmpty || nextSegment.isEmpty) return false;
    if (_dropCoveredNoisePrefixInsideFirstNext(
      removedTail: removedTail,
      nextSegment: nextSegment,
    )) {
      return true;
    }
    if (nextSegment.length < 2) return false;

    final removedStart = removedTail.first.start;
    var skipped = 0;
    while (skipped < nextSegment.length &&
        nextSegment[skipped].end <= removedStart) {
      skipped++;
    }
    if (skipped <= 0 || skipped >= nextSegment.length) return false;

    final replacementCandidate = nextSegment.sublist(skipped);
    if (!_nextSegmentReplacesRemovedTail(removedTail, replacementCandidate)) {
      return false;
    }
    nextSegment.removeRange(0, skipped);
    return true;
  }

  static bool _dropCoveredNoisePrefixInsideFirstNext({
    required List<FluencyWindowSubtitle> removedTail,
    required List<FluencyWindowSubtitle> nextSegment,
  }) {
    final first = nextSegment.first;
    if (first.words.isEmpty) return false;

    final sentences = _splitSentences(first.text);
    if (sentences.length < 2) return false;

    final removedStart = removedTail.first.start;
    var consumedWordCount = 0;
    for (
      var sentenceCount = 1;
      sentenceCount < sentences.length;
      sentenceCount++
    ) {
      consumedWordCount += _wordCount(sentences[sentenceCount - 1]);
      if (consumedWordCount <= 0 || consumedWordCount >= first.words.length) {
        continue;
      }

      final consumedEnd = first.words[consumedWordCount - 1].end;
      if (consumedEnd > removedStart) continue;

      final remainingWords = renumberSubtitleWords(
        first.words.skip(consumedWordCount).toList(),
      );
      if (remainingWords.isEmpty) continue;
      final remaining = first.copyWith(
        start: remainingWords.first.start,
        text: sentences.skip(sentenceCount).join(' '),
        words: remainingWords,
      );
      final replacementCandidate = [remaining, ...nextSegment.skip(1)];
      if (!_nextSegmentReplacesRemovedTail(removedTail, replacementCandidate)) {
        continue;
      }

      nextSegment[0] = remaining;
      return true;
    }

    return false;
  }

  static bool _nextSegmentReplacesRemovedTail(
    List<FluencyWindowSubtitle> removedTail,
    List<FluencyWindowSubtitle> nextSegment,
  ) {
    if (removedTail.isEmpty || nextSegment.isEmpty) return false;

    final removedWords = wordTokens(
      removedTail.map((subtitle) => subtitle.text).join(' '),
    );
    final nextWords = wordTokens(nextSegment.first.text);
    final maxComparable = removedWords.length < nextWords.length
        ? removedWords.length
        : nextWords.length;
    if (maxComparable < 1) return false;

    // 只有下窗从同一个文本起点重听，才用它替换上窗尾部；
    // 下窗若带 "Pew" 这类额外噪声前缀，则继续保留上窗干净结果。
    final minOverlap = removedWords.length == 1 ? 1 : 2;
    for (var count = maxComparable; count >= 2; count--) {
      final removedHead = removedWords.sublist(0, count);
      final nextHead = nextWords.sublist(0, count);
      if (listEquals(removedHead, nextHead)) return true;
    }
    if (minOverlap == 1) {
      return removedWords.first == nextWords.first;
    }
    return false;
  }

  static _OverlapTrailingReplacement? _replaceTrailingSentencesWithNextSuffix({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
  }) {
    final previousSentences = _splitSentences(previous.text);
    if (previousSentences.length < 2) return null;

    final nextTokens = wordTokens(next.text);
    if (nextTokens.length < 4) return null;

    for (var tailStart = 1; tailStart < previousSentences.length; tailStart++) {
      final prefixText = previousSentences.take(tailStart).join(' ');
      if (!_endsWithSentenceTerminator(prefixText)) continue;

      final tailText = previousSentences.skip(tailStart).join(' ');
      final tailTokens = wordTokens(tailText);
      if (tailTokens.length < 2) continue;

      final nextTailStart = _indexOfTokenSequence(nextTokens, tailTokens);
      if (nextTailStart <= 0 || nextTailStart > 4) continue;
      if (nextTailStart + tailTokens.length != nextTokens.length) continue;

      final nextText = _dropLeadingWords(next.text, nextTailStart);
      if (nextText.isEmpty) continue;

      final previousWords = previous.words.isEmpty
          ? const <FluencySubtitleWord>[]
          : _dropTrailingTokens(previous.words, tailTokens.length);
      final previousEnd = previousWords.isNotEmpty
          ? previousWords.last.end
          : next.start > previous.start
          ? next.start
          : previous.end;
      final nextWords = next.words.isEmpty
          ? const <FluencySubtitleWord>[]
          : _dropLeadingTokens(next.words, nextTailStart);
      final nextStart = nextWords.isNotEmpty
          ? nextWords.first.start
          : next.start;

      return _OverlapTrailingReplacement(
        previous: previous.copyWith(
          end: previousEnd,
          text: prefixText,
          words: previousWords,
        ),
        next: next.copyWith(start: nextStart, text: nextText, words: nextWords),
      );
    }

    return null;
  }

  static int _indexOfTokenSequence(List<String> tokens, List<String> sequence) {
    if (sequence.isEmpty || sequence.length > tokens.length) return -1;
    for (var i = 0; i <= tokens.length - sequence.length; i++) {
      var matched = true;
      for (var j = 0; j < sequence.length; j++) {
        if (tokens[i + j] == sequence[j]) continue;
        matched = false;
        break;
      }
      if (matched) return i;
    }
    return -1;
  }

  static FluencyWindowSubtitle? _removeDuplicateTailSentence({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
  }) {
    final previousSentences = _splitSentences(previous.text);
    if (previousSentences.length < 2) return null;

    final tailSentence = previousSentences.last;
    final tailWords = wordTokens(tailSentence);
    final nextWords = wordTokens(next.text);
    if (tailWords.isEmpty || tailWords.length > 3) return null;
    if (nextWords.length <= tailWords.length) return null;

    for (var i = 0; i < tailWords.length; i++) {
      if (tailWords[i] != nextWords[i]) return null;
    }

    final prefixText = previousSentences
        .take(previousSentences.length - 1)
        .join(' ');
    if (prefixText.trim().isEmpty) return null;

    final prefixWords = _dropTrailingTokens(previous.words, tailWords.length);
    final prefixEnd = prefixWords.isNotEmpty
        ? prefixWords.last.end
        : next.start > previous.start
        ? next.start
        : previous.end;
    return previous.copyWith(
      end: prefixEnd,
      text: prefixText,
      words: prefixWords,
    );
  }

  static FluencyWindowSubtitle? _mergeInternalTailOverlapWithNextExtension({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
  }) {
    if (next.end <= previous.end && next.text.length <= previous.text.length) {
      return null;
    }

    final previousTokens = wordTokens(previous.text);
    final nextTokens = wordTokens(next.text);
    // 省略号噪声、短错听前缀等已有更精确的边界合并策略；让调用方继续走
    // `_mergeOverlappingSubtitleText`，不要被长片段近似匹配提前覆盖。
    final boundaryMerge = _findOverlapMerge(
      previousWords: previousTokens,
      nextWords: nextTokens,
      previousText: previous.text,
    );
    if (boundaryMerge != null &&
        (boundaryMerge.droppedNextHead > 0 ||
            boundaryMerge.droppedPreviousTail > 0)) {
      return null;
    }
    final match = _findInternalTailOverlap(
      previousTokens: previousTokens,
      nextTokens: nextTokens,
    );
    if (match == null) return null;

    final previousPrefix = _takeLeadingWords(
      _normalizeSubtitleText(previous.text),
      match.start,
    );
    if (previousPrefix.isEmpty) return null;

    final mergedText = _normalizeSubtitleText(
      '$previousPrefix ${_normalizeSubtitleText(next.text)}',
    );
    // 中段重听合并：重叠文本用下窗扩展，重叠词轴保留上窗，避免逐词高亮回跳。
    final prefixWords = previous.words.isEmpty
        ? const <FluencySubtitleWord>[]
        : _dropTrailingTokens(previous.words, match.unmatchedPreviousTail);
    final retimedPrefixWords = _useNextWordsForPreservedOverlap(
      previousWords: prefixWords,
      nextWords: next.words,
      overlapCount: match.count,
    );
    final mergedWords =
        prefixWords.isNotEmpty &&
            next.words.isNotEmpty &&
            match.count == match.nextCount
        ? renumberSubtitleWords([
            ...retimedPrefixWords,
            ..._dropLeadingTokens(next.words, match.nextCount),
          ])
        : const <FluencySubtitleWord>[];

    return previous.copyWith(
      end: next.end > previous.end ? next.end : previous.end,
      text: mergedText,
      words: mergedWords,
    );
  }

  static _InternalTailOverlap? _findInternalTailOverlap({
    required List<String> previousTokens,
    required List<String> nextTokens,
  }) {
    if (previousTokens.length <= _internalTailOverlapMinWords ||
        nextTokens.length < _internalTailOverlapMinWords) {
      return null;
    }

    _InternalTailOverlap? best;
    for (
      var start = 1;
      start <= previousTokens.length - _internalTailOverlapMinWords;
      start++
    ) {
      final previousTailLength = previousTokens.length - start;
      final maxComparable = previousTailLength < nextTokens.length
          ? previousTailLength
          : nextTokens.length;
      for (
        var count = maxComparable;
        count >= _internalTailOverlapMinWords;
        count--
      ) {
        final unmatchedPreviousTail = previousTailLength - count;
        if (unmatchedPreviousTail > _internalTailOverlapMaxUnmatchedTailWords) {
          continue;
        }
        final previousSlice = previousTokens.sublist(start, start + count);
        final nextHead = nextTokens.sublist(0, count);
        if (!listEquals(previousSlice, nextHead)) continue;
        final nextExtendsPreviousTail = nextTokens.length > count;
        if (!nextExtendsPreviousTail) continue;

        final candidate = _InternalTailOverlap(
          start: start,
          count: count,
          nextCount: count,
          unmatchedPreviousTail: unmatchedPreviousTail,
        );
        if (best == null || candidate.isBetterThan(best)) {
          best = candidate;
        }
      }
    }
    if (best != null) return best;

    // 专有名词及复合词在相邻窗口可能被拆成不同 token（例如
    // "welterweight / Dela-Mack" 与 "Walter weight / Della Madalena"）。
    // 只对足够长、位于上窗内部尾段且下窗仍有新增后缀的文本做高相似匹配，
    // 避免仅凭时间重叠或短常用短语误合并不同语义。
    _InternalTailOverlap? fuzzyBest;
    var fuzzyBestSimilarity = 0.0;
    for (
      var start = 1;
      start <= previousTokens.length - _internalTailOverlapMinWords;
      start++
    ) {
      final previousTailLength = previousTokens.length - start;
      final maxPreviousCount =
          previousTailLength < _fuzzyInternalTailOverlapMaxWords
          ? previousTailLength
          : _fuzzyInternalTailOverlapMaxWords;
      for (
        var previousCount = maxPreviousCount;
        previousCount >= _internalTailOverlapMinWords;
        previousCount--
      ) {
        final unmatchedPreviousTail = previousTailLength - previousCount;
        if (unmatchedPreviousTail > _internalTailOverlapMaxUnmatchedTailWords) {
          continue;
        }
        final previousText = fuzzyOverlapText(
          previousTokens.sublist(start, start + previousCount),
        );
        if (previousText.length < _fuzzyInternalTailOverlapMinChars) continue;

        final maxNextCount =
            nextTokens.length - 1 < _fuzzyInternalTailOverlapMaxWords
            ? nextTokens.length - 1
            : _fuzzyInternalTailOverlapMaxWords;
        for (
          var nextCount = maxNextCount;
          nextCount >= _internalTailOverlapMinWords;
          nextCount--
        ) {
          final nextText = fuzzyOverlapText(nextTokens.sublist(0, nextCount));
          if (nextText.length < _fuzzyInternalTailOverlapMinChars) continue;
          final similarity = _levenshteinSimilarity(previousText, nextText);
          if (similarity <= _fuzzyOverlapThreshold) continue;

          final candidate = _InternalTailOverlap(
            start: start,
            count: previousCount,
            nextCount: nextCount,
            unmatchedPreviousTail: unmatchedPreviousTail,
          );
          if (fuzzyBest == null ||
              similarity > fuzzyBestSimilarity ||
              (similarity == fuzzyBestSimilarity &&
                  candidate.isBetterThan(fuzzyBest))) {
            fuzzyBest = candidate;
            fuzzyBestSimilarity = similarity;
          }
        }
      }
    }
    return fuzzyBest;
  }

  static List<FluencySubtitleWord> _useNextWordsForPreservedOverlap({
    required List<FluencySubtitleWord> previousWords,
    required List<FluencySubtitleWord> nextWords,
    required int overlapCount,
  }) {
    if (overlapCount <= 0 ||
        previousWords.length < overlapCount ||
        nextWords.length < overlapCount) {
      return previousWords;
    }

    final retimedWords = List<FluencySubtitleWord>.of(previousWords);
    final overlapStart = retimedWords.length - overlapCount;
    for (var i = 0; i < overlapCount; i++) {
      final previousWord = retimedWords[overlapStart + i];
      retimedWords[overlapStart + i] = previousWord.copyWith(
        word: nextWords[i].word,
      );
    }
    return retimedWords;
  }

  static List<FluencySubtitleWord> _dropTrailingTokens(
    List<FluencySubtitleWord> words,
    int tokenCount,
  ) {
    if (words.isEmpty || tokenCount <= 0) return words;

    final kept = List<FluencySubtitleWord>.of(words);
    var removedTokens = 0;
    while (kept.isNotEmpty && removedTokens < tokenCount) {
      removedTokens += wordTokens(kept.removeLast().word).length;
    }
    return renumberSubtitleWords(kept);
  }

  static List<FluencySubtitleWord> _dropLeadingTokens(
    List<FluencySubtitleWord> words,
    int tokenCount,
  ) {
    if (words.isEmpty || tokenCount <= 0) return words;

    final kept = List<FluencySubtitleWord>.of(words);
    var removedTokens = 0;
    while (kept.isNotEmpty && removedTokens < tokenCount) {
      removedTokens += wordTokens(kept.removeAt(0).word).length;
    }
    return renumberSubtitleWords(kept);
  }

  static void _dropNextSubtitlesCoveredByAccumulated(
    List<FluencyWindowSubtitle> accumulated,
    List<FluencyWindowSubtitle> nextSegment,
  ) {
    if (accumulated.isEmpty || nextSegment.isEmpty) return;

    final coveredEnd = accumulated.last.end;
    // 时间覆盖不能单独证明下窗文本重复；没有足够重复词的正文必须保留给 CTC 对齐。
    while (nextSegment.isNotEmpty && nextSegment.first.end <= coveredEnd) {
      final candidate = nextSegment.first;
      final hasCoveredTextOverlap = accumulated.any(
        (subtitle) =>
            subtitle.end > candidate.start &&
            subtitle.start < candidate.end &&
            _hasMeaningfulWordOverlap(subtitle.text, candidate.text),
      );
      if (!hasCoveredTextOverlap) break;
      nextSegment.removeAt(0);
    }
    if (nextSegment.isEmpty) return;

    final previous = accumulated.last;
    final next = nextSegment.first;
    // 下窗前置覆盖句被清理后，重新检查新的首句是否扩展上窗假句号短尾。
    // 例如 `Peace Prize.` 被去重后，`The Castro regime...` 应替换 `The Castro.`。
    final trimmedPrevious = next.start <= coveredEnd
        ? _removeDuplicateTailSentence(previous: previous, next: next)
        : null;
    if (trimmedPrevious != null) {
      accumulated[accumulated.length - 1] = trimmedPrevious;
      return;
    }
    if (next.start <= coveredEnd &&
        listEquals(wordTokens(previous.text), wordTokens(next.text))) {
      // 相邻窗口完整重听同一句时保留一份，并吸收下窗稍长的结束时间。
      accumulated[accumulated.length - 1] = previous.copyWith(
        end: next.end > previous.end ? next.end : previous.end,
      );
      nextSegment.removeAt(0);
      return;
    }
    if (next.start <= coveredEnd &&
        _nextSubtitleExtendsPrevious(previous, next)) {
      accumulated[accumulated.length - 1] = next;
      nextSegment.removeAt(0);
      return;
    }

    if (next.start <= coveredEnd) {
      final internalTailMerge = _mergeInternalTailOverlapWithNextExtension(
        previous: previous,
        next: next,
      );
      if (internalTailMerge != null) {
        accumulated[accumulated.length - 1] = internalTailMerge;
        nextSegment.removeAt(0);
      }
    }
  }

  static bool _hasMeaningfulWordOverlap(String left, String right) {
    final leftTokens = _wordOverlapTokens(left);
    final rightTokens = _wordOverlapTokens(right);
    if (leftTokens.isEmpty || rightTokens.isEmpty) return false;

    // 至少两个独立词位且包含长词证据才视为重听，避免 be/the 等高频词误杀正文。
    final matchedLeftIndexes = <int>{};
    var matchedWordCount = 0;
    var hasDistinctiveMatch = false;
    for (final rightToken in rightTokens) {
      for (var leftIndex = 0; leftIndex < leftTokens.length; leftIndex++) {
        if (matchedLeftIndexes.contains(leftIndex)) continue;
        final leftToken = leftTokens[leftIndex];
        var matches = leftToken == rightToken;
        final shorter = leftToken.length <= rightToken.length
            ? leftToken
            : rightToken;
        final longer = leftToken.length <= rightToken.length
            ? rightToken
            : leftToken;
        matches |=
            shorter.length >= 3 &&
            (longer.startsWith(shorter) || longer.endsWith(shorter));
        matches |=
            shorter.length >= 4 &&
            _levenshteinSimilarity(leftToken, rightToken) >
                _fuzzyOverlapThreshold;
        matches |= _haveSameTokenCharacters(leftToken, rightToken);
        if (!matches) continue;
        matchedLeftIndexes.add(leftIndex);
        matchedWordCount++;
        hasDistinctiveMatch |= shorter.length >= 4;
        if (matchedWordCount >= 2 && hasDistinctiveMatch) return true;
        break;
      }
    }
    return false;
  }

  static bool _haveSameTokenCharacters(String left, String right) {
    if (left.length < 4 || left.length != right.length) return false;
    final leftCharacters = left.split('')..sort();
    final rightCharacters = right.split('')..sort();
    return listEquals(leftCharacters, rightCharacters);
  }

  static List<String> _wordOverlapTokens(String text) {
    final tokens = wordTokens(text);
    final result = List<String>.of(tokens);
    // 把 U.K. 这类连续单字母 token 补成 UK，兼容相邻窗口的缩写写法差异。
    for (var start = 0; start < tokens.length;) {
      if (tokens[start].length != 1) {
        start++;
        continue;
      }
      var end = start;
      while (end < tokens.length && tokens[end].length == 1) {
        end++;
      }
      if (end - start >= 2) {
        result.add(tokens.sublist(start, end).join());
      }
      start = end;
    }
    return result;
  }

  static bool _nextSubtitleExtendsPrevious(
    FluencyWindowSubtitle previous,
    FluencyWindowSubtitle next,
  ) {
    final previousTokens = wordTokens(previous.text);
    final nextTokens = wordTokens(next.text);
    final minPreviousTokens = _endsWithSentenceTerminator(previous.text)
        ? _internalTailOverlapMinWords
        : 2;
    if (previousTokens.length < minPreviousTokens ||
        nextTokens.length <= previousTokens.length) {
      return false;
    }

    for (var i = 0; i < previousTokens.length; i++) {
      if (previousTokens[i] != nextTokens[i]) return false;
    }
    return true;
  }

  static String? _mergeOverlappingSubtitleText(
    String previousText,
    String nextText,
  ) {
    final previousWords = wordTokens(previousText);
    final nextWords = wordTokens(nextText);
    final merge = _findOverlapMerge(
      previousWords: previousWords,
      nextWords: nextWords,
      previousText: previousText,
    );
    if (merge == null) return null;

    if (merge.preservePreviousOverlap) {
      final previousTextToKeep = _takeLeadingWords(
        _normalizeSubtitleText(previousText),
        previousWords.length - merge.droppedPreviousTail,
      );
      final nextSuffix = _dropLeadingWords(
        _normalizeSubtitleText(nextText),
        merge.droppedNextHead + merge.nextOverlap,
      );
      if (previousTextToKeep.isEmpty) return nextSuffix;
      if (nextSuffix.isEmpty) return previousTextToKeep;
      return _normalizeSubtitleText('$previousTextToKeep $nextSuffix');
    }

    final previousPrefix = _takeLeadingWords(
      _normalizeSubtitleText(previousText),
      previousWords.length - merge.droppedPreviousTail - merge.overlap,
    );
    final normalizedNext = _dropLeadingWords(
      _normalizeSubtitleText(nextText),
      merge.droppedNextHead,
    );
    if (previousPrefix.isEmpty) return normalizedNext;
    return _normalizeSubtitleText('$previousPrefix $normalizedNext');
  }

  static List<FluencySubtitleWord> _mergeOverlappingSubtitleWords(
    FluencyWindowSubtitle previous,
    FluencyWindowSubtitle next,
  ) {
    if (previous.words.isEmpty || next.words.isEmpty) return const [];

    final previousWords = _wordTokensFromSubtitleWords(previous.words);
    final nextWords = _wordTokensFromSubtitleWords(next.words);
    final merge = _findOverlapMerge(
      previousWords: previousWords,
      nextWords: nextWords,
      previousText: previous.text,
    );
    if (merge == null) return const [];

    if (merge.preservePreviousOverlap) {
      return _mergeWordsPreservingPreviousOverlap(previous, next, merge);
    }

    // 词级时间轴跟随文本去重：保留上一窗口独有前缀，尾部以后一窗口重听结果为准。
    final prefixCount =
        previousWords.length - merge.droppedPreviousTail - merge.overlap;
    if (_nextOverlapWouldBacktrack(
      previous: previous,
      next: next,
      prefixCount: prefixCount,
      droppedNextHead: merge.droppedNextHead,
    )) {
      return _mergeWordsPreservingPreviousOverlap(previous, next, merge);
    }
    return renumberSubtitleWords([
      ...previous.words.take(prefixCount),
      ...next.words.skip(merge.droppedNextHead),
    ]);
  }

  static bool _nextOverlapWouldBacktrack({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
    required int prefixCount,
    required int droppedNextHead,
  }) {
    if (prefixCount <= 0 ||
        prefixCount > previous.words.length ||
        droppedNextHead >= next.words.length) {
      return false;
    }
    return next.words[droppedNextHead].start <
        previous.words[prefixCount - 1].end;
  }

  static List<FluencySubtitleWord> _mergeWordsPreservingPreviousOverlap(
    FluencyWindowSubtitle previous,
    FluencyWindowSubtitle next,
    _OverlapMerge merge,
  ) {
    final previousKeepCount =
        _wordTokensFromSubtitleWords(previous.words).length -
        merge.droppedPreviousTail;
    final keptPrevious = previous.words.take(previousKeepCount).toList();
    final matchedNextWords = next.words
        .skip(merge.droppedNextHead)
        .take(merge.nextOverlap > 0 ? merge.nextOverlap : merge.overlap)
        .toList();
    if (keptPrevious.isNotEmpty && matchedNextWords.isNotEmpty) {
      keptPrevious[keptPrevious.length - 1] = keptPrevious.last.copyWith(
        end: matchedNextWords.last.end > keptPrevious.last.end
            ? matchedNextWords.last.end
            : keptPrevious.last.end,
      );
    }
    return renumberSubtitleWords([
      ...keptPrevious,
      ...next.words.skip(
        merge.droppedNextHead +
            (merge.nextOverlap > 0 ? merge.nextOverlap : merge.overlap),
      ),
    ]);
  }

  static _OverlapMerge? _findOverlapMerge({
    required List<String> previousWords,
    required List<String> nextWords,
    required String previousText,
  }) {
    final exact = _findOverlapMergeWithDroppedTail(
      previousWords: previousWords,
      nextWords: nextWords,
      droppedPreviousTail: 0,
    );
    if (exact != null) return exact;

    final fuzzy = _findFuzzyPrefixOverlapWithDroppedTail(
      previousWords: previousWords,
      nextWords: nextWords,
      droppedPreviousTail: 0,
    );
    if (fuzzy != null) return fuzzy;

    // 边界尾部带省略号时，通常是硬切后 Whisper 补出的不可靠尾词；
    // 允许丢掉 1-2 个尾词后再和下一窗口重听结果做前缀匹配。
    if (_endsWithEllipsis(previousText)) {
      for (var droppedTail = 1; droppedTail <= 2; droppedTail++) {
        final exactAfterDroppedTail = _findOverlapMergeWithDroppedTail(
          previousWords: previousWords,
          nextWords: nextWords,
          droppedPreviousTail: droppedTail,
        );
        if (exactAfterDroppedTail != null) return exactAfterDroppedTail;

        final fuzzyAfterDroppedTail = _findFuzzyPrefixOverlapWithDroppedTail(
          previousWords: previousWords,
          nextWords: nextWords,
          droppedPreviousTail: droppedTail,
        );
        if (fuzzyAfterDroppedTail != null) return fuzzyAfterDroppedTail;
      }
    }

    // 下窗重听常在句首补出误识别噪声词(如上窗 "abandon" 被听成 "a bannin'")，导致
    // 首词对不上、上窗尾又不是省略号。跳过下窗头部 1-4 个词后若仍能与上窗尾部 ≥2 词
    // 精确匹配，说明只是重复句尾，按去重合并；匹配落空则返回 null 交由兜底逻辑处理。
    return _findOverlapMergeWithSkippedNextHead(
      previousWords: previousWords,
      nextWords: nextWords,
    );
  }

  static _OverlapMerge? _findOverlapMergeWithSkippedNextHead({
    required List<String> previousWords,
    required List<String> nextWords,
  }) {
    final maxDroppedNextHead = nextWords.length < 4 ? nextWords.length - 1 : 4;
    for (
      var droppedNextHead = 1;
      droppedNextHead <= maxDroppedNextHead;
      droppedNextHead++
    ) {
      final searchableNext = nextWords.sublist(droppedNextHead);
      final maxOverlap = previousWords.length < searchableNext.length
          ? previousWords.length
          : searchableNext.length;
      for (var count = maxOverlap; count >= 2; count--) {
        final previousTail = previousWords.sublist(
          previousWords.length - count,
        );
        final nextHead = searchableNext.sublist(0, count);
        if (listEquals(previousTail, nextHead)) {
          return _OverlapMerge(
            overlap: count,
            droppedPreviousTail: 0,
            droppedNextHead: droppedNextHead,
          );
        }
      }
    }
    return null;
  }

  static _OverlapMerge? _findOverlapMergeWithDroppedTail({
    required List<String> previousWords,
    required List<String> nextWords,
    required int droppedPreviousTail,
  }) {
    if (droppedPreviousTail >= previousWords.length) return null;
    final searchablePrevious = previousWords
        .take(previousWords.length - droppedPreviousTail)
        .toList(growable: false);
    final maxOverlap = searchablePrevious.length < nextWords.length
        ? searchablePrevious.length
        : nextWords.length;

    for (var count = maxOverlap; count >= 2; count--) {
      final previousTail = searchablePrevious.sublist(
        searchablePrevious.length - count,
      );
      final nextHead = nextWords.sublist(0, count);
      if (listEquals(previousTail, nextHead)) {
        return _OverlapMerge(
          overlap: count,
          droppedPreviousTail: droppedPreviousTail,
          droppedNextHead: 0,
        );
      }
    }
    return null;
  }

  static _OverlapMerge? _findFuzzyPrefixOverlapWithDroppedTail({
    required List<String> previousWords,
    required List<String> nextWords,
    required int droppedPreviousTail,
  }) {
    if (droppedPreviousTail >= previousWords.length || nextWords.isEmpty) {
      return null;
    }

    final searchablePrevious = previousWords
        .take(previousWords.length - droppedPreviousTail)
        .toList(growable: false);
    final maxPreviousCount = searchablePrevious.length < _fuzzyOverlapMaxWords
        ? searchablePrevious.length
        : _fuzzyOverlapMaxWords;
    final maxNextCount = nextWords.length < _fuzzyOverlapMaxWords
        ? nextWords.length
        : _fuzzyOverlapMaxWords;

    _FuzzyOverlapCandidate? best;
    for (
      var previousCount = maxPreviousCount;
      previousCount >= 1;
      previousCount--
    ) {
      final previousTail = searchablePrevious.sublist(
        searchablePrevious.length - previousCount,
      );
      final previousText = fuzzyOverlapText(previousTail);
      if (previousText.length < _fuzzyOverlapMinChars) continue;

      for (var nextCount = maxNextCount; nextCount >= 1; nextCount--) {
        final nextHead = nextWords.take(nextCount).toList(growable: false);
        final nextText = fuzzyOverlapText(nextHead);
        if (nextText.length < _fuzzyOverlapMinChars) continue;

        final similarity = _levenshteinSimilarity(previousText, nextText);
        if (similarity <= _fuzzyOverlapThreshold) continue;

        final candidate = _FuzzyOverlapCandidate(
          previousCount: previousCount,
          nextCount: nextCount,
          similarity: similarity,
        );
        if (best == null || candidate.isBetterThan(best)) {
          best = candidate;
        }
      }
    }

    if (best == null) return null;
    return _OverlapMerge(
      overlap: best.previousCount,
      nextOverlap: best.nextCount,
      droppedPreviousTail: droppedPreviousTail,
      droppedNextHead: 0,
      preservePreviousOverlap: true,
    );
  }

  static String fuzzyOverlapText(List<String> words) {
    return words
        .map((word) => word.replaceAll(RegExp(r'[^a-z0-9]'), ''))
        .join();
  }

  static double _levenshteinSimilarity(String left, String right) {
    final longest = left.length > right.length ? left.length : right.length;
    if (longest == 0) return 1;
    final distance = _levenshteinDistance(left, right);
    return 1 - distance / longest;
  }

  static int _levenshteinDistance(String left, String right) {
    if (left == right) return 0;
    if (left.isEmpty) return right.length;
    if (right.isEmpty) return left.length;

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
        current[j + 1] = [
          deletion,
          insertion,
          substitution,
        ].reduce((value, element) => value < element ? value : element);
      }
      previous = current;
    }
    return previous.last;
  }

  static String _takeLeadingWords(String text, int wordCount) {
    if (wordCount <= 0) return '';
    final matches = wordTokenPattern.allMatches(text).toList();
    if (matches.isEmpty) return '';
    final endMatch = matches[wordCount.clamp(1, matches.length) - 1];
    var end = endMatch.end;
    while (end < text.length && RegExp(r'[,;:，；：]').hasMatch(text[end])) {
      end++;
    }
    return text.substring(0, end).trim();
  }

  static List<String> wordTokens(String text) {
    return wordTokenPattern
        .allMatches(text)
        .map((match) => _canonicalWordToken(match.group(0) ?? ''))
        .where((word) => word.isNotEmpty)
        .toList(growable: false);
  }

  static String _canonicalWordToken(String word) {
    final normalized = word.toLowerCase().replaceFirst(r'$', '');
    return _numberWordTokens[normalized] ?? normalized;
  }

  static List<String> _wordTokensFromSubtitleWords(
    List<FluencySubtitleWord> words,
  ) {
    return words
        .expand((word) => wordTokens(word.word))
        .where((word) => word.isNotEmpty)
        .toList(growable: false);
  }

  static List<FluencySubtitleWord> renumberSubtitleWords(
    List<FluencySubtitleWord> words,
  ) {
    return [
      for (var i = 0; i < words.length; i++) words[i].copyWith(wordIndex: i),
    ];
  }

  static const Map<String, String> _numberWordTokens = {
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
  };

  static FluencyBoundaryMergeLog? mergeBoundarySubtitles(
    List<FluencyWindowSubtitle> accumulated,
    List<FluencyWindowSubtitle> nextSegment, {
    required Duration boundary,
  }) {
    if (accumulated.isEmpty || nextSegment.isEmpty) return null;

    final previous = accumulated.last;
    final next = nextSegment.first;
    if (!_isBoundaryMergeCandidate(previous, next, boundary)) return null;
    if (_endsWithSentenceTerminator(previous.text)) return null;

    final previousSentences = _splitSentences(previous.text);
    final nextSentences = _splitSentences(next.text);
    final combinedText = _combineBoundaryText(previous.text, next.text);
    final combinedSentences = _splitSentences(combinedText);
    if (combinedSentences.isEmpty) return null;

    final mergedSentence = combinedSentences.first;
    if (_wordCount(mergedSentence) > _maxMergedSentenceWordCount) return null;

    final wordSplit = _splitBoundarySubtitleWords(
      previous: previous,
      next: next,
      mergedSentence: mergedSentence,
    );
    // 有词级时间轴时按实际 word 边界切分：合并句末尾取实际最后一个词的 end，
    // 剩余句起点取实际首词的 start。避免按词数比例估算(_estimateConsumedBoundaryEnd)
    // 引入几百 ms 误差。没有 words 时退回比例估算。
    final estimatedEnd = _estimateConsumedBoundaryEnd(
      previous: previous,
      next: next,
      mergedSentence: mergedSentence,
    );
    final mergedEnd = wordSplit.merged.isNotEmpty
        ? wordSplit.merged.last.end
        : estimatedEnd;
    final remainingStart = wordSplit.remaining.isNotEmpty
        ? wordSplit.remaining.first.start
        : estimatedEnd;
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

    return FluencyBoundaryMergeLog(
      previousSentences: previousSentences,
      nextSentences: nextSentences,
      mergedSentence: mergedSentence,
      previousSubtitle: _subtitleToJson(previous),
      nextSubtitle: _subtitleToJson(next),
      mergedSubtitle: _subtitleToJson(accumulated.last),
      remainingNextSubtitle: remainingSentences.isEmpty
          ? null
          : _subtitleToJson(nextSegment.first),
    );
  }

  static _BoundaryWordSplit _splitBoundarySubtitleWords({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
    required String mergedSentence,
  }) {
    if (previous.words.isEmpty || next.words.isEmpty) {
      return const _BoundaryWordSplit(merged: [], remaining: []);
    }

    final previousTokens = _wordTokensFromSubtitleWords(previous.words);
    final nextTokens = _wordTokensFromSubtitleWords(next.words);
    if (previousTokens.isEmpty || nextTokens.isEmpty) {
      return const _BoundaryWordSplit(merged: [], remaining: []);
    }

    final hasDuplicateBoundaryWord =
        previousTokens.last == nextTokens.first && next.words.length > 1;
    final nextWordsForMerged = hasDuplicateBoundaryWord
        ? next.words.skip(1).toList()
        : next.words;
    final nextTokenCountForMerged = hasDuplicateBoundaryWord
        ? nextTokens.length - 1
        : nextTokens.length;
    final consumedFromNext =
        (_wordCount(mergedSentence) - _wordCount(previous.text))
            .clamp(0, nextTokenCountForMerged)
            .toInt();
    final consumedOriginalNext =
        consumedFromNext + (hasDuplicateBoundaryWord ? 1 : 0);

    return _BoundaryWordSplit(
      merged: renumberSubtitleWords([
        ...previous.words,
        ...nextWordsForMerged.take(consumedFromNext),
      ]),
      remaining: renumberSubtitleWords(
        next.words.skip(consumedOriginalNext).toList(),
      ),
    );
  }

  static bool _isBoundaryMergeCandidate(
    FluencyWindowSubtitle previous,
    FluencyWindowSubtitle next,
    Duration boundary,
  ) {
    final boundarySeconds =
        boundary.inMilliseconds / Duration.millisecondsPerSecond;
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

  static double _estimateConsumedBoundaryEnd({
    required FluencyWindowSubtitle previous,
    required FluencyWindowSubtitle next,
    required String mergedSentence,
  }) {
    final nextWordCount = _wordCount(next.text);
    if (nextWordCount == 0 || next.end <= next.start) return next.end;

    final consumedRaw = _wordCount(mergedSentence) - _wordCount(previous.text);
    final consumedNextWords = consumedRaw < 0
        ? 0
        : consumedRaw > nextWordCount
        ? nextWordCount
        : consumedRaw;
    final fraction = consumedNextWords / nextWordCount;
    return next.start + (next.end - next.start) * fraction;
  }

  static bool _endsWithSentenceTerminator(String text) {
    // 常见缩写末尾的句点不是断句，边界合并仍需要继续尝试拼接下一窗首句。
    if (_hasAbbreviationExceptionTail(text)) return false;
    return RegExp(r"""[.!?。！？]\s*["”’']?\s*$""").hasMatch(text);
  }

  static bool _hasAbbreviationExceptionTail(String text) {
    final normalized = text
        .toLowerCase()
        .trimRight()
        .replaceFirst(RegExp(r'''["'”’]+$'''), '')
        .trimRight();
    final matches = RegExp(r'[a-z](?:[a-z]|\.)*\.?').allMatches(normalized);
    if (matches.isEmpty) return false;
    return _abbreviationExceptions.contains(matches.last.group(0));
  }

  static bool _endsWithEllipsis(String text) {
    return RegExp(r'(?:\.\.\.|…)\s*$').hasMatch(text);
  }

  static String _combineBoundaryText(String previousText, String nextText) {
    final normalizedPrevious = _normalizeSubtitleText(previousText);
    final normalizedNext = _normalizeSubtitleText(nextText);
    if (normalizedPrevious.isEmpty) return normalizedNext;
    if (normalizedNext.isEmpty) return normalizedPrevious;

    final previousLastWord = _lastWord(normalizedPrevious);
    final nextFirstWord = _firstWord(normalizedNext);
    if (previousLastWord.isNotEmpty &&
        previousLastWord.toLowerCase() == nextFirstWord.toLowerCase()) {
      return _normalizeSubtitleText(
        '$normalizedPrevious ${_removeFirstWord(normalizedNext)}',
      );
    }

    return _normalizeSubtitleText('$normalizedPrevious $normalizedNext');
  }

  static String _firstWord(String text) {
    return wordTokenPattern
            .firstMatch(text)
            ?.group(0)
            ?.replaceFirst(r'$', '') ??
        '';
  }

  static String _lastWord(String text) {
    final matches = wordTokenPattern.allMatches(text).toList();
    return matches.isEmpty
        ? ''
        : matches.last.group(0)?.replaceFirst(r'$', '') ?? '';
  }

  static String _removeFirstWord(String text) {
    return text
        .replaceFirst(
          RegExp(r"^\s*\$?[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?\s*"),
          '',
        )
        .trim();
  }

  static String _dropLeadingWords(String text, int wordCount) {
    if (wordCount <= 0) return _normalizeSubtitleText(text);

    final matches = wordTokenPattern.allMatches(text).toList();
    if (matches.isEmpty || wordCount >= matches.length) return '';

    return text.substring(matches[wordCount].start).trim();
  }

  static List<String> _splitSentences(String text) {
    final normalized = _normalizeSubtitleText(text);
    if (normalized.isEmpty) return const [];

    final protectedText = _protectAbbreviationPeriods(normalized);
    final matches = RegExp(r'[^.!?。！？]+(?:[.!?。！？]+|$)')
        .allMatches(protectedText)
        .map((match) {
          return _restoreAbbreviationPeriods(match.group(0)?.trim() ?? '');
        })
        .where((sentence) => sentence.isNotEmpty)
        .toList();

    return matches.isEmpty ? <String>[normalized] : matches;
  }

  static String _protectAbbreviationPeriods(String text) {
    var protectedText = text;
    for (final abbreviation in _abbreviationExceptions) {
      protectedText = protectedText.replaceAllMapped(
        RegExp(
          '(^|[^A-Za-z])(${RegExp.escape(abbreviation)})(?=\$|[^A-Za-z])',
          caseSensitive: false,
        ),
        (match) {
          final prefix = match.group(1) ?? '';
          final token = match.group(2) ?? '';
          return '$prefix${token.replaceAll('.', '<DOT>')}';
        },
      );
    }
    return protectedText;
  }

  static String _restoreAbbreviationPeriods(String text) {
    return text.replaceAll('<DOT>', '.');
  }

  static int _wordCount(String text) {
    return wordTokenPattern.allMatches(text).length;
  }

  static String _normalizeSubtitleText(String text) {
    return text.replaceAll(RegExp(r'\s+'), ' ').trim();
  }

  static final RegExp wordTokenPattern = RegExp(
    r"\$?[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)?",
  );

  static Map<String, Object?> _subtitleToJson(FluencyWindowSubtitle subtitle) {
    return {
      'start': subtitle.start,
      'end': subtitle.end,
      'text': subtitle.text,
      'words': [
        for (final word in subtitle.words)
          {
            'word': word.word,
            'start': word.start,
            'end': word.end,
            'wordIndex': word.wordIndex,
            'dtwCenter': word.dtwCenter,
          },
      ],
    };
  }
}

class _BoundaryWordSplit {
  const _BoundaryWordSplit({required this.merged, required this.remaining});

  final List<FluencySubtitleWord> merged;
  final List<FluencySubtitleWord> remaining;
}

class _OverlapTrailingReplacement {
  const _OverlapTrailingReplacement({
    required this.previous,
    required this.next,
  });

  final FluencyWindowSubtitle previous;
  final FluencyWindowSubtitle next;
}

class _InternalTailOverlap {
  const _InternalTailOverlap({
    required this.start,
    required this.count,
    required this.nextCount,
    required this.unmatchedPreviousTail,
  });

  final int start;
  final int count;
  final int nextCount;
  final int unmatchedPreviousTail;

  bool isBetterThan(_InternalTailOverlap other) {
    if (unmatchedPreviousTail != other.unmatchedPreviousTail) {
      return unmatchedPreviousTail < other.unmatchedPreviousTail;
    }
    if (count != other.count) return count > other.count;
    return start > other.start;
  }
}

class _OverlapMerge {
  const _OverlapMerge({
    required this.overlap,
    required this.droppedPreviousTail,
    required this.droppedNextHead,
    this.nextOverlap = 0,
    this.preservePreviousOverlap = false,
  });

  final int overlap;
  final int droppedPreviousTail;
  final int droppedNextHead;
  final int nextOverlap;
  final bool preservePreviousOverlap;
}

class _FuzzyOverlapCandidate {
  const _FuzzyOverlapCandidate({
    required this.previousCount,
    required this.nextCount,
    required this.similarity,
  });

  final int previousCount;
  final int nextCount;
  final double similarity;

  bool isBetterThan(_FuzzyOverlapCandidate other) {
    final coverage = previousCount + nextCount;
    final otherCoverage = other.previousCount + other.nextCount;
    if (coverage != otherCoverage) return coverage > otherCoverage;
    return similarity > other.similarity;
  }
}

class FluencyBoundaryMergeLog {
  const FluencyBoundaryMergeLog({
    required this.previousSentences,
    required this.nextSentences,
    required this.mergedSentence,
    required this.previousSubtitle,
    required this.nextSubtitle,
    required this.mergedSubtitle,
    required this.remainingNextSubtitle,
  });

  final List<String> previousSentences;
  final List<String> nextSentences;
  final String mergedSentence;
  final Map<String, Object?> previousSubtitle;
  final Map<String, Object?> nextSubtitle;
  final Map<String, Object?> mergedSubtitle;
  final Map<String, Object?>? remainingNextSubtitle;

  Map<String, Object?> toJson({
    required int segmentIndex,
    required Duration boundary,
  }) {
    return {
      'segmentIndex': segmentIndex,
      'boundary': _durationSeconds(boundary),
      'previousSentences': previousSentences,
      'nextSentences': nextSentences,
      'previousSubtitle': previousSubtitle,
      'nextSubtitle': nextSubtitle,
      'mergedSubtitle': mergedSubtitle,
      if (remainingNextSubtitle != null)
        'remainingNextSubtitle': remainingNextSubtitle,
    };
  }
}

double _durationSeconds(Duration duration) {
  return duration.inMilliseconds / Duration.millisecondsPerSecond;
}
