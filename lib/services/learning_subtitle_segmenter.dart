import 'subtitle_tools.dart';

class LearningSubtitleSegmenter {
  static const int _idealMaxWords = 20;
  static const int _semanticMaxWords = 26;
  static const int _comfortableWords = 12;
  static const Duration _idealMaxDuration = Duration(seconds: 10);
  static const Duration _semanticMaxDuration = Duration(seconds: 12);
  static const Duration _directQuotePause = Duration(milliseconds: 600);
  static const int _maxUnpunctuatedWords = 16;
  static const int _minStandaloneWords = 3;
  static const Duration _unpunctuatedSentencePause = Duration(
    milliseconds: 350,
  );

  List<List<TimedWord>> segmentWords(List<TimedWord> words) {
    final timeline = _filterLearningOnlyWords(_cleanWords(words));
    if (timeline.isEmpty) {
      return const [];
    }

    final candidates = _buildSentenceCandidates(timeline);
    final rawSegments = <List<TimedWord>>[];
    for (final candidate in candidates) {
      rawSegments.addAll(_splitForLearning(candidate));
    }

    return _mergeWeakSegments(rawSegments);
  }

  List<TimedWord> _cleanWords(List<TimedWord> words) {
    final expanded = words
        .expand(_expandCompoundQuoteWord)
        .where((word) => word.text.trim().isNotEmpty && !word.start.isNegative)
        .toList();
    final cleaned = <TimedWord>[];
    Duration? previousEnd;

    for (var i = 0; i < expanded.length; i++) {
      final word = expanded[i];
      var start = word.start;
      var end = word.end;

      if (end <= start) {
        if (cleaned.isEmpty) {
          final next = i + 1 < expanded.length ? expanded[i + 1] : null;
          start = start < end ? start : end;
          if (start.isNegative) start = Duration.zero;
          end = next != null && next.start > start
              ? next.start
              : next != null && next.end > start
              ? next.end
              : start + const Duration(milliseconds: 1);
        } else {
          final previous = cleaned.last;
          start = previous.start;
          end = previous.end;
        }
      } else if (cleaned.isNotEmpty &&
          start == cleaned.last.start &&
          end == cleaned.last.end) {
        // Preserve shared highlight ranges for adjacent zero-duration repairs.
      } else if (previousEnd != null && start < previousEnd) {
        start = previousEnd;
        if (end <= start) {
          end = start + const Duration(milliseconds: 1);
        }
      }

      if (end <= start) {
        continue;
      }
      cleaned.add(
        TimedWord(
          index: cleaned.length,
          text: word.text,
          start: start,
          end: end,
        ),
      );
      previousEnd = end;
    }

    return cleaned;
  }

  List<TimedWord> _filterLearningOnlyWords(List<TimedWord> words) {
    final excluded = <int>{};
    for (var index = 0; index < words.length; index++) {
      if (_isStageDirection(words[index])) excluded.add(index);
    }

    for (var index = 0; index < words.length; index++) {
      if (!_isStageDirection(words[index])) continue;
      var stageEnd = index;
      while (stageEnd + 1 < words.length &&
          _isStageDirection(words[stageEnd + 1])) {
        stageEnd++;
      }
      final speechStart = stageEnd + 1;
      if (speechStart >= words.length ||
          words[speechStart].start - words[stageEnd].end <
              const Duration(seconds: 2)) {
        index = stageEnd;
        continue;
      }
      var speechEnd = speechStart;
      while (speechEnd + 1 < words.length &&
          !_endsSentence(words[speechEnd].text)) {
        speechEnd++;
      }
      if (speechEnd - speechStart + 1 > 2 ||
          !_endsSentence(words[speechEnd].text)) {
        index = stageEnd;
        continue;
      }
      final repeatStart = speechEnd + 1;
      if (repeatStart >= words.length ||
          words[repeatStart].start - words[speechEnd].end >
              const Duration(seconds: 2)) {
        index = stageEnd;
        continue;
      }
      var repeatEnd = repeatStart;
      while (repeatEnd + 1 < words.length &&
          !_endsSentence(words[repeatEnd].text)) {
        repeatEnd++;
      }
      if (repeatEnd - repeatStart != speechEnd - speechStart ||
          !_endsSentence(words[repeatEnd].text) ||
          _normalizedPhrase(words.sublist(speechStart, speechEnd + 1)) !=
              _normalizedPhrase(words.sublist(repeatStart, repeatEnd + 1))) {
        index = stageEnd;
        continue;
      }
      excluded.addAll(
        List<int>.generate(
          repeatEnd - speechStart + 1,
          (offset) => speechStart + offset,
        ),
      );
      index = repeatEnd;
    }

    for (var index = 0; index < words.length; index++) {
      var cursor = index;
      var foundHeading = false;
      if (_normalizedWord(words[cursor].text) == 'section' &&
          cursor + 1 < words.length &&
          _isHeadingNumber(words[cursor + 1])) {
        cursor += 2;
        foundHeading = true;
      }
      if (cursor + 1 < words.length &&
          _normalizedWord(words[cursor].text) == 'chapter' &&
          _isHeadingNumber(words[cursor + 1])) {
        cursor += 2;
        foundHeading = true;
      }
      if (foundHeading &&
          cursor < words.length &&
          _startsWithUppercaseWord(words[cursor].text)) {
        excluded.addAll(
          List<int>.generate(cursor - index, (offset) => index + offset),
        );
      }
    }

    final retained = <TimedWord>[];
    for (var index = 0; index < words.length; index++) {
      if (excluded.contains(index)) continue;
      retained.add(
        TimedWord(
          index: retained.length,
          text: words[index].text,
          start: words[index].start,
          end: words[index].end,
        ),
      );
    }
    return retained;
  }

  bool _isHeadingNumber(TimedWord word) {
    final value = _normalizedWord(word.text);
    return RegExp(r'^[0-9]+$|^[ivxlcdm]+$').hasMatch(value) ||
        _headingNumberWords.contains(value);
  }

  Iterable<TimedWord> _expandCompoundQuoteWord(TimedWord word) {
    final text = word.text.trim();
    final match = RegExp(r'^([A-Za-z]+)([,，])(["“‘].+)$').firstMatch(text);
    if (match == null) {
      return [word];
    }

    final verb = match.group(1)!;
    if (!_quoteReportingVerbs.contains(_normalizedWord(verb))) {
      return [word];
    }

    final duration = word.end - word.start;
    if (duration <= const Duration(milliseconds: 20)) {
      return [word];
    }

    final splitAt = word.start + duration * 0.35;
    return [
      TimedWord(
        index: word.index,
        text: '$verb${match.group(2)!}',
        start: word.start,
        end: splitAt,
      ),
      TimedWord(
        index: word.index,
        text: match.group(3)!,
        start: splitAt,
        end: word.end,
      ),
    ];
  }

  List<List<TimedWord>> _buildSentenceCandidates(List<TimedWord> words) {
    if (_isLongUnpunctuatedRun(words)) {
      final pauseCandidates = _buildUnpunctuatedPauseCandidates(words);
      if (pauseCandidates.length > 1) {
        return pauseCandidates;
      }
    }

    final candidates = <List<TimedWord>>[];
    var start = 0;

    for (var i = 0; i < words.length; i++) {
      if (!_endsSentence(words[i].text)) {
        continue;
      }
      candidates.add(words.sublist(start, i + 1));
      start = i + 1;
    }

    if (start < words.length) {
      candidates.add(words.sublist(start));
    }
    return candidates;
  }

  List<List<TimedWord>> _buildUnpunctuatedPauseCandidates(
    List<TimedWord> words,
  ) {
    final candidates = <List<TimedWord>>[];
    var start = 0;
    for (var i = 0; i < words.length - 1; i++) {
      final candidateLength = i - start + 1;
      final remainingLength = words.length - i - 1;
      if (candidateLength < _minStandaloneWords ||
          remainingLength < _minStandaloneWords) {
        continue;
      }
      final pause = words[i + 1].start - words[i].end;
      if (pause < _unpunctuatedSentencePause) {
        continue;
      }
      candidates.add(words.sublist(start, i + 1));
      start = i + 1;
    }
    if (start < words.length) {
      candidates.add(words.sublist(start));
    }
    return candidates;
  }

  List<List<TimedWord>> _splitForLearning(List<TimedWord> words) {
    if (!_shouldSplit(words)) {
      return [words];
    }

    final splitIndex = _bestSplitIndex(words);
    if (splitIndex == null) {
      return [words];
    }

    final left = words.sublist(0, splitIndex + 1);
    final right = words.sublist(splitIndex + 1);
    if (left.length < _minStandaloneWords ||
        (right.length < _minStandaloneWords && !_isShortCompleteQuote(right))) {
      return [words];
    }

    return [..._splitForLearning(left), ..._splitForLearning(right)];
  }

  bool _shouldSplit(List<TimedWord> words) {
    if (words.length > _semanticMaxWords) {
      return true;
    }
    if (words.length > 10 && _duration(words) > _semanticMaxDuration) {
      return true;
    }
    if (_isLongUnpunctuatedRun(words)) {
      return true;
    }
    if (_hasQuoteSplitBoundary(words)) {
      return true;
    }
    if (_hasIntroductoryClauseBoundary(words)) {
      return true;
    }

    final commaCount = words.where((word) => _endsWithComma(word.text)).length;
    return commaCount >= 2 && words.length >= _comfortableWords - 2;
  }

  int? _bestSplitIndex(List<TimedWord> words) {
    var bestScore = -100000;
    int? bestIndex;

    for (var i = 0; i < words.length - 1; i++) {
      final leftCount = i + 1;
      final rightCount = words.length - leftCount;
      if (leftCount < _minStandaloneWords ||
          (rightCount < _minStandaloneWords &&
              !_isShortCompleteQuote(words.sublist(i + 1)))) {
        continue;
      }

      final score = _splitScore(words, i);
      if (score > bestScore) {
        bestScore = score;
        bestIndex = i;
      }
    }

    if (bestIndex == null) {
      return null;
    }
    if (bestScore >= 35) {
      return bestIndex;
    }
    if (words.length > _semanticMaxWords ||
        (words.length > 10 && _duration(words) > _semanticMaxDuration) ||
        _isLongUnpunctuatedRun(words)) {
      return bestIndex;
    }
    return null;
  }

  int _splitScore(List<TimedWord> words, int index) {
    final left = words.sublist(0, index + 1);
    final right = words.sublist(index + 1);
    final previous = words[index];
    final next = words[index + 1];

    var score = 0;
    score += _pauseScore(next.start - previous.end);
    score += _lengthBalanceScore(left.length, right.length);
    score += _punctuationScore(previous.text, next.text);
    score += _semanticBoundaryScore(previous.text, next.text);
    score += _capitalizationBoundaryScore(previous.text, next.text);
    score += _parallelListBoundaryBonus(words, index);
    score += _connectorSubjectBoundaryBonus(words, index);
    score += _longPhraseBoundaryBonus(words, index);
    score -= _danglingPenalty(left, right);
    score -= _phraseBreakPenalty(previous.text, next.text);
    score -= _bracketMarkerBreakPenalty(previous.text, next.text);
    if (_isTightQuoteBoundary(previous, next)) score -= 80;
    return score;
  }

  int _longPhraseBoundaryBonus(List<TimedWord> words, int index) {
    if (index + 1 >= words.length ||
        (words.length <= _idealMaxWords &&
            _duration(words) <= _idealMaxDuration)) {
      return 0;
    }
    final next = _normalizedWord(words[index + 1].text);
    if (next == 'to' && index >= 11) return 35;
    if (next == 'and' &&
        index + 2 < words.length &&
        _normalizedWord(words[index + 2].text) == 'how') {
      return 38;
    }
    if (next.endsWith('ed') && index >= 8) return 40;
    if (next == 'of' && index >= 11) return 22;
    if (const {
          'for',
          'with',
          'from',
          'under',
          'over',
          'about',
          'during',
          'without',
        }.contains(next) &&
        index >= 11) {
      return 12;
    }
    return 0;
  }

  int _connectorSubjectBoundaryBonus(List<TimedWord> words, int index) {
    if (index + 2 >= words.length) {
      return 0;
    }
    if (_endsWithComma(words[index].text)) {
      return 0;
    }
    final next = _normalizedWord(words[index + 1].text);
    if (next != 'and' && next != 'but') {
      return 0;
    }
    final subject = _normalizedWord(words[index + 2].text);
    if (_subjectPronouns.contains(subject)) {
      return 16;
    }
    if (_startsWithUppercaseWord(words[index + 2].text)) {
      return 10;
    }
    return 0;
  }

  int _parallelListBoundaryBonus(List<TimedWord> words, int index) {
    if (!_endsWithComma(words[index].text)) {
      return 0;
    }
    final right = words.sublist(index + 1);
    final hasAnd =
        right.length >= 2 && _normalizedWord(right.first.text) == 'and';
    if (!hasAnd) {
      return 0;
    }

    final left = words.sublist(0, index + 1);
    final leftPriorCommas = left
        .take(left.length - 1)
        .where((word) => _endsWithComma(word.text))
        .length;
    if (leftPriorCommas != 0) {
      return -15;
    }

    if (left.length >= right.length + 3) {
      return 25;
    }
    return 0;
  }

  bool _isLongUnpunctuatedRun(List<TimedWord> words) {
    if (words.length <= _maxUnpunctuatedWords) {
      return false;
    }
    return !words.any((word) => RegExp(r'[,.!?;:，。！？；：]').hasMatch(word.text));
  }

  int _pauseScore(Duration pause) {
    final pauseMs = pause.inMilliseconds;
    if (pauseMs >= 800) {
      return 35;
    }
    if (pauseMs >= 600) {
      return 30;
    }
    if (pauseMs >= 400) {
      return 22;
    }
    if (pauseMs >= 250) {
      return 12;
    }
    return 0;
  }

  int _lengthBalanceScore(int leftCount, int rightCount) {
    final leftIdeal = _isIdealWordCount(leftCount);
    final rightIdeal = _isIdealWordCount(rightCount);
    if (leftIdeal && rightIdeal) {
      return 25;
    }
    if (leftIdeal || rightIdeal) {
      return 16;
    }
    if (leftCount >= _minStandaloneWords && rightCount >= _minStandaloneWords) {
      return 10;
    }
    return -25;
  }

  int _punctuationScore(String previous, String next) {
    if (_endsSentence(previous)) {
      return 35;
    }
    if (_startsWithQuote(next) && _endsWithComma(previous)) {
      return 30;
    }
    if (RegExp(r'[;:]\s*["”’]?$').hasMatch(previous)) {
      return 24;
    }
    if (_endsWithComma(previous)) {
      return 16;
    }
    return 0;
  }

  int _semanticBoundaryScore(String previous, String next) {
    final nextWord = _normalizedWord(next);
    if (const {'but', 'so'}.contains(nextWord)) {
      return 20;
    }
    if (const {
      'when',
      'if',
      'although',
      'while',
      'because',
    }.contains(nextWord)) {
      return 18;
    }
    if (const {'maybe', 'during', 'before', 'or'}.contains(nextWord)) {
      return 16;
    }
    if (nextWord == 'and') {
      return 10;
    }
    if (_endsWithComma(previous)) {
      return 8;
    }
    return 0;
  }

  int _capitalizationBoundaryScore(String previous, String next) {
    if (!_startsWithUppercaseWord(next)) {
      return 0;
    }
    if (_startsWithQuote(next)) {
      return 0;
    }
    if (_endsSentence(previous)) {
      return 0;
    }
    final normalizedNext = _normalizedWord(next);
    if (_subjectPronouns.contains(normalizedNext)) {
      return 0;
    }
    return 12;
  }

  int _danglingPenalty(List<TimedWord> left, List<TimedWord> right) {
    final last = _normalizedWord(left.last.text);
    final next = _normalizedWord(right.first.text);
    final secondLast = left.length >= 2
        ? _normalizedWord(left[left.length - 2].text)
        : '';

    if (_strongDanglingEndings.contains(last)) {
      return 45;
    }
    if (_weakDanglingEndings.contains(last)) {
      return 30;
    }
    if (_subjectPronouns.contains(last) && _verbStarters.contains(next)) {
      return 45;
    }
    if (_subjectPronouns.contains(last) &&
        const {'and', 'but', 'so', 'because', 'that'}.contains(secondLast)) {
      return 35;
    }
    if (_isFillerOnly(left)) {
      return 30;
    }
    return 0;
  }

  int _phraseBreakPenalty(String previous, String next) {
    final previousWord = _normalizedWord(previous);
    final nextWord = _normalizedWord(next);
    final pair = '$previousWord $nextWord';
    if (_fixedPairs.contains(pair)) {
      return 55;
    }
    if (_isProperNounContinuation(previous, next)) {
      return 55;
    }
    if (_isParentheticalAdverbBeforeVerb(previousWord, nextWord)) {
      return 35;
    }
    if (_modifierWords.contains(previousWord) && _canBeModified(nextWord)) {
      return 35;
    }
    return 0;
  }

  bool _isProperNounContinuation(String previous, String next) {
    if (_endsSentence(previous)) {
      return false;
    }
    if (!_startsWithUppercaseWord(previous) ||
        !_startsWithUppercaseWord(next)) {
      return false;
    }
    final previousWord = _normalizedWord(previous);
    final nextWord = _normalizedWord(next);
    if (previousWord.isEmpty || nextWord.isEmpty) {
      return false;
    }
    if (_sentenceStarterWords.contains(nextWord)) {
      return false;
    }
    return true;
  }

  bool _isParentheticalAdverbBeforeVerb(String previousWord, String nextWord) {
    if (previousWord != 'fact' && previousWord != 'actually') {
      return false;
    }
    return _verbStarters.contains(nextWord);
  }

  int _bracketMarkerBreakPenalty(String previous, String next) {
    if (_opensBracketMarker(previous)) {
      return 120;
    }
    if (_closesBracketMarker(next)) {
      return 120;
    }
    return 0;
  }

  bool _opensBracketMarker(String word) {
    final trimmed = word.trim();
    return trimmed.startsWith('[') && !trimmed.contains(']');
  }

  bool _closesBracketMarker(String word) {
    final trimmed = word.trim();
    return trimmed.endsWith(']') && !trimmed.contains('[');
  }

  List<List<TimedWord>> _mergeWeakSegments(List<List<TimedWord>> segments) {
    final merged = <List<TimedWord>>[];

    for (final segment in segments) {
      if (merged.isEmpty) {
        merged.add(List<TimedWord>.of(segment));
        continue;
      }

      if (_shouldMergeWithPrevious(segment, previous: merged.last) &&
          _fitsDisplayLimits([...merged.last, ...segment])) {
        merged.last = [...merged.last, ...segment];
      } else {
        merged.add(List<TimedWord>.of(segment));
      }
    }

    for (var i = 0; i < merged.length - 1; i++) {
      final current = merged[i];
      final next = merged[i + 1];
      if (!_shouldMergeWithNext(current, next) ||
          !_fitsDisplayLimits([...current, ...next])) {
        continue;
      }
      merged[i + 1] = [...current, ...merged[i + 1]];
      merged[i] = const [];
    }

    return merged.where((segment) => segment.isNotEmpty).toList();
  }

  bool _shouldMergeWithPrevious(
    List<TimedWord> segment, {
    List<TimedWord>? previous,
  }) {
    if (previous != null &&
        _isQuoteReportClause(previous) &&
        _startsWithQuote(segment.first.text) &&
        _isTightQuoteBoundary(previous.last, segment.first)) {
      return true;
    }
    if (previous != null &&
        (_isNumberedHeading(previous) || _isAcronymHeading(previous))) {
      return false;
    }
    if (_isSceneLeadIn(segment)) {
      return false;
    }
    if (_isSpeakerIntro(segment)) {
      return false;
    }
    if (_isReactionPrompt(segment)) {
      return false;
    }
    if (_isReassuranceLeadIn(segment)) {
      return false;
    }
    if (_isDefinitionLeadIn(segment)) {
      return false;
    }
    if (_isNumberedHeading(segment)) {
      return false;
    }
    if (_isAcronymHeading(segment)) {
      return false;
    }
    if (_isQuoteReportClause(segment)) {
      return false;
    }
    if (_isFollowUpQuestion(segment)) {
      return false;
    }
    if (_startsWithQuote(segment.first.text)) {
      return false;
    }
    if (previous != null && _endsWithOpenDirectQuote(previous)) {
      return false;
    }
    if (_startsWithLightConnector(segment) &&
        segment.length <= 4 &&
        !_endsSentence(segment.last.text)) {
      return true;
    }
    if (_isShortConnectorPrepositionalTail(segment)) {
      return true;
    }
    if (segment.length >= _minStandaloneWords) {
      return false;
    }
    return !_isCompleteShortAnswer(segment);
  }

  bool _shouldMergeWithNext(List<TimedWord> segment, List<TimedWord> next) {
    if (_isSceneLeadIn(segment)) {
      return true;
    }
    if (_hasOpenDirectQuote(segment)) {
      return _canMergeOpenQuoteWithNext(segment, next);
    }
    if (_isForwardConnectorLeadIn(segment)) {
      return true;
    }
    if (_isReactionPrompt(segment) && _isFollowUpPrompt(next)) {
      return true;
    }
    if (_isReassuranceLeadIn(segment)) {
      return true;
    }
    if (_isDefinitionLeadIn(segment) && _isDefinitionExplanation(next)) {
      return true;
    }
    if (_closesDirectQuote(segment) && _isShortNarrationTail(next)) {
      return true;
    }
    if (_isFollowUpQuestion(segment)) {
      return true;
    }
    if (_isNumberedHeading(segment)) {
      return false;
    }
    if (_isAcronymHeading(segment)) {
      return false;
    }
    if (_isCompleteShortAnswer(segment)) {
      return false;
    }
    if (_endsSentence(segment.last.text) && segment.length >= 2) {
      return false;
    }
    if (_isFillerOnly(segment)) {
      return true;
    }
    if (segment.length < _minStandaloneWords) {
      return true;
    }
    return _weakDanglingEndings.contains(_normalizedWord(segment.last.text));
  }

  bool _isSceneLeadIn(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.mergeWithNext);
  }

  bool _isSpeakerIntro(List<TimedWord> segment) {
    return _isSpeakerIntroWords(segment);
  }

  bool _isReactionPrompt(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.mergeWithNextIfShort);
  }

  bool _isFollowUpPrompt(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.followUpPrompt);
  }

  bool _isReassuranceLeadIn(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.reassuranceLeadIn);
  }

  bool _isDefinitionLeadIn(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.mergePair);
  }

  bool _isDefinitionExplanation(List<TimedWord> segment) {
    return _matchesMergePattern(segment, _MergeAction.definitionExplanation);
  }

  bool _matchesMergePattern(List<TimedWord> segment, _MergeAction action) {
    final normalized = _normalizedPhrase(segment);
    return _semanticMergePatterns.any((pattern) {
      return pattern.action == action && pattern.regex.hasMatch(normalized);
    });
  }

  bool _isNumberedHeading(List<TimedWord> segment) {
    if (segment.length != 2 || !_endsSentence(segment.last.text)) {
      return false;
    }
    final first = _normalizedWord(segment.first.text);
    final second = _normalizedWord(segment.last.text);
    return _numberedHeadingStarters.contains(first) &&
        _headingOrdinals.contains(second);
  }

  bool _isAcronymHeading(List<TimedWord> segment) {
    if (segment.length != 1 || !_endsSentence(segment.single.text)) {
      return false;
    }
    final word = _normalizedWord(segment.single.text);
    return RegExp(r'^(?:[a-z]-){2,}[a-z]$').hasMatch(word);
  }

  bool _isQuoteReportClause(List<TimedWord> segment) {
    if (segment.length < 2 || !_endsWithComma(segment.last.text)) {
      return false;
    }
    return _quoteReportingVerbs.contains(_normalizedWord(segment.last.text));
  }

  bool _isShortCompleteQuote(List<TimedWord> segment) {
    return segment.length >= 2 &&
        _startsWithQuote(segment.first.text) &&
        _endsSentence(segment.last.text);
  }

  bool _isSpeakerIntroWords(List<TimedWord> words) {
    if (words.length == 2) {
      final first = _normalizedWord(words.first.text);
      return const {"i'm", 'im'}.contains(first) &&
          _startsWithUppercaseWord(words.last.text);
    }
    if (words.length == 3) {
      return _normalizedWord(words[0].text) == 'i' &&
          _normalizedWord(words[1].text) == 'am' &&
          _startsWithUppercaseWord(words.last.text);
    }
    return false;
  }

  bool _isCompleteShortAnswer(List<TimedWord> segment) {
    if (segment.isEmpty || !_endsSentence(segment.last.text)) {
      return false;
    }

    if (_isSubjectContractionClause(segment)) {
      return true;
    }

    final normalized = _normalizedPhrase(segment);
    return const {
      'yes.',
      'yes, please.',
      'no.',
      'oh, no.',
      'oh no.',
      'exactly.',
      'exactly!',
      'good question.',
      'example.',
    }.contains(normalized);
  }

  bool _isSubjectContractionClause(List<TimedWord> segment) {
    if (segment.length < 2 || segment.length > 4) {
      return false;
    }
    final first = _normalizedWord(segment.first.text);
    return _subjectContractions.contains(first);
  }

  bool _endsWithOpenDirectQuote(List<TimedWord> segment) {
    final text = _composeText(segment);
    return _hasUnclosedDoubleQuote(text) && _endsSentence(segment.last.text);
  }

  bool _hasOpenDirectQuote(List<TimedWord> segment) {
    return _startsWithQuote(segment.first.text) &&
        _hasUnclosedDoubleQuote(_composeText(segment));
  }

  bool _canMergeOpenQuoteWithNext(
    List<TimedWord> segment,
    List<TimedWord> next,
  ) {
    return _fitsDisplayLimits([...segment, ...next]);
  }

  bool _fitsDisplayLimits(List<TimedWord> words) {
    return words.length <= _semanticMaxWords &&
        _duration(words) <= _semanticMaxDuration;
  }

  bool _closesDirectQuote(List<TimedWord> segment) {
    return RegExp(r'[.!?]\s*["”]$').hasMatch(segment.last.text);
  }

  bool _isShortNarrationTail(List<TimedWord> segment) {
    if (segment.length > 3 || !_endsSentence(segment.last.text)) {
      return false;
    }
    final normalized = _normalizedPhrase(segment);
    return RegExp(
      r'^(?:one|two|three|a|the)\s+[a-z]+[.!?]$',
    ).hasMatch(normalized);
  }

  bool _isFollowUpQuestion(List<TimedWord> segment) {
    final normalized = _normalizedPhrase(segment);
    return RegExp(r'^(?:and\s+)?then\?+$').hasMatch(normalized);
  }

  bool _hasUnclosedDoubleQuote(String text) {
    var open = false;
    for (final codeUnit in text.codeUnits) {
      if (codeUnit == 0x22) {
        open = !open;
      }
      if (codeUnit == 0x201C) {
        open = true;
      }
      if (codeUnit == 0x201D) {
        open = false;
      }
    }
    return open;
  }

  bool _isFillerOnly(List<TimedWord> segment) {
    return segment.every(
      (word) => _fillerWords.contains(_normalizedWord(word.text)),
    );
  }

  bool _hasQuoteSplitBoundary(List<TimedWord> words) {
    for (var i = 0; i < words.length - 1; i++) {
      if (_endsWithComma(words[i].text) &&
          _startsWithQuote(words[i + 1].text) &&
          !_isTightQuoteBoundary(words[i], words[i + 1])) {
        return true;
      }
    }
    return false;
  }

  bool _isTightQuoteBoundary(TimedWord previous, TimedWord next) {
    return _endsWithComma(previous.text) &&
        _quoteReportingVerbs.contains(_normalizedWord(previous.text)) &&
        _startsWithQuote(next.text) &&
        next.start - previous.end < _directQuotePause;
  }

  bool _hasIntroductoryClauseBoundary(List<TimedWord> words) {
    for (var i = _minStandaloneWords - 1; i < words.length - 1; i++) {
      if (!_endsWithComma(words[i].text)) {
        continue;
      }
      if (i + 1 < _minStandaloneWords || words.length - i - 1 < 5) {
        continue;
      }
      if (!_subjectPronouns.contains(_normalizedWord(words[i + 1].text))) {
        continue;
      }
      if (_introductoryClauseStarters.contains(
        _normalizedWord(words.first.text),
      )) {
        return true;
      }
    }
    return false;
  }

  bool _startsWithLightConnector(List<TimedWord> segment) {
    if (segment.isEmpty) {
      return false;
    }
    final first = _normalizedWord(segment.first.text);
    return const {'and', 'but', 'so', 'or'}.contains(first);
  }

  bool _isShortConnectorPrepositionalTail(List<TimedWord> segment) {
    if (segment.length < 2 || segment.length > 6) {
      return false;
    }
    if (_endsWithComma(segment.last.text)) {
      return false;
    }
    final first = _normalizedWord(segment.first.text);
    if (first != 'and' && first != 'or') {
      return false;
    }
    final second = _normalizedWord(segment[1].text);
    return const {
      'in',
      'on',
      'at',
      'for',
      'with',
      'from',
      'to',
      'by',
      'of',
    }.contains(second);
  }

  bool _isForwardConnectorLeadIn(List<TimedWord> segment) {
    if (segment.length < 3 || segment.length > 6) {
      return false;
    }
    if (!_endsWithComma(segment.last.text)) {
      return false;
    }
    final first = _normalizedWord(segment.first.text);
    final second = _normalizedWord(segment[1].text);
    return first == 'and' &&
        const {'with', 'for', 'in', 'on', 'at', 'from'}.contains(second);
  }

  bool _isIdealWordCount(int count) => count >= 5 && count <= _idealMaxWords;

  Duration _duration(List<TimedWord> words) {
    if (words.isEmpty) {
      return Duration.zero;
    }

    final speech = words.where((word) => !_isStageDirection(word)).toList();
    if (speech.isEmpty) {
      return Duration.zero;
    }
    return speech.last.end - speech.first.start;
  }

  bool _isStageDirection(TimedWord word) {
    final text = word.text.trim();
    if (text.isEmpty) {
      return false;
    }
    return RegExp(r'^[\[(].*$|.*[\])]\s*\.?$').hasMatch(text);
  }

  bool _endsSentence(String word) => RegExp(r'[.!?]\s*["”’]?$').hasMatch(word);

  bool _endsWithComma(String word) => RegExp(r'[,，]\s*["”’]?$').hasMatch(word);

  bool _startsWithQuote(String word) => RegExp(r'^\s*["“‘]').hasMatch(word);

  bool _startsWithUppercaseWord(String word) {
    return RegExp(
      r'^[A-Z][A-Za-z0-9]*',
    ).hasMatch(word.replaceFirst(RegExp(r'^\s+'), ''));
  }

  String _normalizedWord(String word) {
    return word.toLowerCase().replaceAll(
      RegExp(r'^[^a-z0-9]+|[^a-z0-9]+$'),
      '',
    );
  }

  bool _canBeModified(String word) {
    if (word.isEmpty) {
      return false;
    }
    return !_modifierBlocklist.contains(word);
  }

  String _normalizedPhrase(List<TimedWord> words) {
    return _composeText(words).toLowerCase();
  }

  String _composeText(List<TimedWord> words) {
    return words
        .map((word) => word.text.trim())
        .where((word) => word.isNotEmpty)
        .join(' ');
  }

  static const Set<String> _strongDanglingEndings = {
    'and',
    'but',
    'so',
    'or',
    'because',
    'although',
    'if',
    'when',
    'while',
    'to',
    'of',
    'for',
    'with',
    'in',
    'on',
    'at',
    'the',
    'a',
    'an',
    'that',
    'which',
    'who',
    'where',
    'am',
    'is',
    'are',
    'was',
    'were',
    'be',
    'been',
    'being',
  };

  static const Set<String> _weakDanglingEndings = {
    'i',
    'you',
    'we',
    'they',
    'he',
    'she',
    'it',
  };

  static const Set<String> _subjectPronouns = {
    'i',
    'you',
    'we',
    'they',
    'he',
    'she',
    'it',
  };

  static const Set<String> _verbStarters = {
    'say',
    'says',
    'said',
    'ask',
    'asks',
    'asked',
    'tell',
    'tells',
    'told',
    'think',
    'thinks',
    'thought',
    'go',
    'goes',
    'went',
    'start',
    'starts',
    'started',
    'burn',
    'burns',
    'burned',
    'burning',
  };

  static const Set<String> _fillerWords = {
    'um',
    'uh',
    'er',
    'hmm',
    'like',
    'you',
    'know',
    'i',
    'mean',
  };

  static const Set<String> _fixedPairs = {
    'bread and',
    'black and',
    'kind of',
    'sort of',
    'a lot',
    'one of',
    'lack of',
    'as soon',
    'not only',
    'barack obama',
    'donald trump',
    'george w',
    'w bush',
    'white house',
    'affordable care',
    'care act',
    'supreme court',
    'over and',
    'over again',
    'all-time lows',
    'small talk',
  };

  static const Set<String> _sentenceStarterWords = {
    'i',
    'you',
    'we',
    'they',
    'he',
    'she',
    'it',
    'this',
    'that',
    'these',
    'those',
    'there',
    'here',
    'and',
    'but',
    'so',
    'because',
    'if',
    'when',
    'while',
    'although',
    'what',
    'who',
    'where',
    'why',
    'how',
  };

  static const Set<String> _modifierWords = {
    'almost',
    'nearly',
    'barely',
    'hardly',
    'just',
    'only',
    'even',
    'really',
    'very',
    'quite',
    'rather',
    'pretty',
    'too',
    'so',
    'more',
    'most',
    'less',
    'especially',
    'particularly',
    'absolutely',
    'completely',
    'totally',
    'extremely',
    'highly',
  };

  static const Set<String> _modifierBlocklist = {
    'and',
    'but',
    'or',
    'because',
    'although',
    'if',
    'when',
    'while',
    'that',
    'which',
    'who',
    'where',
    'to',
    'of',
    'for',
    'with',
    'in',
    'on',
    'at',
    'a',
    'an',
    'the',
  };

  static const Set<String> _quoteReportingVerbs = {
    'say',
    'says',
    'said',
    'ask',
    'asks',
    'asked',
    'tell',
    'tells',
    'told',
  };

  static const Set<String> _subjectContractions = {
    "i'm",
    'im',
    "it's",
    'its',
    "that's",
    'thats',
    "he's",
    "she's",
    "we're",
    "they're",
    "you're",
    'youre',
    "there's",
    'theres',
  };

  static final List<_MergePattern> _semanticMergePatterns = [
    _MergePattern(
      regex: RegExp(
        r'^(?:imagine|picture|consider|think about|look at)\s+(?:this|that)\.?$',
      ),
      action: _MergeAction.mergeWithNext,
      priority: 10,
    ),
    _MergePattern(
      regex: RegExp(r'^(?:oh|wow|really|seriously)\s*,?\s*(?:really)?\?$'),
      action: _MergeAction.mergeWithNextIfShort,
      priority: 8,
    ),
    _MergePattern(
      regex: RegExp(r'^(?:tell|show)\s+(?:us|me)\.?$'),
      action: _MergeAction.followUpPrompt,
      priority: 7,
    ),
    _MergePattern(
      regex: RegExp(r"^(?:don't|do not)\s+worry\.?$"),
      action: _MergeAction.reassuranceLeadIn,
      priority: 6,
    ),
    _MergePattern(
      regex: RegExp(
        r'^(?:uncomfortable|[a-z]+(?:ful|less|ing|ed|able|ible|ive|ous|al|ic))\.?$',
      ),
      action: _MergeAction.mergePair,
      priority: 5,
    ),
    _MergePattern(
      regex: RegExp(r'^(?:not|that means|which means|meaning)\s+.+[.!?]?$'),
      action: _MergeAction.definitionExplanation,
      priority: 5,
    ),
  ]..sort((a, b) => b.priority.compareTo(a.priority));

  static const Set<String> _numberedHeadingStarters = {
    'lesson',
    'part',
    'step',
    'tool',
    'rule',
    'section',
    'chapter',
  };

  static const Set<String> _headingOrdinals = {
    '1',
    '2',
    '3',
    '4',
    '5',
    '6',
    '7',
    '8',
    '9',
    '10',
    'one',
    'two',
    'three',
    'four',
    'five',
    'six',
    'seven',
    'eight',
    'nine',
    'ten',
    'first',
    'second',
    'third',
    'fourth',
    'fifth',
    'sixth',
    'seventh',
    'eighth',
    'ninth',
    'tenth',
  };

  static const Set<String> _headingNumberWords = {
    'one',
    'two',
    'three',
    'four',
    'five',
    'six',
    'seven',
    'eight',
    'nine',
    'ten',
    'eleven',
    'twelve',
    'thirteen',
    'fourteen',
    'fifteen',
    'sixteen',
    'seventeen',
    'eighteen',
    'nineteen',
    'twenty',
  };

  static const Set<String> _introductoryClauseStarters = {
    'after',
    'although',
    'as',
    'at',
    'because',
    'before',
    'by',
    'during',
    'if',
    'in',
    'once',
    'since',
    'so',
    'when',
    'while',
  };
}

enum _MergeAction {
  mergeWithNext,
  mergeWithNextIfShort,
  followUpPrompt,
  reassuranceLeadIn,
  mergePair,
  definitionExplanation,
}

class _MergePattern {
  const _MergePattern({
    required this.regex,
    required this.action,
    required this.priority,
  });

  final RegExp regex;
  final _MergeAction action;
  final int priority;
}
