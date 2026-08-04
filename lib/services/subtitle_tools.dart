import 'dart:math' as math;

class SubtitleCue {
  const SubtitleCue({
    required this.index,
    required this.start,
    required this.end,
    required this.text,
  });

  final int index;
  final Duration start;
  final Duration end;
  final String text;
}

class TimedWord {
  const TimedWord({
    required this.index,
    required this.text,
    required this.start,
    required this.end,
  });

  final int index;
  final String text;
  final Duration start;
  final Duration end;
}

List<SubtitleCue> buildSubtitleCuesFromSegments(
  List<List<TimedWord>> segments,
) {
  final cues = <SubtitleCue>[];
  for (final segment in segments.where((segment) => segment.isNotEmpty)) {
    cues.add(
      SubtitleCue(
        index: cues.length + 1,
        start: segment.first.start,
        end: segment.last.end,
        text: _wordsText(segment),
      ),
    );
  }
  return cues;
}

List<TimedWord> buildTimedWords({
  required List<String> tokens,
  required List<double> timestamps,
  required double audioSeconds,
}) {
  if (tokens.isEmpty ||
      timestamps.isEmpty ||
      tokens.length != timestamps.length) {
    return const [];
  }

  final words = <TimedWord>[];
  final buffer = StringBuffer();
  var wordStart = timestamps.first;
  var lastTime = timestamps.first;

  void flush(double endSeconds) {
    final text = buffer.toString().trim();
    if (text.isEmpty) {
      buffer.clear();
      return;
    }
    words.add(
      TimedWord(
        index: words.length,
        text: text,
        start: _seconds(wordStart),
        end: _seconds(_safeWordEnd(lastTime, endSeconds, audioSeconds)),
      ),
    );
    buffer.clear();
  }

  for (var i = 0; i < tokens.length; i++) {
    final raw = tokens[i];
    final piece = normalizeToken(raw);
    if (piece.isEmpty) {
      continue;
    }

    final current = timestamps[i];
    final next = i + 1 < timestamps.length ? timestamps[i + 1] : audioSeconds;
    final startsNewWord =
        piece.startsWith(' ') || raw.startsWith('▁') || buffer.isEmpty;
    final punctuation = RegExp(r'^[,.;:!?，。！？、；：)]$').hasMatch(piece.trim());

    if (startsNewWord && buffer.isNotEmpty && !punctuation) {
      flush(current);
      wordStart = current;
    } else if (buffer.isEmpty) {
      wordStart = current;
    }

    appendToken(buffer, piece);
    lastTime = current;

    if (_isBoundary(piece)) {
      flush(next);
      wordStart = next;
    }
  }

  if (buffer.isNotEmpty) {
    flush(audioSeconds == 0 ? lastTime + 0.8 : audioSeconds);
  }

  return words;
}

List<SubtitleCue> buildSubtitleCues({
  required String text,
  required List<String> tokens,
  required List<double> timestamps,
  required double audioSeconds,
}) {
  if (tokens.isEmpty ||
      timestamps.isEmpty ||
      tokens.length != timestamps.length) {
    return [
      SubtitleCue(
        index: 1,
        start: Duration.zero,
        end: _seconds(audioSeconds == 0 ? 1 : audioSeconds),
        text: text.isEmpty ? '(empty)' : text,
      ),
    ];
  }

  final cues = <SubtitleCue>[];
  final buffer = StringBuffer();
  var cueStart = timestamps.first;
  var cueIndex = 1;

  for (var i = 0; i < tokens.length; i++) {
    final piece = normalizeToken(tokens[i]);
    if (piece.isEmpty) {
      continue;
    }

    appendToken(buffer, piece);
    final start = cueStart;
    final current = timestamps[i];
    final next = i + 1 < timestamps.length ? timestamps[i + 1] : audioSeconds;
    final segmentText = buffer.toString().trim();
    final shouldBreak =
        _isBoundary(piece) ||
        current - start >= 6.0 ||
        (segmentText.length >= 70 && piece.endsWith(' '));

    if (shouldBreak && segmentText.isNotEmpty) {
      cues.add(
        SubtitleCue(
          index: cueIndex++,
          start: _seconds(start),
          end: _seconds(_safeCueEnd(current, next, audioSeconds)),
          text: segmentText,
        ),
      );
      buffer.clear();
      cueStart = next;
    }
  }

  final tail = buffer.toString().trim();
  if (tail.isNotEmpty) {
    cues.add(
      SubtitleCue(
        index: cueIndex,
        start: _seconds(cueStart),
        end: _seconds(audioSeconds == 0 ? cueStart + 1 : audioSeconds),
        text: tail,
      ),
    );
  }

  return cues.isEmpty
      ? [
          SubtitleCue(
            index: 1,
            start: Duration.zero,
            end: _seconds(audioSeconds == 0 ? 1 : audioSeconds),
            text: text.isEmpty ? '(empty)' : text,
          ),
        ]
      : cues;
}

String normalizeToken(String token) {
  var value = token
      .replaceAll('▁', ' ')
      .replaceAll('<blk>', '')
      .replaceAll('<blank>', '')
      .replaceAll('<s>', '')
      .replaceAll('</s>', '');
  if (value.startsWith('##')) {
    value = value.substring(2);
  }
  return value;
}

void appendToken(StringBuffer buffer, String piece) {
  final text = buffer.toString();
  final trimmedPiece = piece.trimLeft();
  final noLeadingSpace = piece == trimmedPiece;
  final punctuation = RegExp(r'^[,.;:!?，。！？、；：)]$').hasMatch(trimmedPiece);

  if (text.isEmpty || punctuation || noLeadingSpace) {
    buffer.write(trimmedPiece);
  } else {
    buffer.write(piece);
  }
}

String formatSrt(List<SubtitleCue> cues) {
  return cues
      .map(
        (cue) =>
            '${cue.index}\n${formatSrtTime(cue.start)} --> ${formatSrtTime(cue.end)}\n${cue.text}\n',
      )
      .join('\n');
}

String formatVtt(List<SubtitleCue> cues) {
  final body = cues
      .map(
        (cue) =>
            '${formatVttTime(cue.start)} --> ${formatVttTime(cue.end)}\n${cue.text}\n',
      )
      .join('\n');
  return 'WEBVTT\n\n$body';
}

String formatTokens(List<String> tokens, List<double> timestamps) {
  final lines = ['index\ttime_seconds\ttoken'];
  for (var i = 0; i < tokens.length; i++) {
    final time = i < timestamps.length ? timestamps[i].toStringAsFixed(3) : '';
    lines.add('$i\t$time\t${tokens[i]}');
  }
  return '${lines.join('\n')}\n';
}

String formatSrtTime(Duration value) {
  final hours = value.inHours.toString().padLeft(2, '0');
  final minutes = value.inMinutes.remainder(60).toString().padLeft(2, '0');
  final seconds = value.inSeconds.remainder(60).toString().padLeft(2, '0');
  final millis = value.inMilliseconds
      .remainder(1000)
      .toString()
      .padLeft(3, '0');
  return '$hours:$minutes:$seconds,$millis';
}

String formatVttTime(Duration value) {
  return formatSrtTime(value).replaceFirst(',', '.');
}

String _wordsText(List<TimedWord> words) {
  final buffer = StringBuffer();
  for (final word in words) {
    final text = word.text.trim();
    if (text.isEmpty) {
      continue;
    }
    final punctuation = RegExp(r'^[,.;:!?，。！？、；：)]$').hasMatch(text);
    if (punctuation) {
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

bool _isBoundary(String piece) {
  final text = piece.trim();
  return text.endsWith('.') ||
      text.endsWith('?') ||
      text.endsWith('!') ||
      text.endsWith('。') ||
      text.endsWith('？') ||
      text.endsWith('！');
}

double _safeCueEnd(double current, double next, double audioSeconds) {
  final proposed = next > current ? next : current + 0.8;
  if (audioSeconds <= 0) {
    return proposed;
  }
  return math.min(math.max(proposed, current + 0.1), audioSeconds);
}

double _safeWordEnd(double current, double next, double audioSeconds) {
  final proposed = next > current ? next : current + 0.01;
  if (audioSeconds <= 0) {
    return proposed;
  }
  return math.min(proposed, audioSeconds);
}

Duration _seconds(double seconds) {
  return Duration(milliseconds: (seconds * 1000).round());
}
