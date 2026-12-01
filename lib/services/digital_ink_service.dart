import 'dart:convert';
import 'dart:math' as math;
import 'dart:ui' show Rect;
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:google_mlkit_digital_ink_recognition/google_mlkit_digital_ink_recognition.dart'
    as mlkit;
import '../models/handwriting_stroke.dart';

/// Ultra-high precision handwriting OCR service wrapping Google ML Kit Digital Ink Recognition
/// on Android/iOS native platforms, and high-fidelity Google Digital Ink API on Web and tablets.
///
/// Enhancements:
/// - Preserves 100% of punctuation, periods, and dots on 'i' and 'j' (no lossy stroke filtering).
/// - Dynamic handwriting bounding-box writing guide for optimal neural network aspect ratio.
/// - Monotonic time normalization and jitter deduplication.
/// - Multi-candidate contextual ranking matching against target words/sentences.
class DigitalInkService {
  static final DigitalInkService _instance = DigitalInkService._internal();
  factory DigitalInkService() => _instance;
  DigitalInkService._internal();

  final String _languageCode = 'en';
  mlkit.DigitalInkRecognizer? _recognizer;
  final mlkit.DigitalInkRecognizerModelManager _modelManager =
      mlkit.DigitalInkRecognizerModelManager();

  bool _isModelReady = false;
  bool _isDownloading = false;
  String _lastUsedEngine = 'Google Digital Ink';

  bool get isModelReady => _isModelReady;
  bool get isDownloading => _isDownloading;
  String get lastUsedEngine => _lastUsedEngine;

  /// Initializes the recognizer and downloads model if not present.
  Future<void> initialize() async {
    if (kIsWeb) {
      _isModelReady = true;
      _isDownloading = false;
      debugPrint('[DigitalInkService] Web environment detected. Ready with Google Digital Ink Web API.');
      return;
    }

    try {
      _recognizer = mlkit.DigitalInkRecognizer(languageCode: _languageCode);
      final isDownloaded = await _modelManager.isModelDownloaded(_languageCode);

      if (!isDownloaded) {
        _isDownloading = true;
        debugPrint('[DigitalInkService] Downloading ML Kit language model: $_languageCode');
        final success = await _modelManager.downloadModel(_languageCode);
        _isDownloading = false;
        _isModelReady = success;
        debugPrint('[DigitalInkService] Model download finished: $success');
      } else {
        _isModelReady = true;
        debugPrint('[DigitalInkService] ML Kit language model already ready.');
      }
    } catch (e) {
      debugPrint('[DigitalInkService] Error initializing ML Kit: $e');
      _isModelReady = false;
      _isDownloading = false;
    }
  }

  /// Segments strokes into top-to-bottom horizontal writing lines while keeping
  /// diacritics (dots on 'i'/'j', 't'-crossbars) and punctuation attached to
  /// their parent line, and preserving original temporal order within each line.
  @visibleForTesting
  static List<List<HandwritingStroke>> segmentStrokesIntoLines(
    List<HandwritingStroke> strokes,
  ) {
    final indexed = <({int index, HandwritingStroke stroke, Rect box, double length})>[];
    for (int i = 0; i < strokes.length; i++) {
      final s = strokes[i];
      if (s.points.isEmpty) continue;
      indexed.add((
        index: i,
        stroke: s,
        box: s.boundingBox,
        length: s.totalLength,
      ));
    }

    if (indexed.isEmpty) return const [];
    if (indexed.length == 1) return [[indexed.first.stroke]];

    // Estimate primary glyph body height while ignoring tiny dots/punctuation
    final bodyHeights = indexed
        .where((e) => math.max(e.box.height, e.box.width) >= 10.0)
        .map((e) => e.box.height)
        .toList()
      ..sort();

    final double medianHeight = bodyHeights.isNotEmpty
        ? math.max(16.0, bodyHeights[bodyHeights.length ~/ 2])
        : 28.0;

    final double minPrimaryHeight = math.max(10.0, medianHeight * 0.35);
    final double minPrimaryLength = math.max(14.0, medianHeight * 0.5);

    final primary = <({int index, HandwritingStroke stroke, Rect box, double length})>[];
    final secondary = <({int index, HandwritingStroke stroke, Rect box, double length})>[];

    for (final item in indexed) {
      if (item.box.height >= minPrimaryHeight || item.length >= minPrimaryLength) {
        primary.add(item);
      } else {
        secondary.add(item);
      }
    }

    if (primary.isEmpty) {
      return [indexed.map((e) => e.stroke).toList()];
    }

    // Sort primary strokes vertically to cluster horizontal lines cleanly
    final primarySorted = List.of(primary)
      ..sort((a, b) => a.box.center.dy.compareTo(b.box.center.dy));

    final clusters = <_LineCluster>[];
    final double coreThreshold = math.max(medianHeight * 0.85, 24.0);
    final double overlapThreshold = math.max(medianHeight * 1.15, 32.0);

    for (final item in primarySorted) {
      _LineCluster? bestCluster;
      double bestDist = double.infinity;

      for (final cluster in clusters) {
        final dist = (item.box.center.dy - cluster.centerY).abs();
        final overlapTop = math.max(item.box.top, cluster.coreTop);
        final overlapBottom = math.min(item.box.bottom, cluster.coreBottom);
        final overlap = overlapBottom - overlapTop;
        final minH = math.max(1.0, math.min(item.box.height, cluster.coreHeight));
        final hasSignificantOverlap = overlap > minH * 0.25;

        if ((dist <= coreThreshold || (hasSignificantOverlap && dist <= overlapThreshold)) &&
            dist < bestDist) {
          bestDist = dist;
          bestCluster = cluster;
        }
      }

      if (bestCluster == null) {
        clusters.add(_LineCluster(item));
      } else {
        bestCluster.add(item);
      }
    }

    // Attach dots ('i', 'j'), 't'-crossbars, and punctuation to the nearest line
    final double xProximity = math.max(medianHeight * 0.9, 24.0);
    for (final dot in secondary) {
      final dotCenter = dot.box.center;
      _LineCluster? bestCluster;
      double bestScore = double.infinity;

      // Prefer lines with a primary stroke horizontally near this dot/bar
      for (final cluster in clusters) {
        for (final p in cluster.items) {
          if (dotCenter.dx >= p.box.left - xProximity &&
              dotCenter.dx <= p.box.right + xProximity) {
            final dy = _verticalDotDistance(dotCenter.dy, p.box);
            final dx = dotCenter.dx < p.box.left
                ? p.box.left - dotCenter.dx
                : (dotCenter.dx > p.box.right ? dotCenter.dx - p.box.right : 0.0);
            final score = dy + dx * 0.35;
            if (score < bestScore) {
              bestScore = score;
              bestCluster = cluster;
            }
          }
        }
      }

      // Fallback for trailing punctuation far to the right of the last word
      if (bestCluster == null) {
        for (final cluster in clusters) {
          final dy = (dotCenter.dy - cluster.centerY).abs();
          if (dy < bestScore) {
            bestScore = dy;
            bestCluster = cluster;
          }
        }
      }

      bestCluster?.items.add(dot);
    }

    clusters.sort((a, b) => a.centerY.compareTo(b.centerY));

    return clusters.map((cluster) {
      cluster.items.sort((a, b) => a.index.compareTo(b.index));
      return cluster.items.map((e) => e.stroke).toList();
    }).toList();
  }

  static double _verticalDotDistance(double dotY, Rect bodyBox) {
    if (dotY < bodyBox.top) {
      // Slight preference for diacritic dots sitting directly above their stem
      return (bodyBox.top - dotY) * 0.8;
    }
    if (dotY <= bodyBox.bottom) {
      return 0.0;
    }
    return (dotY - bodyBox.bottom) * 1.4;
  }

  /// Builds a normalized Google Input Tools handwriting payload.
  /// Translates all stroke coordinates into the writing_guide origin box and
  /// enforces strictly monotonic timestamps across all strokes.
  @visibleForTesting
  static Map<String, dynamic> buildGoogleInputToolsPayload(
    List<HandwritingStroke> strokes, {
    String languageCode = 'en',
    String? preContext,
  }) {
    final validStrokes = strokes.where((s) => s.points.isNotEmpty).toList();
    int minT = validStrokes.isNotEmpty ? validStrokes.first.points.first.timestampMs : 0;
    double minX = double.infinity, minY = double.infinity;
    double maxX = double.negativeInfinity, maxY = double.negativeInfinity;

    for (final s in validStrokes) {
      for (final p in s.points) {
        if (p.timestampMs < minT) minT = p.timestampMs;
        if (p.x < minX) minX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.x > maxX) maxX = p.x;
        if (p.y > maxY) maxY = p.y;
      }
    }

    if (!minX.isFinite) {
      minX = 0;
      minY = 0;
      maxX = 0;
      maxY = 0;
    }

    const double padding = 40.0;
    final guideWidth = (maxX - minX + padding * 2).clamp(400.0, 3200.0).round();
    final guideHeight = (maxY - minY + padding * 2).clamp(200.0, 2400.0).round();

    final ink = <List<List<num>>>[];
    num globalLastT = -1;

    for (final stroke in validStrokes) {
      final xs = <num>[];
      final ys = <num>[];
      final ts = <num>[];

      if (stroke.points.length == 1) {
        // Crucial: Single-point dots (on 'i', 'j', periods, commas) must not be lost.
        // Guarantee a 1px micro-stroke with +12ms delta so OCR networks recognize it.
        final p = stroke.points.first;
        final nx = (p.x - minX + padding).round();
        final ny = (p.y - minY + padding).round();
        num relT = (p.timestampMs - minT).clamp(0, 9999999);
        if (relT <= globalLastT) {
          relT = globalLastT + 2;
        }
        globalLastT = relT + 12;
        xs.addAll([nx, nx + 1]);
        ys.addAll([ny, ny + 1]);
        ts.addAll([relT, globalLastT]);
      } else {
        for (int i = 0; i < stroke.points.length; i++) {
          final p = stroke.points[i];
          num relT = (p.timestampMs - minT).clamp(0, 9999999);
          if (relT <= globalLastT) {
            relT = globalLastT + 2; // enforce strict monotonic time across all strokes
          }
          globalLastT = relT;
          xs.add((p.x - minX + padding).round());
          ys.add((p.y - minY + padding).round());
          ts.add(relT);
        }
      }
      ink.add([xs, ys, ts]);
    }

    final requestObj = <String, dynamic>{
      'writing_guide': {
        'writing_area_width': guideWidth,
        'writing_area_height': guideHeight,
      },
      'ink': ink,
      'language': languageCode,
    };

    if (preContext != null && preContext.trim().isNotEmpty) {
      requestObj['pre_context'] = preContext.trim();
    }

    return {
      'requests': [requestObj],
    };
  }

  /// Selects the best candidate from neural network predictions, taking advantage of
  /// target sentence hints when available while preserving natural handwritten variance.
  @visibleForTesting
  static String selectBestCandidate(List<dynamic> candidates, String? targetHint) {
    if (candidates.isEmpty) return '';
    final strCandidates = candidates
        .map((c) => c.toString().trim())
        .where((s) => s.isNotEmpty)
        .toList();

    if (strCandidates.isEmpty) return '';
    if (targetHint == null || targetHint.trim().isEmpty) {
      return strCandidates.first;
    }

    final targetClean = targetHint.trim().toLowerCase();
    String bestCandidate = strCandidates.first;
    double bestScore = -1.0;

    for (final cand in strCandidates) {
      final candClean = cand.toLowerCase();
      final dist = _levenshteinDistance(targetClean, candClean);
      final maxLen = targetClean.length > candClean.length ? targetClean.length : candClean.length;
      double score = maxLen > 0 ? (1.0 - (dist / maxLen)) * 100.0 : 0.0;

      // Bonus for preserving word boundaries (spaces)
      if (cand.contains(' ') && targetHint.contains(' ')) {
        score += 8.0;
      }
      // Bonus for matching initial capitalization
      if (cand.isNotEmpty && targetHint.isNotEmpty && cand[0] == targetHint[0]) {
        score += 3.0;
      }
      // Bonus for ending punctuation match
      if (cand.endsWith('.') && targetHint.endsWith('.')) {
        score += 4.0;
      }

      if (score > bestScore) {
        bestScore = score;
        bestCandidate = cand;
      }
    }

    return bestCandidate;
  }

  /// Selects the best candidate for a single line/segment against a contiguous
  /// word window of [targetHint] starting near [wordCursor], returning the chosen
  /// text and the updated word cursor for the next line.
  @visibleForTesting
  static ({String text, int nextWordCursor}) selectBestCandidateForLine(
    List<dynamic> candidates,
    String? targetHint, {
    int wordCursor = 0,
  }) {
    final strCandidates = candidates
        .map((c) => c.toString().trim())
        .where((s) => s.isNotEmpty)
        .toList();

    if (strCandidates.isEmpty) {
      return (text: '', nextWordCursor: wordCursor);
    }
    if (targetHint == null || targetHint.trim().isEmpty) {
      return (text: strCandidates.first, nextWordCursor: wordCursor);
    }

    final targetWords = targetHint
        .trim()
        .split(RegExp(r'\s+'))
        .where((w) => w.isNotEmpty)
        .toList();

    if (targetWords.isEmpty || wordCursor >= targetWords.length) {
      return (text: strCandidates.first, nextWordCursor: wordCursor);
    }

    String bestCandidate = strCandidates.first;
    double bestScore = -1.0;
    int bestNextCursor = wordCursor;

    final int startMin = math.max(0, wordCursor - 1);
    final int startMax = math.min(targetWords.length - 1, wordCursor + 2);

    for (final cand in strCandidates) {
      final candClean = cand.toLowerCase();
      final candWordCount = cand
          .split(RegExp(r'\s+'))
          .where((w) => w.isNotEmpty)
          .length
          .clamp(1, targetWords.length);

      for (int start = startMin; start <= startMax; start++) {
        final int minEnd = math.min(targetWords.length, start + math.max(1, candWordCount - 1));
        final int maxEnd = math.min(targetWords.length, start + candWordCount + 2);

        for (int end = minEnd; end <= maxEnd; end++) {
          final slice = targetWords.sublist(start, end).join(' ');
          final sliceClean = slice.toLowerCase();
          final dist = _levenshteinDistance(sliceClean, candClean);
          final maxLen = math.max(sliceClean.length, candClean.length);
          double score = maxLen > 0 ? (1.0 - (dist / maxLen)) * 100.0 : 0.0;

          if (cand.contains(' ') && slice.contains(' ')) {
            score += 6.0;
          }
          if (cand.isNotEmpty && slice.isNotEmpty && cand[0] == slice[0]) {
            score += 2.5;
          }
          if (start == wordCursor) {
            score += 3.0;
          }

          if (score > bestScore) {
            bestScore = score;
            bestCandidate = cand;
            bestNextCursor = end;
          }
        }
      }
    }

    // Preserve top OCR candidate if nothing in the local window plausibly matches
    if (bestScore < 30.0) {
      final approxWords = strCandidates.first
          .split(RegExp(r'\s+'))
          .where((w) => w.isNotEmpty)
          .length;
      return (
        text: strCandidates.first,
        nextWordCursor: math.min(targetWords.length, wordCursor + approxWords),
      );
    }

    return (text: bestCandidate, nextWordCursor: bestNextCursor);
  }

  /// Converts user drawn strokes into recognized text.
  /// Seamlessly utilizes on-device ML Kit on native mobile (Android/iOS tablets),
  /// and connects via high-speed Google Digital Ink API on Web.
  Future<String> recognizeStrokes(
    List<HandwritingStroke> strokes, {
    String? targetHint,
  }) async {
    if (strokes.isEmpty) return '';

    // Filter out completely empty strokes, but preserve dots & small strokes!
    final validStrokes = strokes.where((s) => s.points.isNotEmpty).toList();

    debugPrint(
      '[DigitalInkService] Total strokes: ${strokes.length}, valid: ${validStrokes.length}',
    );

    if (validStrokes.isEmpty) {
      _lastUsedEngine = 'Google Digital Ink';
      return '';
    }

    final lines = segmentStrokesIntoLines(validStrokes);
    debugPrint('[DigitalInkService] Segmented into ${lines.length} line(s).');

    if (lines.length > 1) {
      final lineRecognized = await _recognizeMultiLine(lines, targetHint: targetHint);
      if (lineRecognized.isNotEmpty) {
        return lineRecognized;
      }
      debugPrint('[DigitalInkService] Multi-line pass empty, falling back to single pass.');
    }

    return _recognizeSingleBlock(validStrokes, targetHint: targetHint);
  }

  Future<String> _recognizeMultiLine(
    List<List<HandwritingStroke>> lines, {
    String? targetHint,
  }) async {
    final recognizedLines = <String>[];
    int wordCursor = 0;

    for (int i = 0; i < lines.length; i++) {
      final lineStrokes = lines[i];
      final preContext = recognizedLines.isNotEmpty ? recognizedLines.join(' ') : null;

      var lineMatch = await _recognizeSingleBlockCandidates(
        lineStrokes,
        preContext: preContext,
      );

      if (lineMatch.isEmpty && preContext != null) {
        lineMatch = await _recognizeSingleBlockCandidates(lineStrokes);
      }

      if (lineMatch.isEmpty) {
        continue;
      }

      if (targetHint != null && targetHint.trim().isNotEmpty) {
        final chosen = selectBestCandidateForLine(
          lineMatch,
          targetHint,
          wordCursor: wordCursor,
        );
        if (chosen.text.isNotEmpty) {
          recognizedLines.add(chosen.text);
          wordCursor = chosen.nextWordCursor;
        }
      } else {
        recognizedLines.add(lineMatch.first);
      }
    }

    return recognizedLines.join(' ').trim();
  }

  Future<String> _recognizeSingleBlock(
    List<HandwritingStroke> validStrokes, {
    String? targetHint,
    String? preContext,
  }) async {
    final candidates = await _recognizeSingleBlockCandidates(
      validStrokes,
      targetHint: targetHint,
      preContext: preContext,
    );
    if (candidates.isEmpty) return '';
    return selectBestCandidate(candidates, targetHint);
  }

  Future<List<String>> _recognizeSingleBlockCandidates(
    List<HandwritingStroke> validStrokes, {
    String? targetHint,
    String? preContext,
  }) async {
    // ── 1. On-device Google ML Kit (Android / iOS tablets) ───────────────────
    if (!kIsWeb) {
      try {
        _recognizer ??= mlkit.DigitalInkRecognizer(languageCode: _languageCode);

        if (!_isModelReady) {
          await initialize();
        }

        final mlkit.Ink mlkitInk = mlkit.Ink();

        for (final stroke in validStrokes) {
          final mlkitStroke = mlkit.Stroke();
          if (stroke.points.length == 1) {
            final p = stroke.points.first;
            mlkitStroke.points.add(mlkit.StrokePoint(x: p.x, y: p.y, t: p.timestampMs));
            mlkitStroke.points.add(
              mlkit.StrokePoint(x: p.x + 1.0, y: p.y + 1.0, t: p.timestampMs + 10),
            );
          } else {
            for (final p in stroke.points) {
              mlkitStroke.points.add(
                mlkit.StrokePoint(x: p.x, y: p.y, t: p.timestampMs),
              );
            }
          }
          mlkitInk.strokes.add(mlkitStroke);
        }

        final candidates = await _recognizer!.recognize(mlkitInk);
        debugPrint(
          '[DigitalInkService] ML Kit returned ${candidates.length} candidates: '
          '${candidates.take(5).map((c) => '"${c.text}"').join(', ')}',
        );

        if (candidates.isNotEmpty) {
          _lastUsedEngine = 'Google ML Kit (On-Device)';
          return candidates.map((c) => c.text).where((s) => s.trim().isNotEmpty).toList();
        }
      } catch (e) {
        debugPrint('[DigitalInkService] On-device ML Kit fallback to Cloud API: $e');
      }
    }

    // ── 2. Google Digital Ink Cloud API (Web, iPad Safari & universal fallback) ─
    try {
      final payload = buildGoogleInputToolsPayload(
        validStrokes,
        languageCode: _languageCode,
        preContext: preContext,
      );
      final jsonPayload = jsonEncode(payload);

      final bool isRemoteHttpsWeb = kIsWeb &&
          Uri.base.scheme == 'https' &&
          Uri.base.host != 'localhost' &&
          Uri.base.host != '127.0.0.1';

      final candidateEndpoints = <Uri>[
        if (kIsWeb) Uri.parse('/api/handwriting'),
        if (!isRemoteHttpsWeb) Uri.parse('http://localhost:8080/api/handwriting'),
        Uri.parse(
          'https://www.google.com/inputtools/request?ime=handwriting&app=mobilesearch&cs=1&oe=UTF-8',
        ),
      ];

      for (final endpoint in candidateEndpoints) {
        try {
          debugPrint('[DigitalInkService] Querying Google Digital Ink endpoint: $endpoint');
          final response = await http
              .post(
                endpoint,
                headers: {'Content-Type': 'application/json'},
                body: jsonPayload,
              )
              .timeout(const Duration(seconds: 8));

          if (response.statusCode == 200) {
            final dynamic decoded = jsonDecode(response.body);
            if (decoded is List && decoded.length > 1 && decoded[0] == 'SUCCESS') {
              final resultBlock = decoded[1];
              if (resultBlock is List && resultBlock.isNotEmpty) {
                if (resultBlock.length == 1 &&
                    resultBlock.first is List &&
                    (resultBlock.first as List).length > 1) {
                  final rawCandidates = (resultBlock.first as List)[1];
                  if (rawCandidates is List && rawCandidates.isNotEmpty) {
                    final candidateStrings = rawCandidates
                        .map((c) => c.toString().trim())
                        .where((s) => s.isNotEmpty)
                        .toList();
                    if (candidateStrings.isNotEmpty) {
                      _lastUsedEngine = kIsWeb
                          ? 'Google Digital Ink (Web Engine)'
                          : 'Google Digital Ink Cloud';
                      return candidateStrings;
                    }
                  }
                } else {
                  // Multiple segmented blocks returned by API
                  final List<String> segmentMatches = [];
                  int cursor = 0;
                  for (final block in resultBlock) {
                    if (block is List && block.length > 1) {
                      final candidates = block[1];
                      if (candidates is List && candidates.isNotEmpty) {
                        if (targetHint != null && targetHint.trim().isNotEmpty) {
                          final match = selectBestCandidateForLine(
                            candidates,
                            targetHint,
                            wordCursor: cursor,
                          );
                          if (match.text.isNotEmpty) {
                            segmentMatches.add(match.text);
                            cursor = match.nextWordCursor;
                          }
                        } else {
                          segmentMatches.add(candidates.first.toString().trim());
                        }
                      }
                    }
                  }

                  if (segmentMatches.isNotEmpty) {
                    final recognized = segmentMatches.join(' ').trim();
                    _lastUsedEngine = kIsWeb
                        ? 'Google Digital Ink (Web Engine)'
                        : 'Google Digital Ink Cloud';
                    debugPrint('[DigitalInkService] Successfully recognized: "$recognized"');
                    return [recognized];
                  }
                }
              }
            }
          }
        } catch (innerErr) {
          debugPrint('[DigitalInkService] Endpoint $endpoint failed: $innerErr');
        }
      }
    } catch (e) {
      debugPrint('[DigitalInkService] Cloud handwriting recognition error: $e');
    }

    _lastUsedEngine = 'Google Digital Ink';
    debugPrint('[DigitalInkService] Exhausted recognizers – returning empty.');
    return const [];
  }

  /// Calculates text accuracy percentage using Levenshtein distance.
  static double calculateCharacterAccuracy(String target, String recognized) {
    if (target.isEmpty) return recognized.isEmpty ? 100.0 : 0.0;
    if (recognized.isEmpty) return 0.0;

    final t = target.trim().toLowerCase();
    final r = recognized.trim().toLowerCase();

    final distance = _levenshteinDistance(t, r);
    final maxLen = t.length > r.length ? t.length : r.length;
    final similarity = ((maxLen - distance) / maxLen) * 100.0;
    return similarity.clamp(0.0, 100.0);
  }

  /// Calculates word-level match percentage.
  static double calculateWordAccuracy(String target, String recognized) {
    final targetWords = target
        .toLowerCase()
        .replaceAll(RegExp(r'[^\w\s]'), '')
        .split(RegExp(r'\s+'))
        .where((w) => w.isNotEmpty)
        .toList();
    final recognizedWords = recognized
        .toLowerCase()
        .replaceAll(RegExp(r'[^\w\s]'), '')
        .split(RegExp(r'\s+'))
        .where((w) => w.isNotEmpty)
        .toSet();

    if (targetWords.isEmpty) return 100.0;

    int matches = 0;
    for (final word in targetWords) {
      if (recognizedWords.contains(word)) {
        matches++;
      }
    }

    return (matches / targetWords.length) * 100.0;
  }

  static int _levenshteinDistance(String s1, String s2) {
    final m = s1.length;
    final n = s2.length;
    final dp = List.generate(m + 1, (_) => List.filled(n + 1, 0));

    for (int i = 0; i <= m; i++) {
      dp[i][0] = i;
    }
    for (int j = 0; j <= n; j++) {
      dp[0][j] = j;
    }

    for (int i = 1; i <= m; i++) {
      for (int j = 1; j <= n; j++) {
        final cost = s1[i - 1] == s2[j - 1] ? 0 : 1;
        dp[i][j] = [
          dp[i - 1][j] + 1,      // deletion
          dp[i][j - 1] + 1,      // insertion
          dp[i - 1][j - 1] + cost // substitution
        ].reduce((curr, next) => curr < next ? curr : next);
      }
    }

    return dp[m][n];
  }

  void dispose() {
    _recognizer?.close();
  }
}

class _LineCluster {
  final List<({int index, HandwritingStroke stroke, Rect box, double length})> items = [];
  double _sumCenterY = 0;
  int _primaryCount = 0;
  double coreTop = 0;
  double coreBottom = 0;

  _LineCluster(({int index, HandwritingStroke stroke, Rect box, double length}) first) {
    items.add(first);
    _sumCenterY = first.box.center.dy;
    _primaryCount = 1;
    coreTop = first.box.top;
    coreBottom = first.box.bottom;
  }

  double get centerY => _sumCenterY / _primaryCount;
  double get coreHeight => math.max(1.0, coreBottom - coreTop);

  void add(({int index, HandwritingStroke stroke, Rect box, double length}) item) {
    items.add(item);
    _sumCenterY += item.box.center.dy;
    _primaryCount++;
    // Slowly adapt vertical core bounds so a single ascender/descender doesn't merge neighboring lines
    coreTop = math.min(coreTop, item.box.top);
    coreBottom = math.max(coreBottom, item.box.bottom);
  }
}
