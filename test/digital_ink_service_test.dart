import 'package:flutter_test/flutter_test.dart';
import 'package:stylus_handwriting_evaluator/models/handwriting_stroke.dart';
import 'package:stylus_handwriting_evaluator/models/stroke_point.dart';
import 'package:stylus_handwriting_evaluator/services/digital_ink_service.dart';

HandwritingStroke _stroke(List<(double, double)> coords, {int startMs = 1000, int stepMs = 10}) {
  return HandwritingStroke(
    points: [
      for (int i = 0; i < coords.length; i++)
        StrokePoint(
          x: coords[i].$1,
          y: coords[i].$2,
          timestampMs: startMs + i * stepMs,
        ),
    ],
  );
}

void main() {
  group('DigitalInkService multi-line segmentation & payload normalization', () {
    test('Segments 3-line sentence into 3 ordered lines keeping i-dots and periods on their parent line', () {
      // Line 1 (y ~ 50..90): "We like to read good"
      final l1We = _stroke([(80, 50), (90, 90), (100, 65), (110, 90), (120, 50)], startMs: 1000);
      final l1LikeStem = _stroke([(150, 50), (150, 90)], startMs: 1200);
      final l1LikeDot = _stroke([(165.6, 44.6)], startMs: 1300); // fractional single-point i-dot
      final l1GoodDescender = _stroke([(550, 65), (550, 108)], startMs: 1600);

      // Line 2 (y ~ 145..185): "books an write with" with i-dots sitting slightly above line 2
      final l2Books = _stroke([(80, 145), (80, 185), (105, 185), (105, 165)], startMs: 2000);
      final l2Write = _stroke([(420, 155), (430, 185), (440, 165), (450, 185)], startMs: 2400);
      // High circular i-dot above 'write' (y = 126..132, closer to line 2 top than line 1 bottom)
      final l2WriteDot = _stroke([(465, 126), (470, 129), (465, 132), (460, 129)], startMs: 2600);
      final l2TBar = _stroke([(475, 160), (495, 160)], startMs: 2700);

      // Line 3 (y ~ 240..285): "neat ink."
      final l3Neat = _stroke([(120, 250), (120, 285), (140, 255), (140, 285)], startMs: 3200);
      final l3InkDot = _stroke([(220, 232)], startMs: 3500);
      final l3Ink = _stroke([(220, 250), (220, 285)], startMs: 3600);
      final l3Period = _stroke([(285, 284)], startMs: 3800);

      final lines = DigitalInkService.segmentStrokesIntoLines([
        l1We,
        l1LikeStem,
        l1LikeDot,
        l1GoodDescender,
        l2Books,
        l2Write,
        l2WriteDot,
        l2TBar,
        l3Neat,
        l3InkDot,
        l3Ink,
        l3Period,
      ]);

      expect(lines.length, equals(3));
      expect(lines[0], equals([l1We, l1LikeStem, l1LikeDot, l1GoodDescender]));
      expect(lines[1], equals([l2Books, l2Write, l2WriteDot, l2TBar]));
      expect(lines[2], equals([l3Neat, l3InkDot, l3Ink, l3Period]));
    });

    test('Normalizes coordinates inside writing_guide, preserves dots, and enforces global monotonic timestamps', () {
      // Strokes far from origin with identical millisecond timestamps
      final s1 = _stroke([(320.2, 260.4), (350.8, 300.1), (380.3, 265.9)], startMs: 5000, stepMs: 0);
      final sDot = _stroke([(400.6, 255.7)], startMs: 5000, stepMs: 0);
      final s2 = _stroke([(420.0, 265.0), (450.0, 305.0)], startMs: 5000, stepMs: 0);

      final payload = DigitalInkService.buildGoogleInputToolsPayload(
        [s1, sDot, s2],
        preContext: 'We like to read good',
      );

      final req = (payload['requests'] as List).first as Map<String, dynamic>;
      final guide = req['writing_guide'] as Map<String, dynamic>;
      final int guideW = guide['writing_area_width'] as int;
      final int guideH = guide['writing_area_height'] as int;
      expect(req['pre_context'], equals('We like to read good'));

      final ink = req['ink'] as List;
      expect(ink.length, equals(3));

      // All normalized coordinates must sit inside [0, guideW] x [0, guideH]
      // and timestamps must be strictly increasing across ALL strokes
      num prevT = -1;
      for (final rawStroke in ink) {
        final stroke = rawStroke as List;
        final xs = stroke[0] as List;
        final ys = stroke[1] as List;
        final ts = stroke[2] as List;
        expect(xs.length, greaterThanOrEqualTo(2));
        for (int i = 0; i < xs.length; i++) {
          expect((xs[i] as num) >= 0 && (xs[i] as num) <= guideW, isTrue);
          expect((ys[i] as num) >= 0 && (ys[i] as num) <= guideH, isTrue);
          expect((ts[i] as num) > prevT, isTrue);
          prevT = ts[i] as num;
        }
      }

      // Single-point dot must have non-zero spatial delta
      final dotXs = (ink[1] as List)[0] as List;
      final dotYs = (ink[1] as List)[1] as List;
      expect(dotXs[1], isNot(equals(dotXs[0])));
      expect(dotYs[1], isNot(equals(dotYs[0])));
    });

    test('selectBestCandidateForLine aligns sequential lines against targetHint word windows', () {
      const target = 'We like to read good books and write with neat ink.';

      final line1 = DigitalInkService.selectBestCandidateForLine(
        ['We like to read 5000', 'We like to read good', 'We wke to read good'],
        target,
        wordCursor: 0,
      );
      expect(line1.text, equals('We like to read good'));
      expect(line1.nextWordCursor, equals(5));

      final line2 = DigitalInkService.selectBestCandidateForLine(
        ['books and write with', 'bucks and write with'],
        target,
        wordCursor: line1.nextWordCursor,
      );
      expect(line2.text, equals('books and write with'));
      expect(line2.nextWordCursor, equals(9));

      final line3 = DigitalInkService.selectBestCandidateForLine(
        ['heat ink', 'neat ink', 'nect ink'],
        target,
        wordCursor: line2.nextWordCursor,
      );
      expect(line3.text, equals('neat ink'));
      expect(line3.nextWordCursor, equals(11));

      // Preserves actual mismatched OCR when handwriting does not match target
      final mismatched = DigitalInkService.selectBestCandidateForLine(
        ['completely wrong words', 'completely wrong word'],
        target,
        wordCursor: 0,
      );
      expect(mismatched.text, equals('completely wrong words'));
    });
  });
}
