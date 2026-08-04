import 'package:flutter_test/flutter_test.dart';
import 'package:parakeet_int4_benchmark/main.dart';

void main() {
  testWidgets('shows the fixed INT4 benchmark entry', (tester) async {
    await tester.pumpWidget(const BenchmarkApp());

    expect(find.text('INT4 字幕性能测试'), findsWidgets);
    expect(find.text('开始提取'), findsOneWidget);
    expect(find.textContaining('20s 主窗口 + 2s 左重叠'), findsOneWidget);
  });
}
