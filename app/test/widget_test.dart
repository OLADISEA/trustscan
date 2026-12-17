import 'package:flutter_test/flutter_test.dart';
import 'package:trustscan/main.dart';

void main() {
  testWidgets('shows the research-demo notice', (tester) async {
    await tester.pumpWidget(const TrustScanApp());
    expect(find.text('Research demo. Not for medical use.'), findsOneWidget);
  });
}
