// TrustScan: on-device chest X-ray classifier that says "I'm not sure" when it should.
// Research demo only. Not a medical device.
//
// Needs two files from the Colab notebook's outputs/ folder, copied into app/assets/:
//   trustscan.tflite   and   trust_config.json

import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

void main() => runApp(const TrustScanApp());

class TrustScanApp extends StatelessWidget {
  const TrustScanApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'TrustScan',
      theme: ThemeData(colorSchemeSeed: Colors.teal, useMaterial3: true),
      home: const ScanPage(),
    );
  }
}

/// Settings exported by the notebook, so the phone uses the same threshold.
class TrustConfig {
  final int inputSize;
  final List<String> classNames;
  final double threshold;

  TrustConfig(this.inputSize, this.classNames, this.threshold);

  factory TrustConfig.fromJson(Map<String, dynamic> j) => TrustConfig(
        (j['input_size'] as num).toInt(),
        (j['class_names'] as List).cast<String>(),
        (j['threshold'] as num).toDouble(),
      );
}

class ScanResult {
  final List<double> probs; // already calibrated inside the model
  final int predicted;
  final double confidence;
  final bool answered; // false = "not confident, refer"
  final Uint8List xrayPng;
  final Uint8List heatmapPng;
  final int millis;

  ScanResult(this.probs, this.predicted, this.confidence, this.answered,
      this.xrayPng, this.heatmapPng, this.millis);
}

class ScanPage extends StatefulWidget {
  const ScanPage({super.key});

  @override
  State<ScanPage> createState() => _ScanPageState();
}

class _ScanPageState extends State<ScanPage> {
  Interpreter? _interpreter;
  TrustConfig? _config;
  ScanResult? _result;
  String? _error;
  bool _busy = false;
  bool _showHeatmap = true;

  @override
  void initState() {
    super.initState();
    _load();
  }

  Future<void> _load() async {
    try {
      final cfg = jsonDecode(await rootBundle.loadString('assets/trust_config.json'));
      _config = TrustConfig.fromJson(cfg as Map<String, dynamic>);
      _interpreter = await Interpreter.fromAsset('assets/trustscan.tflite');
      setState(() {});
    } catch (e) {
      setState(() => _error =
          'Could not load the model. Copy trustscan.tflite and trust_config.json '
          'from the notebook outputs into app/assets/.\n\n$e');
    }
  }

  Future<void> _pickAndScan(ImageSource source) async {
    final picked = await ImagePicker().pickImage(source: source);
    if (picked == null) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final result = _scan(await picked.readAsBytes());
      setState(() => _result = result);
    } catch (e) {
      setState(() => _error = 'Scan failed: $e');
    } finally {
      setState(() => _busy = false);
    }
  }

  ScanResult _scan(Uint8List bytes) {
    final cfg = _config!;
    final interp = _interpreter!;
    final s = cfg.inputSize;
    final watch = Stopwatch()..start();

    // 1. Decode, centre-crop to a square, resize, and make it greyscale
    //    (the training images are greyscale copied into 3 channels, pixels 0-255).
    final decoded = img.decodeImage(bytes);
    if (decoded == null) throw Exception('not an image file');
    final square = img.copyResizeCropSquare(decoded, size: s);
    final grey = img.grayscale(square);

    final input = [
      List.generate(s, (y) => List.generate(s, (x) {
            final v = grey.getPixel(x, y).r.toDouble();
            return [v, v, v];
          }))
    ];

    // 2. Find which output is which: probs has shape [1, 2], cam has shape [1, h, w, 2].
    final outTensors = interp.getOutputTensors();
    final probsIdx = outTensors.indexWhere((t) => t.shape.length == 2);
    final camIdx = outTensors.indexWhere((t) => t.shape.length == 4);
    final camShape = outTensors[camIdx].shape;
    final h = camShape[1], w = camShape[2], k = camShape[3];

    final probsOut = [List.filled(k, 0.0)];
    final camOut = [
      List.generate(h, (_) => List.generate(w, (_) => List.filled(k, 0.0)))
    ];
    interp.runForMultipleInputs([input], {probsIdx: probsOut, camIdx: camOut});
    watch.stop();

    // 3. Trust decision: answer only if calibrated confidence clears the threshold.
    final probs = probsOut[0];
    var predicted = 0;
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > probs[predicted]) predicted = i;
    }
    final confidence = probs[predicted];
    final answered = confidence >= cfg.threshold;

    // 4. Heatmap for the predicted class, normalised to 0-1, drawn in red.
    var maxV = 1e-8;
    for (final row in camOut[0]) {
      for (final cell in row) {
        maxV = math.max(maxV, cell[predicted]);
      }
    }
    final small = img.Image(width: w, height: h, numChannels: 4);
    for (var y = 0; y < h; y++) {
      for (var x = 0; x < w; x++) {
        final v = camOut[0][y][x][predicted] / maxV;
        small.setPixelRgba(x, y, 255, (80 * (1 - v)).round(), 0, (170 * v).round());
      }
    }
    final heat = img.copyResize(small,
        width: s, height: s, interpolation: img.Interpolation.linear);

    return ScanResult(probs, predicted, confidence, answered,
        img.encodePng(grey), img.encodePng(heat), watch.elapsedMilliseconds);
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final ready = _interpreter != null && _config != null && !_busy;
    return Scaffold(
      appBar: AppBar(title: const Text('TrustScan')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          const Text(
            'Research demo. Not for medical use.',
            style: TextStyle(fontStyle: FontStyle.italic),
          ),
          const SizedBox(height: 12),
          if (_error != null)
            Text(_error!, style: const TextStyle(color: Colors.red)),
          if (_busy) const Center(child: CircularProgressIndicator()),
          if (_result != null) _resultView(_result!),
        ],
      ),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(12),
          child: Row(
            children: [
              Expanded(
                child: FilledButton.icon(
                  onPressed: ready ? () => _pickAndScan(ImageSource.gallery) : null,
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Choose X-ray'),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: ready ? () => _pickAndScan(ImageSource.camera) : null,
                  icon: const Icon(Icons.camera_alt),
                  label: const Text('Camera'),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _resultView(ScanResult r) {
    final cfg = _config!;
    final label = cfg.classNames[r.predicted];
    final pct = (r.confidence * 100).toStringAsFixed(1);
    final card = r.answered
        ? Card(
            color: Colors.teal.shade50,
            child: ListTile(
              leading: const Icon(Icons.check_circle, color: Colors.teal),
              title: Text('$label ($pct% confident)'),
              subtitle: Text('Above the ${(cfg.threshold * 100).toStringAsFixed(1)}% '
                  'confidence threshold. Ran on this phone in ${r.millis} ms.'),
            ),
          )
        : Card(
            color: Colors.amber.shade50,
            child: ListTile(
              leading: const Icon(Icons.help, color: Colors.orange),
              title: const Text('Not confident: refer to a clinician'),
              subtitle: Text('Best guess $label at $pct%, below the '
                  '${(cfg.threshold * 100).toStringAsFixed(1)}% threshold, '
                  'so TrustScan does not give an answer.'),
            ),
          );

    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        card,
        const SizedBox(height: 12),
        AspectRatio(
          aspectRatio: 1,
          child: Stack(fit: StackFit.expand, children: [
            Image.memory(r.xrayPng, fit: BoxFit.cover, gaplessPlayback: true),
            if (_showHeatmap)
              Image.memory(r.heatmapPng, fit: BoxFit.cover, gaplessPlayback: true),
          ]),
        ),
        SwitchListTile(
          title: const Text('Show heatmap'),
          subtitle: const Text('Red = regions that pushed the model to its answer'),
          value: _showHeatmap,
          onChanged: (v) => setState(() => _showHeatmap = v),
        ),
        for (var i = 0; i < r.probs.length; i++)
          Text('${cfg.classNames[i]}: ${(r.probs[i] * 100).toStringAsFixed(1)}%'),
      ],
    );
  }
}
