import 'dart:io';

import 'package:flutter/material.dart';

import 'services/parakeet_asr_service.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const BenchmarkApp());
}

class BenchmarkApp extends StatelessWidget {
  const BenchmarkApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: Platform.isAndroid
          ? 'Parakeet TDT MediaTek CPU 测试'
          : 'INT4 字幕性能测试',
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF087F68),
          surface: const Color(0xFFF8FAF7),
        ),
        scaffoldBackgroundColor: const Color(0xFFF3F7F3),
        useMaterial3: true,
      ),
      home: const BenchmarkPage(),
    );
  }
}

class BenchmarkPage extends StatefulWidget {
  const BenchmarkPage({super.key});

  @override
  State<BenchmarkPage> createState() => _BenchmarkPageState();
}

class _BenchmarkPageState extends State<BenchmarkPage> {
  static const _audioAsset = 'assets/benchmark/input_16k_mono.wav';
  static const _referenceAsset = 'assets/benchmark/pua0_reference.txt';

  final _service = ParakeetAsrService();
  ParakeetBenchmarkResult? _result;
  MemoryPressureSample? _memory;
  ParakeetExtractionProgress? _progress;
  String? _error;
  var _running = false;
  var _preparing = Platform.isAndroid;
  var _prepared = !Platform.isAndroid;

  @override
  void initState() {
    super.initState();
    if (Platform.isAndroid) {
      _prepareBenchmark();
    }
  }

  Future<void> _prepareBenchmark() async {
    if (mounted) {
      setState(() {
        _preparing = true;
        _prepared = false;
        _error = null;
      });
    }
    try {
      await _service.prepareBenchmarkAssets(assetPath: _audioAsset);
      if (mounted) setState(() => _prepared = true);
    } catch (error, stackTrace) {
      debugPrintStack(label: '$error', stackTrace: stackTrace);
      if (mounted) setState(() => _error = error.toString());
    } finally {
      if (mounted) setState(() => _preparing = false);
    }
  }

  Future<void> _runBenchmark() async {
    if (_running) return;
    setState(() {
      _running = true;
      _result = null;
      _memory = null;
      _progress = null;
      _error = null;
    });

    try {
      final result = await _service.runWaveAssetBenchmark(
        assetPath: _audioAsset,
        referenceAssetPath: _referenceAsset,
        onMemoryPressure: (sample) {
          if (mounted) setState(() => _memory = sample);
        },
        onProgress: (progress) {
          if (mounted) setState(() => _progress = progress);
        },
      );
      if (mounted) setState(() => _result = result);
    } catch (error, stackTrace) {
      debugPrintStack(label: '$error', stackTrace: stackTrace);
      if (mounted) setState(() => _error = error.toString());
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final result = _result;
    final progress = _progress;
    final transcript =
        result?.text ??
        progress?.text ??
        (Platform.isAndroid
            ? '完整测试音频：input_16k_mono.wav\n'
                  '时长：689.284 秒 · 35 个 20 秒窗口\n\n'
                  '点击下方按钮后，将运行 Parakeet TDT 0.6B；'
                  '每个完整窗口完成后立即上屏。'
            : '运行后在这里增量显示识别结果。');
    final fraction =
        progress == null || progress.audioDuration.inMilliseconds == 0
        ? null
        : progress.decodedDuration.inMilliseconds /
              progress.audioDuration.inMilliseconds;

    return Scaffold(
      appBar: AppBar(
        title: Text(
          Platform.isAndroid ? 'Parakeet TDT MediaTek CPU 测试' : 'INT4 字幕性能测试',
        ),
      ),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            _InfoCard(
              icon: Icons.memory,
              title: Platform.isAndroid
                  ? 'Parakeet TDT 0.6B · Q4_K / CPU_REPACK'
                  : 'Moonshine Tiny 27M · INT4 Q4_K',
              subtitle: Platform.isAndroid
                  ? '4×ARM 大核 · 固定 20s + 2s · TDT 原生时间戳 · 逐窗上屏'
                  : '固定音频 input_16k_mono.wav · 20s 主窗口 + 2s 左重叠',
            ),
            const SizedBox(height: 14),
            Container(
              constraints: const BoxConstraints(minHeight: 150),
              padding: const EdgeInsets.all(18),
              decoration: BoxDecoration(
                color: const Color(0xFF14201C),
                borderRadius: BorderRadius.circular(14),
              ),
              child: SelectableText(
                transcript,
                style: const TextStyle(
                  color: Color(0xE6FFFFFF),
                  fontSize: 17,
                  height: 1.45,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ),
            const SizedBox(height: 12),
            if (_running) ...[
              LinearProgressIndicator(
                value: fraction?.clamp(0.0, 1.0).toDouble(),
              ),
              const SizedBox(height: 8),
              Text(
                progress == null
                    ? Platform.isAndroid
                          ? '正在加载并重排 Parakeet Q4 权重...'
                          : '正在初始化模型...'
                    : '已处理 ${_duration(progress.decodedDuration)} / ${_duration(progress.audioDuration)}',
              ),
            ] else
              Text(
                _error ??
                    (_preparing
                        ? Platform.isAndroid
                              ? '正在准备 378.55 MiB Parakeet 模型与固定测试音频。'
                              : '正在准备模型与测试音频，完成后即可开始。'
                        : result == null
                        ? Platform.isAndroid
                              ? '点击下方按钮，亲自运行完整音频端到端测试。'
                              : '点击下方按钮开始固定样本测试。'
                        : '测试完成，原始字幕和最终上屏文件已保存。'),
                style: TextStyle(
                  color: _error == null
                      ? Theme.of(context).colorScheme.onSurfaceVariant
                      : Theme.of(context).colorScheme.error,
                ),
              ),
            if (_memory != null) ...[
              const SizedBox(height: 6),
              Text(
                '当前 RSS ${_bytes(_memory!.currentRssBytes)} · 历史 MaxRSS ${_bytes(_memory!.maxRssBytes)}',
              ),
            ],
            if (result != null) ...[
              const SizedBox(height: 16),
              _Metrics(result: result),
              const SizedBox(height: 16),
              _OutputFiles(result: result),
            ],
            const SizedBox(height: 20),
            FilledButton.icon(
              onPressed: _running || _preparing
                  ? null
                  : _prepared
                  ? _runBenchmark
                  : _prepareBenchmark,
              icon: const Icon(Icons.closed_caption),
              label: Text(
                Platform.isAndroid
                    ? (_preparing
                          ? '正在准备...'
                          : _running
                          ? '完整音频识别中...'
                          : _prepared
                          ? '开始完整 689 秒测试'
                          : '重新准备引擎')
                    : (_running ? '提取中...' : '开始提取'),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _Metrics extends StatelessWidget {
  const _Metrics({required this.result});

  final ParakeetBenchmarkResult result;

  @override
  Widget build(BuildContext context) {
    final values = <(String, String)>[
      ('音频时长', _duration(result.audioDuration)),
      ('总推理时间', _precise(result.inferenceDuration)),
      ('总提取时间', _precise(result.extractionDuration)),
      (
        '首段出现',
        result.firstSegmentLatency == null
            ? '—'
            : _precise(result.firstSegmentLatency!),
      ),
      (
        '窗口平均间隔',
        result.averageWindowInterval == null
            ? '—'
            : _precise(result.averageWindowInterval!),
      ),
      (
        'WER',
        result.wordErrorRate == null
            ? '—'
            : '${(result.wordErrorRate! * 100).toStringAsFixed(2)}%',
      ),
      (
        '实时速度',
        result.realtimeFactor == 0
            ? '—'
            : '${(1 / result.realtimeFactor).toStringAsFixed(2)}×',
      ),
      ('提取词数', '${result.words.length}'),
      (
        '峰值 RSS',
        _bytes(result.memoryPressure.peakCurrentRss?.currentRssBytes ?? 0),
      ),
      ('RSS 增量', _bytes(result.memoryPressure.peakIncreaseBytes)),
      ('采样平均 RSS', _bytes(result.memoryPressure.averageCurrentRssBytes)),
      if (result.decodeThreadCount > 0)
        ('推理线程数', '${result.decodeThreadCount}'),
      if (result.cpuCountUsed > 0)
        ('CPU 使用数', '${result.cpuCountUsed} / ${result.logicalProcessorCount}')
      else
        ('CPU 回退', '禁止'),
      ('计算后端', result.computeProvider),
    ];

    return Card(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('性能数据', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 12),
            Wrap(
              spacing: 10,
              runSpacing: 10,
              children: [
                for (final value in values)
                  _MetricChip(label: value.$1, value: value.$2),
              ],
            ),
            const SizedBox(height: 12),
            Text(
              '${result.platform} · ${result.deviceName}\n'
              '${result.modelName} · ${result.modelQuantization} · ${_bytes(result.modelSizeBytes)}',
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}

class _OutputFiles extends StatelessWidget {
  const _OutputFiles({required this.result});

  final ParakeetBenchmarkResult result;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: EdgeInsets.zero,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('已保存文件', style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 10),
            const Text('1. 字幕原始文件'),
            SelectableText(
              result.rawAsrPath,
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 10),
            const Text('2. 最终上屏文件'),
            SelectableText(
              result.screenPath,
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }
}

class _InfoCard extends StatelessWidget {
  const _InfoCard({
    required this.icon,
    required this.title,
    required this.subtitle,
  });

  final IconData icon;
  final String title;
  final String subtitle;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: EdgeInsets.zero,
      color: Theme.of(context).colorScheme.primaryContainer,
      child: ListTile(
        leading: Icon(icon),
        title: Text(title, style: const TextStyle(fontWeight: FontWeight.w700)),
        subtitle: Text(subtitle),
      ),
    );
  }
}

class _MetricChip extends StatelessWidget {
  const _MetricChip({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 13, vertical: 10),
      decoration: BoxDecoration(
        border: Border.all(color: Theme.of(context).colorScheme.outlineVariant),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Text(
        '$label  $value',
        style: const TextStyle(fontWeight: FontWeight.w600),
      ),
    );
  }
}

String _duration(Duration value) {
  final minutes = value.inMinutes;
  final seconds = value.inSeconds.remainder(60).toString().padLeft(2, '0');
  return '$minutes:$seconds';
}

String _precise(Duration value) =>
    '${(value.inMilliseconds / 1000).toStringAsFixed(2)}s';

String _bytes(int value) => '${(value / (1 << 20)).toStringAsFixed(1)} MB';
