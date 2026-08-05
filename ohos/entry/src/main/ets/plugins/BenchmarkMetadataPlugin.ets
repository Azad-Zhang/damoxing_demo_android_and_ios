import common from '@ohos.app.ability.common';
import deviceInfo from '@ohos.deviceInfo';
import { mindSporeLite } from '@kit.MindSporeLiteKit';
import {
  FlutterPlugin,
  FlutterPluginBinding,
  MethodCall,
  MethodCallHandler,
  MethodChannel,
  MethodResult,
} from '@ohos/flutter_ohos';

interface NNRTDeviceMetadata {
  id: string;
  name: string;
  type: number;
  typeName: string;
}

interface NNRTDecoderProbeResult {
  acceleratorName: string;
  warmUpRuns: number;
  measuredRuns: number;
  totalMs: number;
  averageMs: number;
  cpuMeasuredRuns: number;
  cpuTotalMs: number;
  cpuAverageMs: number;
  speedup: number;
  inputCount: number;
  cpuFallbackExcluded: boolean;
}

export default class BenchmarkMetadataPlugin implements FlutterPlugin, MethodCallHandler {
  private benchmarkChannel: MethodChannel | null = null;
  private pathProviderChannel: MethodChannel | null = null;
  private context: common.Context | null = null;
  private nnrtProbeStage: string = 'not started';

  getUniqueClassName(): string {
    return 'BenchmarkMetadataPlugin';
  }

  onAttachedToEngine(binding: FlutterPluginBinding): void {
    this.context = binding.getApplicationContext();
    this.benchmarkChannel = new MethodChannel(
      binding.getBinaryMessenger(),
      'parakeet_asr/benchmark',
    );
    this.benchmarkChannel.setMethodCallHandler(this);
    this.pathProviderChannel = new MethodChannel(
      binding.getBinaryMessenger(),
      'plugins.flutter.io/path_provider',
    );
    this.pathProviderChannel.setMethodCallHandler(this);
  }

  onDetachedFromEngine(binding: FlutterPluginBinding): void {
    this.benchmarkChannel?.setMethodCallHandler(null);
    this.pathProviderChannel?.setMethodCallHandler(null);
    this.benchmarkChannel = null;
    this.pathProviderChannel = null;
    this.context = null;
  }

  onMethodCall(call: MethodCall, result: MethodResult): void {
    if (this.context === null) {
      result.notImplemented();
      return;
    }
    if (call.method === 'getBenchmarkContext') {
      result.success({
        'platform': 'HarmonyOS',
        'deviceName': deviceInfo.productModel,
        'nnrtDevices': this.getNNRTDevices(),
      });
      return;
    }
    if (call.method === 'runNnrtDecoderProbe') {
      const modelPath: string = call.argument('modelPath');
      this.runNnrtDecoderProbe(modelPath)
        .then((probe) => result.success(probe))
        .catch((_: Error) => {
          result.error('NNRT_PROBE_FAILED', this.nnrtProbeStage, null);
        });
      return;
    }
    if (call.method === 'getApplicationSupportDirectory' ||
      call.method === 'getApplicationDocumentsDirectory') {
      result.success(this.context.filesDir);
      return;
    }
    if (call.method === 'getTemporaryDirectory' ||
      call.method === 'getApplicationCacheDirectory') {
      result.success(this.context.cacheDir);
      return;
    }
    result.notImplemented();
  }

  private getNNRTDevices(): NNRTDeviceMetadata[] {
    try {
      return mindSporeLite.getAllNNRTDeviceDescriptions().map((device): NNRTDeviceMetadata => {
        const type = device.deviceType();
        return {
          id: device.deviceID().toString(),
          name: device.deviceName(),
          type: type,
          typeName: this.nnrtDeviceTypeName(type),
        };
      });
    } catch (_) {
      return [];
    }
  }

  private nnrtDeviceTypeName(type: mindSporeLite.NNRTDeviceType): string {
    switch (type) {
      case mindSporeLite.NNRTDeviceType.NNRTDEVICE_CPU:
        return 'CPU';
      case mindSporeLite.NNRTDeviceType.NNRTDEVICE_GPU:
        return 'GPU';
      case mindSporeLite.NNRTDeviceType.NNRTDEVICE_ACCELERATOR:
        return 'ACCELERATOR';
      default:
        return 'OTHERS';
    }
  }

  private async runNnrtDecoderProbe(modelPath: string): Promise<NNRTDecoderProbeResult> {
    this.nnrtProbeStage = 'enumerating NNRT devices';
    const devices = mindSporeLite.getAllNNRTDeviceDescriptions();
    let accelerator: mindSporeLite.NNRTDeviceDescription | null = null;
    for (const device of devices) {
      if (device.deviceType() === mindSporeLite.NNRTDeviceType.NNRTDEVICE_ACCELERATOR &&
        device.deviceName().includes('NPU')) {
        accelerator = device;
        break;
      }
    }
    if (accelerator === null) {
      throw new Error('Kirin NNRT accelerator is unavailable.');
    }

    this.nnrtProbeStage = 'reading Kirin accelerator ID';
    const acceleratorId = accelerator.deviceID();
    this.nnrtProbeStage = 'creating NNRT context';
    const nnrt: mindSporeLite.NNRTDevice = {
      deviceID: acceleratorId,
      performanceMode: mindSporeLite.PerformanceMode.PERFORMANCE_EXTREME,
      priority: mindSporeLite.Priority.PRIORITY_HIGH,
    };
    const context: mindSporeLite.Context = {
      target: ['nnrt'],
      nnrt: nnrt,
    };
    const cpuContext: mindSporeLite.Context = {
      target: ['cpu'],
    };
    let cpuModel: mindSporeLite.Model;
    this.nnrtProbeStage = 'CPU model-load preflight';
    try {
      cpuModel = await mindSporeLite.loadModelFromFile(modelPath, cpuContext);
    } catch (_) {
      throw new Error('CPU model-load preflight failed.');
    }
    let model: mindSporeLite.Model;
    this.nnrtProbeStage = 'NNRT model load';
    try {
      model = await mindSporeLite.loadModelFromFile(modelPath, context);
    } catch (_) {
      throw new Error('NNRT model load failed.');
    }
    this.nnrtProbeStage = 'reading decoder inputs';
    const inputs = cpuModel.getInputs();
    this.nnrtProbeStage = 'setting encoder_outputs input';
    inputs[0].setData(new ArrayBuffer(4096));
    this.nnrtProbeStage = 'setting targets input';
    inputs[1].setData(new Int32Array(1).buffer);
    this.nnrtProbeStage = 'setting prednet_lengths input';
    const prednetLengths = new Int32Array(1);
    prednetLengths[0] = 1;
    inputs[2].setData(prednetLengths.buffer);
    this.nnrtProbeStage = 'setting input_states_1 input';
    inputs[3].setData(new ArrayBuffer(5120));
    this.nnrtProbeStage = 'setting input_states_2 input';
    inputs[4].setData(new ArrayBuffer(5120));

    const warmUpRuns = 3;
    const cpuMeasuredRuns = 100;
    const measuredRuns = 2000;
    this.nnrtProbeStage = 'warming up decoder on CPU';
    try {
      for (let index = 0; index < warmUpRuns; index++) {
        await cpuModel.predict(inputs);
      }
    } catch (_) {
      throw new Error('CPU decoder warm-up predict failed.');
    }
    const cpuStartedAt = Date.now();
    let cpuOutputs: mindSporeLite.MSTensor[] = [];
    this.nnrtProbeStage = 'measuring decoder on CPU';
    try {
      for (let index = 0; index < cpuMeasuredRuns; index++) {
        cpuOutputs = await cpuModel.predict(inputs);
      }
      this.nnrtProbeStage = 'synchronizing decoder output on CPU';
      cpuOutputs[0].getData();
    } catch (_) {
      throw new Error('CPU decoder measured predict failed.');
    }
    const cpuTotalMs = Date.now() - cpuStartedAt;
    const cpuAverageMs = cpuTotalMs / cpuMeasuredRuns;
    this.nnrtProbeStage = 'warming up decoder on NNRT';
    try {
      for (let index = 0; index < warmUpRuns; index++) {
        await model.predict(inputs);
      }
    } catch (_) {
      throw new Error('NNRT decoder warm-up predict failed.');
    }
    const startedAt = Date.now();
    let nnrtOutputs: mindSporeLite.MSTensor[] = [];
    this.nnrtProbeStage = 'measuring decoder on NNRT';
    try {
      for (let index = 0; index < measuredRuns; index++) {
        nnrtOutputs = await model.predict(inputs);
      }
      this.nnrtProbeStage = 'synchronizing decoder output on NNRT';
      nnrtOutputs[0].getData();
    } catch (_) {
      throw new Error('NNRT decoder measured predict failed.');
    }
    const totalMs = Date.now() - startedAt;
    const averageMs = totalMs / measuredRuns;
    this.nnrtProbeStage = `NNRT timing completed: ${totalMs} ms total, ${averageMs} ms/run`;
    return {
      acceleratorName: accelerator.deviceName(),
      warmUpRuns: warmUpRuns,
      measuredRuns: measuredRuns,
      totalMs: totalMs,
      averageMs: averageMs,
      cpuMeasuredRuns: cpuMeasuredRuns,
      cpuTotalMs: cpuTotalMs,
      cpuAverageMs: cpuAverageMs,
      speedup: cpuAverageMs / averageMs,
      inputCount: 5,
      cpuFallbackExcluded: true,
    };
  }

}
