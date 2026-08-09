import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    FlutterMethodChannel(
      name: "parakeet_asr/benchmark",
      binaryMessenger: engineBridge.applicationRegistrar.messenger()
    ).setMethodCallHandler { call, result in
      if call.method == "getBenchmarkContext" {
        result([
          "platform": "iOS",
          "deviceName": UIDevice.current.name,
          "deviceModel": UIDevice.current.model,
          "systemVersion": UIDevice.current.systemVersion,
        ])
        return
      }

      guard call.method == "runIosAneWaveBenchmark",
            let arguments = call.arguments as? [String: Any],
            let wavPath = arguments["wavPath"] as? String else {
        result(FlutterMethodNotImplemented)
        return
      }

      Task {
        do {
          let json = try await IOSAneBenchmarkBridge.shared.run(wavPath: wavPath)
          await MainActor.run { result(json) }
        } catch {
          await MainActor.run {
            result(
              FlutterError(
                code: "IOS_ANE_BENCHMARK_FAILED",
                message: error.localizedDescription,
                details: String(describing: error)
              )
            )
          }
        }
      }
    }
  }
}
