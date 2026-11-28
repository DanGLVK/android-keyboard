# Whisper GPU test app

Minimal Android app for experimenting with Vulkan/AdrenoTools drivers against
whisper.cpp. It is **not** part of the keyboard build.

## Status

- **CPU**: works; this is the shipped v1.7.6 backend.
- **Vendor Vulkan**: the Adreno 618 driver reports `fp16: 0` (no 16-bit
  storage), so ggml-vulkan aborts with `Unsupported device`.
- **Turnip via AdrenoTools**: the driver loads and enumerates as
  `Turnip Adreno (TM) 618 (turnip Mesa driver)`, but both the a6xx v24.1.0
  package and the v26 package report `fp16: 0`. ggml-vulkan therefore still
  refuses the device.

So the remaining blocker is the a6xx Turnip feature set, not AdrenoTools
wiring. The app is kept as a harness for a driver that advertises
`VK_KHR_16bit_storage`.

## Layout

- `app/src/main/java/.../MainActivity.java` — UI plus an intent-driven
  headless mode (`--ez autorun true --ei mode N`).
- `app/src/main/cpp/whisper_test.cpp` — WAV reader and whisper call, with
  AdrenoTools loading for mode 2.
- `app/src/main/cpp/prebuilt/` — prebuilt whisper/ggml static libraries.
  The `.a` files are gitignored; only the matching headers are tracked.
- `app/src/main/assets/turnip/` — Turnip driver and `meta.json`. The `.so` is
  gitignored.

## Required artifacts

The prebuilt libraries are whisper.cpp/ggml v1.7.6 built for Android arm64
with:

- the CPU backend,
- the Vulkan backend using `VULKAN_HPP_DISPATCH_LOADER_DYNAMIC=1`,
- the AdrenoTools dispatcher hook
  (`ggml_vk_set_get_instance_proc_addr`) and
  `VULKAN_HPP_DEFAULT_DISPATCHER.init(...)` for instance and device.

Place these under `app/src/main/cpp/prebuilt/arm64-v8a/`:

```
libwhisper.a
libggml.a
libggml-vulkan.a
libggml-cpu.a
libggml-base.a
```

Put a Turnip driver package in `app/src/main/assets/turnip/`:

```
vulkan.ad07XX.so
meta.json
```

The app copies both into its internal `files/drivers/turnip/` directory on
launch and passes the app's native library directory to AdrenoTools as the hook
directory.

## Build

```sh
ANDROID_HOME=... JAVA_HOME=... ./gradlew -p tools/whisper-gpu-test :app:assembleDebug
adb install -r -t tools/whisper-gpu-test/app/build/outputs/apk/debug/app-debug.apk
```

`useLegacyPackaging = true` is set so the AdrenoTools hook libraries are
extracted to `nativeLibraryDir`.

## Run

Push a model and a 16 kHz mono PCM16 WAV to the app's external files directory:

```sh
adb shell mkdir -p /sdcard/Android/data/org.futo.whispertest/files
adb push model.bin /sdcard/Android/data/org.futo.whispertest/files/
adb push test.wav  /sdcard/Android/data/org.futo.whispertest/files/
```

Then launch one backend:

```sh
# 0 = CPU, 1 = vendor Vulkan, 2 = Turnip via AdrenoTools
adb shell am force-stop org.futo.whispertest
adb shell am start -n org.futo.whispertest/.MainActivity \
  --ez autorun true --ei mode 2
```

Results are appended to:

```
/sdcard/Android/data/org.futo.whispertest/files/results.txt
/sdcard/Android/data/org.futo.whispertest/files/whisper.log
/sdcard/Android/data/org.futo.whispertest/files/hook.log
```

The same backends can be run from the UI buttons when the device is unlocked.
