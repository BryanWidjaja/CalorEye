# Phone benchmark (Samsung Galaxy S21 FE, Android 14)

Model-only benchmark of the two exported `.pte` files through ExecuTorch `executor_runner`.
It measures Stage 1 and Stage 2 separately on the phone CPU (XNNPACK, 4 threads) and estimates
the full pipeline as `stage1 + items_per_photo * stage2` (default 4 items). The result is
marked "measured on Android 14, not on API 37". It does not time image decoding, letterboxing,
mask decoding or the app UI.

## Protocol

- 10 warm-up + 200 timed executions per model, per repeat (`--num_executions 210`, first 10 dropped).
- 4 threads (`--cpu_threads 4`), two repeats, 60 s cool-down between repeats.
- Peak memory: `VmHWM` from `/proc/<pid>/status` and the largest `TOTAL PSS` seen in
  `dumpsys meminfo <pid>`, polled once per second while the runner is alive.

## One-time setup

1. Build `executor_runner` for arm64 (the ExecuTorch version must match the exporter, 1.5.1).
   From an ExecuTorch 1.5 checkout with the Android NDK installed (Linux, macOS or WSL):

       export ANDROID_NDK=/path/to/android-ndk
       cmake -S . -B cmake-out-android --preset android-arm64-v8a \
           -DEXECUTORCH_BUILD_XNNPACK=ON -DEXECUTORCH_BUILD_EXECUTOR_RUNNER=ON \
           -DCMAKE_BUILD_TYPE=Release
       cmake --build cmake-out-android -j8 --target executor_runner

   The binary is `cmake-out-android/executor_runner`. If the preset name differs in your
   checkout, use the toolchain-file form from the ExecuTorch Android build docs
   (`-DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake
   -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-30`).
2. Install Android platform-tools so `adb` is on `PATH`.
3. On the phone: Settings > About phone > Software information, tap Build number 7 times;
   Settings > Developer options > USB debugging on. Connect by USB and accept the prompt.
   Check with `adb devices` (state must be `device`). Keep the screen on, unplug other
   chargers, let the phone cool to room temperature and set battery saver off.

## Run (one command)

    EXECUTOR_RUNNER=/path/to/cmake-out-android/executor_runner \
        ml/bench/run_phone_bench.sh data/models/<bundle_id> [ADB_SERIAL]

Run it from Git Bash or WSL at the repo root; `PYTHON` can point at `ml/.venv/Scripts/python`
(default `python`, which needs the `caloreye` package importable).
It writes `phone_bench_raw/` inside the bundle directory with the raw logs
(`stage_one_run1.log`, `.mem`, ...), `device.txt` and `phone_bench.json`. Keep the raw logs.

## Known limits

- The `executor_runner` log format and flags (`--model_path`, `--num_executions`, `--cpu_threads`)
  were not verified against a build on this machine. The parser expects per-iteration lines
  such as `Iteration 3 of 210: 8.5 ms`. If your runner prints only
  `Model executed successfully N time(s) in X ms`, the script warns and `phone_bench.json` holds
  the mean only (`percentiles_are_means: true`), so p50 and p95 are not real percentiles.
  In that case add per-iteration logging to `executor_runner.cpp` and rebuild.
- The memory figures belong to the runner process with one model loaded, not to the app.
- The full-pipeline numbers are an estimate; the instrumented in-app benchmark is still pending.
