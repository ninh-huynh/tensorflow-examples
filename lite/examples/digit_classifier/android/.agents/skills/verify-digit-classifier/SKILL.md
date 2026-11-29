---
name: verify-digit-classifier
description: Build, install, and verify the TFLite Digit Classification Android demo app on a connected device or emulator using the Android CLI (`android`) and `adb`. Use whenever you need to smoke-test or verify that the digit classifier app builds, launches, classifies drawn digits, and clears results properly.
---

# Verify Digit Classifier Demo App

Repeatable end-to-end smoke test for the Android `digit_classifier` app (`org.tensorflow.lite.examples.digitclassification`) using the `android` CLI and `adb`.

## Prerequisites

- The `android` CLI (`android-cli` plugin) is installed (`which android`).
- `fd` and `fzf` are installed (used to locate and select the built APK).
- **Exactly one** online Android device or emulator is connected, so all `android` and `adb` commands below target it automatically without passing `--device <serial>` or `-s <serial>`. Verify with:
  ```bash
  adb devices -l
  ```
  *(If `adb` is not on `PATH`, use `$ANDROID_HOME/platform-tools/adb` or `$(android info sdk)/platform-tools/adb`. If more than one device is online, disconnect/stop the extra devices before proceeding, or set `export ANDROID_SERIAL=<serial>` for `adb` and pass `--device <serial>` to `android` commands.)*

## Verification Steps

### 1. Build and Install

Build the debug APK if it has not been built for the current code:

```bash
./gradlew assembleDebug
```

Install and launch the app:

```bash
android run --apks=$(fd -I -e apk | fzf --select-1 --exit-0)
```

### 2. Verify Initial Launch

Inspect the UI hierarchy and capture a screenshot (save screenshots under your scratch directory, not inside the repo):

```bash
android layout --flat --pretty
android screen capture -o <scratch_dir>/initial_screen.png
```

Visually inspect `initial_screen.png` and verify:
- Window title is `TFLite Digit Classification Demo`.
- The black square drawing canvas is visible below the TensorFlow Lite header.
- `tvPredictedResults` (`"Predicted results:"`), `recyclerViewResults`, `btnClear` (`"CLEAR"`), and `bottom_sheet_layout` are present.
- Record the `center` of `btnClear` and the top `y` coordinate of `tvPredictedResults` (the canvas sits directly above it, spanning the full screen width).

### 3. Verify Drawing and Digit Classification

Draw a vertical stroke (`1`) in the center of the drawing canvas using `adb shell input swipe`:
- `x` = horizontal center of the screen (e.g. `540` on a `1080`px-wide screen).
- `y1` to `y2` = vertical span inside the black canvas (e.g. `450` to `1150` on a `1080x2340` screen, staying well above `tvPredictedResults`).

```bash
adb shell input swipe <x> <y1> <x> <y2> 300
```

Inspect the updated layout and screenshot:

```bash
android layout --flat --pretty
android screen capture -o <scratch_dir>/drawn_1.png
```

Visually inspect `drawn_1.png` and confirm:
- A white stroke for `1` is rendered on the black canvas.
- `org.tensorflow.lite.examples.digitclassification:id/tvLabel` has text `"1"`.
- `org.tensorflow.lite.examples.digitclassification:id/tvScore` shows a valid confidence score (typically `> 0.9`).
- `org.tensorflow.lite.examples.digitclassification:id/tvInferenceTime` shows `"Inference Time: <N> ms"`.

### 4. Verify Clear Button

Tap `btnClear` using the `center` coordinates recorded from `android layout`:

```bash
adb shell input tap <clear_x> <clear_y>
```

Inspect the layout and screenshot again:

```bash
android layout --flat --pretty
android screen capture -o <scratch_dir>/after_clear.png
```

Visually inspect `after_clear.png` and confirm:
- The drawing canvas is completely cleared (solid black).
- `tvLabel` and `tvScore` are no longer present in `recyclerViewResults`.
- The app remains responsive with no crashes.
