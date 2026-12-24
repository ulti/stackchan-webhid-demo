# StackChan WebHID Pet Demo

Standalone demo firmware and browser controller for the **M5Stack StackChan** (CoreS3 + StackChan Base) using **USB Vendor-Defined HID** (`Usage Page 0xFF00`) and **WebHID**.

Works in **Chrome 158+ on Android 17+** as well as desktop Chrome/Edge over HTTPS (GitHub Pages) or `localhost`.

## Features

### WebHID Control (`Usage Page 0xFF00`, VID `0x303A`, PID `0x8123`)
* **Output Report ID `1` (31 bytes, Browser → StackChan):**
  * Pan/tilt head angles (`-128°..128°` yaw, safe `5°..85°` pitch) & continuous yaw rotation
  * 8 facial expressions (Neutral, Happy, Sad, Angry, Sleepy, Surprised, Dizzy, Love) + mouth open + eye gaze
  * 12× RGB body LEDs (Solid, Breathe, Rainbow, Off)
  * Preset chimes & custom tones
  * Speech bubble text (up to 29 chars)
  * Servo torque toggle, autonomous Pet Mode toggle, and preset head animations
* **Input Report ID `2` (31 bytes, StackChan → Browser @ ~15 Hz):**
  * Real-time SCS0009 servo feedback angles
  * 3-zone Si12T top touch panel intensities & swipe/tap gestures
  * LTR-553 proximity sensor reading
  * BMI270 3-axis accelerometer & shake detection
  * INA226 battery voltage & current
  * Screen touch coordinates & affection score

### Autonomous Pet Mode
* **Pet / swipe top touch panel:** Love/Blush eyes, pink LEDs, purr chime, happy head bob, +affection
* **Tap top touch panel:** Happy face, chirp, nod
* **Touch screen:** Eyes follow your finger
* **Shake:** Dizzy spinning eyes + rainbow LEDs
* **Wave in front of face (proximity):** Wakes up from sleepy idle with a surprised reaction

## Building

```bash
pio run
```

PlatformIO produces a single merged factory image at `.pio/build/m5stack-cores3/firmware.factory.bin` flashable at offset `0x0` (`ESP32-S3`, `DIO`, `80 MHz`, `16 MB`).

## WebHID Controller (GitHub Pages)

The self-contained WebHID controller lives at [`docs/index.html`](docs/index.html). Enable GitHub Pages from the `main` branch `/docs` folder to serve it over HTTPS for Android Chrome and desktop browsers.
