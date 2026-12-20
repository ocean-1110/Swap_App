# Live FaceSwap (Windows)

Real-time, fully **local** face swap for your webcam, with output to a **virtual camera**.
Zoom, Discord, Teams, Google Meet, OBS and other apps can select it like a normal webcam.

```
Webcam ─► detect + track ─► swap identity ─► colour match + masks ─► eyes/lips restore ─► enhance ─► mouth pass-through ─► Virtual camera
```

> Use it with friends who have agreed to it. Don't use someone's face without their consent,
> and don't use it to deceive people. The optional "AI face swap" label on the output is on by default.

---

## 1. Quick start

1. Install **Python 3.10 to 3.12** from python.org and tick *"Add python.exe to PATH"*.
2. Install **OBS Studio** (https://obsproject.com). It provides the *OBS Virtual Camera* driver.
   OBS does not need to be running.
3. Double-click **`install.bat`** and choose your GPU (1 = NVIDIA, 2 = AMD/Intel, 3 = CPU).
4. Double-click **`run.bat`**. On first start the app offers to download the basic models (~450 MB).
5. **Source** tab: add 1 to 5 photos of the face you want to wear.
   **Camera** tab: pick your webcam. Then press **Start**.
6. Tick **Send to virtual camera**. In Zoom, Discord and other apps, choose **"OBS Virtual Camera"** as your camera.

To build a portable `.exe`, run `build_exe.bat` (PyInstaller). The output goes to `dist\LiveFaceSwap\`.

---

## 2. Which model for which feature

| Feature | Best for speed | Best for quality | Notes |
|---|---|---|---|
| Face detection | **SCRFD 2.5G @ 320** | SCRFD @ 640 / YOLOFace 8n | 2 to 4 ms on GPU. Use 640 for small or distant faces. |
| Identity swap | **InSwapper 128 FP16** | **HyperSwap 1A/1B/1C 256** | InSwapper is the live standard. HyperSwap (2025) is native 256 px and much sharper. AlphaFace 256 is newest but heavy. Ghost 256 is the only Apache-2.0 option. |
| Sharper swap | Pixel boost 128→256 | HyperSwap at native 256 | Boost runs the model on 2×2 tiles (4× swap cost). |
| **Lips** (talking) | **Mouth pass-through** + FAN-68/5 | Mouth pass-through + 2DFAN4 | Keeps your real lips, teeth and tongue, so lip sync is perfect. Almost free. |
| **Eyes + lips** expression | – | **LivePortrait expression restore** | Re-applies your real blinks, gaze, brows and mouth shape to the swapped face. ~10–20 ms on an RTX GPU. |
| Hands / mic in front of face | – | XSeg 1/2/3 occlusion | Keeps objects in front of the face. |
| Hair / face edges | Box mask + blur | BiSeNet R18 / R34 region mask | Swaps only skin, eyes, nose and lips. |
| Skin tone / lighting | **LAB colour match** (built in) | same | Removes the "pasted-on" look. Free. |
| Face restoration | **GPEN-BFR 256** | GPEN-BFR 512 / GFPGAN 1.4 / CodeFormer | GPEN-256 is the only one cheap enough for 30 fps on mid-range GPUs. |
| Jitter | One-Euro landmark filter (built in) | same | Removes shaking without adding lag. |
| Animated avatar (not identity swap) | – | LivePortrait | You drive a still photo with your face. This app already uses LivePortrait for eyes and lips. |

### Presets (Quality tab)

| Preset | Settings | Typical GPU for ~30 fps @ 720p |
|---|---|---|
| Fastest | InSwapper FP16 128, colour match | GTX 1060 / any DirectML GPU. A CPU gets only a few fps. |
| Balanced | InSwapper FP16 + boost 256, mouth pass-through, GPEN-256 | GTX 1660 / RTX 3050 |
| Best quality | HyperSwap 1A 256, LivePortrait eyes+lips, XSeg occlusion, GPEN-512 | RTX 3070 / 4060 or better (or Remote GPU) |

Timings for every stage show under the preview, so you can see what each feature costs on your PC.

### Getting the most speed

How the engine stays fast:
- **Parallel frames** (Backend tab, Auto = 2 on GPU). One thread detects faces in order while 2 or more workers render frames at the same time. The GPU runs one frame's models while the CPU blends another. That gives about +35% fps, at the cost of about 1 frame of extra latency.
- **No queueing.** A camera frame is taken only when a worker is free, so the delay never builds up.
- **Low CPU overhead per frame.** Pre/post-processing uses one-pass `cv2.dnn.blobFromImage` and `cv2.blendLinear`. Color statistics come from 64×64 thumbnails, the mouth pass-through only touches the mouth box, masks are cached, and there is one frame copy per frame. That is about 4× less CPU work than v1.0.
- **Warm-up.** All models are loaded and run once when you press Start or change a model. On NVIDIA, cuDNN also picks the fastest kernels then, so the first frames don't stutter.
- The **virtual camera** is fed from its own output thread.

What you can do, ordered by impact:
1. Use an **NVIDIA GPU with CUDA** (`install.bat` option 1). The exe uses DirectML, which works on every GPU but is slower on NVIDIA than CUDA. Choose **TensorRT** on the Backend tab for another ~1.5–2×; the first start takes a few minutes while engines build.
2. **InSwapper 128 FP16**, pixel boost **128**. Each boost step multiplies the swap cost: 256 = 4×, 512 = 16×.
3. **Largest face only**, detector size **320** (or 160 if your face fills the frame).
4. Use **Mouth pass-through** for lips; it's almost free. Expression restore and the 512-px enhancers are the most expensive features.
5. 1280×720 camera input is plenty; 1080p mainly costs capture and blending time.

### Runtimes

| Device | Package | Notes |
|---|---|---|
| NVIDIA CUDA | `onnxruntime-gpu[cuda,cudnn]` | CUDA and cuDNN install as pip wheels, so no CUDA Toolkit is needed. Keep your NVIDIA driver up to date. |
| NVIDIA TensorRT | add TensorRT to the CUDA env | Fastest, but the first start builds engines (minutes). Cached in `models\trt_cache`. |
| AMD / Intel | `onnxruntime-directml` | Any DirectX 12 GPU. |
| CPU | `onnxruntime` | Choose InSwapper FP32. FP16 models are very slow on CPU. |

---

## 3. Free vs paid

| | **Local (free)** | **Remote GPU (paid)** |
|---|---|---|
| Where it runs | Your PC | A rented cloud GPU (RunPod, Vast.ai, Lambda, AWS g5 …), roughly $0.20 to $0.80 per hour |
| Privacy | Nothing leaves your PC | Frames are sent to your own server |
| Latency | Lowest | +30 to 80 ms network |
| Who it's for | Any PC with a decent GPU | Laptops without a strong GPU that want the "Best quality" preset |

**Setting up the Remote GPU** (on the rented machine):

```bash
# copy this FaceSwap_App folder to the server (scp, git, zip...), then:
cd FaceSwap_App
pip install -r requirements-server.txt
python -m faceswap.server --port 8765 --token CHOOSE_A_LONG_SECRET
```

In the app, open **Backend** and choose **Remote GPU**. Enter `ws://SERVER_IP:8765` and the token, then press **Test connection**.
The server downloads the models it needs on first use. Over the public internet, put the server behind TLS (`wss://`),
for example the HTTPS proxy your GPU provider offers. Always set a token.

Hosted face-swap APIs (Replicate, fal.ai and others) work on single images or uploaded clips, not live 30 fps
streams. A rented GPU running this same engine is the practical paid option for live use.

**Model licenses.** Most face-swap weights (InSwapper, SimSwap, HyperSwap, AlphaFace, GPEN …) are for
non-commercial or research use only. Ghost (Apache-2.0), GFPGAN (Apache-2.0) and LivePortrait (MIT) are more
permissive. The Models tab lists the license of each file. If you ever go commercial, InsightFace sells commercial
licenses for its models.

---

## 4. Tips for best results

- **Source photos:** sharp, well lit, looking at the camera, no glasses or hair over the eyes. 3 to 5 photos of the same person give a steadier identity than 1.
- **Lighting:** even, frontal light on your face matters more than the model.
- **Talking:** turn on *Mouth pass-through*. For blinks and gaze, turn on *Expression restore*.
- **Identity strength** slider: values above 0.5 look more like the source, below 0.5 more natural.
- **Seams at the forehead or chin:** increase *Edge softness*, or set top/bottom padding of 5 to 10 %.
- **Testing without a webcam:** Camera tab, then *Use a video file instead*.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| "Virtual camera failed" | Install OBS Studio 28 or newer (or Unity Capture). Stop OBS's own *Start Virtual Camera* first. |
| The virtual camera doesn't appear in Zoom/Discord | Restart that app after installing OBS. Choose "OBS Virtual Camera". |
| Device list shows only CPU | Re-run `install.bat` and choose your GPU. For NVIDIA, update the driver. |
| Low fps | Use the *Fastest* preset, detector size 160/320, *Largest face only*, and turn the enhancer off. Check the per-stage timings under the preview. |
| Black or garbled face with FP16 | Switch to InSwapper 128 FP32 (some older GPUs/drivers). |
| Camera busy | Close other apps that use the webcam (the camera list hides virtual cameras on purpose). |

## 6. Project layout

```
faceswap/
  gui.py          PySide6 desktop app
  engine.py       threads: camera -> detect/track -> parallel render workers -> output (virtual cam / preview)
  pipeline.py     per-frame processing chain
  analyser.py     SCRFD / YOLOFace detection, 2DFAN4 / FAN-68-5 landmarks, ArcFace embedding
  swapper.py      InSwapper, HyperSwap, AlphaFace, Ghost, SimSwap (+ pixel boost)
  expression.py   LivePortrait expression restore (eyes + lips)
  masker.py       XSeg occlusion, BiSeNet regions, landmark mouth masks
  enhancer.py     GPEN / GFPGAN / CodeFormer / RestoreFormer++
  smoothing.py    One-Euro landmark filter + face tracking
  camera.py       low-latency capture (newest frame only)
  vcam.py         virtual camera output (pyvirtualcam)
  remote.py       remote GPU client;  server.py  remote GPU server
  models.py       model registry + downloader;  runtime.py  ONNX Runtime providers
models/           downloaded ONNX files (created on first run)
```

Model weights are downloaded from the public FaceFusion asset mirrors (GitHub releases, with Hugging Face as fallback).
The pre- and post-processing follow the FaceFusion reference implementation.
