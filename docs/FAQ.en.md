# FAQ and troubleshooting

Problems reported by real users, each with the symptom, the cause, how to fix it, and the version that contains the fix.

- Press Ctrl+F and search for a keyword from your error message.
- Most problems are solved by the [latest version](https://github.com/xiaowu-iot/wulabel/releases/latest). Wulabel tells you about updates on startup; click "Update now". Your projects and training environment are kept.
- Problem not listed? See [How to report a problem](#how-to-report-a-problem).

[简体中文](常见问题.md) · [Online version](https://wulabel.xiaowuiot.com/en/faq.html)

## Training environment

### The environment check fails after installation, with an empty error or "DLL load failed"
<!-- id: vc-runtime -->

**Symptom**: the training environment is installed, but Settings shows "Not ready" or says the check failed. The error is empty, or contains `DLL load failed while importing _C`.

**Cause**: the VC++ runtime on this Windows PC is missing or too old. PyTorch and onnxruntime need a recent one. With an old runtime the program crashes before it can print an error, which is why the message is empty.

**Fix**:

1. Update to v0.6.20 or later.
2. Open "Settings → Training environment" and run the install again. It adds a recent runtime to the environment without downloading PyTorch again.
3. If that does not help, install the official [VC++ runtime (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) from Microsoft, restart the PC and click "Check again".

**Fixed in**: v0.6.20. The environment now ships with a recent runtime, and a failed check names the component and tells you what to do.

### The CPU version is recommended although I have an NVIDIA GPU, and training is very slow
<!-- id: cpu-only -->

**Symptom**: the PC has an NVIDIA GPU, but Settings recommends the CPU build of PyTorch. The training log starts with a CPU device, and one epoch takes tens of minutes or more.

**Cause**: on some PCs, older versions could not read which CUDA version the driver supports and fell back to CPU.

**Fix**:

1. Update to v0.6.17 or later.
2. In "Settings → Training environment", "PyTorch version" now recommends the CUDA build for your GPU. Click "Reinstall". It is about 3 GB and only needed once.
3. Start a new training run. If the log starts with `CUDA:0` and your GPU name, the GPU is in use.
4. If the app says the driver is too old, update the NVIDIA driver first, then reinstall.

**Fixed in**: v0.6.17.

### Reinstalling the training environment fails with "Access is denied" (os error 5)
<!-- id: access-denied -->

**Symptom**: "Reinstall" fails, and the error contains "Access is denied" or `os error 5`.

**Cause**: evaluation, AI assist and live test run a Python process in the background. It keeps files of the environment open, so Windows refuses to replace them.

**Fix**:

1. Update to v0.6.18 or later, which stops these processes before installing.
2. If you cannot update yet, close and reopen Wulabel, do not open a project, and go straight to Settings → "Reinstall".
3. If it still fails, end the python.exe that runs from Wulabel's environment folder in Task Manager → Details, or restart the PC and try again.

The failed attempt does not damage the existing environment; you can keep using it.

**Fixed in**: v0.6.18.

## Training

### Training stops at once: CUDA error: device-side assert triggered
<!-- id: cuda-assert -->

**Symptom**: training a built-in model such as YOLOX on the GPU fails in the first epoch with `CUDA error: device-side assert triggered`. The GPU is a GTX 16 series card, such as the GTX 1660 or 1650.

**Cause**: Wulabel trains in half precision (FP16) by default to save time and memory. GTX 16 series cards have known problems with half precision and produce invalid values, which stops training. Your data and settings are not the cause.

**Fix**:

1. Update to v0.6.19 or later and train again with the same settings and batch size 0 (automatic).
2. The start of the log says that full precision is used. This needs a little more GPU memory; if it runs out, the batch size is reduced automatically.
3. If you cannot update yet, train YOLO11-S instead, which detects these cards by itself. YOLO11 is licensed under AGPL-3.0, so check the terms before selling a closed-source product that contains the model.

**Fixed in**: v0.6.19. Other GPUs also switch to full precision if half precision keeps producing invalid values.

### Resuming a stopped run fails with "not enough memory"
<!-- id: not-enough-memory -->

**Symptom**: the first run works, but "Resume training" fails with `not enough memory`.

**Cause**: resuming loads the previous model and training state, so it needs a bit more memory than the first run. This is more likely with CPU training, large images or a large batch size.

**Fix**:

1. Update to v0.6.17 or later. When memory runs out, the batch size is reduced and training continues from where it stopped.
2. If you have an NVIDIA GPU, make sure the GPU build is installed; see [the entry above](#the-cpu-version-is-recommended-although-i-have-an-nvidia-gpu-and-training-is-very-slow).
3. If it is still not enough, create a new run, choose the previous run as "Starting point", and use a smaller batch size (for example 4) or a smaller input size. Close other programs that use a lot of memory.

The model from before the interruption is already saved. Click "View evaluation" on that run to use it.

**Fixed in**: v0.6.17.

### The training loss is always 0
<!-- id: loss-zero -->

**Symptom**: with an Ultralytics model (YOLO26, YOLO11, YOLOv8 and others) the loss curve stays at 0.

**Cause**: a display problem only. Newer Ultralytics versions changed how the loss is recorded and older Wulabel versions did not read it. Training itself was fine.

**Fix**: update to v0.6.12 or later. Models trained earlier are not affected and do not need to be trained again.

**Fixed in**: v0.6.12.

### I changed images or annotations after stopping. Does "Resume training" use the new data?
<!-- id: resume-data -->

No. Resuming uses the data as it was when that run started. Images you added, changed or deleted afterwards are not included.

**Fix**: create a new run and choose the previous run as "Starting point". Every new run builds its dataset from the current data and only uses the old model as a starting point. After large changes to classes or many corrected labels, training from the pretrained weights is cleaner.

### Scores jump up and down, or look great while the model performs badly in practice
<!-- id: unstable-score -->

**Symptom**: mAP changes a lot from epoch to epoch, or is close to 1 while the model fails on site.

**Cause**: usually too few images. With only a few images in the validation set, one mistake changes the score a lot, and the score says little about real use.

**Fix**:

1. Label at least 50 to 100 images per class before training, with lighting, angles, distances and backgrounds like those on site.
2. Click "View and adjust" next to "Trainable images" on the training page and move some images to the test set.
3. Run "Health check" to find missed labels, wrong classes and duplicate images, correct them, and train again.
4. Run the "False-positive test" on footage without any targets and add the false alarms to your training data.

## Interface and features

### The page goes blank after exporting a model, or says "This page ran into an error"
<!-- id: blank-page -->

**Symptom**: after exporting a model on the deployment page, "This page ran into an error" appears. In older versions the whole window turned white and stopped responding.

**Cause**: the export progress display fails on recent versions of the Windows web component (WebView2). Only the display is affected; the export continues in the background.

**Fix**:

1. Update to v0.6.13 or later.
2. If it happens, click "Retry", or restart the app.
3. Check the export folder you chose. The model has usually been created and can be used.

**Fixed in**: v0.6.13. Since v0.6.11 an error on one page no longer blanks the whole window.

### "Multi-label classification" is missing when I create a project
<!-- id: no-multilabel -->

**Cause**: the installed version is too old. Multi-label classification was added in v0.6.4.

**Fix**: update to the latest version. Labeled detection, segmentation and keypoint projects can be converted on the data page with "Convert to a multi-label classification project". This creates a new project and leaves the original unchanged.

### Can I box one example and have similar objects found automatically?
<!-- id: image-prompt -->

Yes. Since v0.6.14, "AI assist" on the annotation page includes "Image prompt": box a few examples and similar objects are found in other images, with no text prompt needed. It was suggested in [issue #2](https://github.com/xiaowu-iot/wulabel/issues/2).

### Can it read sizes or gauge values and decide whether they are within limits?
<!-- id: read-values -->

**Symptom**: the model should judge the dimensions of a pit, a gauge reading or a ruler mark directly.

**Cause**: the models you train recognize what is in the picture and where it is. They cannot read exact values and do not know the required value at each site. Perspective and distance also make measuring from a photo unreliable.

**Fix**: use Wulabel to train a model that finds the object, such as a gauge or a ruler. Let your own program read the value (OCR or manual entry) and compare it with the requirement. The inference service package has an HTTP API for this.

If you only need "pass" or "fail" and the difference is visible in the picture, use image classification.

## Video streams

### Extracting frames from an RTSP stream times out
<!-- id: rtsp-timeout -->

**Symptom**: Wulabel reports a timeout or cannot read the live stream from a camera.

**Cause**: in older versions the timeout setting had no effect, and only TCP was used, which some cameras do not accept.

**Fix**:

1. Update to v0.4.2 or later. If TCP fails, UDP is tried automatically.
2. Open the same address in VLC. If VLC cannot play it either, check the user name, password, IP address and port, and whether the PC and the camera are on the same network.
3. Escape special characters in the password such as `@`, `#` and `/`. For example, write `@` as `%40`.

**Fixed in**: v0.4.2.

## Deployment and the inference service package

### How do I set the minimum number of matching frames in the inference service package?
<!-- id: min-frames -->

**Symptom**: batch recognition lets you require a minimum number of matching frames, but the export form of the service package has no such option.

**Fix**: folder mode of the service package supports it. Add one line to the configuration.

1. Open `config.json` in the package, find the `watch` section and add `min_frames`:

```json
"watch": {
  "dir": "D:/folder-to-watch",
  "out": "watch_results",
  "every": 1.0,
  "interval": 10,
  "settle": 5,
  "min_frames": 2
}
```

2. Save the file, stop the service and run `run.bat` again.

Notes:

- Frames are counted over the whole video and do not need to be consecutive.
- An image has only one frame. With a value of 2 or more, every image in the folder is reported as having no target.
- Videos that were already processed are not processed again. To redo them, stop the service, delete `.wulabel-watch.json` in `watch_results` and start it again.
- This applies to folder mode only. Live streams are judged frame by frame and currently have no such option.

**Available since**: v0.6.8.

### The service log keeps saying the connection failed and retries every 10 seconds
<!-- id: connection-failed -->

**Cause**: the address of that stream cannot be opened.

**Fix**:

- Local video: enter the path of the video file itself, including the extension such as `.mp4`. A folder path does not work. For a whole folder, use "Batch recognition" on the deployment page or folder mode of the service package.
- Camera: check the user name, password, IP address and port, and make sure the PC on site can reach the camera. Try the same address in VLC first.

## How to report a problem

1. Click "Feedback" at the top right of the app and describe the problem. Keep the screenshot and log options ticked; they help us find the cause quickly.
2. Leave your email address and we will tell you the result. Without contact details we cannot reply.
3. Or open an [issue](https://github.com/xiaowu-iot/wulabel/issues) on GitHub with the app version, operating system, GPU model and the full error message.

Feedback sends only your description, the screenshot and the logs, never your project images or annotations.
