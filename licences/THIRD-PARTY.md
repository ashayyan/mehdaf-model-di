# Work of others in OnBall

The packaged app contains these. Their own licence texts are in the folders ending in `.dist-info` and in
`onnxruntime` inside the app's `_internal` folder, and in this folder.

| Part | Used for | Licence |
|---|---|---|
| Python | runs the app | PSF licence |
| Qt and PySide6 (Essentials) | the windows and buttons | LGPL-3.0 (`LGPL-3.txt`, which builds on `GPL-3.txt`) |
| PyAV | reading video | BSD |
| FFmpeg, inside PyAV and OpenCV | decoding video | LGPL-2.1 or later (`LGPL-2.1.txt`) |
| OpenCV | image work | Apache-2.0 |
| NumPy | numbers | BSD |
| ONNX Runtime | runs the networks | MIT |
| DirectML, inside ONNX Runtime for Windows | runs them on a graphics card | Microsoft's licence, in `ThirdPartyNotices.txt` |
| MobileNetV3 weights from timm | starting point of the image networks | Apache-2.0 (`Apache-2.0.txt`) |

Qt, PySide6 and FFmpeg are separate files in `_internal` and may be replaced by your own builds of the same versions.
Their source code: <https://code.qt.io>, <https://ffmpeg.org> and <https://github.com/PyAV-Org/pyav-ffmpeg>. PyAV also
comes with the GPL encoders x264 and x265; the packaged app leaves them out.

Not in the app, only used to make it: the simulated matches come from Google Research Football (Apache-2.0). The
networks were trained on those pictures and on nothing else. A 30-second part of the SoccerTrack v2 demo
(CC BY 4.0, Scott and others) was used to check them on real football.
