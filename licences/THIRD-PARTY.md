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
| SciPy, with OpenBLAS and parts of the GCC runtime inside | working out who is who | BSD; the rest is in its `LICENSE.txt` |
| ONNX Runtime | runs the networks | MIT |
| DirectML, inside ONNX Runtime for Windows | runs them on a graphics card | Microsoft's licence, in `ThirdPartyNotices.txt` |
| MobileNetV3 weights from timm | starting point of the image networks | Apache-2.0 (`Apache-2.0.txt`) |

Qt, PySide6 and FFmpeg are separate files in `_internal` and may be replaced by your own builds of the same versions.
Their source code: <https://code.qt.io>, <https://ffmpeg.org> and <https://github.com/PyAV-Org/pyav-ffmpeg>. PyAV also
comes with the GPL encoders x264 and x265; the packaged app leaves them out.

Not in the app, only used to make it. The networks were trained on these and on nothing else:

- Simulated matches from Google Research Football (Apache-2.0).
- Eight real matches of SoccerTrack v2 by Atom Scott and others, <https://github.com/AtomScott/SoccerTrack-v2>, licence
  CC BY 4.0, <https://creativecommons.org/licenses/by/4.0/>. Changes made: a moving view was cut out of the whole-pitch
  video, the ball track was refined, and the labels were corrected and converted. The other two matches were used only to
  measure the result.
- 4,092 pictures from 73 short clips of Saudi matches, given by the owner of this project for this purpose. The clips and the
  pictures are not part of this project's files. People and balls in them were labelled with D-FINE
  (<https://github.com/Peterande/D-FINE>, Apache-2.0), then corrected by eye. D-FINE itself is not in the app.
