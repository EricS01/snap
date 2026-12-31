# Snap

A hand snaps its fingers, shatters into 140,000 specks, and a tracker follows every piece until the hand is back. A 7.5 second video that loops, with sound, in plain Python.

![A hand made of scan lines snaps its fingers and shatters](docs/preview.gif)

**[See it on my site](https://ericsamuel.dev/snap)**

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python snap.py --draft           # half size, under a minute
python snap.py                   # full 1080x1920 video with sound, plus a cover
python snap.py --still 0 3.1     # pictures at those seconds
```

Everything lands in `out/`.

## How it works

- **The hand** is 21 joints with skin grown around them. The points sit in rings, so it looks like a laser scanner is sweeping over it.
- **The movement** is a list of short functions in `sim.py`: `snap`, `shatter`, `chase`, `fist`, `punch`, `impact`, `grab`, `crush`, `hush`, `bang`, `recall`. Each one only turns a few knobs, like how hard the hand pulls its dust back.
- **The dust** follows 84 tracked points. Every speck rides a little behind one of them, on one strand of a braid.
- **The boxes** are the real positions of those 84 points, with their distance from the camera. The dotted lines show where each one goes next. The number on the hand is the share of its dust that is in place.
- **The code on screen** is the real source with real line numbers. The function running right now is always at the top, and the `lock(...)` lines carry live positions.
- **The sound** is math too. Every lock makes a tick, on the side of the screen where the box is.

| File | What it does |
|---|---|
| `hand.py` | The hand: joints, poses, skin |
| `sim.py` | The beats and the physics |
| `draw.py` | Dust, boxes, wires, radar and the code panel |
| `sound.py` | The sound |
| `snap.py` | Runs it all and writes the video |

To make it yours, change the times in `BEATS`, or add a pose to `POSES` in `hand.py`.

---

Made by [Eric Samuel](https://ericsamuel.dev). If you like it, a star would make my day.

The code-wired-to-the-picture look is inspired by [@terneinchernaja](https://www.instagram.com/reel/DhksokquSJ3/). All code here is original and under the MIT License.
