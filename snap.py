"""A hand snaps its fingers, shatters, and every piece is tracked until it is back.

    python snap.py --still 0 .8 3.3     pictures at those seconds, side by side
    python snap.py --draft              half size, for checking movement
    python snap.py                      full 1080x1920 video, upload copy and cover

Everything lands in out/.
"""
import argparse, os, subprocess, time
from multiprocessing import Pool
import cv2
import numpy as np
import draw, sim, sound

_job = {}


def _init(path, half):
    cv2.setNumThreads(1)
    _job.update(sc=draw.Scene(path), half=half)


def _frame(f):
    img = draw.frame(_job["sc"], f)
    return cv2.resize(img, (draw.W // 2, draw.H // 2), interpolation=cv2.INTER_AREA) if _job["half"] else img


def _bytes(f):
    return _frame(f).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--still", type=float, nargs="+")
    a = ap.parse_args()
    t0 = time.time()
    path = sim.run()
    print(f"movement ready, {time.time() - t0:.0f}s")
    os.makedirs("out", exist_ok=True)
    cores = max(1, (os.cpu_count() or 2) - 1)
    if a.still:
        with Pool(min(cores, len(a.still)), _init, (path, len(a.still) > 2)) as pool:
            cv2.imwrite("out/still.png", np.concatenate(pool.map(_frame, [round(t * sim.FPS) % sim.N for t in a.still], chunksize=1), 1))
        return print(f"saved out/still.png, {time.time() - t0:.0f}s")
    out = "out/draft.mp4" if a.draft else "out/snap.mp4"
    w, h = (draw.W // 2, draw.H // 2) if a.draft else (draw.W, draw.H)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(sim.FPS), "-i", "-",
                           "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-c:v", "libx264", "-crf", "20" if a.draft else "15", "-preset", "fast" if a.draft else "slow",
                           "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(cores, _init, (path, a.draft)) as pool:
        for b in pool.imap(_bytes, range(sim.N), chunksize=1):
            ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg could not write the video.")
    sound.for_scene(out, draw.Scene(path))
    if not a.draft:                                                      # a lighter copy to upload, and the cover
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out, "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709",
                        "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "copy", "-movflags", "+faststart", "out/snap-instagram.mp4"], check=True)
        cv2.imwrite("out/snap-cover.png", draw.frame(draw.Scene(path), 0))
    print(f"saved {out}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
