"""The movement. 140,000 specks of dust and 84 tracked points, pushed around by the functions below.

Each beat is one short function. The video shows these exact lines while they run.
"""
import hashlib, os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")             # the work is already split across processes
from multiprocessing import Pool
import numpy as np
import hand
from hand import F, rot, unit

T, FPS, SUB = 7.5, 30, 4                     # seconds, frames per second, steps per frame
N, DT = round(T * FPS), 1 / (30 * 4)
CM = .091                                    # one centimeter of hand, in scene units
TRACKED, STRANDS = 84, 8
BEATS = {"ready": 0., "snap": .60, "shatter": .70, "chase": 1.10, "fist": 2.45, "punch": 2.95,
         "impact": 3.20, "grab": 4.30, "crush": 5.10, "hush": 5.40, "bang": 5.80, "recall": 6.28, "home": 7.20}
NAMES = list(BEATS)


def beat_at(t):
    name = [b for b in NAMES if BEATS[b] <= t + 1e-6][-1]
    return name, t - BEATS[name]


# ------------------------------------------------------------- the beats

def ready(w, u):
    w.grip = 1.0
    w.tense = .004 * np.sin(u * 5.24)


def snap(w, u):
    w.grip = 1.0
    w.pose = mix("ready", "snapped", u / .07)


def shatter(w, u):
    if w.first:
        w.v += burst(w.p, w.snap_at, 7.5)
        w.cv += burst(w.cp, w.snap_at, 9.0)
    w.grip, w.weave = 0, smooth(u / .3)
    w.drag, w.noise = 2.6, 3.0


def chase(w, u):
    w.orbit = 5.2 + 1.5 * u
    w.weave, w.tail = 1.0, .55
    w.drag, w.noise = 1.2, 2.2


def fist(w, u):
    w.pose, w.weave = "fist", 0
    w.grip = smooth(u / .28)
    w.drag = 9.0


def punch(w, u):
    w.grip, w.pose = 1.0, "fist"
    w.reach = (u / .25) ** 2 * 2.5


def impact(w, u):
    if w.first:
        w.v += burst(w.p, w.fist_at, 9.0)
        w.cv += burst(w.cp, w.fist_at, 12.)
    w.orbit = 7.4
    w.weave, w.tail = smooth(u / .3), .85
    w.drag, w.noise = 1.0, 2.6


def grab(w, u):
    w.pose = mix("open", "claw", u / .5)
    w.grip = .62 * smooth(u / .4)
    w.orbit, w.tail = 8.2, .70
    w.weave = 1.0


def crush(w, u):
    w.pose = mix("claw", "fist", u / .2)
    w.weave, w.grip = 0, .62 * (u < .12)
    w.suck = 260 * smooth(u / .2)
    w.drag = 10.


def hush(w, u):
    w.p[:] = w.core + w.speck
    w.v[:], w.cv[:] = 0, 0


def bang(w, u):
    if w.first:
        w.v += w.shell * 13.5
        w.cv += w.cshell * 10.5
    w.drag, w.noise = 3.0, 1.2
    w.brake, w.fall = 1.7, 1.6


def recall(w, u):
    late = w.along * .45
    w.grip = smooth((u - late) / .42)
    w.drag = 3 + 9 * w.grip
    w.noise = 2.0


def home(w, u):
    w.grip = 1.0
    w.settle = smooth(u / .20)


# ------------------------------------------------------------- helpers

def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return (a, b, round(float(smooth(t)) * 12) / 12)


def burst(p, at, speed, seed=[0]):
    """Away from a point, faster for what is close to it, never quite even."""
    d = p - at
    r = np.linalg.norm(d, axis=1, keepdims=True)
    rng = np.random.default_rng(seed[0] + len(p))
    kick = d / (r + .05) + rng.normal(0, .42, p.shape)
    return (kick * speed * (.35 + .9 * rng.random((len(p), 1))) * np.exp(-r * .45)).astype(F)


def flow(p, t, k):
    """Swirling air (an ABC flow, so nothing piles up)."""
    q = p * k + np.array([t * .9, -t * 1.3, t * .7], F)
    s, c = np.sin(q), np.cos(q)
    return np.stack([s[:, 2] + c[:, 1], s[:, 0] + c[:, 2], s[:, 1] + c[:, 0]], 1)


def place_hand(t, w):
    """Where the hand sits: rotation, position and size."""
    name, u = beat_at(t)
    if name in ("fist", "punch", "impact"):
        a = smooth(u / .5) if name == "fist" else 1.
        return rot(-24 + 10 * a, 74, -10 + 14 * a), np.array([.04, .10 - .06 * a, -1.0 + w.reach]), 1.15
    if name in ("grab", "crush", "hush"):
        a = u if name == "grab" else .8 + u
        return rot(-14 + 16 * a, 24 + 12 * a, 10 - 14 * a), np.array([-.05, -.12 + .10 * a, .05 + .30 * a]), .94
    return rot(60, 0, 40 + w.tense * 200), np.array([-.02, .02 + w.tense, 0]), 1.


def _skin(key):
    a, b, t = key
    pose = hand.mix(a, b, t)
    return hand.Skin().place(pose)


class World:
    def __init__(self, part=slice(None)):
        self.skin = hand.Skin()
        n, rng = self.skin.n, np.random.default_rng(11)
        self.p, self.v = np.zeros((n, 3), F), np.zeros((n, 3), F)
        self.cp, self.cv = np.zeros((TRACKED, 3)), np.zeros((TRACKED, 3))
        self.along = np.clip((self.skin.s + 12.5) / 23, 0, 1)[:, None] * .75
        self.along[self.skin.own < 5] = (.62 + .38 * np.clip(self.skin.s / 9, 0, 1))[self.skin.own < 5][:, None]
        self.along = (self.along + rng.random((n, 1)) * .12).astype(F)
        self.core, self.speck = np.array([.02, .10, .35], F), rng.normal(0, .006, (n, 3)).astype(F)
        self.speck[rng.random(n) < .012] *= 90
        self.shell = unit(rng.normal(0, 1, (n, 3))).astype(F) * (rng.random((n, 1)) ** .45).astype(F)
        self.cshell = unit(rng.normal(0, 1, (TRACKED, 3))) * (.55 + .6 * rng.random((TRACKED, 1)))
        self.axis = unit(rng.normal(0, 1, (TRACKED, 3)) + [0, .8, .6])
        # every speck rides behind one tracked point, on one strand of its braid
        self.boss = rng.integers(0, TRACKED, n)
        self.lag = (rng.random(n) ** 1.25).astype(F)
        self.strand = rng.integers(0, STRANDS, n)
        self.stray = rng.random((n, 1)) < .20
        self.rate = (.7 + .6 * rng.random((n, 1))).astype(F)
        for name in ("p", "v", "along", "speck", "shell", "boss", "lag", "strand", "stray", "rate"):
            setattr(self, name, getattr(self, name)[part])
        self.snap_at = self.fist_at = None
        self.first = False

    def knobs(self):
        self.grip, self.weave, self.suck, self.reach, self.tense = 0., 0., 0., 0., 0.
        self.drag, self.noise, self.orbit, self.tail, self.fall, self.settle = 2., 1., 0., .3, 0., 0.
        self.pose, self.brake = "ready", .35


def timeline(w, keys, skins, part=slice(None), pick=None):
    """Steps through the video. At every step: the knobs for this beat, and where the hand's skin is."""
    last = None
    for i in range(N * SUB):
        t = i * DT
        name, u = beat_at(t)
        w.knobs(); w.first = name != last; last = name
        sk, up, seen, j = skins[keys[i]]
        w.reach = (min(u, .25) / .25) ** 2 * 2.5 if name == "punch" else 2.5 if name == "impact" else 0.
        w.tense = .004 * np.sin(u * 5.24) if name == "ready" else 0.
        R, off, size = place_hand(t, w)
        put = lambda q: (((q - np.array([0, 6, 1.5])) @ R.T) * CM * size + off).astype(F)
        jq = put(j)
        w.snap_at, w.fist_at = jq[12], jq[9] * .5 + jq[10] * .5
        yield i, t, name, u, put(sk), up @ R.T, seen, jq


def fly_tracked(w, keys, skins, pick):
    """The 84 tracked points. They lead, the dust follows."""
    C, J = np.zeros((N * SUB, TRACKED, 3), F), np.full((N, 21, 3), np.nan, F)
    for i, t, name, u, q, _, _, jq in timeline(w, keys, skins):
        anchor = np.concatenate([jq, q])
        globals()[name](w, u)
        g = float(np.max(w.grip))
        if name in ("grab", "crush"):                                # joints hold the hand, the rest keeps flying
            g = np.where(np.arange(TRACKED) < 21, g / .62, 0)[:, None]
        fly, drag = 1 - g, float(np.mean(w.drag))
        a = (-w.orbit ** 2 * (w.cp - [0, .06, 0]) + w.orbit * 1.1 * np.cross(w.axis, w.cp)) * fly
        a += (w.noise * 1.6 * flow(w.cp.astype(F), t, 2.1) - w.cv * drag * w.brake) * fly
        a += w.suck * 1.4 * (w.core - w.cp) - w.cv * (14 if w.suck else 0)
        a[:, 1] -= w.fall
        if name == "recall":                                          # joints lock on one after another
            g = smooth((u - np.r_[np.linspace(.12, .5, 21), w.along_picked * .45]) / .36)[:, None]
        a += g * (900 * (anchor - w.cp) - 46 * w.cv)
        w.cv += a * DT
        w.cp += w.cv * DT
        if name in ("ready", "snap", "punch"):
            w.cv, w.cp = np.clip((anchor - w.cp) / DT, -8, 8) * (i > 0), anchor.astype(float)
        elif name == "home":
            w.cp += (anchor - w.cp) * w.settle
        elif name == "hush":
            w.cp[:], w.cv[:] = w.core, 0
        C[i] = w.cp
        if i % SUB == 0:
            J[i // SUB] = jq
    return C, J


def fly_dust(job):
    """One share of the dust, start to finish."""
    path, lo_n, hi_n, keys, skins, C = job
    w = World(slice(lo_n, hi_n))
    burst.__defaults__[0][0] = lo_n
    past = np.concatenate([np.repeat(C[:1], 400, 0), C])             # where the tracked points have been
    P, S = (np.load(path + e, mmap_mode="r+") for e in ("-p.npy", "-s.npy"))
    turns = w.strand * (2 * np.pi / (STRANDS / 2))
    way, axis = np.where(w.strand % 2, 1, -1), w.axis[w.boss].astype(F)
    wide, tied = (.006 + .085 * w.lag ** .8)[:, None], np.where(w.stray, 0, 1).astype(F)
    stats = []
    w.cp, w.cv = np.zeros((1, 3)), np.zeros((1, 3)); w.cshell = np.zeros((1, 3))
    for i, t, name, u, q, up, seen, _ in timeline(w, keys, skins):
        globals()[name](w, u)
        if name in ("ready", "snap", "punch"):
            w.v[:], w.p = 0, q.copy()
        elif name != "hush":
            a = flow(w.p, t, 2.4) * (w.noise * 2.2) + flow(w.p, -t, 6.1) * (w.noise * .9) - w.v * w.drag
            a[:, 1] -= w.fall
            if np.max(w.weave) > 0:                                   # ride the path of a tracked point, a little later
                back = i + 400 - w.lag * (w.tail / DT)
                lo = np.floor(back).astype(int)
                fr = (back - lo)[:, None].astype(F)
                A, B = past[lo, w.boss], past[lo + 1, w.boss]
                d = unit(B - A + 1e-7)
                n1 = unit(np.cross(d, axis))
                ang = (turns + way * back * (DT * 34)).astype(F)[:, None]
                spot = A * (1 - fr) + B * fr + (np.cos(ang) * n1 + np.sin(ang) * np.cross(d, n1)) * wide
                a += (spot - w.p) * ((4 + 696 * tied) * w.rate * w.weave) - w.v * (tied * 34 * w.weave)
            if np.max(w.grip) > 0:
                k = w.grip * (1300 * w.rate)
                if name == "grab":                                    # the rest of the dust keeps storming around the hand
                    k = k * (w.lag[:, None] > .22)
                    a = np.where(k > 0, 0, a)
                a += (q - w.p) * k - w.v * (np.sqrt(k) * 1.7)
            if w.suck:
                a += (w.core + w.speck - w.p) * (w.suck * 2.2 * w.rate) - w.v * 14
            w.v += (a * DT).astype(F)
            w.v *= np.minimum(1, 22 / np.maximum(np.linalg.norm(w.v, axis=1, keepdims=True), 1e-6))
            w.p = (w.p + w.v * DT).astype(F)
            if w.settle:
                w.p += (q - w.p) * w.settle
        if i % SUB == 0:
            f = i // SUB
            held = np.max(w.grip) > 0
            near = np.clip(1 - (np.linalg.norm(w.p - q, axis=1) - .012) / .05, 0, 1) * (seen > 0) if held else np.zeros(len(q))
            P[f, lo_n:hi_n], S[f, lo_n:hi_n, :3], S[f, lo_n:hi_n, 3] = w.p, np.clip(up * 127, -127, 127), near * 127
            stats.append([np.max(w.grip), np.max(w.weave), np.mean(w.drag), w.noise, w.orbit, w.tail, np.linalg.norm(w.v, axis=1).mean(), near.mean()])
    P.flush(); S.flush()
    return stats


def run(cache="cache"):
    """Works out every frame once and stores it, so the pictures can be drawn in parallel."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(cache, hashlib.md5(b"".join(open(os.path.join(here, f), "rb").read() for f in ("sim.py", "hand.py"))).hexdigest()[:10])
    if os.path.exists(path + "-done"):
        return path
    os.makedirs(cache, exist_ok=True)
    for f in os.listdir(cache):
        os.remove(os.path.join(cache, f))
    w, cores = World(), max(1, (os.cpu_count() or 2) - 1)
    n, keys = w.skin.n, []
    for i in range(N * SUB):                                          # every hand shape the video needs
        w.knobs(); w.first = False
        name, u = beat_at(i * DT)
        if name in ("snap", "fist", "punch", "grab", "crush"):
            globals()[name](w, u)
        keys.append(w.pose if isinstance(w.pose, tuple) else (w.pose, w.pose, 0.))
    todo = sorted(set(keys))
    with Pool(cores) as pool:
        skins = dict(zip(todo, pool.map(_skin, todo, chunksize=1)))
        seen = skins[("ready", "ready", 0.)][2]
        pick = np.random.default_rng(4).choice(np.flatnonzero((seen > 0) & (w.skin.s > -6)), TRACKED - 21, replace=False)
        w.along_picked = w.along[pick, 0]
        some = lambda at: {k: (p[at], up[at], s[at], j) for k, (p, up, s, j) in skins.items()}
        C, J = fly_tracked(w, keys, some(pick), pick)
        np.lib.format.open_memmap(path + "-p.npy", "w+", np.float16, (N, n, 3)).flush()
        np.lib.format.open_memmap(path + "-s.npy", "w+", np.int8, (N, n, 4)).flush()
        cuts = np.linspace(0, n, cores * 2 + 1).astype(int)
        stats = pool.map(fly_dust, [(path, a, b, keys, some(slice(a, b)), C) for a, b in zip(cuts, cuts[1:])], chunksize=1)
    np.savez(path + "-c.npz", C=C, J=J, info=np.mean(stats, 0), seen=seen, pick=pick)
    open(path + "-done", "w").close()
    return path


if __name__ == "__main__":
    import time
    t0 = time.time()
    print(run(), f"{time.time() - t0:.0f}s")
