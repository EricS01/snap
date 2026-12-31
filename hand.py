"""A hand made of scan lines. Give it joint angles, get back points on its skin.

Units are centimeters. y runs up the fingers, x toward the thumb, z out of the palm.
"""
import numpy as np

F = np.float32
RAD = np.pi / 180

#            knuckle            bone lengths      radius at knuckle, joint, joint, tip
FINGERS = {
    "index":  ((2.75, 8.8, .05), (4.2, 2.5, 1.9), (1.08, .97, .84, .66)),
    "middle": ((.75, 9.2, .20),  (4.7, 2.9, 2.0), (1.10, .99, .86, .68)),
    "ring":   ((-1.25, 8.7, .10), (4.3, 2.7, 2.0), (1.03, .93, .81, .64)),
    "pinky":  ((-3.05, 7.7, -.1), (3.4, 1.9, 1.7), (.90, .79, .70, .56)),
}
THUMB = ((2.3, 2.3, .7), (4.4, 3.3, 2.4), (1.40, 1.16, 1.06, .80))
NAMES = ["thumb"] + list(FINGERS)

# Joint angles in degrees. Fingers: knuckle bend, sideways spread, middle joint, end joint.
# Thumb: swing out, lift off the palm, twist of the bending axis, middle joint, end joint.
POSES = {
    "ready": dict(index=(38, 6, 34, 14), middle=(58, 1, 44, 22), ring=(74, -3, 92, 46), pinky=(76, -8, 90, 46), thumb=(30, 48, 90, 12, 8)),
    "snapped": dict(index=(26, 9, 30, 12), middle=(84, 1, 100, 62), ring=(80, -3, 98, 50), pinky=(80, -8, 96, 48), thumb=(42, 34, 80, 4, -12)),
    "fist": dict(index=(86, 1, 102, 58), middle=(88, 0, 104, 58), ring=(88, -1, 104, 58), pinky=(88, -3, 100, 54), thumb=(26, 52, 40, 46, 46)),
    "claw": dict(index=(6, 15, 34, 22), middle=(2, 3, 34, 22), ring=(6, -10, 36, 22), pinky=(8, -25, 36, 22), thumb=(40, 34, 70, 10, 30)),
    "open": dict(index=(-6, 13, 8, 4), middle=(-6, 2, 8, 4), ring=(-6, -9, 9, 4), pinky=(-4, -23, 10, 5), thumb=(44, 20, 70, 0, 0)),
}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def turn(v, axis, a):
    """Rotates v around an axis (Rodrigues)."""
    return v * np.cos(a) + np.cross(axis, v) * np.sin(a) + axis * np.dot(axis, v) * (1 - np.cos(a))


def rot(yaw=0., pitch=0., roll=0.):
    y, p, r = np.array([yaw, pitch, roll]) * RAD
    Y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    R = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return R @ P @ Y


def bones(pose):
    """The 21 joints: wrist, then four per digit, plus the sideways axis of every digit."""
    joints, side = [np.zeros(3)], {}
    base, lens, _ = THUMB
    out, lift, twist, a, b = np.array(pose["thumb"]) * RAD
    d = np.array([np.sin(out) * np.cos(lift), np.cos(out) * np.cos(lift), np.sin(lift)])
    n = unit(np.cross(d, [0, 0, 1.]))
    n = turn(n, d, twist)
    p = np.array(base)
    joints.append(p)
    for l, bend in zip(lens, (0, a, b)):
        d = turn(d, n, bend)
        p = p + d * l
        joints.append(p)
    side["thumb"] = n
    for name, (base, lens, _) in FINGERS.items():
        a, s, b, c = np.array(pose[name]) * RAD
        p, th = np.array(base), 0.
        joints.append(p)
        for l, bend in zip(lens, (a, b, c)):
            th += bend
            p = p + l * np.array([np.sin(s) * np.cos(th), np.cos(s) * np.cos(th), np.sin(th)])
            joints.append(p)
        side[name] = np.array([np.cos(s), -np.sin(s), 0])
    return np.array(joints), side


def solve_thumb(pose, spot, comfort, face=0.):
    """Bends the thumb until its tip reaches a spot. comfort = the angles it would rather have."""
    rng, best = np.random.default_rng(3), np.array(comfort, float)

    def miss(th):
        j, _ = bones({**pose, "thumb": th})
        strain = np.sum(((np.asarray(th) - comfort) / np.array([30, 30, 40, 25, 25])) ** 2)
        along = unit(j[4] - j[3]) @ unit(j[12] - j[11])          # for a snap, both tips point the same way
        return max(np.linalg.norm(j[4] - spot(j)) - .02, 0) ** 2 + face * (1 - along) + .02 * strain

    e, step = miss(best), 14.
    for _ in range(5000):
        c = best + rng.normal(0, step, 5) * (rng.random(5) < .5)
        m = miss(c)
        if m < e:
            best, e = c, m
        step = max(.3, step * .9992)
    return {**pose, "thumb": tuple(best)}


def pad(j):
    """Where the thumb tip rests when it presses on the middle fingertip."""
    away = unit(j[2] * .5 + j[3] * .5 - j[12])
    return j[12] + away * (THUMB[2][3] + FINGERS["middle"][2][3]) * .93


def over(j):
    """Across the front of the curled index and middle finger, like a real fist."""
    mid = (j[6] + j[7] + j[10] + j[11]) / 4
    return mid + np.array([.35, -.55, 1.55])


POSES["ready"] = solve_thumb(POSES["ready"], pad, (34, 50, 90, 14, 10), .25)
POSES["fist"] = solve_thumb(POSES["fist"], over, (24, 58, 100, 34, 42))


def mix(a, b, t):
    a, b = (POSES[p] if isinstance(p, str) else p for p in (a, b))
    return {k: tuple(np.array(a[k], float) * (1 - t) + np.array(b[k], float) * t) for k in a}


# ---------------------------------------------------------------- skin

def cone(p, a, b, ra, rb):
    """Distance to a limb that goes from a (radius ra) to b (radius rb)."""
    ab = (b - a).astype(F)
    t = np.clip(((p - a.astype(F)) @ ab) / float(ab @ ab), 0, 1)
    return np.linalg.norm(p - a.astype(F) - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


def blend(ds, k):
    ds = np.stack(ds)
    m = ds.min(0)
    return m - k * np.log(np.exp(-(ds - m) / k).sum(0))


def palm(p, j):
    v = lambda *c: np.array(c, float)
    d = [cone(p, v(-1.2 + .9 * i, .6, -.1), np.array(FINGERS[n][0]) - v(0, .5, .1), 1.15, r) for i, (n, r) in enumerate((("pinky", .92), ("ring", 1.02), ("middle", 1.1), ("index", 1.06)))]
    d += [cone(p, v(-2.0, 1.6, .55), v(-2.75, 5.6, .45), 1.05, .85)]                      # heel of the hand
    d += [cone(p, np.array(j[1]) - v(.5, .6, .3), j[1] * .35 + j[2] * .65, 1.2, 1.35)]    # thumb muscle
    d += [cone(p, v(1.6, 7.0, .1), j[1] * .5 + j[2] * .5, .7, .8)]                        # web between thumb and index
    d += [cone(p * np.array([.60, 1, 1], F), v(-.05, 1.2, 0), v(-.05, -14, 0), 1.50, 2.25)]  # wrist and forearm, wider than deep
    return blend(d, .40)


def limb(p, j, k):
    """One digit (k = 0 thumb .. 4 pinky)."""
    r = THUMB[2] if k == 0 else FINGERS[NAMES[k]][2]
    a = j[1 + 4 * k:5 + 4 * k]
    d = [cone(p, a[i], a[i + 1], r[i], r[i + 1]) for i in range(3)]
    d += [np.linalg.norm(p - a[i].astype(F), axis=1) - r[i] * 1.02 for i in (1, 2)]       # knuckles
    return blend(d, .14)


def distance(p, j, own=None):
    """Distance to the skin. own = only the digit each point grew on, so touching fingers do not melt together."""
    hand = palm(p, j)
    if own is None:
        return np.min([blend([limb(p, j, k), hand], .22) for k in range(5)], 0)
    d = hand.copy()
    near = (own == 5) & (p[:, 1] > .5)
    if near.any():
        d[near] = np.min([blend([limb(p[near], j, k), hand[near]], .22) for k in range(5)], 0)
    for k in range(5):
        at = own == k
        if at.any():
            d[at] = blend([limb(p[at], j, k), hand[at]], .22)
    return d


class Skin:
    """Points laid out in rings, so the hand looks like something a scanner is sweeping over."""

    def __init__(self, gap=.15, per_cm=26, loose=.22, seed=5):
        rng = np.random.default_rng(seed)
        own, s, a, mark = [], [], [], []
        for k, name in enumerate(NAMES):
            _, lens, r = THUMB if k == 0 else FINGERS[name]
            total = sum(lens) + r[3]
            for q in np.arange(-1.3, total - .02, gap * .85):
                n = int(2 * np.pi * np.mean(r) * per_cm)
                own += [k] * n; s += [q] * n; a += list(rng.random(n) * 2 * np.pi)
        for q in np.arange(-12.5, 10.4, gap):
            n = int(20 * per_cm)
            own += [5] * n; s += [q] * n; a += list(rng.random(n) * 2 * np.pi)
        self.own, self.s, self.a = np.array(own), np.array(s, F), np.array(a, F)
        off = rng.random(len(own)) < loose
        self.s = self.s + np.where(off, rng.normal(0, gap, len(own)), rng.normal(0, .007, len(own))).astype(F)
        self.weight = np.where(off, .45, 1.).astype(F)
        self.n = len(own)

    def place(self, pose):
        """Skin points, their outward directions, how bright each may be, and the 21 joints."""
        j, side = bones(pose)
        p, up = np.zeros((self.n, 3), F), np.zeros((self.n, 3), F)
        detail = np.ones(self.n, F)
        for k, name in enumerate(NAMES):
            at = np.flatnonzero(self.own == k)
            _, lens, r = THUMB if k == 0 else FINGERS[name]
            a, s, ang = j[1 + 4 * k:5 + 4 * k], self.s[at], self.a[at]
            ends = np.cumsum(lens)
            seg = np.clip(np.searchsorted(ends, s), 0, 2)
            t = (s - np.r_[0, ends][seg]) / np.array(lens)[seg]
            before = unit(a[0] - np.array([-.05, .4, .1])) if k else unit(a[1] - a[0])
            dirs = np.array([before] + [unit(a[i + 1] - a[i]) for i in range(3)])
            c, d = a[0] + s[:, None] * dirs[0], np.repeat(dirs[:1], len(s), 0)
            for i, corner in enumerate(np.r_[0, ends[:2]]):            # walk along the bones, rounding every bend
                w = r[i] * .95
                u = np.clip((s - corner + w) / (2 * w), 0, 1)[:, None]
                arc = (1 - u) ** 2 * (a[i] - w * dirs[i]) + 2 * u * (1 - u) * a[i] + u ** 2 * (a[i] + w * dirs[i + 1])
                in_bend, after = (u[:, 0] > 0) & (u[:, 0] < 1), u[:, 0] >= 1
                c[in_bend], c[after] = arc[in_bend], (a[i] + (s - corner)[:, None] * dirs[i + 1])[after]
                d = np.where(u > 0, dirs[i] * (1 - u) + dirs[i + 1] * u, d)
            d = unit(d)
            sd = unit(side[name] - (d @ side[name])[:, None] * d)
            bk = np.cross(d, sd)
            rad = np.interp(s, np.r_[0, ends], r)
            past = np.clip((s - ends[2]) / r[3], 0, 1)
            rad = rad * np.sqrt(np.maximum(1 - past ** 2, .0004))
            o = np.cos(ang)[:, None] * sd + np.sin(ang)[:, None] * bk
            p[at], up[at] = c + o * rad[:, None], o
            # nail: a bright rim on the back of the last bone. bk points away from the palm or toward it, so check.
            back = np.sign(-(bk[-1] @ np.cross(sd[-1], a[3] - a[2])) or 1.)
            e = ((t - .80) / .36) ** 2 + ((np.mod(ang - back * np.pi / 2 + np.pi, 2 * np.pi) - np.pi) / .86) ** 2
            last = seg == 2
            detail[at] *= np.where(last & (np.abs(e - 1) < .16), 1.9, np.where(last & (e < .84), 1.25, 1.))
            for c in ends[:2]:
                detail[at] *= 1 - .35 * np.exp(-((s - c) / .10) ** 2)
        at = np.flatnonzero(self.own == 5)
        s, ang = self.s[at], self.a[at]
        wide = np.interp(s, [-12.5, 0, 3, 8, 10.4], [3.2, 2.5, 3.6, 4.4, 4.0])
        p[at] = np.stack([np.cos(ang) * wide - .1, s, np.sin(ang) * 1.6], 1)
        up[at] = np.stack([np.cos(ang) * .5, 0 * ang, np.sin(ang)], 1)
        for i in range(5):                                           # slide every point onto the skin
            dist = distance(p, j, self.own)
            g = np.stack([distance(p + np.eye(3, dtype=F)[c] * .02, j, self.own) - dist for c in range(3)], 1) / .02
            g = unit(g)
            p -= g * np.clip(dist, -1.2, 1.2)[:, None]
        up = g
        dist = distance(p, j, self.own)
        shown = (np.abs(dist) < .05) & (distance(p, j) > -.12)       # drop what ended up inside another part
        shown &= ~((self.own == 5) & (p[:, 1] > 9.9))
        detail *= np.clip((p[:, 1] + 11.5) / 7, 0, 1)                # the forearm fades out
        return p, up.astype(F), detail * self.weight * shown, j
