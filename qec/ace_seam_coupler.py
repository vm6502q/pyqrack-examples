#!/usr/bin/env python3
# ace_seam_coupler.py -- logical COUPLER between the 5-qubit phase-flip
# repetition code across an ACE seam and an ideal in-patch (bulk) qubit B.
#
# Builds on ace_seam_phase5.py (same layout, same checks, same frame
# bookkeeping, same AND-filtered syndrome decoding). The question here is not
# memory but whether the encoded qubit stays protected while a logical
# two-qubit gate acts on it.
#
# Logical gate (X-frame CNOT, "L ^= B"): CX(d, B) on every data qubit d, with
# B as target. A Z on B (an X-value flip) would spread to all five data, but
# B is a bulk qubit. A seam error on any one coupler gate lands on a single
# data qubit, which the code corrects. This is the standard fan-out logical
# CNOT for a repetition code.
#
# Geometry: columns 2 and 5 are both seam columns, so no bulk qubit couples to
# all five data qubits (left-patch qubits can't reach p_R). B sits at (0,0),
# which reaches p_L and the three col-2 seam data directly. The p_R link goes
# through relay H at (0,5), on the other seam:
#     CX(H,B) CX(p_R,H) CX(H,B)  ==  CX(p_R,H) CX(p_R,B)  ==  CX(p_R,B)
# with H prepared in |+> (CX onto a |+> target is the identity). H is reused
# for every coupler call.
#
# Protocol (each shot):
#   logical X value b random; B in |0>_Z, an equal superposition of its X
#   values. R rounds (R odd), each: coupler, optional spectator traffic
#   (--depth), then syndrome extraction + correction (--reps AND filter).
#   Since CX^2 = I, R odd leaves the logical Bell state
#       |b_L>|+>_B + |b^1_L>|->_B,   |0_L> = |+++++>, |1_L> = |----->
#   with stabilizers
#       g1 = (logical X value) XOR (B X value) == b    (code-protected)
#       g2 = Z(p_L)Z(s_top)Z(s_mid)Z(s_bot)Z(p_R)Z(B) == +1
#   One basis per shot, chosen at random. Entanglement witness:
#       F >= P(g1) + P(g2) - 1, and F > 1/2 certifies logical-bulk entanglement.
#   The 4 checks X(d_i)X(d_j) commute with the coupler (it adds B's X value to
#   every data qubit equally), so error correction keeps running mid-coupler.
#
# Baseline: bare s_mid, coupled to the same B by one direct CX(s_mid, B) per
# round. Same R, same witness, traffic exposure-matched on s_mid as in
# phase5. No correction.
#
# --ideal swaps QrackAceBackend for a plain QrackSimulator (no seam), so the
# protocol itself can be checked: both witnesses should read 1.000.

import argparse
import itertools
import math
import random

from pyqrack import QrackAceBackend, QrackSimulator

from ace_seam_phase5 import prob_correct  # same DATA layout and frame convention

ROWS, COLS = 5, 6


def lq(r, c):
    return r * COLS + c


P_L, S_TOP, S_MID, S_BOT, P_R = lq(2, 1), lq(1, 2), lq(2, 2), lq(3, 2), lq(2, 3)
DATA = [P_L, S_TOP, S_MID, S_BOT, P_R]
CHECKS = [(0, 2), (1, 2), (2, 3), (2, 4)]
ANC = [lq(1, 1), lq(0, 2), lq(4, 2), lq(1, 3)]
SPECT = [lq(3, 1), lq(3, 3), lq(0, 1), lq(4, 3)]
BULK = lq(0, 0)   # ideal in-patch qubit (left patch)
RELAY = lq(0, 5)  # other seam column; reaches both B and p_R

_TABLE = {}
for _e in itertools.product((0, 1), repeat=5):
    _s = tuple(_e[i] ^ _e[j] for i, j in CHECKS)
    if _s not in _TABLE or sum(_e) < sum(_TABLE[_s]):
        _TABLE[_s] = _e


class IdealSim(QrackSimulator):
    def cx(self, c, t):
        self.mcx([c], t)


def new_backend(o):
    if o.ideal:
        return IdealSim(ROWS * COLS, is_gpu=False)
    return QrackAceBackend(
        ROWS * COLS,
        long_range_columns=2,
        long_range_rows=4,
        is_torus=True,
        is_gpu=bool(o.gpu),
        use_crossbars=bool(o.crossbars),
        is_error_detection=bool(o.detect),
        is_boundary_repetition_code=bool(o.authority),
    )


_CM = None


def coupling_map(o):
    global _CM
    if _CM is None:
        b = QrackAceBackend(
            ROWS * COLS, long_range_columns=2, long_range_rows=4, is_torus=True,
            is_gpu=bool(o.gpu), use_crossbars=bool(o.crossbars),
            is_error_detection=bool(o.detect), is_boundary_repetition_code=bool(o.authority))
        _CM = set(b.get_logical_coupling_map())
    return _CM


def check_geometry(o):
    cm = coupling_map(o)
    need = [(d, BULK) for d in DATA[:4]] + [(RELAY, BULK), (P_R, RELAY), (S_MID, BULK)]
    need += [(BULK, d) for d in DATA[:4]] + [(BULK, RELAY), (RELAY, P_R), (BULK, S_MID)]
    need += [(a, DATA[i]) for (i, j), a in zip(CHECKS, ANC)]
    need += [(a, DATA[j]) for (i, j), a in zip(CHECKS, ANC)]
    missing = [p for p in need if p not in cm]
    assert not missing, f"pairs not in coupling map: {missing}"


def traffic(b, pairs, depth, data, fr, touch_target=None, strict=False):
    # phase5 rule: skip only gates that would move the logical bit out of a
    # data qubit. strict rule (needed for the g2 witness): data never a target.
    done = touches = 0
    if not pairs:
        return 0
    while (done < depth) if touch_target is None else (touches < touch_target):
        c, t = random.choice(pairs)
        if c in data and (t in data or fr[t][0]):
            continue
        if strict and t in data:
            continue
        b.cx(c, t)
        if S_MID in (c, t):
            touches += 1
        fr[c][0] ^= fr[t][0]
        fr[c][1] ^= fr[t][1]
        done += 1
    return touches


def coupler(b, encoded, fr=None, v=None, gate="cz"):
    # Logical L ^= B.
    #  gate=cx: CX(d, B) fan, reads B's X value by kickback (B exposed to the
    #           seam in X, which the seam does not carry exactly).
    #  gate=cz: CZ(B, d) = H(d) CX(B, d) H(d) fan, flips the logical X value
    #           by B's Z value; B is only ever a Z-control, which the seam
    #           carries exactly. Relay H for p_R starts in |0>:
    #           CX(B,H) CX(H,p_R) CX(B,H) == CX(B,p_R).
    # In --mode value, B holds a known value v and the data frames absorb it.
    if gate == "cz":
        if not encoded:
            b.h(S_MID)
            b.cx(BULK, S_MID)
            b.h(S_MID)
        else:
            for d in (P_L, S_TOP, S_MID, S_BOT):
                b.h(d)
                b.cx(BULK, d)
                b.h(d)
            b.cx(BULK, RELAY)
            b.h(P_R)
            b.cx(RELAY, P_R)
            b.h(P_R)
            b.cx(BULK, RELAY)
        if v:
            for d in (DATA if encoded else [S_MID]):
                fr[d][1] ^= 1
        return
    if not encoded:
        b.cx(S_MID, BULK)
    else:
        for d in (P_L, S_TOP, S_MID, S_BOT):
            b.cx(d, BULK)
        b.cx(RELAY, BULK)
        b.cx(P_R, RELAY)
        b.cx(RELAY, BULK)
    if v:
        for d in (DATA if encoded else [S_MID]):
            fr[d][1] ^= 1


def syndrome_round(b, o, fr):
    det = [1] * 4
    for _rep in range(o.reps):
        for k, ((i, j), a) in enumerate(zip(CHECKS, ANC)):
            b.h(a)
            b.cx(a, DATA[i])
            b.cx(a, DATA[j])
            b.h(a)
            s = int(b.m(a))
            if s:
                b.x(a)
            det[k] &= s ^ fr[DATA[i]][1] ^ fr[DATA[j]][1]
    if o.correct == "syndrome":
        for k, flip in enumerate(_TABLE[tuple(det)]):
            if flip:
                b.z(DATA[k])


def run_shot(o, rounds, encoded, basis, match=None):
    b = new_backend(o)
    data = DATA if encoded else [S_MID]
    fr = {}
    logical = random.randint(0, 1)
    for q in data:
        if logical:
            b.x(q)
        b.h(q)
        fr[q] = [1, 0]
    for q in SPECT:
        v = random.randint(0, 1)
        if v:
            b.x(q)
        b.h(q)
        fr[q] = [0, v]
    if encoded and o.gate == "cx":
        b.h(RELAY)  # relay in |+> (cx gate); stays |0> for cz
    v = None
    if o.mode == "value":
        v = random.randint(0, 1)
        if v:
            b.x(BULK)
        if o.gate == "cx":
            b.h(BULK)  # X eigenstate for the cx fan; Z eigenstate for cz
    # in --mode bell, BULK stays in |0>_Z
    pairs = [(c, t) for c in data + SPECT for t in data + SPECT
             if c != t and (o.ideal or (c, t) in coupling_map(o))]

    touches = []
    for r in range(rounds):
        if o.coupler:
            coupler(b, encoded, fr, v, o.gate)
        touches.append(traffic(b, pairs, o.depth, data, fr,
                               None if match is None else match[r],
                               strict=(o.traffic == "strict" or o.mode == "bell")))
        if encoded:
            if o.correct == "prob":
                prob_correct(b, fr)
            else:
                syndrome_round(b, o, fr)

    if o.mode == "value":
        bits = []
        for q in data:
            b.h(q)
            bits.append(int(b.m(q)) ^ fr[q][1])
        if o.gate == "cx":
            b.h(BULK)
        lg = int(sum(bits) > len(bits) // 2)
        return (lg == logical, int(b.m(BULK)) == v), touches
    if basis == "x":
        bits = []
        for q in data:
            b.h(q)
            bits.append(int(b.m(q)) ^ fr[q][1])
        b.h(BULK)
        bx = int(b.m(BULK))
        lg = int(sum(bits) > len(bits) // 2)
        ok = (lg ^ bx) == logical
    else:
        par = int(b.m(BULK))
        for q in data:
            par ^= int(b.m(q))
        ok = par == 0
    return ok, touches


def eps_per_round(p, rounds):
    if p >= 0.5:
        return float("nan")
    return (1 - (1 - 2 * p) ** (1.0 / rounds)) / 2


def main_value(o):
    print(f"{'R':>3} {'bare err':>15} {'logical err':>15} {'eps/rd bare':>12} {'eps/rd log':>11}  "
          f"{'B err(bare/enc)':>15}  verdict")
    n = o.shots
    for R in [int(x) for x in o.scan.split(",")]:
        lerr = berr = bq_b = bq_e = 0
        for _ in range(n):
            (okl, okB), touches = run_shot(o, R, True, None)
            lerr += not okl
            bq_e += not okB
            (okbl, okbB), _ = run_shot(o, R, False, None, match=touches)
            berr += not okbl
            bq_b += not okbB
        pl, pb = lerr / n, berr / n
        sl = math.sqrt(pl * (1 - pl) / n)
        sb = math.sqrt(pb * (1 - pb) / n)
        sig = 2 * math.sqrt(sl**2 + sb**2) + 1e-12
        v = "GAIN" if pb - pl > sig else ("LOSS" if pl - pb > sig else "n.s.")
        print(f"{R:>3} {pb:.4f}+/-{sb:.4f} {pl:.4f}+/-{sl:.4f} "
              f"{eps_per_round(pb, R):>12.4f} {eps_per_round(pl, R):>11.4f}  "
              f"{bq_b / n:>7.3f}/{bq_e / n:<7.3f}  {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=600, help="per basis")
    ap.add_argument("--scan", type=str, default="1,3,5,9", help="odd round counts")
    ap.add_argument("--depth", type=int, default=0, help="spectator CX traffic per round")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--correct", choices=["syndrome", "prob", "none"], default="prob",
                    help="syndrome: min-weight decoding of AND-filtered checks; prob: "
                         "ace_seam_phase5's pseudo-repetition-code correction (prob() peeks, "
                         "simulator affordance; value mode only)")
    ap.add_argument("--crossbars", type=int, default=1)
    ap.add_argument("--detect", type=int, default=1)
    ap.add_argument("--authority", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--coupler", type=int, default=1, help="0: memory only (control run)")
    ap.add_argument("--traffic", choices=["phase5", "strict"], default="phase5",
                    help="phase5: spectators may also act on data (as in ace_seam_phase5.py); "
                         "strict: data never a target (required for --mode bell)")
    ap.add_argument("--gate", choices=["cz", "cx"], default="cz")
    ap.add_argument("--mode", choices=["value", "bell"], default="value",
                    help="value: B in a random X eigenstate, check logical and B values; "
                         "bell: B in |0>_Z, entanglement witness (needs odd R)")
    ap.add_argument("--ideal", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    o = ap.parse_args()
    if o.seed is not None:
        random.seed(o.seed)
    check_geometry(o)

    print("config:", vars(o))
    if o.mode == "value":
        return main_value(o)
    assert o.gate == "cx", "--mode bell is implemented for the cx fan"
    assert o.correct != "prob", "prob correction assumes product data states"
    print(f"{'R':>3} | {'bare g1':>7} {'bare g2':>7} {'F_bare>=':>15} | "
          f"{'log g1':>7} {'log g2':>7} {'F_log>=':>15} | verdict")
    n = o.shots
    for R in [int(x) for x in o.scan.split(",")]:
        assert R % 2 == 1, "use odd R (the coupler is applied once per round)"
        res = {(e, bs): 0 for e in (0, 1) for bs in "xz"}
        for bs in "xz":
            for _ in range(n):
                ok, touches = run_shot(o, R, True, bs)
                res[(1, bs)] += ok
                okb, _ = run_shot(o, R, False, bs, match=touches)
                res[(0, bs)] += okb
        out = []
        for e in (0, 1):
            p1, p2 = res[(e, "x")] / n, res[(e, "z")] / n
            f = p1 + p2 - 1
            sf = math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
            out.append((p1, p2, f, sf))
        (b1, b2, fb, sb), (l1, l2, fl, sl) = out
        sig = 2 * math.sqrt(sb**2 + sl**2) + 1e-12
        v = "GAIN" if fl - fb > sig else ("LOSS" if fb - fl > sig else "n.s.")
        ent = "entangled" if fl - 2 * sl > 0.5 else ""
        print(f"{R:>3} | {b1:7.4f} {b2:7.4f} {fb:7.4f}+/-{sb:.4f} | "
              f"{l1:7.4f} {l2:7.4f} {fl:7.4f}+/-{sl:.4f} | {v} {ent}")


if __name__ == "__main__":
    main()
