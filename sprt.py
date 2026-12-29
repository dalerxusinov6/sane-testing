#!/usr/bin/env python3
"""Fast A/B test of two UCI builds that stops by itself once the result is clear (SPRT).

  python tools/sprt.py --new target/release/sane --base old/sane --movetime 20 --workers 6

Every random opening is played twice with colours swapped, and the pair's score (0..2) is the statistical unit
(pentanomial GSPRT), which needs fewer games than counting single games. H0: Elo <= elo0, H1: Elo >= elo1.
Results depend on the time control: confirm an accepted change once at a longer --movetime.
"""
import argparse, math, multiprocessing as mp, os, random, time
import chess, chess.engine

RESIGN_CP, RESIGN_PLIES = 1000, 6     # both engines agree on a lost position for this many plies in a row
DRAW_CP, DRAW_PLIES, DRAW_FROM = 8, 12, 80


def opening(eng, rng, plies, limit_cp):
    """Random opening that the base engine considers roughly balanced."""
    while True:
        b = chess.Board()
        for _ in range(plies):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if b.is_game_over():
            continue
        score = eng.analyse(b, chess.engine.Limit(depth=8), game=object())["score"].white().score(mate_score=30000)
        if abs(score) <= limit_cp:
            return b


def play(white, black, start, limit):
    """White's score: 1, 0.5 or 0. `limit` is a chess.engine.Limit or (seconds, increment) for real clocks."""
    b, game = start.copy(), object()
    tc = limit if isinstance(limit, tuple) else None
    clock = {True: tc[0], False: tc[0]} if tc else None
    lost, flat = 0, 0
    while not b.is_game_over(claim_draw=False):
        if b.can_claim_draw() or b.ply() > 400:
            return 0.5
        if tc:
            limit = chess.engine.Limit(white_clock=clock[True], black_clock=clock[False], white_inc=tc[1], black_inc=tc[1])
        t = time.perf_counter()
        r = (white if b.turn else black).play(b, limit, game=game, info=chess.engine.INFO_SCORE)
        if tc:
            clock[b.turn] -= time.perf_counter() - t
            if clock[b.turn] < 0:
                print("lost on time:", "white" if b.turn else "black", flush=True)
                return 0.0 if b.turn else 1.0
            clock[b.turn] += tc[1]
        if r.move is None:
            raise RuntimeError("engine returned no move in " + b.fen())
        s = r.info.get("score")
        cp = s.white().score(mate_score=30000) if s else None
        b.push(r.move)
        if cp is None:
            lost = flat = 0
            continue
        sign = (cp > 0) - (cp < 0)
        lost = (lost + sign if lost * sign >= 0 else sign) if abs(cp) >= RESIGN_CP else 0
        flat = flat + 1 if abs(cp) <= DRAW_CP and b.ply() >= DRAW_FROM else 0
        if abs(lost) >= RESIGN_PLIES:
            return 1.0 if lost > 0 else 0.0
        if flat >= DRAW_PLIES:
            return 0.5
    return {"1-0": 1.0, "0-1": 0.0}.get(b.result(claim_draw=False), 0.5)


def worker(a, wid, stop, out):
    try:
        engines = []
        for path, net, flags in ((a.new, a.new_net, a.new_flags), (a.base, a.base_net, a.base_flags)):
            env = dict(os.environ)
            if net:
                env["SANE_NET"] = os.path.abspath(net)
            if flags >= 0:
                env["SANE_FLAGS"] = str(flags)
            e = chess.engine.SimpleEngine.popen_uci(os.path.abspath(path), env=env)
            e.configure({"Hash": a.hash, "Move Overhead": 0})
            engines.append(e)
        for option in filter(None, a.base_options.split(",")):
            name, value = option.split("=")
            engines[1].configure({name: value if not value.isdigit() else int(value)} if value not in ("true", "false") else {name: value == "true"})
        new, base = engines
        rng = random.Random(a.seed * 1000 + wid)
        limit = tuple(map(float, a.tc.split("+"))) if a.tc else chess.engine.Limit(nodes=a.nodes) if a.nodes else chess.engine.Limit(time=a.movetime / 1000)
        while not stop.is_set():
            start = opening(new if a.base_options else base, rng, a.plies, a.balance)
            out.put((play(new, base, start, limit), 1.0 - play(base, new, start, limit)))
        for e in engines:
            e.quit()
    except Exception as ex:  # reported by the parent, which then stops the test
        out.put(f"worker {wid}: {type(ex).__name__}: {ex}")


def expected(elo):
    return 1 / (1 + 10 ** (-elo / 400))


def elo_of(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / p - 1)


def stats(pairs, elo0, elo1):
    """Mean score per game, Elo with its 95% margins, and the log-likelihood ratio."""
    n = sum(pairs)
    mean = sum(c * i / 4 for i, c in enumerate(pairs)) / n
    var = sum(c * (i / 4 - mean) ** 2 for i, c in enumerate(pairs)) / n
    if var == 0:
        return mean, elo_of(mean), -math.inf, math.inf, 0.0
    se = math.sqrt(var / n)
    s0, s1 = expected(elo0), expected(elo1)
    llr = n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)
    return mean, elo_of(mean), elo_of(mean - 1.96 * se), elo_of(mean + 1.96 * se), llr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new-net", default="", help="net file to use instead of the one compiled in")
    ap.add_argument("--base-net", default="")
    ap.add_argument("--new-flags", type=int, default=-1, help="SANE_FLAGS for that engine")
    ap.add_argument("--base-flags", type=int, default=-1)
    ap.add_argument("--base-options", default="", help="UCI options of the base engine, e.g. UCI_LimitStrength=true,UCI_Elo=2800")
    ap.add_argument("--movetime", type=int, default=20, help="ms per move")
    ap.add_argument("--nodes", type=int, default=0, help="nodes per move instead of a time: compares nets without their speed")
    ap.add_argument("--tc", default="", help="real clocks instead of a fixed time: seconds+increment, e.g. 3+0.03. The fairest test: "
                    "with --movetime an engine that stops early is at a disadvantage")
    ap.add_argument("--workers", type=int, default=6, help="games at once; keep below the number of physical cores")
    ap.add_argument("--max-games", type=int, default=20000)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--elo0", type=float, default=0)
    ap.add_argument("--elo1", type=float, default=5)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--hash", type=int, default=16)
    ap.add_argument("--plies", type=int, default=8)
    ap.add_argument("--balance", type=int, default=120, help="skip openings beyond this many centipawns")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    for net in (a.new_net, a.base_net):
        if net and not os.path.isfile(net):
            raise SystemExit("no such net: " + net)

    lo, hi = math.log(a.beta / (1 - a.alpha)), math.log((1 - a.beta) / a.alpha)
    stop, out = mp.Event(), mp.Queue()
    procs = [mp.Process(target=worker, args=(a, i, stop, out), daemon=True) for i in range(a.workers)]
    t0 = time.time()
    for p in procs:
        p.start()
    pairs, wdl, verdict = [0] * 5, [0, 0, 0], "limit reached, no clear result"

    def report():
        n = 2 * sum(pairs)
        mean, elo, low, high, llr = stats(pairs, a.elo0, a.elo1)
        print(f"{n:6} games  +{wdl[0]} ={wdl[1]} -{wdl[2]}  {100 * mean:.1f}%  Elo {elo:+.1f} [{low:+.1f}, {high:+.1f}]  "
              f"LLR {llr:+.2f} ({lo:.2f}, {hi:.2f})  {(time.time() - t0) / 60:.1f} min", flush=True)

    while True:
        r = out.get()
        if isinstance(r, str):
            verdict = "ERROR " + r
            break
        pairs[round(2 * sum(r))] += 1
        for s in r:
            wdl[0 if s == 1 else 1 if s == 0.5 else 2] += 1
        n = sum(pairs)
        if n % 100 == 0:
            report()
        if n >= 50:  # the variance estimate is unreliable before that
            llr = stats(pairs, a.elo0, a.elo1)[4]
            if llr >= hi:
                verdict = f"ACCEPTED: new is better (H1, Elo >= {a.elo1:g} favoured over <= {a.elo0:g})"
                break
            if llr <= lo:
                verdict = f"REJECTED: no gain (H0, Elo <= {a.elo0:g} favoured over >= {a.elo1:g})"
                break
        if 2 * n >= a.max_games or (a.max_minutes and time.time() - t0 > a.max_minutes * 60):
            break
    if sum(pairs):
        report()
        print("pairs 0/0.5/1/1.5/2:", pairs)
    print(verdict, flush=True)
    stop.set()
    # Let games in progress end so the engines quit cleanly.
    end = time.time() + 20
    while any(p.is_alive() for p in procs) and time.time() < end:
        while not out.empty():
            out.get()
        time.sleep(0.1)
    for p in procs:
        if p.is_alive():
            p.terminate()
    raise SystemExit(verdict.startswith("ERROR"))


if __name__ == "__main__":
    main()
