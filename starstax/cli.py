"""Command-line interface (batch / headless use).

Examples
--------
  python -m starstax.cli stack "D:/Seestar/M 81_sub" -o M81.fit --render M81.jpg
  python -m starstax.cli process M81.fit -o M81.tif --set stretch=0.6 star_intensity=0.7
  python -m starstax.cli combine M81.fit "D:/Seestar/M 81" -o M81_combined.fit
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from .processing import Params, Processor, save_image
from .stacker import StackConfig, Stacker, load_stack, save_stack


def _progress():
    last = [0.0]

    def cb(label, done, total):
        now = time.time()
        if done == total or now - last[0] > 1.0:
            last[0] = now
            print(f"  {label}: {done}/{total}", flush=True)
    return cb


def _params(proc: Processor, sets: list[str]) -> Params:
    p = proc.auto_params()
    for item in sets or []:
        k, _, v = item.partition("=")
        if not hasattr(p, k):
            raise SystemExit(f"Unknown parameter '{k}'. Valid: {', '.join(vars(p))}")
        cur = getattr(p, k)
        setattr(p, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(float(v)))
    return p


def cmd_stack(a) -> None:
    st = Stacker(a.folder, log=lambda m: print(m, flush=True))
    groups = st.scan(a.threads)
    if not groups:
        raise SystemExit("No light frames found.")
    for k, v in groups.items():
        print(f"group [{k}]: {len(v)} frames")
    cfg = StackConfig(threads=a.threads, keep_percent=a.keep, kappa=a.kappa,
                      fixed_pattern=not a.no_fpn, hot_pixels=not a.no_fpn,
                      weighting=not a.no_weights, auto_reject=not a.no_reject, group=a.group,
                      drizzle=a.drizzle, pixfrac=a.pixfrac)
    res = st.stack(cfg, _progress())
    out = a.output or os.path.join(os.getcwd(), f"{(res.meta.get('OBJECT') or 'stack').replace(' ', '')}.fit")
    save_stack(res, out)
    print(f"Saved linear stack: {out}")
    if a.render:
        proc = Processor(res.image, res.coverage, res.meta)
        save_image(a.render, proc.render(_params(proc, a.set), "Final"))
        print(f"Saved image: {a.render}")


def cmd_process(a) -> None:
    img, cov, hdr = load_stack(a.input)
    proc = Processor(img, cov, hdr)
    p = _params(proc, a.set)
    save_image(a.output, proc.render(p, a.view))
    print(f"Saved {a.output}")


def cmd_combine(a) -> None:
    from . import combine as cb
    img, cov, hdr = load_stack(a.input)
    meta = dict(hdr)
    sessions = cb.sessions_from_meta(meta)
    sources = []
    for item in a.stacks:
        if os.path.isdir(item):
            sources += cb.find_candidates(item)
        else:
            sources.append(cb.describe(item))
    if not sources:
        raise SystemExit("No stacks to combine.")
    if sessions is None:
        # older stack: assume it holds every night of the raw folders given and of
        # the Seestar stacks' "_sub" sibling folders
        sessions, used = cb.infer_raw_sessions(
            sources, [cb.logged_source(a.input)] + [d for d in a.stacks if os.path.isdir(d)])
        if used:
            print("Note: this stack doesn't record its nights; assuming it contains every "
                  "night of the raw frames in: " + ", ".join(used))
    cb.plan(meta, sessions, sources)
    if a.all:
        for s in sources:
            s.use = True
    print(cb.CAVEAT)
    if sessions is None:
        print("WARNING: this stack doesn't record its nights; overlap with raw frames can't be checked.")
    for s in sources:
        print(f"  {'use ' if s.use else 'skip'} {s.name}  {s.frames} frames  {s.note}")
    if not any(s.use for s in sources):
        raise SystemExit("Nothing to add: none of these stacks brings new light "
                         "(use --all to force).")
    res = cb.combine(img, cov, meta, sources, sessions, a.threads, _progress(),
                     log=lambda m: print(m, flush=True))
    for s in sources:
        if s.use:
            print(f"  {s.name}: {s.status}")
    save_stack(res, a.output)
    print(f"Saved combined stack: {a.output}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="starstax", description="Seestar S50 stacking & processing")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stack", help="stack a folder of Light_*.fit frames")
    s.add_argument("folder")
    s.add_argument("-o", "--output", help="linear stack FITS path")
    s.add_argument("--render", help="also save a processed image (.tif/.png/.jpg)")
    s.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    s.add_argument("--keep", type=float, default=100.0, help="keep best N%% of frames")
    s.add_argument("--kappa", type=float, default=2.8)
    s.add_argument("--group", help="filter/exposure group key (default: largest)")
    s.add_argument("--drizzle", type=float, default=0.0,
                   help="drizzle output scale: 1 (Bayer drizzle), 1.5 or 2 (default: off)")
    s.add_argument("--pixfrac", type=float, default=0.75, help="drizzle drop size (0.3-1)")
    s.add_argument("--no-fpn", action="store_true", help="disable hot-pixel / pattern removal")
    s.add_argument("--no-weights", action="store_true")
    s.add_argument("--no-reject", action="store_true")
    s.add_argument("--set", nargs="*", help="processing levers, e.g. stretch=0.6")
    s.set_defaults(func=cmd_stack)
    p = sub.add_parser("process", help="process a linear stack into a picture")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--view", default="Final")
    p.add_argument("--set", nargs="*", help="processing levers, e.g. stretch=0.6")
    p.set_defaults(func=cmd_process)
    c = sub.add_parser("combine", help="add finished stacks (e.g. Seestar Stacked_*.fit) "
                                       "to a StarStax stack")
    c.add_argument("input", help="StarStax linear stack (.fit)")
    c.add_argument("stacks", nargs="+",
                   help="stack files, or folders (a raw '_sub' folder finds its Seestar stacks)")
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--all", action="store_true",
                   help="use every stack given, even duplicates (not recommended)")
    c.add_argument("--threads", type=int, default=4)
    c.set_defaults(func=cmd_combine)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main(sys.argv[1:])
