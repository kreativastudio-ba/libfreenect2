#!/usr/bin/env python3
"""Synthetic Kinect v2 body data generator.

  python3 generate.py --count N --seed S --out DIR --workers K [--threads T] [--blender /usr/bin/blender]

Runs K headless Blender processes (--factory-startup; never touches a running Blender). Deterministic per seed:
sample i depends only on (seed, i). Resumable: finished samples (joints.json present) are skipped, so re-running the
same command continues an interrupted run. Writes DIR/manifest.jsonl + DIR/info.json at the end.
"""
import argparse, glob, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--count', type=int, required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=0, help='Cycles CPU threads per worker (0 = cores / workers)')
    ap.add_argument('--blender', default='blender')
    a = ap.parse_args()
    if not os.path.exists(os.path.join(common.CACHE, 'motion.npz')):
        sys.exit(f'assets missing: run fetch_assets.py first (cache: {common.CACHE})')
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    info_path = os.path.join(out, 'info.json')
    if os.path.exists(info_path):
        old = json.load(open(info_path))
        if old['seed'] != a.seed:
            sys.exit(f'{out} was generated with seed {old["seed"]}; refusing to mix seeds')
    threads = a.threads or max(1, (os.cpu_count() or 4) // a.workers)
    done0 = len(glob.glob(os.path.join(out, '*', '*_joints.json')))
    t0 = time.time()
    procs = []
    for k in range(a.workers):
        log = open(os.path.join(out, f'worker{k}.log'), 'w')
        procs.append(subprocess.Popen(
            [a.blender, '-b', '--factory-startup', '--python', os.path.join(HERE, 'worker.py'), '--',
             '--out', out, '--seed', str(a.seed), '--count', str(a.count), '--worker', str(k), '--workers', str(a.workers),
             '--threads', str(threads)], stdout=log, stderr=subprocess.STDOUT))
    while any(p.poll() is None for p in procs):
        time.sleep(5)
        n = len(glob.glob(os.path.join(out, '*', '*_joints.json')))
        dt = time.time() - t0
        print(f'\r{n}/{a.count} samples, {(n - done0) / max(dt, 1e-6):.2f}/s', end='', flush=True)
    print()
    bad = [k for k, p in enumerate(procs) if p.returncode != 0]
    if bad:
        sys.exit(f'workers {bad} failed, see {out}/worker*.log (re-run the same command to resume)')
    dt = time.time() - t0
    # manifest: one line per sample
    rows, nbytes = [], 0
    for i in range(a.count):
        pre = common.sample_prefix(out, i)
        js = json.load(open(pre + '_joints.json'))
        files = {k: os.path.relpath(f'{pre}_{k}', out) for k in
                 ('depth.png', 'depth_clean.png', 'ir.png', 'parts.png', 'person.png', 'joints.json')}
        nbytes += sum(os.path.getsize(os.path.join(out, f)) for f in files.values())
        rows.append(dict(id=i, files=files, people=len(js['people']), desk=js['camera']['desk'],
                         seated=[p['seated'] for p in js['people']],
                         visible_joints=[sum(v == 2 for v in p['kinect_joints']['vis']) for p in js['people']]))
    with open(os.path.join(out, 'manifest.jsonl'), 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    new = a.count - done0
    info = dict(seed=a.seed, count=a.count, ir_params=common.ir_params(), size=[common.W, common.H],
                parts=[[i, n, c] for i, n, c in common.PARTS], kinect_joints=[n for n, _ in common.KINECT_JOINTS],
                wholebody=[n for n, _ in common.COCO_WB], wholebody_index=common.COCO_WB_INDEX,
                bytes_per_sample=nbytes / max(a.count, 1),
                last_run=dict(new_samples=new, seconds=round(dt, 1), samples_per_s=round(new / max(dt, 1e-6), 3),
                              workers=a.workers, threads=threads))
    common.write_json(info_path, info)
    print(f'{new} new samples in {dt:.0f}s = {new / max(dt, 1e-6):.2f}/s; {nbytes / max(a.count, 1) / 1024:.0f} KiB/sample')


if __name__ == '__main__':
    main()
