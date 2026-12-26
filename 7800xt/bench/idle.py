#!/usr/bin/env python3
"""Where the graphics card sits idle or poorly used.  Reads the dump of STRATA_PM4_TIMES (see IDLE.md).

    idle.py DUMP [--anchor REGEX] [--wait REGEX] [--top N] [--csv FILE] [--timeline N]

A round runs from one launch of the anchor kernel to the next.  Nothing here knows the model: the anchor, the round's size and the groups are
worked out from the dump.  In each round every moment is exactly one of: work (some job other than a CPU wait is running), waiting for the CPU
(only wait jobs are running), idle (no job is running).
"""
import argparse, bisect, collections, csv, re, statistics as st, sys
import numpy as np

SIMDS, TICK = 120, 0.01   # RX 7800 XT: 30 WGPs x 4 SIMD32; one tick of the card's clock in us
AQL, DRAIN, LIGHT, FULL, OVER, NOBAR, PACKET = 1, 2, 4, 8, 16, 32, 64
REC = np.dtype([('host', '<u8'), ('kobj', '<u8'), ('ib', '<u4'), ('g', '<u4', 3), ('w', '<u2', 3), ('flags', '<u2'), ('lds', '<u4'),
                ('queue', '<u2'), ('ready', '<u2'), ('start', '<u8'), ('end', '<u8')])

ap = argparse.ArgumentParser(); ap.add_argument('dump'); ap.add_argument('--anchor'); ap.add_argument('--wait', default=r'wait')
ap.add_argument('--log', help="the engine's log of the same run (STRATA_DECODE_TIMING=1), to compare round times")
ap.add_argument('--pause', type=float, default=2.0, help='ms: a round in which the host kept the card waiting longer than this once is left out')
ap.add_argument('--top', type=int, default=25); ap.add_argument('--csv'); ap.add_argument('--timeline', type=int, help='print round N job by job')
o = ap.parse_args()


def plain(k):
    """The kernel's name without namespaces and arguments, template arguments kept."""
    k = k.replace('(anonymous namespace)::', '').replace('strata::kernels::', '').replace('void ', '')
    d = 0
    for i, c in enumerate(k):
        if c == '<': d += 1
        elif c == '>': d -= 1
        elif c == '(' and d == 0: return k[:i]
    return k


def base(k):
    """plain(), template arguments removed too, so that the same kernel at another size is the same group."""
    out, d = '', 0
    for c in k:
        if c == '<': d += 1
        elif c == '>': d -= 1
        elif d == 0: out += c
    return out[:44]


a = np.fromfile(o.dump, REC)
names, clocks = {}, []
for line in open(o.dump + '.kern'):
    p = line.rstrip('\n').split(' ', 2)
    if p[0] == 'K': names[int(p[1])] = p[2]
    elif p[0] == 'C': clocks.append([int(x) for x in line.split()[2:]])
if len(clocks) < 2 or not len(a): sys.exit('empty dump')
rate = (clocks[-1][0] - clocks[0][0]) / (clocks[-1][1] - clocks[0][1]) * 1e9   # card ticks a second, as measured
if abs(rate - 1 / TICK * 1e6) > 1e5: sys.exit(f'the card clock runs at {rate / 1e6:.2f} MHz here, not {1 / TICK:.0f} MHz')
off = st.median(g - s // 10 for g, s, _ in clocks)   # host time (ns) // 10 + off = card ticks

# Barrier packets carry no times.  A job handed over behind one that waits for a signal (another queue, the host) is marked.
behind, pend = [], set()
for q, f in zip(a['queue'].tolist(), a['flags'].tolist()):
    if f & PACKET:
        if f & 128: pend.add(q)
        behind.append(False)
    else: behind.append(q in pend); pend.discard(q)
behind = np.array(behind)
n_packets = int((a['flags'] & PACKET > 0).sum())
keep = (a['flags'] & PACKET) == 0; a = a[keep]; behind = behind[keep]
n_untimed = int(((a['start'] == 0) | (a['end'] == 0)).sum())
keep = (a['start'] > 0) & (a['end'] >= a['start']); a = a[keep]; behind = behind[keep].tolist()
t0 = int(a['start'].min())
N = len(a)
start = (a['start'].astype(np.int64) - t0) * TICK
end = (a['end'].astype(np.int64) - t0) * TICK
sub = (a['host'].astype(np.int64) // 10 + off - t0) * TICK
flags, queue, ib = a['flags'].tolist(), a['queue'].tolist(), a['ib'].tolist()
full = [plain(names.get(k, f'kernel {k:#x}')) for k in a['kobj'].tolist()]
short = [base(k) for k in full]
waves = [max(1, int(g[0] // max(1, w[0])) * int(g[1] // max(1, w[1])) * int(g[2] // max(1, w[2]))) * int(np.ceil(int(w[0]) * int(w[1]) * int(w[2]) / 32))
         for g, w in zip(a['g'].tolist(), a['w'].tolist())]
wgs = [int(g[0] // max(1, w[0]) * (g[1] // max(1, w[1])) * (g[2] // max(1, w[2]))) for g, w in zip(a['g'].tolist(), a['w'].tolist())]
start, end, sub = start.tolist(), end.tolist(), sub.tolist()
is_wait = [bool(re.search(o.wait, s)) for s in short]

# A job launched without waiting for the one before has its end stamped only when that one has finished too (the stamp is "all work up to here done").
# Where the two ends coincide its own time is not known: the median of the same kernel's known times stands in (never more than what was seen).
prev_q, inflated = {}, [False] * N
for i in range(N):
    p = prev_q.get(queue[i])
    if p is not None and flags[i] & (OVER | NOBAR) and end[i] - end[p] < 0.5 and end[p] > start[i]: inflated[i] = True
    prev_q[queue[i]] = i
known, alone = collections.defaultdict(list), collections.defaultdict(list)
for i in range(N):
    if not inflated[i]: known[full[i]].append(end[i] - start[i])
    if not flags[i] & (OVER | NOBAR): alone[full[i]].append(end[i] - start[i])
# (launches that waited for the job before are the unbiased sample; the others that show their own time are only the longer ones)
med = {k: st.median(v) for k, v in (known | alone).items()}
seen_end = end[:]
for i in range(N):
    if inflated[i]: end[i] = min(end[i], start[i] + med.get(full[i], end[i] - start[i]))

order = sorted(range(N), key=lambda i: start[i])
S = [start[i] for i in order]

# ---- the anchor ----
occ = collections.defaultdict(list)
for i in order: occ[short[i]].append(i)
if o.anchor:
    cand = [k for k in occ if re.search(o.anchor, k)]
    if not cand: sys.exit('no kernel matches --anchor')
    anchor = max(cand, key=lambda k: len(occ[k]))
else:   # A kernel that runs once a round: its launches lie milliseconds apart, and the rounds it cuts out are alike.  The one whose alike rounds
    # hold the most jobs wins; among kernels with that same count, the one before which the card has been quiet longest (waiting for the host).
    pos = {i: j for j, i in enumerate(order)}
    nw = np.concatenate([[0], np.cumsum([is_wait[i] for i in order])])
    def cover(v):
        rs = [(pos[y] - pos[x], start[y] - start[x], int(nw[pos[y]] - nw[pos[x]])) for x, y in zip(v, v[1:])]
        mw = collections.Counter(w for _, _, w in rs).most_common(1)[0][0]
        mt, mj = st.median(t for _, t, _ in rs), st.median(j for j, _, _ in rs)
        return sum(j for j, t, w in rs if w == mw and t <= 3 * mt and 0.5 * mj <= j <= 2 * mj)
    cand = {k: cover(v) for k, v in occ.items() if len(v) >= 20 and st.median(start[y] - start[x] for x, y in zip(v, v[1:])) >= 3000}
    if not cand: sys.exit('no once-a-round kernel found; give --anchor')
    best = max(cand, key=cand.get)
    reach, m = [], 0.0
    for i in order: reach.append(m); m = max(m, end[i])
    anchor = max((k for k in cand if len(occ[k]) == len(occ[best]) and cand[k] >= 0.98 * cand[best]),
                 key=lambda k: st.median(max(0.0, start[i] - reach[pos[i]]) for i in occ[k]))
marks = [start[i] for i in occ[anchor]]

# ---- the timeline: idle stretches, and the CPU wait that nothing else covers ----
def union(idx):
    out = []
    for i in idx:
        if out and start[i] <= out[-1][1]:
            if end[i] > out[-1][1]: out[-1][1] = end[i]; out[-1][3] = i
        else: out.append([start[i], end[i], i, i])   # from, to, first job, job that ends it
    return out

work = union([i for i in order if not is_wait[i]])
every = union(order)
idle = [(x[1], y[0], x[3], y[2]) for x, y in zip(every, every[1:])]   # from, to, job before, job after

def overlap_with(spans, lo, hi, froms):
    s, j = 0.0, max(0, bisect.bisect_right(froms, lo) - 1)
    while j < len(spans) and spans[j][0] < hi:
        s += max(0.0, min(hi, spans[j][1]) - max(lo, spans[j][0])); j += 1
    return s

work_f, every_f, idle_f = [x[0] for x in work], [x[0] for x in every], [g[0] for g in idle]

# ---- rounds ----
rounds = []
for x, y in zip(marks, marks[1:]):
    lo, hi = bisect.bisect_left(S, x), bisect.bisect_left(S, y)
    rounds.append(dict(lo=x, hi=y, jobs=order[lo:hi], total=y - x, waits=sum(is_wait[i] for i in order[lo:hi])))
if not rounds: sys.exit('fewer than two rounds')
mode_w = collections.Counter(r['waits'] for r in rounds).most_common(1)[0][0]
med_total = st.median(r['total'] for r in rounds)
med_jobs = st.median(len(r['jobs']) for r in rounds)
good, why = [], collections.Counter()
for r in rounds:
    if r['waits'] != mode_w: why['another number of CPU waits (prompt reading, two rounds run together, other phases)'] += 1
    elif r['total'] > 3 * med_total: why['over 3 x the median time (a pause between requests)'] += 1
    elif not 0.5 * med_jobs <= len(r['jobs']) <= 2 * med_jobs: why['unusual number of jobs'] += 1
    elif max((min(sub[g[3]], g[1], r['hi']) - g[0] for g in idle[bisect.bisect_left(idle_f, r['lo']):bisect.bisect_left(idle_f, r['hi'])]), default=0) > o.pause * 1000:
        why[f'the host kept the card waiting over {o.pause:g} ms (between requests)'] += 1
    else: good.append(r)
if not good: sys.exit('no steady rounds')
R = len(good)

# The round's size, if the engine shows it: a kernel family whose first template number is the same for nearly all its launches in a round but
# changes from round to round (its token count).  The family launched most often is taken.
fam = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
for ri, r in enumerate(good):
    for i in r['jobs']:
        m = re.search(r'<(\d+)[,>]', full[i])
        if m: fam[short[i]][ri][int(m[1])] += 1
size_of, size_from, most = {}, None, (0, 0)
for k, v in sorted(fam.items()):
    if len(v) < 0.95 * R: continue
    top = {ri: c.most_common(1)[0] for ri, c in v.items()}
    n, total = sum(t[1] for t in top.values()), sum(sum(c.values()) for c in v.values())
    vals = {t[0] for t in top.values()}
    if n > 0.85 * total and 4 <= len(vals) and max(vals) <= 64 and (len(vals), n / len(v)) > most:   # the widest range: others may stop at a cap
        size_of, size_from, most = {ri: t[0] for ri, t in top.items()}, k, (len(vals), n / len(v))

for ri, r in enumerate(good):
    lo, hi = r['lo'], r['hi']
    busy_all = overlap_with(every, lo, hi, every_f)
    r['work'] = overlap_with(work, lo, hi, work_f)
    r['wait'] = busy_all - r['work']
    r['idle'] = r['total'] - busy_all
    r['size'] = size_of.get(ri)

def mean(k, rs=good): return st.mean(r[k] for r in rs) / 1000

# ---- gaps and jobs inside the good rounds ----
def kind(A, B):
    if behind[B]: return 'behind a barrier packet that waits for a signal'
    if flags[B] & AQL or flags[A] & AQL: return 'AQL'
    s = 'new buffer' if ib[A] != ib[B] or queue[A] != queue[B] else 'same buffer'
    return s + (', drain+L2 flush' if flags[B] & FULL else ', drain+L0/L1 inval' if flags[B] & LIGHT else ', drain' if flags[B] & DRAIN else ', no drain')

gaps = collections.defaultdict(lambda: [0, 0.0, 0.0, collections.Counter()])   # count, us, of which the host had not handed over, kinds
g_host = g_tot = 0.0
kern = collections.defaultdict(lambda: [0, 0.0, [], 0, 0.0])   # count, us, waves, inflated, us of free SIMDs
kinds = collections.defaultdict(lambda: [0, 0.0])
levels = [0.0] * 4   # work time with waves running: <30, <60, <120, >=120
pairs = collections.defaultdict(lambda: [0, 0.0, 0.0])   # consecutive jobs: count, gap us, overlap-bound us
sum_jobs = 0.0
for r in good:
    lo, hi = r['lo'], r['hi']
    j = bisect.bisect_left(idle_f, lo)
    while j < len(idle) and idle[j][0] < hi:
        x, y, A, B = idle[j]; j += 1
        d = min(y, hi) - x
        if d <= 0: continue
        h = max(0.0, min(sub[B], y) - x)
        e = gaps[(short[A], short[B])]; e[0] += 1; e[1] += d; e[2] += min(h, d); e[3][kind(A, B)] += 1
        k = kinds['host had not handed the job over yet' if h > 0.5 * d else kind(A, B)]; k[0] += 1; k[1] += d
        g_host += min(h, d); g_tot += d
    ev = []
    for i in r['jobs']:
        d = end[i] - start[i]; sum_jobs += d
        e = kern[short[i]]; e[0] += 1; e[1] += d; e[2].append(waves[i]); e[3] += inflated[i]; e[4] += d * max(0, 1 - waves[i] / SIMDS)
        if not is_wait[i]: ev += [(start[i], waves[i]), (end[i], -waves[i])]
    ev.sort(); run = 0; last = None
    for t, w in ev:
        if run > 0: levels[0 if run < 30 else 1 if run < 60 else 2 if run < SIMDS else 3] += t - last
        run += w; last = t
    last_q = {}
    for i in r['jobs']:
        p = last_q.get(queue[i]); last_q[queue[i]] = i
        if p is None or is_wait[p] or is_wait[i]: continue
        # only time in which no job at all was running, and not the host's lateness
        x = max(seen_end[p], sub[i])
        gap = overlap_with(idle, x, start[i], idle_f) if start[i] > x and not flags[i] & (OVER | NOBAR) else 0.0
        e = pairs[(short[p], short[i])]; e[0] += 1; e[1] += gap
        if flags[i] & DRAIN and waves[p] + waves[i] <= SIMDS: e[2] += gap + min(end[p] - start[p], end[i] - start[i])
        else: e[2] += gap

P = print
P('IDLE-TIME REPORT'); P(f'dump: {o.dump.split("/")[-1]}   records: {N} timed jobs, {n_untimed} without times, {n_packets} barrier/other packets (no times)')
P(f'anchor: {anchor}   rounds: {len(rounds)} found, {R} steady; left out: ' + (', '.join(f'{v} {k}' for k, v in why.items()) or 'none'))
P(f'card clock measured at {rate / 1e6:.3f} MHz; jobs timed as AQL packets: {sum(1 for r in good for i in r["jobs"] if flags[i] & AQL) / R:.1f} a round; '
  f'jobs whose own end is hidden by an earlier job (time estimated): {sum(inflated[i] for r in good for i in r["jobs"]) / R:.1f} a round')
P('\n== 1. The average round (ms) ==')
P(f'  total {mean("total"):.3f} = work {mean("work"):.3f} + waiting for the CPU {mean("wait"):.3f} + idle {mean("idle"):.3f}')
face = []   # the same split with every hidden end taken as stamped, without estimates
for i in order:
    if not is_wait[i]:
        if face and start[i] <= face[-1][1]: face[-1][1] = max(face[-1][1], seen_end[i])
        else: face.append([start[i], seen_end[i]])
face_work = sum(overlap_with(face, r['lo'], r['hi'], [x[0] for x in face]) for r in good) / R / 1000 if face else 0.0
P(f'  the CPU wait depends on the estimated times: with hidden ends taken at face value it would be {mean("work") + mean("wait") - face_work:.3f} ms')
P(f'  idle: {g_host / R / 1000:.3f} before the host had handed over the next job, {(g_tot - g_host) / R / 1000:.3f} with the job already in the queue')
P(f'  jobs a round: {st.mean(len(r["jobs"]) for r in good):.0f}; sum of job times {sum_jobs / R / 1000:.3f} ms, more than work+wait by '
  f'{sum_jobs / R / 1000 - mean("work") - mean("wait"):.3f} ms of jobs running side by side')
short_jobs = [end[i] - start[i] for r in good for i in r['jobs'] if not is_wait[i] and end[i] - start[i] < 3]
P(f'  jobs shorter than 3 us: {len(short_jobs) / R:.0f} a round, {sum(short_jobs) / R / 1000:.3f} ms of job time (mostly launch and wind-down)')
# A job's time starts when the launch is read, so what it costs to launch and finish any job lies inside it, not in the gaps.
lone = [end[i] - start[i] for r in good for i in r['jobs'] if not inflated[i] and not is_wait[i] and not flags[i] & AQL]
floor = float(np.percentile(lone, 1))
P(f'  fixed cost inside job times: the shortest 1% of jobs take under {floor:.2f} us; that much x the jobs that start after a drain is '
  f'{floor * sum(1 for r in good for i in r["jobs"] if flags[i] & DRAIN) / R / 1000:.3f} ms a round (a rough size of what fewer, bigger jobs could win besides the gaps)')
if o.log:
    w = [(int(m[1]), float(m[2]), float(m[3])) for m in re.finditer(r'decode timing: (\d+) windows, avg T ([\d.]+), [\d.]+ tokens/window, ([\d.]+) ms/window', open(o.log).read())]
    n = sum(x[0] for x in w)
    if n:
        P(f'  engine log of this run: {n} windows, avg size {sum(x[0] * x[1] for x in w) / n:.2f}, {sum(x[0] * x[2] for x in w) / n:.3f} ms a window; '
          f'here {R} rounds, {mean("total"):.3f} ms' + (f', avg size {st.mean(r["size"] for r in good if r["size"]):.2f}' if size_from else ''))
P(f'  check: idle from the gap list {g_tot / R / 1000:.3f} ms against {mean("idle"):.3f} ms')
if size_from:
    P(f'\n  by round size (the number in {size_from}<N>)')
    P('  size  rounds   total    work    wait    idle')
    for s in sorted({r['size'] for r in good if r['size'] is not None}):
        rs = [r for r in good if r['size'] == s]
        P(f'  {s:4d}  {len(rs):6d}  ' + '  '.join(f'{mean(k, rs):6.3f}' for k in ('total', 'work', 'wait', 'idle')))
    xs = [(r['size'], r['total'] / 1000) for r in good if r['size'] is not None]
    if len({x for x, _ in xs}) > 1:
        b, c = np.polyfit([x for x, _ in xs], [y for _, y in xs], 1); P(f'  fit: {c:.2f} ms + {b:.2f} ms per unit of size')
P('\n  why the idle time is there')
for k, (c, us) in sorted(kinds.items(), key=lambda x: -x[1][1]): P(f'  {us / R / 1000:7.3f} ms  {c / R:7.1f} gaps  avg {us / c:6.2f} us  {k}')
w = sum(levels)
P('\n  work time by waves launched in the jobs then running (120 SIMDs; a job at its tail uses fewer than it launched)')
for name, v in zip(('under 30', '30 to 59', '60 to 119', '120 or more'), levels): P(f'  {v / R / 1000:7.3f} ms  {100 * v / w:5.1f}%  {name}')

P('\n== 2. Gaps: after kernel A, before kernel B (sorted by ms per round) ==')
P('  ms/round  count  avg us  host-late ms  after A -> before B   [usual kind]')
for (A, B), (c, us, h, ks) in sorted(gaps.items(), key=lambda x: -x[1][1])[:o.top]:
    P(f'  {us / R / 1000:8.3f} {c / R:6.1f} {us / c:7.2f} {h / R / 1000:13.3f}  {A} -> {B}   [{ks.most_common(1)[0][0]}]')

P('\n== 3. Kernels by total time ==')
P('  ms/round  count  avg us  waves (min/median/max)  fills  est.  kernel')
for k, (c, us, wv, inf, free) in sorted(kern.items(), key=lambda x: -x[1][1])[:o.top + 10]:
    m = st.median(wv)
    P(f'  {us / R / 1000:8.3f} {c / R:6.1f} {us / c:7.2f}  {min(wv):6d} {int(m):6d} {max(wv):6d}  {min(100, 100 * m / SIMDS):4.0f}%  {100 * inf / c:3.0f}%  {k}')
P('\n  Too small to fill the card (time x share of SIMDs left without a wave; CPU waits left out)')
for k, (c, us, wv, inf, free) in sorted(((k, v) for k, v in kern.items() if not re.search(o.wait, k)), key=lambda x: -x[1][4])[:10]:
    P(f'  {free / R / 1000:8.3f} ms  of {us / R / 1000:.3f}  {c / R:6.1f}x  median {int(st.median(wv))} waves  {k}')

P('\n== 4. Candidates: consecutive jobs to merge or overlap (upper bounds, not additive; whether B needs A\'s result is NOT known) ==')
P('  merge = the gap between them; overlap = that plus the shorter job, counted only where both together launch <= 120 waves')
P('  merge ms  overlap ms  count  A -> B')
for (A, B), (c, gap, ov) in sorted(pairs.items(), key=lambda x: -x[1][2])[:15]:
    P(f'  {gap / R / 1000:8.3f} {ov / R / 1000:11.3f} {c / R:6.1f}  {A} -> {B}')

if o.csv:
    with open(o.csv, 'w', newline='') as f:
        c = csv.writer(f); c.writerow(['round', 'size', 'jobs', 'total_us', 'work_us', 'wait_us', 'idle_us'])
        for i, r in enumerate(good): c.writerow([i, r['size'], len(r['jobs'])] + [round(r[k], 2) for k in ('total', 'work', 'wait', 'idle')])
if o.timeline is not None:
    r = good[o.timeline]
    P(f'\n== round {o.timeline}: size {r["size"]} ==\n   at us      us  queue  waves  kernel')
    for i in r['jobs']:
        P(f'  {start[i] - r["lo"]:8.1f} {end[i] - start[i]:7.1f}  {queue[i]:5d} {waves[i]:6d}  {full[i][:80]}{"  (estimated)" if inflated[i] else ""}{"  (AQL)" if flags[i] & AQL else ""}')
