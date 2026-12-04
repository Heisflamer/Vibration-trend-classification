import os, json, math

def median(a):
    s = sorted(a); n = len(s)
    return s[n//2] if n % 2 else 0.5*(s[n//2-1]+s[n//2])

def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    y = [math.log(max(x, 1e-9)) for x in v]
    s = sorted(y)
    thr = -1e99; best = 0.0
    med_all = median(y)
    for i in range(n-1):
        if s[i] < med_all:
            g = s[i+1]-s[i]
            if g > best:
                best = g; thr = 0.5*(s[i]+s[i+1])
    if best < 0.8:
        thr = -1e99
    ta = []; ya = []
    for ti, yi in zip(t, y):
        if yi > thr:
            ta.append(ti); ya.append(yi)
    k_t = []; k_y = []
    m = len(ya)
    for i in range(m):
        if 0 < i < m-1 and ya[i]-max(ya[i-1], ya[i+1]) > 1.0 and abs(ya[i-1]-ya[i+1]) < 0.3:
            continue
        k_t.append(ta[i]); k_y.append(ya[i])
    ta, ya = k_t, k_y
    if len(ta) < 15 or (ta[-1]-ta[0] < 14 if ta else True):
        return "insufficient_data", None
    bins = {}
    for ti, yi in zip(ta, ya):
        bins.setdefault(int(ti//3), []).append(yi)
    bt = sorted(bins)
    bv = [median(bins[k]) for k in bt]
    nb = len(bv)
    if nb < 5:
        return "no_change", None
    base = median(bv[:max(2, nb//3)])
    mad = median([abs(x-base) for x in bv]) or 0.15
    thresh = base + max(0.4, 3*mad)
    cnt = 0
    for val in reversed(ya):
        if val > thresh: cnt += 1
        else: break
    if 2 <= cnt <= 5:
        first_elev = ta[len(ta)-cnt]
        pre = [x for x in ta if x < first_elev]
        if pre and ta[-1] - 0.5*(pre[-1]+first_elev) < 7:
            return "insufficient_data", None
    pref = [0.0]; pref2 = [0.0]
    for x in bv:
        pref.append(pref[-1]+x); pref2.append(pref2[-1]+x*x)
    def sse(l, r):
        c = r-l
        if c <= 0: return 0.0
        s1 = pref[r]-pref[l]; s2 = pref2[r]-pref2[l]
        return s2 - s1*s1/c
    e_const = sse(0, nb)
    best_step = (1e99, 0)
    for sp in range(2, nb-1):
        e = sse(0, sp)+sse(sp, nb)
        if e < best_step[0]: best_step = (e, sp)
    e_step, s_step = best_step
    mx = sum(bt)/nb; my = sum(bv)/nb
    num = sum((bt[i]-mx)*(bv[i]-my) for i in range(nb))
    den = sum((x-mx)**2 for x in bt) or 1.0
    slope = num/den; ic = my-slope*mx
    e_rise = sum((bv[i]-(slope*bt[i]+ic))**2 for i in range(nb))
    peak_i = max(range(nb), key=lambda i: bv[i])
    peak = bv[peak_i]
    late = median(bv[-max(2, nb//4):])
    is_spike = peak-base > 0.6 and peak_i < nb-1 and abs(late-base) < 0.35
    e_spike = 1e99
    if is_spike:
        best_a = (1e99, 0)
        for a in range(1, peak_i+1):
            e = sse(0, a)+sse(a, peak_i+1)
            if e < best_a[0]: best_a = (e, a)
        best_b = (1e99, nb)
        for b in range(peak_i+1, nb):
            e = sse(peak_i+1, b)+sse(b, nb)
            if e < best_b[0]: best_b = (e, b)
        e_spike = best_a[0]+best_b[0]
    elev = late-base
    if e_const <= min(e_step, e_rise, e_spike)*0.9 or (abs(elev) < 0.35 and peak-base < 0.6):
        return "no_change", None
    if is_spike and e_spike < min(e_step, e_rise):
        label = "spike_recovery"; post = peak
    elif e_rise < e_step and slope > 0.02 and elev > 0.4:
        label = "sustained_rise"; post = late
    elif e_step <= e_rise:
        label = "step_stable"; post = late
    else:
        label = "sustained_rise" if slope > 0 else "step_stable"; post = late
    if post-base < 0.3:
        return "no_change", None
    thr2 = base + 0.5*(post-base)
    idx = None
    for i, val in enumerate(ya):
        if val > thr2:
            idx = i; break
    if idx is None: idx = 0
    onset = 0.5*(ta[idx-1]+ta[idx]) if idx > 0 else ta[0]
    before = [x for x in ta if x < ta[idx]]
    after = [x for x in ta if x >= ta[idx]]
    if len(before) < 6 or (len(before) > 1 and before[-1]-before[0] < 10) or len(after) < 7 or (len(after) > 1 and after[-1]-after[0] < 14):
        if len(after) <= 5:
            return "insufficient_data", None
        return "no_change", None
    onset = max(t[0], min(t[-1], onset))
    return label, float(onset)

def main():
    inp = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out, exist_ok=True)
    for fn in os.listdir(inp):
        if not fn.endswith(".in"): continue
        with open(os.path.join(inp, fn)) as f:
            d = json.loads(f.read().strip())
        label, onset = classify(d.get("timestamps", []), d.get("values", []))
        with open(os.path.join(out, fn[:-3]+".out"), "w") as f:
            f.write(json.dumps({"label": label, "onset_time": onset})+"\n")

if __name__ == "__main__":
    main()
