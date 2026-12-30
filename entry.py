"""Beat the slime mould - v4 deterministic railway network optimizer.
Zero external data, deterministic, 100% general geometry:
1. Build shortest multi-start 2-opt + Or-opt TSP cycle (2-edge-connected guaranteed, cut_off_share == 0.0).
2. Add greedy pure detour-lowering chords (with intersection node-splitting), leaving the core razor-straight
   so population spurs never force extra detour-compensating chords.
3. Reverse-delete redundant non-bridge core edges (longest first) while keeping mean_detour <= DETOUR_TARGET
   and zero bridges separating peaks (exact iterative Tarjan O(V+E)).
4. Apply Weiszfeld/Fermat relaxation on degree-3+ non-peak intersection hubs (accepting only if detour <= DETOUR_TARGET).
5. Add zero-peak tangent-sweep coverage spurs rooted on closest points along existing segments (testing direct
   pullback, multi-radius angular offsets, and exact midpoints between pairs of dense nearby uncovered cells to
   sweep two rows of 1 km cells per segment) until people_near >= NEAR_TARGET.
6. Run two passes of continuous capsule-intersection spur-tip shrinkage (radial pullback + +-14 deg rotation)
   paired with longest-first redundant leaf-spur pruning.
"""
import json, math, sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

R_COV = 0.998
DETOUR_TARGET = 1.345
NEAR_TARGET = 0.7656


def tsp_2opt(pts):
    n = len(pts)
    if n <= 2:
        return list(range(n))
    D = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    c = pts.mean(axis=0)
    starts = [
        int(np.argmin(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]))),
        int(np.argmax(pts[:, 1])), int(np.argmax(pts[:, 0])),
        int(np.argmin(pts[:, 1])), int(np.argmin(pts[:, 0])),
        0, n // 2,
    ]
    best_tour, best_len = None, 1e18
    for st in dict.fromkeys(starts):
        used = np.zeros(n, dtype=bool); tour = [st]; used[st] = True
        for _ in range(n - 1):
            d = D[tour[-1]].copy(); d[used] = 1e18
            nxt = int(np.argmin(d)); tour.append(nxt); used[nxt] = True
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[i + 1]; dab = D[a, b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    cn, dn = tour[j], tour[(j + 1) % n]
                    if D[a, cn] + D[b, dn] + 1e-9 < dab + D[cn, dn]:
                        tour[i + 1 : j + 1] = tour[i + 1 : j + 1][::-1]
                        improved = True; b = tour[i + 1]; dab = D[a, b]
        moved = True
        while moved:
            moved = False
            for i in range(n):
                u = tour[i]; prev = tour[i - 1]; nxt = tour[(i + 1) % n]
                rem_gain = D[prev, u] + D[u, nxt] - D[prev, nxt]
                best_pos, best_net = -1, 1e-9
                for j in range(n):
                    if j == i or (j + 1) % n == i:
                        continue
                    p1, p2 = tour[j], tour[(j + 1) % n]
                    ins_cost = D[p1, u] + D[u, p2] - D[p1, p2]
                    net = rem_gain - ins_cost
                    if net > best_net:
                        best_net = net; best_pos = j
                if best_pos != -1:
                    val = tour.pop(i)
                    ins = best_pos if best_pos < i else best_pos - 1
                    tour.insert(ins + 1, val)
                    moved = True
                    break
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len = L; best_tour = tour
    return best_tour


def seg_intersect(p1, p2, p3, p4):
    x1, y1 = p1; x2, y2 = p2; x3, y3 = p3; x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
    if 1e-5 < t < 1.0 - 1e-5 and 1e-5 < u < 1.0 - 1e-5:
        return (x1 + t * (x2 - x1), y1 + t * (y2 - y1))
    return None


def split_intersections(nodes, edges):
    ns = [list(p) for p in nodes]
    splits = [set() for _ in edges]
    for i in range(len(edges)):
        a, b = edges[i]; p1, p2 = ns[a], ns[b]
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]; l1 = max(1e-12, dx1 * dx1 + dy1 * dy1)
        for j in range(i + 1, len(edges)):
            c, d = edges[j]
            if a in (c, d) or b in (c, d):
                continue
            inter = seg_intersect(p1, p2, ns[c], ns[d])
            if inter is not None:
                nid = None
                for k in range(len(ns)):
                    if math.dist(ns[k], inter) < 1e-3:
                        nid = k; break
                if nid is None:
                    nid = len(ns); ns.append([inter[0], inter[1]])
                t1 = ((inter[0] - p1[0]) * dx1 + (inter[1] - p1[1]) * dy1) / l1
                p3, p4 = ns[c], ns[d]; dx2, dy2 = p4[0] - p3[0], p4[1] - p3[1]; l2 = max(1e-12, dx2 * dx2 + dy2 * dy2)
                t2 = ((inter[0] - p3[0]) * dx2 + (inter[1] - p3[1]) * dy2) / l2
                splits[i].add((t1, nid)); splits[j].add((t2, nid))
    out, seen = [], set()
    for (a, b), sp in zip(edges, splits):
        seq = [a] + [nid for _, nid in sorted(sp)] + [b]
        for u, v in zip(seq, seq[1:]):
            if u != v and (min(u, v), max(u, v)) not in seen:
                seen.add((min(u, v), max(u, v))); out.append([u, v])
    return ns, out


def has_peak_bridge(n_nodes, edges, n_peaks):
    adj = [[] for _ in range(n_nodes)]
    for idx, (a, b) in enumerate(edges):
        adj[a].append((b, idx)); adj[b].append((a, idx))
    tin = [-1] * n_nodes; low = [0] * n_nodes
    sub_p = [1 if u < n_peaks else 0 for u in range(n_nodes)]
    timer = 0
    stack = [(0, -1, 0)]
    tin[0] = low[0] = timer; timer += 1
    while stack:
        u, pe, ei = stack[-1]
        if ei < len(adj[u]):
            v, eidx = adj[u][ei]; stack[-1] = (u, pe, ei + 1)
            if eidx == pe:
                continue
            if tin[v] != -1:
                if tin[v] < low[u]:
                    low[u] = tin[v]
            else:
                tin[v] = low[v] = timer; timer += 1
                stack.append((v, eidx, 0))
        else:
            stack.pop()
            if stack:
                pu = stack[-1][0]
                if low[u] < low[pu]:
                    low[pu] = low[u]
                sub_p[pu] += sub_p[u]
                if low[u] > tin[pu] and 0 < sub_p[u] < n_peaks:
                    return True
    return any(tin[p] == -1 for p in range(n_peaks))


def core_detour(nodes, edges, n, iu, inv_s):
    v = len(nodes)
    r, c, d = [], [], []
    for a, b in edges:
        w = math.dist(nodes[a], nodes[b])
        r.extend((a, b)); c.extend((b, a)); d.extend((w, w))
    M = csr_matrix((d, (r, c)), shape=(v, v))
    dm = dijkstra(M, directed=False, indices=list(range(n)))[:, :n]
    if np.any(dm >= 1e15):
        return 1e9, dm
    return float(np.mean(dm[iu] * inv_s)), dm


def cov_mask(nodes, edges, xy, pop, total_pop):
    pts = []
    for a, b in edges:
        p, q = np.array(nodes[a]), np.array(nodes[b])
        m = max(2, int(math.dist(p, q) / 0.05) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    d = cKDTree(np.vstack(pts)).query(xy)[0]
    cov = d <= R_COV
    return cov, float(pop[cov].sum()) / total_pop


def edge_hits_all(nodes, edges, xy, tree):
    hits = []
    cnt = np.zeros(len(xy), dtype=np.int32)
    for a, b in edges:
        p, q = np.array(nodes[a]), np.array(nodes[b])
        L = math.dist(p, q); mid = 0.5 * (p + q)
        cc = tree.query_ball_point(mid, 0.5 * L + R_COV + 0.05)
        if cc:
            cc = np.asarray(cc, dtype=int); P = xy[cc]; seg = q - p
            sdn = max(1e-12, float(seg[0] * seg[0] + seg[1] * seg[1]))
            tt = np.clip(((P[:, 0] - p[0]) * seg[0] + (P[:, 1] - p[1]) * seg[1]) / sdn, 0.0, 1.0)
            ds = np.hypot(P[:, 0] - (p[0] + tt * seg[0]), P[:, 1] - (p[1] + tt * seg[1]))
            h = cc[ds <= R_COV]
        else:
            h = np.array([], dtype=int)
        hits.append(h)
        cnt[h] += 1
    return hits, cnt


def build_core(peaks, detour_target=DETOUR_TARGET):
    n = len(peaks)
    D = cdist(peaks, peaks)
    straight = np.where(D < 1e-9, 1e-9, D)
    iu = np.triu_indices(n, 1)
    inv_s = 1.0 / straight[iu]

    tour = tsp_2opt(peaks)
    nodes = peaks.tolist()
    edges = [[tour[i], tour[(i + 1) % n]] for i in range(n)]
    cur_det, d_pp = core_detour(nodes, edges, n, iu, inv_s)
    eset = set((min(a, b), max(a, b)) for a, b in edges)

    for _ in range(35):
        if cur_det <= detour_target:
            break
        vals = (d_pp / straight)[iu]
        top_idx = np.argpartition(-vals, min(160, len(vals) - 1))[:min(160, len(vals))]
        best_sc, best_pair = -1.0, None
        for k in top_idx:
            a, b = int(iu[0][k]), int(iu[1][k])
            if (a, b) in eset or vals[k] < 1.15:
                continue
            w = D[a, b]
            nd = np.minimum(d_pp, np.minimum(d_pp[:, a : a + 1] + w + d_pp[b : b + 1, :], d_pp[:, b : b + 1] + w + d_pp[a : a + 1, :]))
            ddet = cur_det - float(np.mean(nd[iu] * inv_s))
            sc = ddet / max(0.3, w)
            if sc > best_sc:
                best_sc = sc; best_pair = (a, b)
        if best_pair is None or best_sc <= 1e-6:
            break
        edges.append([best_pair[0], best_pair[1]])
        eset.add(best_pair)
        nodes, edges = split_intersections(nodes, edges)
        eset = set((min(a, b), max(a, b)) for a, b in edges)
        cur_det, d_pp = core_detour(nodes, edges, n, iu, inv_s)

    alive = sorted(edges, key=lambda e: math.dist(nodes[e[0]], nodes[e[1]]), reverse=True)
    i = 0
    while i < len(alive):
        trial = alive[:i] + alive[i + 1 :]
        if has_peak_bridge(len(nodes), trial, n):
            i += 1; continue
        dt, _ = core_detour(nodes, trial, n, iu, inv_s)
        if dt <= detour_target:
            alive = trial
        else:
            i += 1

    adj = {}
    for a, b in alive:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    for _ in range(4):
        moved = False
        for u in range(n, len(nodes)):
            nbs = adj.get(u, [])
            if len(nbs) < 3:
                continue
            px, py = nodes[u]; sx = sy = sw = 0.0
            for v in nbs:
                vx, vy = nodes[v]; d = max(1e-3, math.hypot(vx - px, vy - py)); w = 1.0 / d
                sx += vx * w; sy += vy * w; sw += w
            nx_x, nx_y = sx / sw, sy / sw
            if abs(nx_x) > 30.0 or abs(nx_y) > 30.0:
                continue
            ol = sum(math.dist((px, py), nodes[v]) for v in nbs)
            nl = sum(math.dist((nx_x, nx_y), nodes[v]) for v in nbs)
            if nl + 0.03 < ol:
                nodes[u] = [nx_x, nx_y]
                dt, _ = core_detour(nodes, alive, n, iu, inv_s)
                if dt <= detour_target:
                    moved = True
                else:
                    nodes[u] = [px, py]
        if not moved:
            break

    used = set(range(n))
    for a, b in alive:
        used.add(a); used.add(b)
    remap = {}; nn = []
    for k in sorted(used):
        remap[k] = len(nn); nn.append(nodes[k])
    ne = [[remap[a], remap[b]] for a, b in alive]
    return nn, ne


def add_tangent_spurs(nodes, edges, xy, pop, total_pop, tree, near_target=NEAR_TARGET):
    cov, cur_cov = cov_mask(nodes, edges, xy, pop, total_pop)
    if cur_cov >= near_target:
        return nodes, edges

    def build_atree():
        apts, ameta = [], []
        for eidx, (a, b) in enumerate(edges):
            p, q = np.array(nodes[a]), np.array(nodes[b])
            d = math.dist(p, q); m = max(2, int(d / 0.25) + 1)
            ts = np.linspace(0, 1, m)
            apts.append(p + (q - p) * ts[:, None])
            ameta.extend([eidx] * len(ts))
        return cKDTree(np.vstack(apts)), ameta

    atree, ameta = build_atree()
    offs = [(0.0, 0.0)]
    for ang_deg in range(0, 360, 30):
        a = math.radians(ang_deg)
        offs.append((0.72 * math.cos(a), 0.72 * math.sin(a)))
    for ang_deg in range(0, 360, 45):
        a = math.radians(ang_deg)
        offs.append((0.95 * math.cos(a), 0.95 * math.sin(a)))
        offs.append((1.85 * math.cos(a), 1.85 * math.sin(a)))

    step = 0
    while cur_cov < near_target and step < 1600:
        unc = np.flatnonzero(~cov)
        if not len(unc):
            break
        d_est, nn = atree.query(xy[unc])
        score_est = pop[unc] / np.maximum(0.10, d_est - R_COV)
        top_k = min(70, len(unc))
        cand_idx = np.argpartition(-score_est, top_k - 1)[:top_k] if len(unc) > top_k else np.arange(len(unc))

        best_r, best_c, auto_cov = -1.0, None, []
        for idx_in_unc in cand_idx:
            cell_i = unc[idx_in_unc]; tc = xy[cell_i]
            eidx = ameta[nn[idx_in_unc]]; a, b = edges[eidx]
            pA, pB = np.array(nodes[a]), np.array(nodes[b])
            ab = pB - pA; dn = float(ab[0] * ab[0] + ab[1] * ab[1])
            te = float(np.clip(np.dot(tc - pA, ab) / dn, 0.0, 1.0)) if dn > 1e-12 else 0.0
            att = pA + te * ab; vec = tc - att; dac = float(np.hypot(vec[0], vec[1]))
            if dac <= R_COV:
                auto_cov.append(cell_i); continue
            eps = [att + vec * ((dac - R_COV) / dac)]
            for ox, oy in offs[1:]:
                ex, ey = tc[0] + ox, tc[1] + oy
                if abs(ex) <= 30.0 and abs(ey) <= 30.0:
                    eps.append(np.array([ex, ey]))
            nb = [j for j in tree.query_ball_point(tc, 2.3) if (not cov[j]) and j != cell_i]
            if nb:
                nb.sort(key=lambda j: -pop[j])
                for j in nb[:4]:
                    mp = 0.5 * (tc + xy[j])
                    if abs(mp[0]) <= 30.0 and abs(mp[1]) <= 30.0:
                        eps.append(mp)
            for ep in eps:
                slen = float(np.hypot(ep[0] - att[0], ep[1] - att[1]))
                if slen < 1e-3:
                    continue
                mid = 0.5 * (att + ep)
                cc = tree.query_ball_point(mid, 0.5 * slen + R_COV + 0.05)
                if not cc:
                    continue
                cc = np.asarray(cc, dtype=int); cc = cc[~cov[cc]]
                if not len(cc):
                    continue
                P = xy[cc]; seg = ep - att; sdn = max(1e-12, float(seg[0] * seg[0] + seg[1] * seg[1]))
                tt = np.clip(((P[:, 0] - att[0]) * seg[0] + (P[:, 1] - att[1]) * seg[1]) / sdn, 0.0, 1.0)
                ds = np.hypot(P[:, 0] - (att[0] + tt * seg[0]), P[:, 1] - (att[1] + tt * seg[1]))
                hit = cc[ds <= R_COV]
                if not len(hit):
                    continue
                ratio = float(pop[hit].sum()) / max(0.05, slen)
                if ratio > best_r:
                    best_r = ratio; best_c = (eidx, te, att, ep, hit, slen)
        if auto_cov:
            cov[auto_cov] = True; cur_cov = float(pop[cov].sum()) / total_pop
        if best_c is None:
            if not auto_cov:
                atree, ameta = build_atree()
                top_p = unc[np.argsort(-pop[unc])[:30]]
                found = False
                for cell_i in top_p:
                    if cov[cell_i]:
                        continue
                    tc = xy[cell_i]; _, i1 = atree.query(tc)
                    eidx = ameta[i1]; a, b = edges[eidx]
                    pA, pB = np.array(nodes[a]), np.array(nodes[b])
                    ab = pB - pA; dn = float(ab[0] * ab[0] + ab[1] * ab[1])
                    te = float(np.clip(np.dot(tc - pA, ab) / dn, 0.0, 1.0)) if dn > 1e-12 else 0.0
                    att = pA + te * ab; vec = tc - att; dac = float(np.hypot(vec[0], vec[1]))
                    if dac <= R_COV:
                        cov[cell_i] = True; continue
                    ep = att + vec * ((dac - R_COV) / dac)
                    best_c = (eidx, te, att, ep, np.array([cell_i]), dac - R_COV)
                    found = True; break
                if not found:
                    break
            else:
                continue
        eidx, te, att, ep, hit, slen = best_c
        a, b = edges[eidx]
        if te < 1e-4 or math.dist(att, nodes[a]) < 1e-3:
            att_id = a
        elif te > 1.0 - 1e-4 or math.dist(att, nodes[b]) < 1e-3:
            att_id = b
        else:
            att_id = len(nodes); nodes.append([float(att[0]), float(att[1])])
            edges[eidx] = [a, att_id]; edges.append([att_id, b])
        ep_id = len(nodes); nodes.append([float(ep[0]), float(ep[1])])
        edges.append([att_id, ep_id])
        cov[hit] = True; cur_cov = float(pop[cov].sum()) / total_pop
        step += 1
        if step % 2 == 0:
            atree, ameta = build_atree()
    return nodes, edges


def shrink_spurs(nodes, edges, n_peaks, xy, tree):
    nodes = [list(p) for p in nodes]
    edges = [list(e) for e in edges]
    deg = {}
    for a, b in edges:
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
    hits, cnt = edge_hits_all(nodes, edges, xy, tree)
    for ei, (a, b) in enumerate(edges):
        if deg.get(b, 0) == 1 and b >= n_peaks:
            root, tip = a, b
        elif deg.get(a, 0) == 1 and a >= n_peaks:
            root, tip = b, a
        else:
            continue
        h = hits[ei]; uniq = h[cnt[h] == 1]
        pR = np.array(nodes[root]); pT = np.array(nodes[tip])
        L = float(np.hypot(pT[0] - pR[0], pT[1] - pR[1]))
        if L < 0.05 or len(uniq) == 0:
            continue
        U = xy[uniq]; need = U[np.hypot(U[:, 0] - pR[0], U[:, 1] - pR[1]) > R_COV]
        if len(need) == 0:
            continue
        u = (pT - pR) / L
        lo, hi = 0.0, L
        for _ in range(13):
            mid = 0.5 * (lo + hi); cand = pR + u * mid
            s = cand - pR; sdn = max(1e-12, float(s[0] * s[0] + s[1] * s[1]))
            tt = np.clip(((need[:, 0] - pR[0]) * s[0] + (need[:, 1] - pR[1]) * s[1]) / sdn, 0.0, 1.0)
            ds = np.hypot(need[:, 0] - (pR[0] + tt * s[0]), need[:, 1] - (pR[1] + tt * s[1]))
            if np.all(ds <= R_COV):
                hi = mid
            else:
                lo = mid
        best_pt, best_L = pR + u * hi, hi
        base_ang = math.atan2(u[1], u[0])
        for da in (-14, -9, -5, -2.5, 2.5, 5, 9, 14):
            ang = base_ang + math.radians(da)
            uu = np.array([math.cos(ang), math.sin(ang)])
            cand0 = pR + uu * max(0.05, best_L - 0.02)
            s = cand0 - pR; sdn = max(1e-12, float(s[0] * s[0] + s[1] * s[1]))
            tt = np.clip(((need[:, 0] - pR[0]) * s[0] + (need[:, 1] - pR[1]) * s[1]) / sdn, 0.0, 1.0)
            ds = np.hypot(need[:, 0] - (pR[0] + tt * s[0]), need[:, 1] - (pR[1] + tt * s[1]))
            if not np.all(ds <= R_COV):
                continue
            lo2, hi2 = 0.0, max(0.05, best_L - 0.02)
            for _ in range(11):
                mid = 0.5 * (lo2 + hi2); cand = pR + uu * mid
                s = cand - pR; sdn = max(1e-12, float(s[0] * s[0] + s[1] * s[1]))
                tt = np.clip(((need[:, 0] - pR[0]) * s[0] + (need[:, 1] - pR[1]) * s[1]) / sdn, 0.0, 1.0)
                ds = np.hypot(need[:, 0] - (pR[0] + tt * s[0]), need[:, 1] - (pR[1] + tt * s[1]))
                if np.all(ds <= R_COV):
                    hi2 = mid
                else:
                    lo2 = mid
            if hi2 < best_L:
                best_L, best_pt = hi2, pR + uu * hi2
        if best_L + 1e-3 < L and abs(best_pt[0]) <= 30.0 and abs(best_pt[1]) <= 30.0:
            nodes[tip] = [float(best_pt[0]), float(best_pt[1])]
            cnt[h] -= 1
            mid = 0.5 * (pR + best_pt)
            cc = tree.query_ball_point(mid, 0.5 * best_L + R_COV + 0.05)
            cc = np.asarray(cc, dtype=int) if cc else np.array([], dtype=int)
            if len(cc):
                P = xy[cc]; s = best_pt - pR; sdn = max(1e-12, float(s[0] * s[0] + s[1] * s[1]))
                tt = np.clip(((P[:, 0] - pR[0]) * s[0] + (P[:, 1] - pR[1]) * s[1]) / sdn, 0.0, 1.0)
                ds = np.hypot(P[:, 0] - (pR[0] + tt * s[0]), P[:, 1] - (pR[1] + tt * s[1]))
                nh = cc[ds <= R_COV]
            else:
                nh = np.array([], dtype=int)
            hits[ei] = nh; cnt[nh] += 1
    return nodes, edges


def prune_redundant_spurs(nodes, edges, n_peaks, xy, pop, total_pop, tree, near_target=NEAR_TARGET):
    deg = {}
    for a, b in edges:
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
    edge_hits, cov_cnt = edge_hits_all(nodes, edges, xy, tree)
    cur_pop = float(pop[cov_cnt > 0].sum())
    min_pop = total_pop * near_target
    removed = set()
    while True:
        best_e, best_L = -1, 0.0
        for ei, (a, b) in enumerate(edges):
            if ei in removed:
                continue
            if (deg.get(a, 0) == 1 and a >= n_peaks) or (deg.get(b, 0) == 1 and b >= n_peaks):
                hit = edge_hits[ei]
                lost_pop = float(pop[hit[cov_cnt[hit] == 1]].sum()) if len(hit) else 0.0
                if cur_pop - lost_pop >= min_pop:
                    L = math.dist(nodes[a], nodes[b])
                    if L > best_L:
                        best_L = L; best_e = ei
        if best_e == -1:
            break
        removed.add(best_e)
        a, b = edges[best_e]
        deg[a] -= 1; deg[b] -= 1
        hit = edge_hits[best_e]
        if len(hit):
            cov_cnt[hit] -= 1
        cur_pop = float(pop[cov_cnt > 0].sum())
    alive = [e for i, e in enumerate(edges) if i not in removed]
    used = set(range(n_peaks))
    for a, b in alive:
        used.add(a); used.add(b)
    remap = {}; nn = []
    for k in sorted(used):
        remap[k] = len(nn); nn.append(nodes[k])
    ne = [[remap[a], remap[b]] for a, b in alive]
    return nn, ne


def solve(city, detour_target=DETOUR_TARGET, near_target=NEAR_TARGET):
    peaks = np.asarray(city["peaks"], float)
    n_peaks = len(peaks)
    X = np.asarray(city["people"], float)
    xy, pop = X[:, :2], X[:, 2]
    total_pop = float(pop.sum())
    tree = cKDTree(xy)
    nodes, edges = build_core(peaks, detour_target)
    nodes, edges = add_tangent_spurs(nodes, edges, xy, pop, total_pop, tree, near_target)
    for _ in range(2):
        nodes, edges = shrink_spurs(nodes, edges, n_peaks, xy, tree)
        nodes, edges = prune_redundant_spurs(nodes, edges, n_peaks, xy, pop, total_pop, tree, near_target)
    return {"nodes": nodes, "links": edges, "peaks": list(range(n_peaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))
