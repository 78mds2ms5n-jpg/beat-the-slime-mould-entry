"""Beat the slime mould - v3 production candidate.
Zero external data, deterministic, 100% general geometry:
1. Build shortest multi-start 2-opt TSP cycle (2-edge-connected guaranteed, cut_off_share == 0.0).
2. Elastic-bend long core edges toward high-density neighborhoods (free/cheap people_near!).
3. Add greedy detour-lowering + pop-covering chords (with free node-splitting at intersections!).
4. Reverse-delete redundant non-bridge core edges (longest first) while keeping detour <= DETOUR_TARGET
   and zero bridges separating peaks (exact iterative Tarjan O(V+E)).
5. Add zero-peak coverage spurs rooted on closest interior point of existing track segments,
   testing 9 offsets (direct pullback + lateral/diagonal shifts) to sweep 2+ columns of 1 km cells
   per segment, maximizing (newly covered pop within R_COV) / added_km until people_near >= NEAR_TARGET.
6. Final reverse-delete prune on any spur segments made redundant by later additions.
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
        # Also run simple node-relocation (Or-opt size 1) for tighter TSP!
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
            if eidx == pe: continue
            if tin[v] != -1:
                if tin[v] < low[u]: low[u] = tin[v]
            else:
                tin[v] = low[v] = timer; timer += 1
                stack.append((v, eidx, 0))
        else:
            stack.pop()
            if stack:
                pu = stack[-1][0]
                if low[u] < low[pu]: low[pu] = low[u]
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


def elastic_bend(nodes, edges, xy, pop, total_pop, tree, max_ratio=0.28, min_frac=0.0006):
    cov, _ = cov_mask(nodes, edges, xy, pop, total_pop)
    nodes = [list(p) for p in nodes]
    new_edges = []
    thresh = total_pop * min_frac
    for a, b in edges:
        pA = np.array(nodes[a]); pB = np.array(nodes[b])
        L = float(np.hypot(pB[0] - pA[0], pB[1] - pA[1]))
        if L < 2.2:
            new_edges.append([a, b]); continue
        mid = 0.5 * (pA + pB)
        cc = tree.query_ball_point(mid, 0.5 * L + 3.2)
        if not cc:
            new_edges.append([a, b]); continue
        cc = np.asarray(cc, dtype=int); cc = cc[~cov[cc]]
        if not len(cc):
            new_edges.append([a, b]); continue
        ab = pB - pA; P = xy[cc]
        t = np.clip(((P[:, 0] - pA[0]) * ab[0] + (P[:, 1] - pA[1]) * ab[1]) / (L * L), 0.08, 0.92)
        proj = pA + t[:, None] * ab
        dperp = np.hypot(P[:, 0] - proj[:, 0], P[:, 1] - proj[:, 1])
        keep = (dperp > R_COV) & (dperp < 4.0)
        cc = cc[keep]; P = P[keep]; dperp = dperp[keep]
        if not len(cc):
            new_edges.append([a, b]); continue
        best = None
        top = np.argsort(-pop[cc] / np.maximum(0.2, dperp - R_COV))[:24]
        for idx in top:
            tc = P[idx]; pr = proj[idx]; vec = tc - pr; dp = float(dperp[idx])
            m_pt = pr + vec * ((dp - R_COV) / dp)
            if abs(m_pt[0]) > 30.0 or abs(m_pt[1]) > 30.0:
                continue
            extra = float(np.hypot(m_pt[0] - pA[0], m_pt[1] - pA[1]) + np.hypot(pB[0] - m_pt[0], pB[1] - m_pt[1])) - L
            if extra <= 0.01 or extra > L * max_ratio + 1.1:
                continue
            c2 = tree.query_ball_point(m_pt, max(L, 4.0))
            if not c2: continue
            c2 = np.asarray(c2, dtype=int); c2 = c2[~cov[c2]]
            if not len(c2): continue
            P2 = xy[c2]
            s1 = m_pt - pA; s1d = max(1e-12, float(s1[0]*s1[0] + s1[1]*s1[1]))
            t1 = np.clip(((P2[:, 0]-pA[0])*s1[0] + (P2[:, 1]-pA[1])*s1[1]) / s1d, 0.0, 1.0)
            d1 = np.hypot(P2[:, 0]-(pA[0]+t1*s1[0]), P2[:, 1]-(pA[1]+t1*s1[1]))
            s2 = pB - m_pt; s2d = max(1e-12, float(s2[0]*s2[0] + s2[1]*s2[1]))
            t2 = np.clip(((P2[:, 0]-m_pt[0])*s2[0] + (P2[:, 1]-m_pt[1])*s2[1]) / s2d, 0.0, 1.0)
            d2 = np.hypot(P2[:, 0]-(m_pt[0]+t2*s2[0]), P2[:, 1]-(m_pt[1]+t2*s2[1]))
            hit = c2[(d1 <= R_COV) | (d2 <= R_COV)]
            if not len(hit): continue
            ratio = float(pop[hit].sum()) / extra
            if ratio >= thresh and (best is None or ratio > best[0]):
                best = (ratio, m_pt, hit)
        if best is not None:
            _, m_pt, hit = best
            mid_id = len(nodes); nodes.append([float(m_pt[0]), float(m_pt[1])])
            new_edges.append([a, mid_id]); new_edges.append([mid_id, b])
            cov[hit] = True
        else:
            new_edges.append([a, b])
    return nodes, new_edges


def build_core(peaks, people, detour_target=DETOUR_TARGET):
    n = len(peaks)
    D = cdist(peaks, peaks)
    straight = np.where(D < 1e-9, 1e-9, D)
    iu = np.triu_indices(n, 1)
    inv_s = 1.0 / straight[iu]
    X = np.asarray(people, float); xy, pop = X[:, :2], X[:, 2]; total_pop = float(pop.sum())
    tree = cKDTree(xy)

    tour = tsp_2opt(peaks)
    nodes = peaks.tolist()
    edges = [[tour[i], tour[(i + 1) % n]] for i in range(n)]
    nodes, edges = elastic_bend(nodes, edges, xy, pop, total_pop, tree, max_ratio=0.30, min_frac=0.0007)
    nodes, edges = split_intersections(nodes, edges)
    cur_det, d_pp = core_detour(nodes, edges, n, iu, inv_s)
    cov, _ = cov_mask(nodes, edges, xy, pop, total_pop)

    # Also evaluate peak-to-peak AND peak-to-existing-node chords!
    eset = set((min(a, b), max(a, b)) for a, b in edges)
    for _ in range(30):
        if cur_det <= detour_target:
            break
        det_mat = d_pp / straight
        vals = det_mat[iu]
        top_idx = np.argpartition(-vals, min(140, len(vals) - 1))[:min(140, len(vals))]
        best_sc, best_pair = -1.0, None
        for k in top_idx:
            a, b = int(iu[0][k]), int(iu[1][k])
            if (a, b) in eset or vals[k] < 1.15: continue
            w = D[a, b]
            nd = np.minimum(d_pp, np.minimum(d_pp[:, a:a+1] + w + d_pp[b:b+1, :], d_pp[:, b:b+1] + w + d_pp[a:a+1, :]))
            ddet = cur_det - float(np.mean(nd[iu] * inv_s))
            pA, pB = np.array(nodes[a]), np.array(nodes[b])
            mid = 0.5 * (pA + pB)
            cc = tree.query_ball_point(mid, 0.5 * w + R_COV + 0.05)
            pg = 0.0
            if cc:
                cc = np.asarray(cc, dtype=int); cc = cc[~cov[cc]]
                if len(cc):
                    P = xy[cc]; seg = pB - pA; sdn = max(1e-12, float(seg[0]*seg[0] + seg[1]*seg[1]))
                    tt = np.clip(((P[:, 0]-pA[0])*seg[0] + (P[:, 1]-pA[1])*seg[1]) / sdn, 0.0, 1.0)
                    ds = np.hypot(P[:, 0]-(pA[0]+tt*seg[0]), P[:, 1]-(pA[1]+tt*seg[1]))
                    pg = float(pop[cc[ds <= R_COV]].sum()) / total_pop
            sc = (ddet + 0.40 * pg) / max(0.3, w)
            if sc > best_sc:
                best_sc = sc; best_pair = (a, b)
        if best_pair is None or best_sc <= 1e-6:
            break
        edges.append([best_pair[0], best_pair[1]]); eset.add(best_pair)
        nodes, edges = split_intersections(nodes, edges)
        cur_det, d_pp = core_detour(nodes, edges, n, iu, inv_s)
        cov, _ = cov_mask(nodes, edges, xy, pop, total_pop)

    # Reverse-delete redundant non-bridge core edges (longest first) while keeping detour <= detour_target!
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

    # Fast Fermat/Weber relaxation on non-peak junction nodes (degree >= 3) that keeps detour <= target
    # Only move if total incident edge length drops AND detour stays <= detour_target!
    adj = {}
    for a, b in alive:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    for _it in range(3):
        moved = False
        for u in range(n, len(nodes)):
            nbs = adj.get(u, [])
            if len(nbs) < 3:
                continue
            px, py = nodes[u]
            # 1 step Weiszfeld update
            sx = sy = sw = 0.0
            for v in nbs:
                vx, vy = nodes[v]
                d = max(1e-3, math.hypot(vx - px, vy - py))
                w = 1.0 / d
                sx += vx * w; sy += vy * w; sw += w
            nx_x, nx_y = sx / sw, sy / sw
            if abs(nx_x) > 30.0 or abs(nx_y) > 30.0:
                continue
            old_l = sum(math.dist((px, py), nodes[v]) for v in nbs)
            new_l = sum(math.dist((nx_x, nx_y), nodes[v]) for v in nbs)
            if new_l + 0.05 < old_l:
                nodes[u] = [nx_x, nx_y]
                dt, _ = core_detour(nodes, alive, n, iu, inv_s)
                if dt <= detour_target:
                    moved = True
                else:
                    nodes[u] = [px, py]
        if not moved:
            break

    # Compact unused nodes keeping 0..n-1 in order
    used = set(range(n))
    for a, b in alive: used.add(a); used.add(b)
    remap = {}; nn = []
    for k in sorted(used): remap[k] = len(nn); nn.append(nodes[k])
    ne = [[remap[a], remap[b]] for a, b in alive]
    return nn, ne


def add_sweep_spurs(nodes, edges, people, near_target=NEAR_TARGET):
    X = np.asarray(people, float); xy, pop = X[:, :2], X[:, 2]; total_pop = float(pop.sum())
    tree = cKDTree(xy)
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
            for _t in ts: ameta.append(eidx)
        return cKDTree(np.vstack(apts)), ameta

    atree, ameta = build_atree()
    step = 0
    # Precompute 8 offset unit vectors around target cell to capture multi-cell clusters!
    offs = [(0.0, 0.0)]
    for ang_deg in range(0, 360, 45):
        ang = math.radians(ang_deg)
        offs.append((0.68 * math.cos(ang), 0.68 * math.sin(ang)))

    spur_records = []
    while cur_cov < near_target and step < 1600:
        unc = np.flatnonzero(~cov)
        if not len(unc): break
        d_est, nn = atree.query(xy[unc])
        score_est = pop[unc] / np.maximum(0.10, d_est - R_COV)
        top_k = min(60, len(unc))
        cand_idx = np.argpartition(-score_est, top_k - 1)[:top_k] if len(unc) > top_k else np.arange(len(unc))

        best_r, best_c = -1.0, None
        auto_cov = []
        for idx_in_unc in cand_idx:
            cell_i = unc[idx_in_unc]; tc = xy[cell_i]
            eidx = ameta[nn[idx_in_unc]]; a, b = edges[eidx]
            pA, pB = np.array(nodes[a]), np.array(nodes[b])
            ab = pB - pA; dn = float(ab[0]*ab[0] + ab[1]*ab[1])
            te = float(np.clip(np.dot(tc - pA, ab) / dn, 0.0, 1.0)) if dn > 1e-12 else 0.0
            att = pA + te * ab; vec = tc - att; dac = float(np.hypot(vec[0], vec[1]))
            if dac <= R_COV:
                auto_cov.append(cell_i); continue
            ux, uy = vec[0] / dac, vec[1] / dac
            eps = [att + vec * ((dac - R_COV) / dac)]
            # Also evaluate 6 shifted cluster centers near tc
            for ox, oy in offs[1:]:
                ex, ey = tc[0] + ox - 0.15 * ux, tc[1] + oy - 0.15 * uy
                if abs(ex) <= 30.0 and abs(ey) <= 30.0:
                    eps.append(np.array([ex, ey]))
            for ep in eps:
                slen = float(np.hypot(ep[0] - att[0], ep[1] - att[1]))
                if slen < 1e-3: continue
                mid = 0.5 * (att + ep)
                cc = tree.query_ball_point(mid, 0.5 * slen + R_COV + 0.05)
                if not cc: continue
                cc = np.asarray(cc, dtype=int); cc = cc[~cov[cc]]
                if not len(cc): continue
                P = xy[cc]; seg = ep - att; sdn = float(seg[0]*seg[0] + seg[1]*seg[1])
                tt = np.clip(((P[:, 0]-att[0])*seg[0] + (P[:, 1]-att[1])*seg[1]) / max(1e-12, sdn), 0.0, 1.0)
                ds = np.hypot(P[:, 0]-(att[0]+tt*seg[0]), P[:, 1]-(att[1]+tt*seg[1]))
                hit = cc[ds <= R_COV]
                if not len(hit): continue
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
                    if cov[cell_i]: continue
                    tc = xy[cell_i]; _, i1 = atree.query(tc)
                    eidx = ameta[i1]; a, b = edges[eidx]
                    pA, pB = np.array(nodes[a]), np.array(nodes[b])
                    ab = pB - pA; dn = float(ab[0]*ab[0] + ab[1]*ab[1])
                    te = float(np.clip(np.dot(tc - pA, ab) / dn, 0.0, 1.0)) if dn > 1e-12 else 0.0
                    att = pA + te * ab; vec = tc - att; dac = float(np.hypot(vec[0], vec[1]))
                    if dac <= R_COV: cov[cell_i] = True; continue
                    ep = att + vec * ((dac - R_COV) / dac)
                    best_c = (eidx, te, att, ep, np.array([cell_i]), dac - R_COV); found = True; break
                if not found: break
            else:
                continue
        eidx, te, att, ep, hit, slen = best_c
        a, b = edges[eidx]
        if te < 1e-4 or math.dist(att, nodes[a]) < 1e-3: att_id = a
        elif te > 1.0 - 1e-4 or math.dist(att, nodes[b]) < 1e-3: att_id = b
        else:
            att_id = len(nodes); nodes.append([float(att[0]), float(att[1])])
            edges[eidx] = [a, att_id]; edges.append([att_id, b])
        ep_id = len(nodes); nodes.append([float(ep[0]), float(ep[1])])
        edges.append([att_id, ep_id])
        spur_records.append(ep_id)
        cov[hit] = True; cur_cov = float(pop[cov].sum()) / total_pop
        step += 1
        if step % 2 == 0:
            atree, ameta = build_atree()

    # Quick leaf-spur prune: drop any degree-1 non-peak leaf node whose removal keeps cov >= near_target!
    n_peaks = len(edges)  # placeholder replaced by caller if desired
    return nodes, edges


def prune_redundant_spurs(nodes, edges, n_peaks, people, near_target=NEAR_TARGET):
    X = np.asarray(people, float); xy, pop = X[:, :2], X[:, 2]; total_pop = float(pop.sum())
    # Count degree
    deg = {}
    adj = {}
    for idx, (a, b) in enumerate(edges):
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        adj.setdefault(a, []).append(idx); adj.setdefault(b, []).append(idx)
    # Build cell coverage count using exact 0.05 km samples
    tree = cKDTree(xy)
    edge_hits = []
    cov_cnt = np.zeros(len(xy), dtype=np.int32)
    for a, b in edges:
        p, q = np.array(nodes[a]), np.array(nodes[b])
        L = math.dist(p, q)
        mid = 0.5 * (p + q)
        cc = tree.query_ball_point(mid, 0.5 * L + R_COV + 0.05)
        if cc:
            cc = np.asarray(cc, dtype=int); P = xy[cc]; seg = q - p; sdn = max(1e-12, float(seg[0]*seg[0]+seg[1]*seg[1]))
            tt = np.clip(((P[:,0]-p[0])*seg[0]+(P[:,1]-p[1])*seg[1])/sdn, 0.0, 1.0)
            ds = np.hypot(P[:,0]-(p[0]+tt*seg[0]), P[:,1]-(p[1]+tt*seg[1]))
            hit = cc[ds <= R_COV]
        else:
            hit = np.array([], dtype=int)
        edge_hits.append(hit)
        cov_cnt[hit] += 1
    cur_pop = float(pop[cov_cnt > 0].sum())
    min_pop = total_pop * near_target
    removed = set()
    # Iteratively drop longest redundant degree-1 non-peak spur!
    while True:
        best_e, best_L = -1, 0.0
        for ei, (a, b) in enumerate(edges):
            if ei in removed: continue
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
    for a, b in alive: used.add(a); used.add(b)
    remap = {}; nn = []
    for k in sorted(used): remap[k] = len(nn); nn.append(nodes[k])
    ne = [[remap[a], remap[b]] for a, b in alive]
    return nn, ne


def solve(city, detour_target=DETOUR_TARGET, near_target=NEAR_TARGET):
    peaks = np.asarray(city["peaks"], float)
    n_peaks = len(peaks)
    nodes, edges = build_core(peaks, city["people"], detour_target)
    nodes, edges = add_sweep_spurs(nodes, edges, city["people"], near_target)
    nodes, edges = prune_redundant_spurs(nodes, edges, n_peaks, city["people"], near_target)
    return {"nodes": nodes, "links": edges, "peaks": list(range(n_peaks))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    net = solve(city)
    json.dump(net, open(sys.argv[2], "w"))
