"""多馬競爭純實力模型 v2.0：Plackett-Luce（Top-3）＋ 分場容位置校準 ＋ Bill Benter 兩階段後置融合。

嚴格分層：
1. 第一階段 `PlackettLuceModel` 訓練與預測 **100% 零賠率輸入**（純賽馬實力）。
2. 位置／位置Q 按出賽匹數分組（<=7 / 8-11 / >=12）擬合獨立 Discounted-Harville 冪次 γ，
   再於未見驗證集擬合 Logistic/Platt 校準 (a, b)，消除 55%+ 高機率區間過熱高估。
3. 第二階段 `BenterBlend`（只用於最後落注決策，絕不回流訓練）：
   log p_blend(i) ∝ α * log p_model(i) + β * log p_market(i)（α>=0, β>=0），
   嚴格於 Walk-Forward 驗證集擬合，直接檢驗 Combined LogLoss 能否嚴格打低市場基準。
"""

from __future__ import annotations

import json
import math
from operator import mul
from pathlib import Path
from typing import Any

from hkjc_racing.features import FEATURE_NAMES


def _softmax(scores: list[float]) -> list[float]:
    if not scores:
        return []
    m = max(scores)
    exps = [math.exp(max(-40.0, min(40.0, s - m))) for s in scores]
    tot = sum(exps)
    return [e / tot for e in exps]


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(40.0, z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-40.0, z))
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    q = max(1e-6, min(1.0 - 1e-6, float(p)))
    return math.log(q / (1.0 - q))


def field_size_bucket(n_starters: int) -> str:
    if n_starters <= 7:
        return "small"
    if n_starters <= 11:
        return "mid"
    return "large"


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """高斯消去法（部分主元）求解 d×d 線性方程 Ax = b。"""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            continue
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col and abs(M[r][col]) > 1e-15:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_platt_calibration(probs: list[float], ys: list[float], l2: float = 0.5) -> tuple[float, float]:
    """2D 阻尼 Newton-Raphson 擬合 Logistic 校準 sigmoid(a * logit(p) + b)，強制 a > 0 保持單調。"""
    if len(probs) < 40:
        return 1.0, 0.0
    xs = [_logit(p) for p in probs]
    a, b = 1.0, 0.0

    def _loss(aa: float, bb: float) -> float:
        s = 0.5 * l2 * ((aa - 1.0) ** 2 + bb * bb)
        for x, y in zip(xs, ys):
            q = max(1e-7, min(1.0 - 1e-7, _sigmoid(aa * x + bb)))
            s -= y * math.log(q) + (1.0 - y) * math.log(1.0 - q)
        return s

    cur_loss = _loss(a, b)
    for _ in range(18):
        g0 = l2 * (a - 1.0)
        g1 = l2 * b
        h00 = l2
        h01 = 0.0
        h11 = l2
        for x, y in zip(xs, ys):
            q = _sigmoid(a * x + b)
            diff = q - y
            w = max(1e-7, q * (1.0 - q))
            g0 += diff * x
            g1 += diff
            h00 += w * x * x
            h01 += w * x
            h11 += w
        det = h00 * h11 - h01 * h01
        if det <= 1e-12:
            break
        da = -(h11 * g0 - h01 * g1) / det
        db = -(-h01 * g0 + h00 * g1) / det
        if math.hypot(da, db) < 1e-6:
            break
        step = 1.0
        for _ in range(10):
            na = max(0.25, min(2.0, a + step * da))
            nb = max(-1.5, min(1.5, b + step * db))
            nl = _loss(na, nb)
            if nl <= cur_loss:
                a, b, cur_loss = na, nb, nl
                break
            step *= 0.5
    return round(a, 4), round(b, 4)


def apply_platt(p: float, a: float, b: float) -> float:
    return _sigmoid(a * _logit(p) + b)


def fit_isotonic_calibration(
    probs: list[float],
    ys: list[float],
    prior_m: float = 10.0,
) -> dict[str, Any]:
    """單調分段線性 PAVA（Pool Adjacent Violators）位置機率校準，專門壓平 55%+ 上尾高估誤差。"""
    if len(probs) < 80:
        return {"type": "identity"}
    edges = (0.0, 0.08, 0.14, 0.20, 0.26, 0.32, 0.38, 0.45, 0.52, 0.60, 0.70, 1.01)
    # 收集各區間 (x_sum, y_sum, n)
    buckets: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(len(edges) - 1)]
    for p, y in zip(probs, ys):
        pf = max(0.0, min(1.0, float(p)))
        for k in range(len(edges) - 1):
            if edges[k] <= pf < edges[k + 1]:
                buckets[k][0] += pf
                buckets[k][1] += float(y)
                buckets[k][2] += 1.0
                break

    # PAVA 合併任何違反單調不減嘅相鄰區塊
    blocks: list[list[float]] = []  # [x_weighted_sum, y_weighted_sum, weight]
    for xs, ys_s, n in buckets:
        if n < 5:
            continue
        x_mean = xs / n
        w = n + prior_m
        y_shrunk = (ys_s + prior_m * x_mean) / w
        blocks.append([x_mean * w, y_shrunk * w, w])
        while len(blocks) >= 2 and (blocks[-2][1] / blocks[-2][2]) > (blocks[-1][1] / blocks[-1][2]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])

    if len(blocks) < 2:
        return {"type": "identity"}

    xs_out = [0.0]
    ys_out = [0.0]
    for xw, yw, w in blocks:
        xv = round(xw / w, 5)
        yv = round(max(ys_out[-1], min(0.98, yw / w)), 5)
        if xv > xs_out[-1] + 1e-4:
            xs_out.append(xv)
            ys_out.append(yv)
    top_y = min(0.98, max(ys_out[-1], round(ys_out[-1] + 0.35 * (1.0 - xs_out[-1]), 5)))
    xs_out.append(1.0)
    ys_out.append(top_y)
    return {"type": "isotonic", "xs": xs_out, "ys": ys_out}


def apply_place_cal(p: float, place_cal: Any) -> float:
    """套用位置校準（兼容 isotonic 單調曲線 dict、Platt (a,b) 或 identity）。"""
    pf = max(0.0, min(1.0, float(p)))
    if not place_cal:
        return pf
    if isinstance(place_cal, dict):
        if place_cal.get("type") != "isotonic":
            return pf
        xs = place_cal.get("xs") or []
        ys = place_cal.get("ys") or []
        if len(xs) < 2:
            return pf
        if pf <= xs[0]:
            return float(ys[0])
        if pf >= xs[-1]:
            return float(ys[-1])
        for i in range(len(xs) - 1):
            if xs[i] <= pf <= xs[i + 1]:
                span = xs[i + 1] - xs[i]
                if span <= 1e-9:
                    return float(ys[i])
                t = (pf - xs[i]) / span
                return float(ys[i] + t * (ys[i + 1] - ys[i]))
        return pf
    if isinstance(place_cal, (list, tuple)) and len(place_cal) == 2:
        ca, cb = float(place_cal[0]), float(place_cal[1])
        if abs(ca - 1.0) > 1e-4 or abs(cb) > 1e-4:
            return apply_platt(pf, ca, cb)
    return pf


def calibrated_place_and_qpl(
    win_probs: list[float],
    gamma: float = 0.85,
    place_cal: Any = (1.0, 0.0),
    need_qpl: bool = True,
) -> tuple[list[float], dict[tuple[int, int], float]]:
    """由獨贏勝率計算經分場容冪次折扣 γ ＋ Platt 校準嘅位置率及位置Q（QPL）率（精確 O(n^2) 演算法）。

    香港馬會規則：
      - 出賽 ≤ 7 匹：位置派頭 2 名；位置Q 只有 1 組（頭兩名組合）。
      - 出賽 ≥ 8 匹：位置派頭 3 名；位置Q 有 3 組（頭三名任兩匹）。
    """
    n = len(win_probs)
    if n == 0:
        return [], {}
    if n == 1:
        return [1.0], {}
    eps = 1e-12
    p = [max(eps, float(x)) for x in win_probs]
    s = sum(p)
    p = [x / s for x in p]

    g = max(0.35, min(1.5, float(gamma)))
    q = [x**g for x in p]
    q_sum = sum(q)

    p2: list[list[float]] = [[0.0] * n for _ in range(n)]
    col_p2 = [0.0] * n
    for a in range(n):
        rem_a = q_sum - q[a]
        if rem_a <= 0:
            continue
        pa_inv = p[a] / rem_a
        row = p2[a]
        for b in range(n):
            if b != a:
                v = pa_inv * q[b]
                row[b] = v
                col_p2[b] += v

    place_spots = 2 if n <= 7 else 3
    qpl_probs: dict[tuple[int, int], float] = {}

    if place_spots == 2:
        place_probs = [p[i] + col_p2[i] for i in range(n)]
        if need_qpl:
            for i in range(n):
                for j in range(i + 1, n):
                    qpl_probs[(i, j)] = p2[i][j] + p2[j][i]
    else:
        # 精確 O(n^2) 推導：d[a][b] = p2[a][b] / (Q - q_a - q_b)，
        # P(3rd=c) = q_c * (D_all - row_d[c] - col_d[c])，與 O(n^3) 結果完全一致
        dmat: list[list[float]] = [[0.0] * n for _ in range(n)]
        row_d = [0.0] * n
        col_d = [0.0] * n
        d_all = 0.0
        for a in range(n):
            qa = q[a]
            p2_a = p2[a]
            d_a = dmat[a]
            r_sum = 0.0
            for b in range(n):
                if b == a:
                    continue
                p_ab = p2_a[b]
                if p_ab <= 0.0:
                    continue
                rem_ab = q_sum - qa - q[b]
                if rem_ab > 0.0:
                    dab = p_ab / rem_ab
                    d_a[b] = dab
                    r_sum += dab
                    col_d[b] += dab
            row_d[a] = r_sum
            d_all += r_sum

        place_probs = [p[i] + col_p2[i] + q[i] * (d_all - row_d[i] - col_d[i]) for i in range(n)]
        if need_qpl:
            rc_sum = [row_d[i] + col_d[i] for i in range(n)]
            for u in range(n):
                p2_u = p2[u]
                d_u = dmat[u]
                qu = q[u]
                rc_u = rc_sum[u]
                for v in range(u + 1, n):
                    duv_sym = d_u[v] + dmat[v][u]
                    qpl_probs[(u, v)] = (
                        p2_u[v]
                        + p2[v][u]
                        + q[v] * (rc_u - duv_sym)
                        + qu * (rc_sum[v] - duv_sym)
                    )

    if place_cal:
        place_probs = [apply_place_cal(pr, place_cal) for pr in place_probs]
    return place_probs, qpl_probs


# --------------------------------------------------------------------------
# 第一階段：100% 純賽馬實力模型（嚴格零賠率）
# --------------------------------------------------------------------------
class PlackettLuceModel:
    """Top-3 Plackett-Luce 條件邏輯回歸模型＋分場容位置冪次與 Platt 校準。"""

    def __init__(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        l2: float = 35.0,
        top_k: int = 3,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.l2 = float(l2)
        self.top_k = int(top_k)
        self.weights: list[float] = [0.0] * len(self.feature_names)
        self.scales: list[float] = [1.0] * len(self.feature_names)
        self.temperature: float = 1.0
        self.place_gammas: dict[str, float] = {"small": 0.85, "mid": 0.85, "large": 0.85}
        self.place_cal: tuple[float, float] = (1.0, 0.0)
        self.train_races: int = 0
        # 第二階段後置融合參數（只喺最後決策層使用，絕唔介入純實力模型）
        self.benter_alpha: float = 0.25
        self.benter_beta: float = 0.90
        self.blend_place_gammas: dict[str, float] = {"small": 0.85, "mid": 0.85, "large": 0.85}
        self.blend_place_cal: tuple[float, float] = (1.0, 0.0)
        self.validation_gate_passed: bool = False
        self.validation_summary: dict[str, Any] = {}

    @property
    def place_gamma(self) -> float:
        return self.place_gammas.get("large", 0.85)

    def _standardize_races(
        self,
        races: list[dict[str, Any]],
        fit_scales: bool = False,
    ) -> list[tuple[list[list[float]], list[int]]]:
        d = len(self.feature_names)
        if fit_scales:
            sq = [0.0] * d
            cnt = 0
            for rc in races:
                for rn in rc["runners"]:
                    xc = rn["x_centered"]
                    for j in range(d):
                        sq[j] += xc[j] * xc[j]
                    cnt += 1
            self.scales = [max(0.05, math.sqrt(sq[j] / max(1, cnt))) for j in range(d)]

        out: list[tuple[list[list[float]], list[int]]] = []
        for rc in races:
            rns = rc["runners"]
            if len(rns) < 3:
                continue
            X = [[rn["x_centered"][j] / self.scales[j] for j in range(d)] for rn in rns]
            ranked = sorted(
                [(int(rn["place"]), i) for i, rn in enumerate(rns) if rn.get("place") is not None and int(rn["place"]) >= 1],
                key=lambda t: t[0],
            )
            if not ranked:
                continue
            order = [i for _, i in ranked[: min(self.top_k, len(rns) - 1)]]
            out.append((X, order))
        return out

    def _loss_grad(
        self,
        data: list[tuple[list[list[float]], list[int]]],
        w: list[float],
    ) -> tuple[float, list[float]]:
        d = len(w)
        loss = 0.5 * self.l2 * sum(map(mul, w, w))
        grad = [self.l2 * wj for wj in w]
        stage_weights = (1.0, 0.65, 0.40)
        exp = math.exp
        log = math.log

        for X, order in data:
            n = len(X)
            scores = [sum(map(mul, w, xi)) for xi in X]
            coef = [0.0] * n
            alive = list(range(n))
            for k, win_idx in enumerate(order):
                if len(alive) < 2 or win_idx not in alive:
                    break
                sw = stage_weights[k] if k < 3 else 0.25
                m = max(scores[i] for i in alive)
                exps = [exp(max(-40.0, min(40.0, scores[i] - m))) for i in alive]
                tot = sum(exps)
                scale = sw / tot
                loss -= sw * (scores[win_idx] - m - log(tot))
                coef[win_idx] -= sw
                for idx_a, ex in zip(alive, exps):
                    coef[idx_a] += scale * ex
                alive.remove(win_idx)
            for c, xi in zip(coef, X):
                if c != 0.0:
                    for j in range(d):
                        grad[j] += c * xi[j]
        return loss, grad

    def fit(
        self,
        train_races: list[dict[str, Any]],
        max_iter: int = 35,
        tol: float = 3e-3,
        init_weights: list[float] | None = None,
    ) -> dict[str, Any]:
        """以純 Python L-BFGS（m=10）求解嚴格凸目標 Top-3 Plackett-Luce 全域最優解。"""
        data = self._standardize_races(train_races, fit_scales=True)
        self.train_races = len(data)
        d = len(self.feature_names)
        w = list(init_weights) if (init_weights and len(init_weights) == d) else [0.0] * d
        if not data:
            self.weights = w
            return {"races": 0, "iters": 0}

        n_scale = max(1.0, float(len(data)))
        loss, grad = self._loss_grad(data, w)
        s_hist: list[list[float]] = []
        y_hist: list[list[float]] = []
        rho_hist: list[float] = []
        m_mem = 10
        iters = 0

        for it in range(1, max_iter + 1):
            iters = it
            gnorm = math.sqrt(sum(map(mul, grad, grad)))
            if gnorm / n_scale < tol:
                break

            # L-BFGS 兩輪遞推求搜尋方向 p = -H_k g_k
            q = grad[:]
            alphas: list[float] = []
            for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
                a_i = rho_k * sum(s_k[j] * q[j] for j in range(d))
                alphas.append(a_i)
                for j in range(d):
                    q[j] -= a_i * y_k[j]
            if y_hist:
                sy = sum(s_hist[-1][j] * y_hist[-1][j] for j in range(d))
                yy = sum(y_hist[-1][j] * y_hist[-1][j] for j in range(d))
                gamma0 = sy / max(1e-12, yy)
            else:
                gamma0 = 1.0 / max(1.0, gnorm)
            r = [gamma0 * q[j] for j in range(d)]
            for s_k, y_k, rho_k, a_i in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
                beta_i = rho_k * sum(y_k[j] * r[j] for j in range(d))
                diff_ab = a_i - beta_i
                for j in range(d):
                    r[j] += s_k[j] * diff_ab
            step = [-r[j] for j in range(d)]
            directional = sum(grad[j] * step[j] for j in range(d))
            if directional >= 0:
                step = [-g / max(1.0, gnorm) for g in grad]
                directional = -gnorm
                s_hist.clear()
                y_hist.clear()
                rho_hist.clear()

            # Armijo 回溯線搜尋
            alpha = 1.0
            accepted = False
            for _ in range(14):
                cand = [w[j] + alpha * step[j] for j in range(d)]
                cand_loss, cand_grad = self._loss_grad(data, cand)
                if cand_loss <= loss + 1e-4 * alpha * directional:
                    s_new = [cand[j] - w[j] for j in range(d)]
                    y_new = [cand_grad[j] - grad[j] for j in range(d)]
                    sy = sum(s_new[j] * y_new[j] for j in range(d))
                    if sy > 1e-12:
                        s_hist.append(s_new)
                        y_hist.append(y_new)
                        rho_hist.append(1.0 / sy)
                        if len(s_hist) > m_mem:
                            s_hist.pop(0)
                            y_hist.pop(0)
                            rho_hist.pop(0)
                    w, loss, grad = cand, cand_loss, cand_grad
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha * math.sqrt(sum(s * s for s in step)) < 1e-6:
                break

        self.weights = w
        return {"races": len(data), "iters": iters, "loss": round(loss / max(1, len(data)), 4)}

    def raw_scores(self, race_feat: dict[str, Any]) -> list[float]:
        d = len(self.feature_names)
        out: list[float] = []
        for rn in race_feat["runners"]:
            xc = rn["x_centered"]
            out.append(sum(self.weights[j] * (xc[j] / self.scales[j]) for j in range(d)))
        return out

    def calibrate(self, val_races: list[dict[str, Any]]) -> dict[str, Any]:
        """於未見驗證集校準溫度 τ、分場容位置冪次 γ（small/mid/large）以及位置 Platt 校準 (a, b)。"""
        if not val_races:
            return {"temperature": self.temperature, "place_gammas": self.place_gammas, "place_cal": self.place_cal}

        scored = []
        for rc in val_races:
            rns = rc["runners"]
            if len(rns) < 3:
                continue
            win_idxs = [i for i, rn in enumerate(rns) if rn.get("place") == 1]
            if not win_idxs:
                continue
            scored.append((self.raw_scores(rc), rns, win_idxs, 2 if len(rns) <= 7 else 3, field_size_bucket(len(rns))))

        if not scored:
            return {"temperature": self.temperature, "place_gammas": self.place_gammas, "place_cal": self.place_cal}

        # 1. 獨贏溫度 τ
        best_t, best_wll = 1.0, 1e9
        for ti in range(6, 26):
            tau = ti / 10.0
            ll = 0.0
            cnt = 0
            for sc, _, win_idxs, _, _ in scored:
                probs = _softmax([s / tau for s in sc])
                for wi in win_idxs:
                    ll -= math.log(max(1e-9, probs[wi]))
                    cnt += 1
            if ll / max(1, cnt) < best_wll:
                best_wll = ll / max(1, cnt)
                best_t = tau
        self.temperature = best_t

        # 2. 分場容位置冪次 γ（<=7 / 8-11 / >=12）
        win_prob_list = [_softmax([s / best_t for s in sc]) for sc, *_ in scored]
        gammas: dict[str, float] = {}
        for bkt in ("small", "mid", "large"):
            sub = [(wprobs, rns, k_spots) for wprobs, (_, rns, _, k_spots, b) in zip(win_prob_list, scored) if b == bkt]
            if len(sub) < 12:
                sub = [(wprobs, rns, k_spots) for wprobs, (_, rns, _, k_spots, _) in zip(win_prob_list, scored)]
            best_g, best_pll = 0.85, 1e9
            for gi in range(55, 130, 5):
                gamma = gi / 100.0
                ll = 0.0
                cnt = 0
                for wprobs, rns, k_spots in sub:
                    pprobs, _ = calibrated_place_and_qpl(wprobs, gamma=gamma, need_qpl=False)
                    for i, rn in enumerate(rns):
                        plc = rn.get("place")
                        y = 1.0 if (plc is not None and int(plc) <= k_spots) else 0.0
                        p = max(1e-6, min(1.0 - 1e-6, pprobs[i]))
                        ll -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
                        cnt += 1
                if ll / max(1, cnt) < best_pll:
                    best_pll = ll / max(1, cnt)
                    best_g = gamma
            gammas[bkt] = best_g
        self.place_gammas = gammas

        # 3. 位置單調 PAVA 等序校準（消除 55%+ 上尾高估）
        raw_p_all: list[float] = []
        y_all: list[float] = []
        for wprobs, (_, rns, _, k_spots, bkt) in zip(win_prob_list, scored):
            pprobs, _ = calibrated_place_and_qpl(wprobs, gamma=gammas[bkt], need_qpl=False)
            for i, rn in enumerate(rns):
                plc = rn.get("place")
                raw_p_all.append(pprobs[i])
                y_all.append(1.0 if (plc is not None and int(plc) <= k_spots) else 0.0)
        self.place_cal = fit_isotonic_calibration(raw_p_all, y_all, prior_m=10.0)
        return {"temperature": best_t, "place_gammas": gammas, "place_cal": self.place_cal}

    def predict_race(self, race_feat: dict[str, Any]) -> dict[str, Any]:
        """輸出純實力獨贏率、經分場容與 Platt 校準位置率、以及位置Q 率（100% 零賠率）。"""
        sc = self.raw_scores(race_feat)
        wprobs = _softmax([s / max(0.2, self.temperature) for s in sc])
        bkt = field_size_bucket(len(wprobs))
        gamma = self.place_gammas.get(bkt, 0.85)
        pprobs, qpl = calibrated_place_and_qpl(wprobs, gamma=gamma, place_cal=self.place_cal)
        runners_out: list[dict[str, Any]] = []
        for i, rn in enumerate(race_feat["runners"]):
            runners_out.append(
                {
                    "idx": i,
                    "horse_no": rn["horse_no"],
                    "horse_id": rn["horse_id"],
                    "horse_name": rn["horse_name"],
                    "horse_name_ch": rn.get("horse_name_ch"),
                    "draw": rn["draw"],
                    "actual_wt": rn["actual_wt"],
                    "jockey": rn["jockey"],
                    "jockey_id": rn.get("jockey_id"),
                    "jockey_skill": rn.get("jockey_skill", 0.0),
                    "trainer": rn["trainer"],
                    "rating": rn.get("rating"),
                    "gear": rn.get("gear"),
                    "n_prior_runs": rn["n_prior_runs"],
                    "run_style": rn["run_style"],
                    "layoff_days": rn["layoff_days"],
                    "last_lbw": rn.get("last_lbw"),
                    "vet_30d": rn.get("vet_30d", 0.0),
                    "vet_notes": rn["vet_notes"],
                    "features": rn["features"],
                    "ability_score": round(sc[i], 4),
                    "p_win": round(wprobs[i], 5),
                    "p_place": round(pprobs[i], 5),
                    "fair_win_odds": round(1.0 / max(1e-4, wprobs[i]), 2),
                    "fair_place_odds": round(1.0 / max(1e-4, pprobs[i]), 2),
                }
            )
        qpl_by_no: dict[str, float] = {}
        for (i, j), pr in qpl.items():
            a, b = race_feat["runners"][i]["horse_no"], race_feat["runners"][j]["horse_no"]
            if a is not None and b is not None:
                u, v = (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))
                qpl_by_no[f"{u},{v}"] = round(pr, 5)
        return {
            "race_date": race_feat["race_date"],
            "venue": race_feat["venue"],
            "race_no": race_feat["race_no"],
            "track": race_feat["track"],
            "course": race_feat["course"],
            "distance": race_feat["distance"],
            "going": race_feat["going"],
            "race_class": race_feat["race_class"],
            "n_starters": race_feat["n_starters"],
            "place_spots": race_feat["place_spots"],
            "low_exp_ratio": round(race_feat["low_exp_ratio"], 3),
            "pace_map": race_feat["pace_map"],
            "runners": runners_out,
            "qpl_probs": qpl_by_no,
        }

    def top_feature_weights(self, n: int = 12) -> list[tuple[str, float]]:
        pairs = list(zip(self.feature_names, self.weights))
        pairs.sort(key=lambda t: abs(t[1]), reverse=True)
        return [(k, round(v, 4)) for k, v in pairs[:n]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": "2.0",
            "feature_names": list(self.feature_names),
            "l2": self.l2,
            "top_k": self.top_k,
            "weights": self.weights,
            "scales": self.scales,
            "temperature": self.temperature,
            "place_gammas": self.place_gammas,
            "place_cal": self.place_cal if isinstance(self.place_cal, dict) else list(self.place_cal),
            "train_races": self.train_races,
            "benter_alpha": self.benter_alpha,
            "benter_beta": self.benter_beta,
            "blend_place_gammas": self.blend_place_gammas,
            "blend_place_cal": self.blend_place_cal if isinstance(self.blend_place_cal, dict) else list(self.blend_place_cal),
            "validation_gate_passed": self.validation_gate_passed,
            "validation_summary": self.validation_summary,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlackettLuceModel":
        m = cls(tuple(d["feature_names"]), l2=d["l2"], top_k=d.get("top_k", 3))
        m.weights = [float(x) for x in d["weights"]]
        m.scales = [float(x) for x in d["scales"]]
        m.temperature = float(d.get("temperature", 1.0))
        if "place_gammas" in d:
            m.place_gammas = {k: float(v) for k, v in d["place_gammas"].items()}
        else:
            g = float(d.get("place_gamma", 0.85))
            m.place_gammas = {"small": g, "mid": g, "large": g}
        pc = d.get("place_cal")
        if isinstance(pc, dict):
            m.place_cal = pc
        elif isinstance(pc, (list, tuple)) and len(pc) == 2:
            m.place_cal = (float(pc[0]), float(pc[1]))
        else:
            m.place_cal = {"type": "identity"}
        m.train_races = int(d.get("train_races", 0))
        m.benter_alpha = float(d.get("benter_alpha", 0.25))
        m.benter_beta = float(d.get("benter_beta", 0.90))
        if "blend_place_gammas" in d:
            m.blend_place_gammas = {k: float(v) for k, v in d["blend_place_gammas"].items()}
        bpc = d.get("blend_place_cal")
        if isinstance(bpc, dict):
            m.blend_place_cal = bpc
        elif isinstance(bpc, (list, tuple)) and len(bpc) == 2:
            m.blend_place_cal = (float(bpc[0]), float(bpc[1]))
        else:
            m.blend_place_cal = {"type": "identity"}
        m.validation_gate_passed = bool(d.get("validation_gate_passed", False))
        m.validation_summary = dict(d.get("validation_summary") or {})
        return m

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PlackettLuceModel":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------
# 第二階段：Bill Benter 後置雙參數融合（只用於決策層，絕不回流訓練）
# --------------------------------------------------------------------------
def benter_blend_win_probs(
    model_probs: list[float],
    market_probs: list[float],
    alpha: float,
    beta: float,
) -> list[float]:
    """log p_blend(i) ∝ α * log p_model(i) + β * log p_market(i)。"""
    eps = 1e-6
    scores = [
        alpha * math.log(max(eps, pm)) + beta * math.log(max(eps, mk))
        for pm, mk in zip(model_probs, market_probs)
    ]
    return _softmax(scores)


def fit_benter_blend(
    val_items: list[dict[str, Any]],
    l2_alpha: float = 4.0,
    l2_beta: float = 35.0,
) -> dict[str, Any]:
    """於嚴格過去驗證集擬合 Bill Benter 融合參數 (α>=0, β>=0) ＋ 融合後分場容與單調等序位置校準。

    每個 item 含：
      - model_probs: list[float]
      - market_probs: list[float]
      - win_idxs: list[int]
      - places: list[int | None]
      - n_starters: int
    """
    valid = [it for it in val_items if it["win_idxs"] and len(it["model_probs"]) == len(it["market_probs"]) >= 3]
    if len(valid) < 25:
        return {
            "alpha": 0.05,
            "beta": 1.0,
            "blend_place_gammas": {"small": 0.85, "mid": 0.85, "large": 0.85},
            "blend_place_cal": {"type": "identity"},
        }

    # 預先算對數特徵 (lm, lk)
    eps = 1e-6
    races_log = [
        (
            [math.log(max(eps, p)) for p in it["model_probs"]],
            [math.log(max(eps, p)) for p in it["market_probs"]],
            it["win_idxs"],
        )
        for it in valid
    ]

    def _loss_grad_hess(a: float, b: float) -> tuple[float, float, float, float, float, float]:
        loss = 0.5 * l2_alpha * (a * a) + 0.5 * l2_beta * ((b - 1.0) ** 2)
        ga = l2_alpha * a
        gb = l2_beta * (b - 1.0)
        haa = l2_alpha
        hab = 0.0
        hbb = l2_beta
        for lms, lks, wins in races_log:
            sc = [a * lm + b * lk for lm, lk in zip(lms, lks)]
            pr = _softmax(sc)
            ea = sum(p * lm for p, lm in zip(pr, lms))
            eb = sum(p * lk for p, lk in zip(pr, lks))
            va = sum(p * (lm - ea) ** 2 for p, lm in zip(pr, lms))
            vb = sum(p * (lk - eb) ** 2 for p, lk in zip(pr, lks))
            vab = sum(p * (lm - ea) * (lk - eb) for p, lm, lk in zip(pr, lms, lks))
            n_w = len(wins)
            for wi in wins:
                loss -= math.log(max(1e-12, pr[wi]))
                ga += ea - lms[wi]
                gb += eb - lks[wi]
            haa += n_w * va
            hab += n_w * vab
            hbb += n_w * vb
        return loss, ga, gb, haa, hab, hbb

    a, b = 0.05, 1.00
    cur_loss, ga, gb, haa, hab, hbb = _loss_grad_hess(a, b)
    for _ in range(25):
        det = haa * hbb - hab * hab
        if det <= 1e-12:
            break
        da = -(hbb * ga - hab * gb) / det
        db = -(-hab * ga + haa * gb) / det
        if math.hypot(da, db) < 1e-6:
            break
        step = 1.0
        moved = False
        for _ in range(12):
            na = max(0.0, min(2.0, a + step * da))
            nb = max(0.5, min(1.5, b + step * db))
            nl, nga, ngb, nhaa, nhab, nhbb = _loss_grad_hess(na, nb)
            if nl <= cur_loss + 1e-9:
                a, b, cur_loss, ga, gb, haa, hab, hbb = na, nb, nl, nga, ngb, nhaa, nhab, nhbb
                moved = True
                break
            step *= 0.5
        if not moved:
            break

    # 針對融合後獨贏機率，擬合分場容 γ 與單調 PAVA 等序位置校準
    blend_wins = [benter_blend_win_probs(it["model_probs"], it["market_probs"], a, b) for it in valid]
    bgammas: dict[str, float] = {}
    for bkt in ("small", "mid", "large"):
        sub = [
            (bw, it["places"], 2 if it["n_starters"] <= 7 else 3)
            for bw, it in zip(blend_wins, valid)
            if field_size_bucket(it["n_starters"]) == bkt
        ]
        if len(sub) < 12:
            sub = [(bw, it["places"], 2 if it["n_starters"] <= 7 else 3) for bw, it in zip(blend_wins, valid)]
        best_g, best_pll = 0.85, 1e9
        for gi in range(55, 130, 5):
            gamma = gi / 100.0
            ll = 0.0
            cnt = 0
            for bw, plcs, k_spots in sub:
                pp, _ = calibrated_place_and_qpl(bw, gamma=gamma, need_qpl=False)
                for p_i, plc in zip(pp, plcs):
                    y = 1.0 if (plc is not None and int(plc) <= k_spots) else 0.0
                    q = max(1e-6, min(1.0 - 1e-6, p_i))
                    ll -= y * math.log(q) + (1.0 - y) * math.log(1.0 - q)
                    cnt += 1
            if ll / max(1, cnt) < best_pll:
                best_pll = ll / max(1, cnt)
                best_g = gamma
        bgammas[bkt] = best_g

    raw_ps: list[float] = []
    ys: list[float] = []
    for bw, it in zip(blend_wins, valid):
        k_spots = 2 if it["n_starters"] <= 7 else 3
        pp, _ = calibrated_place_and_qpl(bw, gamma=bgammas[field_size_bucket(it["n_starters"])], need_qpl=False)
        for p_i, plc in zip(pp, it["places"]):
            raw_ps.append(p_i)
            ys.append(1.0 if (plc is not None and int(plc) <= k_spots) else 0.0)
    bcal = fit_isotonic_calibration(raw_ps, ys, prior_m=10.0)

    return {
        "alpha": round(a, 4),
        "beta": round(b, 4),
        "blend_place_gammas": bgammas,
        "blend_place_cal": bcal,
    }


def apply_benter_blend_to_pred(
    pred: dict[str, Any],
    market_probs_by_no: dict[int, float],
    alpha: float,
    beta: float,
    blend_place_gammas: dict[str, float],
    blend_place_cal: Any,
) -> dict[str, Any]:
    """對純實力預測套用第二階段 Benter 後置融合，產出 p_blend_win / p_blend_place / blend_qpl_probs。"""
    rns = pred["runners"]
    if not rns or not market_probs_by_no:
        return {"has_blend": False, "runners": {}, "qpl_probs": {}}

    # 對同場有有效市場賠率嘅馬匹執行 Benter 融合（與 market_implied_probs 覆蓋範圍完全一致）
    m_list: list[float] = []
    mk_list: list[float] = []
    nos: list[int] = []
    for r in rns:
        no = r.get("horse_no")
        if no is None or int(no) not in market_probs_by_no:
            continue
        nos.append(int(no))
        m_list.append(float(r["p_win"]))
        mk_list.append(float(market_probs_by_no[int(no)]))
    if len(nos) < 3:
        return {"has_blend": False, "runners": {}, "qpl_probs": {}}
    msum = sum(m_list)
    if msum > 0:
        m_list = [x / msum for x in m_list]

    bw = benter_blend_win_probs(m_list, mk_list, alpha, beta)
    bkt = field_size_bucket(len(bw))
    bp, bqpl_idx = calibrated_place_and_qpl(
        bw,
        gamma=blend_place_gammas.get(bkt, 0.85),
        place_cal=blend_place_cal,
    )
    by_no = {
        nos[i]: {
            "p_blend_win": round(bw[i], 5),
            "p_blend_place": round(bp[i], 5),
            "fair_blend_win_odds": round(1.0 / max(1e-4, bw[i]), 2),
            "fair_blend_place_odds": round(1.0 / max(1e-4, bp[i]), 2),
        }
        for i in range(len(nos))
    }
    bqpl_by_no: dict[str, float] = {}
    for (i, j), pr in bqpl_idx.items():
        u, v = (nos[i], nos[j]) if nos[i] < nos[j] else (nos[j], nos[i])
        bqpl_by_no[f"{u},{v}"] = round(pr, 5)
    return {"has_blend": True, "runners": by_no, "qpl_probs": bqpl_by_no}
