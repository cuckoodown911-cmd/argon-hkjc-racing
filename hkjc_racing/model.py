"""多馬競爭純實力模型：Plackett-Luce（Top-3 條件邏輯回歸）＋ 經校準嘅位置／位置Q 轉換。

設計原則：
1. 100% 純 Python 標準庫，無任何第三方數值套件依賴。
2. 訓練目標為 Top-3 Plackett-Luce 負對數似然＋L2 正則化（嚴格凸優化，Newton-Raphson 精確收斂至全域最優）。
3. 位置（Place）與位置Q（QPL）唔用傳統 Harville（避免高估冷門位置率），而係用 Discounted-Harville（Stern / Lo & Bacon-Shone 冪次折扣 γ），
   並由未見驗證賽事校準溫度 τ 同 γ，同時嚴格執行香港馬會「≤7 匹只派頭二名、≥8 匹派頭三名」規則。
4. 本模組絕不接觸任何賠率／彩池／派彩欄位。
"""

from __future__ import annotations

import json
import math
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


def _solve_linear_system(A: list[list[float]], b: list[float]) -> list[float]:
    """高斯消去法（部分主元）求解 d×d 線性方程 Ax = b（d ≈ 33）。"""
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


def calibrated_place_and_qpl(
    win_probs: list[float],
    gamma: float = 0.85,
) -> tuple[list[float], dict[tuple[int, int], float]]:
    """由獨贏勝率計算經冪次折扣 γ 校準嘅位置率及所有馬匹組合嘅位置Q（QPL）率。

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

    # 折扣後條件權重 q_i = p_i ** gamma
    g = max(0.35, min(1.5, float(gamma)))
    q = [x**g for x in p]
    q_sum = sum(q)

    # 預先計算第一名係 a、第二名係 b 嘅機率 P(1=a, 2=b)
    p2: list[list[float]] = [[0.0] * n for _ in range(n)]
    for a in range(n):
        rem_a = q_sum - q[a]
        if rem_a <= 0:
            continue
        pa = p[a]
        for b in range(n):
            if b != a:
                p2[a][b] = pa * (q[b] / rem_a)

    place_spots = 2 if n <= 7 else 3
    place_probs = [0.0] * n
    qpl_probs: dict[tuple[int, int], float] = {}

    if place_spots == 2:
        for i in range(n):
            place_probs[i] = p[i] + sum(p2[a][i] for a in range(n) if a != i)
        for i in range(n):
            for j in range(i + 1, n):
                qpl_probs[(i, j)] = p2[i][j] + p2[j][i]
        return place_probs, qpl_probs

    # K = 3：枚舉 (a, b, c) 精確累積位置與位置Q 機率（n<=14 時僅 ~2184 次運算）
    for a in range(n):
        qa = q[a]
        for b in range(n):
            if b == a:
                continue
            p_ab = p2[a][b]
            if p_ab <= 0:
                continue
            rem_ab = q_sum - qa - q[b]
            if rem_ab <= 0:
                continue
            for c in range(n):
                if c == a or c == b:
                    continue
                prob = p_ab * (q[c] / rem_ab)
                place_probs[a] += prob
                place_probs[b] += prob
                place_probs[c] += prob
                # 三對無序組合
                for u, v in ((a, b), (a, c), (b, c)):
                    key = (u, v) if u < v else (v, u)
                    qpl_probs[key] = qpl_probs.get(key, 0.0) + prob

    return place_probs, qpl_probs


class PlackettLuceModel:
    """Top-3 Plackett-Luce 條件邏輯回歸模型＋溫度／位置冪次校準。"""

    def __init__(
        self,
        feature_names: tuple[str, ...] = FEATURE_NAMES,
        l2: float = 25.0,
        top_k: int = 3,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.l2 = float(l2)
        self.top_k = int(top_k)
        self.weights: list[float] = [0.0] * len(self.feature_names)
        self.scales: list[float] = [1.0] * len(self.feature_names)
        self.temperature: float = 1.0
        self.place_gamma: float = 0.85
        self.train_races: int = 0

    def _standardize_races(
        self,
        races: list[dict[str, Any]],
        fit_scales: bool = False,
    ) -> list[tuple[list[list[float]], list[int]]]:
        """抽出 (X_scaled, ordered_winner_indices)。"""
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
            # 按名次排序取頭 top_k（跳過冇名次嘅退賽／拉停馬）
            ranked = sorted(
                [(int(rn["place"]), i) for i, rn in enumerate(rns) if rn.get("place") is not None and int(rn["place"]) >= 1],
                key=lambda t: t[0],
            )
            if not ranked:
                continue
            order = [i for _, i in ranked[: min(self.top_k, len(rns) - 1)]]
            out.append((X, order))
        return out

    def _loss_grad_hess(
        self,
        data: list[tuple[list[list[float]], list[int]]],
        w: list[float],
        need_hess: bool = True,
    ) -> tuple[float, list[float], list[list[float]] | None]:
        d = len(w)
        loss = 0.5 * self.l2 * sum(wj * wj for wj in w)
        grad = [self.l2 * wj for wj in w]
        hess = [[(self.l2 if i == j else 0.0) for j in range(d)] for i in range(d)] if need_hess else None

        for X, order in data:
            n = len(X)
            scores = [sum(w[j] * X[i][j] for j in range(d)) for i in range(n)]
            alive = list(range(n))
            for k, win_idx in enumerate(order):
                if len(alive) < 2 or win_idx not in alive:
                    break
                # 階段權重：頭馬 1.0、第二名 0.65、第三名 0.40（兼顧獨贏與三甲）
                stage_w = (1.0, 0.65, 0.40)[k] if k < 3 else 0.25
                sub_scores = [scores[i] for i in alive]
                m = max(sub_scores)
                exps = [math.exp(max(-40.0, min(40.0, s - m))) for s in sub_scores]
                tot = sum(exps)
                probs = [e / tot for e in exps]

                win_pos = alive.index(win_idx)
                loss -= stage_w * (sub_scores[win_pos] - m - math.log(tot))

                # 期望特徵向量 mu = sum_i p_i x_i
                mu = [0.0] * d
                for idx_a, pr in zip(alive, probs):
                    xi = X[idx_a]
                    for j in range(d):
                        mu[j] += pr * xi[j]
                xw = X[win_idx]
                for j in range(d):
                    grad[j] += stage_w * (mu[j] - xw[j])

                if hess is not None:
                    for idx_a, pr in zip(alive, probs):
                        xi = X[idx_a]
                        diff = [xi[j] - mu[j] for j in range(d)]
                        wpr = stage_w * pr
                        for j in range(d):
                            dj = wpr * diff[j]
                            if dj == 0.0:
                                continue
                            hj = hess[j]
                            for l in range(j, d):
                                hj[l] += dj * diff[l]
                alive.remove(win_idx)

        if hess is not None:
            for j in range(d):
                for l in range(j + 1, d):
                    hess[l][j] = hess[j][l]
        return loss, grad, hess

    def fit(self, train_races: list[dict[str, Any]], max_iter: int = 25, tol: float = 1e-6) -> dict[str, Any]:
        """以阻尼 Newton-Raphson 擬合 Top-3 Plackett-Luce 模型。"""
        data = self._standardize_races(train_races, fit_scales=True)
        self.train_races = len(data)
        d = len(self.feature_names)
        w = [0.0] * d
        if not data:
            self.weights = w
            return {"races": 0, "iters": 0}

        loss, grad, hess = self._loss_grad_hess(data, w, need_hess=True)
        iters = 0
        for it in range(1, max_iter + 1):
            iters = it
            gnorm = math.sqrt(sum(g * g for g in grad))
            if gnorm < tol:
                break
            assert hess is not None
            step = _solve_linear_system(hess, [-g for g in grad])
            directional = sum(grad[j] * step[j] for j in range(d))
            if directional >= 0:
                # 安全退化至負梯度方向
                step = [-g / max(1.0, gnorm) for g in grad]
                directional = -gnorm
            alpha = 1.0
            accepted = False
            for _ in range(12):
                cand = [w[j] + alpha * step[j] for j in range(d)]
                cand_loss, _, _ = self._loss_grad_hess(data, cand, need_hess=False)
                if cand_loss <= loss + 1e-4 * alpha * directional:
                    w = cand
                    loss, grad, hess = self._loss_grad_hess(data, w, need_hess=True)
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted or alpha * math.sqrt(sum(s * s for s in step)) < 1e-7:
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

    def calibrate(self, val_races: list[dict[str, Any]]) -> dict[str, float]:
        """於未見驗證集上格點校準溫度 τ（獨贏 LogLoss 最小）及位置冪次 γ（位置 LogLoss 最小）。"""
        if not val_races:
            return {"temperature": self.temperature, "place_gamma": self.place_gamma}

        scored = []
        for rc in val_races:
            rns = rc["runners"]
            if len(rns) < 3:
                continue
            win_idxs = [i for i, rn in enumerate(rns) if rn.get("place") == 1]
            if not win_idxs:
                continue
            scored.append((self.raw_scores(rc), rns, win_idxs, 2 if len(rns) <= 7 else 3))

        if not scored:
            return {"temperature": self.temperature, "place_gamma": self.place_gamma}

        best_t, best_wll = 1.0, 1e9
        for ti in range(5, 31):  # 0.50 .. 3.00
            tau = ti / 10.0
            ll = 0.0
            cnt = 0
            for sc, _, win_idxs, _ in scored:
                probs = _softmax([s / tau for s in sc])
                for wi in win_idxs:
                    ll -= math.log(max(1e-9, probs[wi]))
                    cnt += 1
            if ll / max(1, cnt) < best_wll:
                best_wll = ll / max(1, cnt)
                best_t = tau
        self.temperature = best_t

        best_g, best_pll = 0.85, 1e9
        for gi in range(50, 135, 5):  # 0.50 .. 1.30
            gamma = gi / 100.0
            ll = 0.0
            cnt = 0
            for sc, rns, _, k_spots in scored:
                wprobs = _softmax([s / best_t for s in sc])
                pprobs, _ = calibrated_place_and_qpl(wprobs, gamma=gamma)
                for i, rn in enumerate(rns):
                    plc = rn.get("place")
                    y = 1.0 if (plc is not None and int(plc) <= k_spots) else 0.0
                    p = max(1e-6, min(1.0 - 1e-6, pprobs[i]))
                    ll -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
                    cnt += 1
            if ll / max(1, cnt) < best_pll:
                best_pll = ll / max(1, cnt)
                best_g = gamma
        self.place_gamma = best_g
        return {"temperature": best_t, "place_gamma": best_g}

    def predict_race(self, race_feat: dict[str, Any]) -> dict[str, Any]:
        """輸出純實力獨贏率、經校準位置率與所有組合嘅位置Q 率（絕不涉及賠率）。"""
        sc = self.raw_scores(race_feat)
        wprobs = _softmax([s / max(0.2, self.temperature) for s in sc])
        pprobs, qpl = calibrated_place_and_qpl(wprobs, gamma=self.place_gamma)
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
                    "trainer": rn["trainer"],
                    "rating": rn.get("rating"),
                    "n_prior_runs": rn["n_prior_runs"],
                    "run_style": rn["run_style"],
                    "layoff_days": rn["layoff_days"],
                    "vet_notes": rn["vet_notes"],
                    "features": rn["features"],
                    "ability_score": round(sc[i], 4),
                    "p_win": round(wprobs[i], 5),
                    "p_place": round(pprobs[i], 5),
                    "fair_win_odds": round(1.0 / max(1e-4, wprobs[i]), 2),
                    "fair_place_odds": round(1.0 / max(1e-4, pprobs[i]), 2),
                }
            )
        # 依馬號轉換 QPL 鍵 "a,b"（由細到大）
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
            "feature_names": list(self.feature_names),
            "l2": self.l2,
            "top_k": self.top_k,
            "weights": self.weights,
            "scales": self.scales,
            "temperature": self.temperature,
            "place_gamma": self.place_gamma,
            "train_races": self.train_races,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlackettLuceModel":
        m = cls(tuple(d["feature_names"]), l2=d["l2"], top_k=d.get("top_k", 3))
        m.weights = [float(x) for x in d["weights"]]
        m.scales = [float(x) for x in d["scales"]]
        m.temperature = float(d.get("temperature", 1.0))
        m.place_gamma = float(d.get("place_gamma", 0.85))
        m.train_races = int(d.get("train_races", 0))
        return m

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PlackettLuceModel":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
