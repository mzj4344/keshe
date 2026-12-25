"""传统 SVM 基线对照实验（负责人：E）。

在原始 RadioML2016.10a 数据上，按队友 B 的 prepare_data.py 完全一致的切分方式
（700/150/150 顺序、无 shuffle、逐样本功率归一化）训练 RBF-SVM，输出整体准确率
与分 SNR 准确率，用于与深度学习模型（cnn_b）同口径对照。

设计目标：不依赖队友分发的 npy 训练分片，直接从原始 pkl 自产 train/test，
保证 SVM 与 CNN 在同一 test 集（33000 条）上评估，数字才可比。

与 CNN 训练对齐的关键约定：
  1. 切分：内联复刻队友 prepare_data.py 的 split_block（每 (调制,SNR) 块按 700/150/150
     顺序取前 700 / 700~850 / 850~1000，无 shuffle）。
  2. 归一化：逐样本功率归一化（I/Q 均方功率 -> 1）。
  3. 类别顺序：sorted(键) 得到的 11 类，与 CNN 输出顺序一致。
  4. 特征：原始 IQ 两路展开为 256 维向量。
  5. RBF-SVM 训练复杂度约 O(n^2)~O(n^3)，训练集采用固定种子的分层子采样（默认 6000 条），
     测试集使用与 CNN 完全相同的全部 33000 条。

用法:
  python code/svm_baseline.py --pkl RML2016.10a_dict.pkl
  python code/svm_baseline.py --pkl <pkl> --max-train 8000 --C 10.0

  # 若队友 B 已切好 npy，也可直接读（优先级高于 pkl）：
  python code/svm_baseline.py --data data
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "docs" / "实验结果"
RAW = ROOT / "docs" / "实验结果" / "raw"


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def summarize(y_true, y_pred, snr, mods, snrs):
    """整体/分SNR/分类别准确率 + 混淆矩阵（纯 numpy，不依赖 torch）。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    snr = np.asarray(snr)
    acc = float((y_true == y_pred).mean())
    per_snr = {}
    for s in snrs:
        m = snr == s
        if m.any():
            per_snr[int(s)] = float((y_true[m] == y_pred[m]).mean())
    per_class = {}
    for i, mname in enumerate(mods):
        k = y_true == i
        if k.any():
            per_class[mname] = float((y_pred[k] == i).mean())
    cm = np.zeros((len(mods), len(mods)), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return {
        "overall_acc": acc,
        "per_snr_acc": per_snr,
        "per_class_acc": per_class,
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
        "chance_level": float(1.0 / len(mods)),
    }


def power_normalize(x):
    """逐样本功率归一化：I/Q 均方功率 -> 1，与队友 CNN 训练口径一致。"""
    x = x.astype(np.float32)
    p = np.mean(np.square(x), axis=(1, 2), keepdims=True) + 1e-12
    return (x / np.sqrt(p)).astype(np.float32)


def to_iq(arr):
    """与队友 prepare_data.py 的 to_iq 一致：直接取 real 并转 float32。"""
    return np.ascontiguousarray(arr.real, dtype=np.float32)


def split_block(blk, n_train, n_val):
    """与队友 prepare_data.py 的 split_block 完全一致（700/150/150 顺序切分）。"""
    n = blk.shape[0]
    if n <= n_train + n_val:
        n1 = max(1, int(n * 0.7))
        n2 = max(n1 + 1, int(n * 0.85))
    else:
        n1, n2 = n_train, n_train + n_val
    return blk[:n1], blk[n1:n2], blk[n2:]


def prepare_from_pkl(pkl_path, n_train=700, n_val=150):
    """从原始 pkl 按队友口径切分，返回 (X_tr,y_tr,s_tr, X_te,y_te,s_te, mods, snrs)。"""
    with open(pkl_path, "rb") as f:
        raw = pickle.load(f, encoding="latin1")
    if not all(isinstance(k, tuple) for k in raw.keys()):
        raise ValueError("不支持的 pkl 键结构，期望 (调制,SNR) 元组键")
    mods = sorted({k[0] for k in raw})
    snrs = sorted({k[1] for k in raw})

    acc = {"train": ([], [], []), "test": ([], [], [])}
    for m_idx, m in enumerate(mods):
        for s in snrs:
            blk = power_normalize(to_iq(raw[(m, s)]))
            tr, va, te = split_block(blk, n_train, n_val)
            acc["train"][0].append(tr)
            acc["train"][1].append(np.full(tr.shape[0], m_idx, dtype=np.int64))
            acc["train"][2].append(np.full(tr.shape[0], s, dtype=np.int16))
            acc["test"][0].append(te)
            acc["test"][1].append(np.full(te.shape[0], m_idx, dtype=np.int64))
            acc["test"][2].append(np.full(te.shape[0], s, dtype=np.int16))

    X_tr = np.concatenate(acc["train"][0], axis=0)
    y_tr = np.concatenate(acc["train"][1], axis=0)
    s_tr = np.concatenate(acc["train"][2], axis=0)
    X_te = np.concatenate(acc["test"][0], axis=0)
    y_te = np.concatenate(acc["test"][1], axis=0)
    s_te = np.concatenate(acc["test"][2], axis=0)
    return X_tr, y_tr, s_tr, X_te, y_te, s_te, mods, snrs


def load_teammate_split(data_dir):
    """读队友 B 已切好的 npy + meta.json（若可用）。"""
    data_dir = Path(data_dir)
    need = ["X_train.npy", "Y_train.npy", "S_train.npy",
            "X_test.npy", "Y_test.npy", "S_test.npy", "meta.json"]
    if all((data_dir / f).exists() for f in need):
        X_tr = np.load(data_dir / "X_train.npy").astype(np.float32)
        y_tr = np.load(data_dir / "Y_train.npy").astype(np.int64)
        s_tr = np.load(data_dir / "S_train.npy").astype(np.int16)
        X_te = np.load(data_dir / "X_test.npy").astype(np.float32)
        y_te = np.load(data_dir / "Y_test.npy").astype(np.int64)
        s_te = np.load(data_dir / "S_test.npy").astype(np.int16)
        meta = json.load(open(data_dir / "meta.json", encoding="utf-8"))
        mods = list(meta["mods"])
        snrs = [int(s) for s in meta["snrs"]]
        # 队友切分已归一化；这里不重复归一化，仅 reshape
        return X_tr, y_tr, s_tr, X_te, y_te, s_te, mods, snrs, True
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="RML2016.10a_dict.pkl",
                    help="原始 RML2016.10a_dict.pkl 路径（无队友 npy 时用）")
    ap.add_argument("--data", default="", help="队友 B 已切好的目录（可选，优先级高于 pkl）")
    ap.add_argument("--max-train", type=int, default=6000)
    ap.add_argument("--C", type=float, default=5.0)
    ap.add_argument("--gamma", default="scale")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    # 优先读队友切好的 npy；否则从原始 pkl 自产
    pre_normed = False
    if args.data:
        got = load_teammate_split(args.data)
        if got is not None:
            X_tr, y_tr, s_tr, X_te, y_te, s_te, mods, snrs, pre_normed = got
            print("[SVM] 使用队友已切分数据：%s" % args.data, flush=True)
        else:
            print("[SVM] %s 缺少完整切分文件，回退到原始 pkl" % args.data, flush=True)
    if "X_tr" not in dir():
        pkl = Path(args.pkl)
        if not pkl.exists():
            raise FileNotFoundError(
                "找不到数据：既没有队友切好的 npy，也没有原始 pkl（%s）。"
                "请下载 RadioML2016.10a_dict.pkl 并用 --pkl 指定。" % pkl)
        X_tr, y_tr, s_tr, X_te, y_te, s_te, mods, snrs = prepare_from_pkl(pkl)
        print("[SVM] 从原始 pkl 切分：%s" % pkl, flush=True)

    if not pre_normed:
        X_tr = power_normalize(X_tr)
        X_te = power_normalize(X_te)
    Xn_tr = X_tr.reshape(len(X_tr), -1)
    Xn_te = X_te.reshape(len(X_te), -1)

    tr_idx = np.arange(len(y_tr))
    if len(tr_idx) > args.max_train:
        strat = y_tr * 1000 + (s_tr - s_tr.min())
        tr_idx, _ = train_test_split(tr_idx, train_size=args.max_train,
                                     random_state=args.seed, stratify=strat)

    print("[SVM] train=%d test=%d C=%s gamma=%s" % (len(tr_idx), len(Xn_te), args.C, args.gamma), flush=True)
    clf = make_pipeline(StandardScaler(),
                        SVC(C=args.C, gamma=args.gamma, kernel="rbf", cache_size=1000))
    t0 = time.perf_counter()
    clf.fit(Xn_tr[tr_idx], y_tr[tr_idx])
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = clf.predict(Xn_te)
    infer_time = time.perf_counter() - t0

    summary = summarize(y_te, pred, s_te, mods, snrs)
    perf = {
        "model": "SVM(RBF)",
        "C": args.C,
        "gamma": args.gamma,
        "n_train": int(len(tr_idx)),
        "n_test": int(len(y_te)),
        "feature_dim": int(Xn_tr.shape[1]),
        "normalization": "power",
        "train_time_s": round(train_time, 2),
        "infer_time_s": round(infer_time, 3),
        "infer_ms_per_sample": round(infer_time / len(y_te) * 1000, 4),
        **summary,
        "source": "pkl_700_150_150",
    }
    save_json(perf, OUT / "svm_baseline_metrics.json")
    np.savez_compressed(RAW / "svm_preds.npz", y_true=y_te, y_pred=pred, snr=s_te)

    hi = [v for k, v in summary["per_snr_acc"].items() if int(k) >= 8]
    lo = [v for k, v in summary["per_snr_acc"].items() if int(k) <= 0]
    rows = [{"模型": "SVM(RBF)", "特征": "原始IQ展开256维", "整体准确率": round(summary["overall_acc"], 4),
             "高SNR准确率(>=8dB)": round(float(np.mean(hi)), 4), "低SNR准确率(<=0dB)": round(float(np.mean(lo)), 4),
             "训练样本数": int(len(tr_idx)), "测试样本数": int(len(y_te)),
             "训练耗时s": round(train_time, 2), "单样本推理ms": round(infer_time / len(y_te) * 1000, 4)}]
    pd.DataFrame(rows).to_csv(OUT / "SVM基线准确率汇总表.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"调制类别": m, "准确率": round(a, 4)} for m, a in summary["per_class_acc"].items()]).to_csv(
        OUT / "SVM基线_分类别准确率.csv", index=False, encoding="utf-8-sig")
    rows2 = [{"SNR_dB": s, "SVM准确率": round(a, 4)} for s, a in summary["per_snr_acc"].items()]
    pd.DataFrame(rows2).to_csv(OUT / "SVM基线_分SNR准确率.csv", index=False, encoding="utf-8-sig")
    print("[SVM] overall_acc=%.4f train=%.1fs infer=%.2fs" % (summary["overall_acc"], train_time, infer_time))
    print("per_snr:", {k: round(v, 3) for k, v in summary["per_snr_acc"].items()})


if __name__ == "__main__":
    main()
