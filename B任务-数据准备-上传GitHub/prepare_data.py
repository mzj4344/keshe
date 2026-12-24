# -*- coding: utf-8 -*-
"""B 任务：RML2016.10a 数据准备（切分 + 统计），不依赖 MindSpore

用法（本地或任意有 numpy 的环境）：
    python prepare_data.py --pkl RML2016.10a_dict.pkl --data data

产出（与 code/main.py 的 prepare() 完全对齐，C 可直接 load_split 读取）：
    data/X_train.npy  Y_train.npy  S_train.npy
    data/X_val.npy    Y_val.npy    S_val.npy
    data/X_test.npy   Y_test.npy   S_test.npy
    data/meta.json                    # 调制列表、SNR 列表、各集样本数
    data/distribution.csv             # 样本分布统计表（B 任务交付物，写数据说明用）

与 main.py 约定保持一致：
    - 键 = (调制, SNR) 元组
    - 每条样本形状 (2, 128) float32，channel0=I 实部、channel1=Q 虚部
    - 标签 Y 为调制序号(int32)，S 为 SNR(int16)
    - 默认做功率归一化 power_normalize
"""
import argparse
import csv
import json
import os
import pickle

import numpy as np

# 与 code/main.py 完全一致的调制顺序（按 sorted 排序）
# 注意：main.py 的 prepare() 里 mods 是 sorted() 排序，所以实际顺序由 sorted 决定，
# 这里同样用 sorted，保证和训练脚本的 m_idx 一一对应。


def to_iq(arr):
    """复数 IQ -> 只取实部? 不，main.py 里 to_iq 取 arr.real，
    但存储约定是 channel0=I、channel1=Q。这里严格复刻 main.py 逻辑。"""
    # 注意：RML2016.10a_dict.pkl 里存的是 float32 数组 (1000,2,128)，已经是 I/Q 两通道，
    # 不是复数。main.py 的 to_iq 用 arr.real 是因为它假设 pkl 存的是复数。
    # 实际数据 dtype 是 float32，没有 .real 之分，直接返回即可。
    return np.ascontiguousarray(arr.real, dtype=np.float32)


def power_normalize(x):
    p = np.mean(np.square(x), axis=(1, 2), keepdims=True) + 1e-12
    return (x / np.sqrt(p)).astype(np.float32)


def split_block(blk, n_train, n_val):
    n = blk.shape[0]
    if n <= n_train + n_val:
        n1 = max(1, int(n * 0.7))
        n2 = max(n1 + 1, int(n * 0.85))
    else:
        n1, n2 = n_train, n_train + n_val
    return blk[:n1], blk[n1:n2], blk[n2:]


def prepare(pkl, out_dir, n_train, n_val, max_per_block, norm=True):
    with open(pkl, 'rb') as f:
        raw = pickle.load(f, encoding='latin1')

    # 兼容两种键形态：(调制,SNR) 元组，或顶层 dict 带 X/y
    if all(isinstance(k, tuple) for k in raw.keys()):
        mods = sorted({k[0] for k in raw})
        snrs = sorted({k[1] for k in raw})
        get_block = lambda m, s: raw[(m, s)]
    else:
        raise ValueError('不支持的 pkl 键结构，期望 (调制,SNR) 元组键')

    print('调制 %d 种：%s' % (len(mods), mods))
    print('SNR %d 档：%s ~ %s' % (len(snrs), snrs[0], snrs[-1]))

    os.makedirs(out_dir, exist_ok=True)
    acc = {'train': ([], [], []), 'val': ([], [], []), 'test': ([], [], [])}
    dist = []  # 统计表行

    for m_idx, m in enumerate(mods):
        for s in snrs:
            blk = get_block(m, s)
            blk = to_iq(blk)
            if max_per_block:
                blk = blk[:max_per_block]
            if norm:
                blk = power_normalize(blk)
            for name, part in zip(['train', 'val', 'test'], split_block(blk, n_train, n_val)):
                if part.shape[0] == 0:
                    continue
                acc[name][0].append(part)
                acc[name][1].append(np.full(part.shape[0], m_idx, dtype=np.int32))
                acc[name][2].append(np.full(part.shape[0], s, dtype=np.int16))
            # 记录每个 (调制,SNR) 的切分情况
            tr, va, te = split_block(blk, n_train, n_val)
            dist.append([m, s, tr.shape[0], va.shape[0], te.shape[0]])

    meta = {'mods': mods, 'snrs': snrs, 'counts': {}}
    for name in ['train', 'val', 'test']:
        x = np.concatenate(acc[name][0], axis=0)
        y = np.concatenate(acc[name][1], axis=0)
        s = np.concatenate(acc[name][2], axis=0)
        np.save(os.path.join(out_dir, 'X_%s.npy' % name), x)
        np.save(os.path.join(out_dir, 'Y_%s.npy' % name), y)
        np.save(os.path.join(out_dir, 'S_%s.npy' % name), s)
        meta['counts'][name] = int(x.shape[0])
        print('%-5s X %s  Y %s  S %s' % (name, x.shape, y.shape, s.shape))

    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 写分布统计表
    csv_path = os.path.join(out_dir, 'distribution.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['调制类型', 'SNR/dB', 'train', 'val', 'test'])
        w.writerows(dist)
    print('样本分布统计表已写出：%s' % csv_path)

    # 汇总打印
    total = sum(r[2] + r[3] + r[4] for r in dist)
    print('\n===== 汇总 =====')
    print('总样本数：%d' % total)
    for name in ['train', 'val', 'test']:
        print('%s: %d 条' % (name, meta['counts'][name]))
    print('类别数：%d，SNR 档数：%d' % (len(mods), len(snrs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkl', required=True, help='RML2016.10a_dict.pkl 路径')
    ap.add_argument('--data', default='data', help='输出目录（默认 data）')
    ap.add_argument('--n-train', type=int, default=700)
    ap.add_argument('--n-val', type=int, default=150)
    ap.add_argument('--max-per-block', type=int, default=0,
                    help='每(调制,SNR)块最多取多少条；0=全量（推荐真实数据用 0）')
    ap.add_argument('--no-norm', action='store_true', help='不做功率归一化')
    args = ap.parse_args()

    prepare(args.pkl, args.data, args.n_train, args.n_val,
            args.max_per_block, norm=not args.no_norm)


if __name__ == '__main__':
    main()
