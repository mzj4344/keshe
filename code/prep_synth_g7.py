# -*- coding: utf-8 -*-
"""G 任务辅助脚本 1/3：生成本组仿真数据（与 repo/code/main.py 同一套确定性生成器）

说明：
- 仓库没有把 data/ 提交进 git（.gitignore 忽略 *.npy），且 GitHub Release `data-v1`
  目前尚未上传真实 RML2016.10a 测试分片；本机可用的唯一测试集是板端包 board_pkg.tar.gz
  里的同结构仿真测试集（3300 条）。
- 为了让量化评估有一个「同分布（in-distribution）」的精度基线，这里按 main.py 里
  纯 numpy 的数据生成函数（原样摘录，仅去掉 MindSpore 模型类）复现同一份数据：
    python code/main.py --step data --per-block 120 --max-per-block 100 --seed 2026
  产出 train 15400 / val 3300 / test 3300，并校验 test 是否与板端包 3300 条逐元素一致。

用法（在仓库根目录运行）：
    python code/prep_synth_g7.py --out synth_data
"""
import argparse
import os
import pickle

import numpy as np

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
SNRS = list(range(-20, 20, 2))
L = 128          # 每样本采样点数，与 RML 一致
SPS = 8          # 每符号采样数


# ============================================================ 以下数据生成函数摘自 repo/code/main.py（numpy 部分）
def rrc_filter(sps, span=4, beta=0.35):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.zeros_like(t, dtype=np.float64)
    for i, ti in enumerate(t):
        if abs(ti) < 1e-8:
            h[i] = 1.0 - beta + 4 * beta / np.pi
        elif abs(abs(4 * beta * ti) - 1.0) < 1e-8:
            h[i] = beta / np.sqrt(2) * ((1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
                                        + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta)))
        else:
            h[i] = (np.sin(np.pi * ti * (1 - beta)) + 4 * beta * ti * np.cos(np.pi * ti * (1 + beta))) \
                   / (np.pi * ti * (1 - (4 * beta * ti) ** 2))
    return h / np.sqrt(np.sum(h ** 2))


FILT = rrc_filter(SPS)


def pulse_shape(sym):
    n, nsym = sym.shape
    up = np.zeros((n, nsym * SPS), dtype=np.complex128)
    up[:, ::SPS] = sym
    out = np.empty((n, up.shape[1] + FILT.size - 1), dtype=np.complex128)
    for i in range(n):
        out[i] = np.convolve(up[i], FILT, mode='full')
    start = (out.shape[1] - L) // 2
    return out[:, start:start + L]


def symbol_alphabet(mod, rng, nsym):
    if mod == 'BPSK':
        return rng.choice([-1.0, 1.0], size=nsym)
    if mod == 'QPSK':
        return (rng.choice([-1.0, 1.0], size=nsym) + 1j * rng.choice([-1.0, 1.0], size=nsym)) / np.sqrt(2)
    if mod == '8PSK':
        return np.exp(1j * 2 * np.pi * rng.integers(0, 8, nsym) / 8)
    if mod == 'PAM4':
        return rng.choice([-3.0, -1.0, 1.0, 3.0], size=nsym) / np.sqrt(5)
    if mod in ('QAM16', 'QAM64'):
        m = 4 if mod == 'QAM16' else 8
        norm = np.sqrt((2.0 / 3.0) * (m ** 2 - 1))
        i = rng.integers(0, m, nsym) * 2 - (m - 1)
        q = rng.integers(0, m, nsym) * 2 - (m - 1)
        return (i + 1j * q) / norm
    raise ValueError(mod)


def gen_digital(mod, n, rng):
    nsym = L // SPS
    return pulse_shape(symbol_alphabet(mod, rng, (n, nsym)))


def gen_cpfsk(n, rng, h=0.5):
    nsym = L // SPS
    bits = rng.choice([-1.0, 1.0], size=(n, nsym))
    freq = np.repeat(bits, SPS, axis=1) / SPS
    phase = 2 * np.pi * h * np.cumsum(freq, axis=1)
    return np.exp(1j * phase)


def gen_gfsk(n, rng, h=0.5, bt=0.3):
    nsym = L // SPS
    bits = rng.choice([-1.0, 1.0], size=(n, nsym))
    freq = np.repeat(bits, SPS, axis=1) / SPS
    sigma = max(1.0, np.sqrt(2 * np.log(2)) / (2 * np.pi * bt) * SPS)
    k = int(4 * sigma) | 1
    g = np.exp(-0.5 * ((np.arange(k) - k // 2) / sigma) ** 2)
    g /= g.sum()
    sm = np.empty_like(freq)
    for i in range(n):
        sm[i] = np.convolve(freq[i], g, mode='same')
    phase = 2 * np.pi * h * np.cumsum(sm, axis=1)
    return np.exp(1j * phase)


def gen_am_dsb(n, rng):
    t = np.arange(L) / L
    m = np.zeros((n, L))
    for _ in range(3):
        f = rng.uniform(0.02, 0.08, size=(n, 1))
        p = rng.uniform(0, 2 * np.pi, size=(n, 1))
        a = rng.uniform(0.2, 0.7, size=(n, 1))
        m += a * np.cos(2 * np.pi * f * t[None, :] + p)
    return 1.0 + 0.6 * m + 0j


def _hilbert(x):
    n = x.shape[-1]
    X = np.fft.fft(x, axis=-1)
    h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0:
        h[n // 2] = 1
        h[1:n // 2] = 2
    else:
        h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h, axis=-1)


def gen_am_ssb(n, rng):
    t = np.arange(L) / L
    m = np.zeros((n, L))
    for _ in range(3):
        f = rng.uniform(0.02, 0.08, size=(n, 1))
        p = rng.uniform(0, 2 * np.pi, size=(n, 1))
        a = rng.uniform(0.2, 0.7, size=(n, 1))
        m += a * np.cos(2 * np.pi * f * t[None, :] + p)
    mh = np.imag(_hilbert(m))
    return m + 1j * mh


def gen_wbfm(n, rng, k=4.0):
    step = rng.normal(0, 1, size=(n, L))
    m = np.cumsum(step, axis=1)
    m = m - np.mean(m, axis=1, keepdims=True)
    m /= (np.max(np.abs(m), axis=1, keepdims=True) + 1e-9)
    phase = 2 * np.pi * k * np.cumsum(m, axis=1) / L
    return np.exp(1j * phase)


def gen_block(mod, n, rng):
    if mod in ('BPSK', 'QPSK', '8PSK', 'PAM4', 'QAM16', 'QAM64'):
        x = gen_digital(mod, n, rng)
    elif mod == 'CPFSK':
        x = gen_cpfsk(n, rng)
    elif mod == 'GFSK':
        x = gen_gfsk(n, rng)
    elif mod == 'AM-DSB':
        x = gen_am_dsb(n, rng)
    elif mod == 'AM-SSB':
        x = gen_am_ssb(n, rng)
    elif mod == 'WBFM':
        x = gen_wbfm(n, rng)
    else:
        raise ValueError(mod)
    t = np.arange(L)
    f0 = rng.uniform(-0.05, 0.05, size=(n, 1))
    phi = rng.uniform(0, 2 * np.pi, size=(n, 1))
    s = x * np.exp(1j * (2 * np.pi * f0 * t[None, :] + phi))
    s = s * rng.uniform(0.5, 2.0, size=(n, 1))
    return s.astype(np.complex128)


def add_noise(s, snr_db, rng):
    p = np.mean(np.abs(s) ** 2, axis=1, keepdims=True)
    sigma = np.sqrt(p / (10 ** (snr_db / 10.0)) / 2.0)
    noise = (rng.normal(0, 1, s.shape) + 1j * rng.normal(0, 1, s.shape)) * sigma
    return s + noise


def gen_synth_dataset(out_pkl, per_block, seed):
    rng = np.random.default_rng(seed)
    if os.path.dirname(out_pkl):
        os.makedirs(os.path.dirname(out_pkl), exist_ok=True)
    data = {}
    for mod in MODS:
        for snr in SNRS:
            s = gen_block(mod, per_block, rng)
            s = add_noise(s, snr, rng)
            data[(mod, snr)] = np.stack([s.real, s.imag], axis=1).astype(np.complex64)
        print('[ok] %-7s 完成' % mod, flush=True)
    with open(out_pkl, 'wb') as f:
        pickle.dump(data, f, protocol=4)
    print('已写出 %s：%d 键，样本 %d' % (out_pkl, len(data), per_block * len(MODS) * len(SNRS)))


def to_iq(arr):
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
    mods = sorted({k[0] for k in raw})
    snrs = sorted({k[1] for k in raw})
    print('调制 %d 种：%s' % (len(mods), mods))

    acc = {'train': ([], [], []), 'val': ([], [], []), 'test': ([], [], [])}
    for m_idx, m in enumerate(mods):
        for s in snrs:
            blk = to_iq(raw[(m, s)])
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

    meta = {'mods': mods, 'snrs': snrs, 'counts': {}}
    for name in ['train', 'val', 'test']:
        x = np.concatenate(acc[name][0], axis=0)
        y = np.concatenate(acc[name][1], axis=0)
        s = np.concatenate(acc[name][2], axis=0)
        np.save(os.path.join(out_dir, 'X_%s.npy' % name), x)
        np.save(os.path.join(out_dir, 'Y_%s.npy' % name), y)
        np.save(os.path.join(out_dir, 'S_%s.npy' % name), s)
        meta['counts'][name] = int(x.shape[0])
        print('%-5s X %s' % (name, x.shape))
    import json
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='synth_data')
    ap.add_argument('--per-block', type=int, default=120)
    ap.add_argument('--max-per-block', type=int, default=100)
    ap.add_argument('--n-train', type=int, default=700)
    ap.add_argument('--n-val', type=int, default=150)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--board-test', default='', help='板端包测试集目录，用来核对复现是否一致')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    pkl = os.path.join(args.out, 'RML2016.10a_synth.pkl')
    if not os.path.exists(pkl):
        gen_synth_dataset(pkl, args.per_block, args.seed)
    prepare(pkl, args.out, args.n_train, args.n_val, args.max_per_block)

    if args.board_test:
        bt = args.board_test
        xb = np.load(os.path.join(bt, 'X_test.npy'))
        yb = np.load(os.path.join(bt, 'Y_test.npy'))
        sb = np.load(os.path.join(bt, 'S_test.npy'))
        xr = np.load(os.path.join(args.out, 'X_test.npy'))
        yr = np.load(os.path.join(args.out, 'Y_test.npy'))
        sr = np.load(os.path.join(args.out, 'S_test.npy'))
        print('--- 与板端包测试集核对 ---')
        print('shape', xr.shape, xb.shape, '| Y equal', bool((yr == yb).all()),
              '| S equal', bool((sr == sb).all()),
              '| X max abs diff', float(np.abs(xr - xb).max()))


if __name__ == '__main__':
    main()
