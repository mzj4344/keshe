# -*- coding: utf-8 -*-
"""F(6) 消融对照实验脚本：网络结构 + 输入长度 + 特征/配方单变量消融

基于仓库 MindSpore 2.7 训练框架（与 code/train_c3.py 和 code/main.py 口径对齐），
支持在真实 RML2016.10a 切分数据（data/）或同结构仿真数据上复现全套对照实验。

实验分组（锚点对照组为 A4_cnn_b: cnn_b, L=128, iq, BN=True, aug=1, ls=0.05）：
  A 组 - 网络结构对比（固定 L=128, iq, 同优化配方）:
    A1_mlp          : 无卷积全连接基线 Flatten -> Dense(256) -> Dense(11)
    A2_cnn_tiny     : 极小通道 16->16->32, MaxPool(1,4)x2, 无BN（显式pad，仅对照）
    A3_cnn_tiny_atc : 旧版轻量基线 24->24->24, MaxPool(1,2)x2, 无BN（ATC 可转）
    A4_cnn_b        : 主交付结构 32->32->64->64->64, BN, MaxPool(1,2)x3（锚点）
    A5_cnn_b_nobn   : 与 cnn_b 完全相同但去掉全部 BatchNorm2d（单变量消融 BN）
    A6_cnn_c        : 加宽结构 64->64->128->128->128, BN, MaxPool(1,2)x3（容量对照）

  B 组 - 输入长度对比（固定 cnn_b, iq, 同优化配方，居中裁剪后重新功率归一化）:
    B1_len32        : L=32  （4 个符号 @ sps=8）
    B2_len64        : L=64  （8 个符号 @ sps=8）
    B3_len96        : L=96  （12 个符号 @ sps=8）
    (L=128 直接复用锚点 A4_cnn_b)

  C 组 - 输入特征与训练配方单变量消融（固定 cnn_b, L=128）:
    C1_cnn_b_feat   : 4x128 物理特征 [I, Q, |r|, Δφ/π]（cnn_b_feat）
    C2_cnn_b_noaug  : 去掉数据增强（aug=0）
    C3_cnn_b_nols   : 去掉 Label Smoothing（ls=0.0）

用法（在仓库根目录执行）：
  # 1) 跑完整套消融（默认读 data/；真实数据到位后可直接用同一命令重跑）
  python3 code/ablation_f6.py --data data --out out/f6 --suite all --epochs 30 --seed 2026

  # 2) 只跑某一组或单个实验
  python3 code/ablation_f6.py --data data --out out/f6 --suite arch --epochs 30
  python3 code/ablation_f6.py --data data --out out/f6 --suite length --epochs 30
  python3 code/ablation_f6.py --data data --out out/f6 --suite recipe --epochs 30
  python3 code/ablation_f6.py --data data --out out/f6 --only A4_cnn_b,B1_len32

  # 3) 断点续跑（跳过已生成 metrics.json 的实验）
  python3 code/ablation_f6.py --data data --out out/f6 --suite all --skip-existing
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import mindspore as ms
from mindspore import nn, Tensor
from mindspore import dataset as ds

ms.set_context(mode=ms.GRAPH_MODE)

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
FULL_L = 128


# ============================================================ 网络定义（兼容可变输入长度 L）
def _conv_pool_width(length, n_pools=3, pool_k=2, valid_trim=2):
    """计算首层 Conv2d(valid, k_w=3) 后经过若干次 MaxPool2d(1, pool_k) 的宽度"""
    w = length - valid_trim
    for _ in range(n_pools):
        w = w // pool_k
    if w < 1:
        raise ValueError(f'输入长度 L={length} 过短，池化后宽度={w}')
    return w


class MlpNet(nn.Cell):
    """拉平全连接网络，无卷积对照（支持可变 L）"""

    def __init__(self, input_len=128, num_class=11, keep_prob=0.3, in_rows=2):
        super().__init__()
        self.net = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(in_rows * input_len, 256, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(256, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.net(x)


class TinyCNN(nn.Cell):
    """极小通道 16->16->32 + MaxPool(1,4)x2，无 BN，显式 pad（与 main.py TinyCNN 对齐）"""

    def __init__(self, input_len=128, num_class=11, keep_prob=0.3, in_rows=2):
        super().__init__()
        w = input_len // 16
        if w < 1:
            raise ValueError(f'TinyCNN 不支持 L={input_len}')
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 16, kernel_size=(in_rows, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=(1, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(p=keep_prob),
            nn.Conv2d(16, 32, kernel_size=(1, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 4), stride=(1, 4)),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(32 * 1 * w, 64, has_bias=True),
            nn.ReLU(),
            nn.Dense(64, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class TinyAtcCNN(nn.Cell):
    """旧版板端基线 24->24->24 + MaxPool(1,2)x2，无 BN，ATC 可转（与 train_c3.py 对齐）"""

    def __init__(self, input_len=128, num_class=11, keep_prob=0.3, in_rows=2):
        super().__init__()
        w = _conv_pool_width(input_len, n_pools=2, pool_k=2, valid_trim=2)
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 24, kernel_size=(in_rows, 3), pad_mode='valid', has_bias=True),
            nn.ReLU(),
            nn.Conv2d(24, 24, kernel_size=(1, 3), pad_mode='same', has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
            nn.Conv2d(24, 24, kernel_size=(1, 3), pad_mode='same', has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(24 * 1 * w, 64, has_bias=True),
            nn.ReLU(),
            nn.Dense(64, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class CnnBlockNet(nn.Cell):
    """5 层时间卷积 + 3 次 MaxPool(1,2) + 可选 BN（覆盖 cnn_b / cnn_b_nobn / cnn_c / cnn_b_feat）"""

    def __init__(self, c1=32, c2=64, fc=128, use_bn=True, input_len=128,
                 num_class=11, keep_prob=0.3, in_rows=2):
        super().__init__()
        w = _conv_pool_width(input_len, n_pools=3, pool_k=2, valid_trim=2)
        bias = not use_bn

        def conv_block(in_c, out_c, k):
            pm = 'valid' if k[0] > 1 else 'same'
            layers = [nn.Conv2d(in_c, out_c, kernel_size=k, pad_mode=pm, has_bias=bias)]
            if use_bn:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.ReLU())
            return layers

        seq = []
        seq += conv_block(1, c1, (in_rows, 3))
        seq += conv_block(c1, c1, (1, 3))
        seq.append(nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)))
        seq += conv_block(c1, c2, (1, 3))
        seq += conv_block(c2, c2, (1, 3))
        seq.append(nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)))
        seq += conv_block(c2, c2, (1, 3))
        seq.append(nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)))
        seq.append(nn.Dropout(p=keep_prob))

        self.features = nn.SequentialCell(seq)
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(c2 * 1 * w, fc, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(fc, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


def build_net(arch, input_len=128, keep_prob=0.3):
    if arch == 'mlp':
        return MlpNet(input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, True
    if arch == 'cnn_tiny':
        return TinyCNN(input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, False
    if arch == 'cnn_tiny_atc':
        return TinyAtcCNN(input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, True
    if arch == 'cnn_b':
        return CnnBlockNet(32, 64, 128, use_bn=True, input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, True
    if arch == 'cnn_b_nobn':
        return CnnBlockNet(32, 64, 128, use_bn=False, input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, True
    if arch == 'cnn_c':
        return CnnBlockNet(64, 128, 192, use_bn=True, input_len=input_len, keep_prob=keep_prob, in_rows=2), 2, True
    if arch == 'cnn_b_feat':
        return CnnBlockNet(32, 64, 128, use_bn=True, input_len=input_len, keep_prob=keep_prob, in_rows=4), 4, True
    raise ValueError(f'未知网络结构: {arch}')


def estimate_macs(arch, input_len=128, num_class=11):
    """估算单样本 Conv2d + Dense 的 MACs（百万次乘加，仅用于横向算力对比）"""
    def conv_mac(c_in, c_out, k_h, k_w, h_out, w_out):
        return c_in * c_out * k_h * k_w * h_out * w_out

    def dense_mac(n_in, n_out):
        return n_in * n_out

    macs = 0
    if arch == 'mlp':
        macs += dense_mac(2 * input_len, 256)
        macs += dense_mac(256, num_class)
    elif arch == 'cnn_tiny':
        macs += conv_mac(1, 16, 2, 3, 1, input_len)
        macs += conv_mac(16, 16, 1, 3, 1, input_len)
        macs += conv_mac(16, 32, 1, 3, 1, input_len // 4)
        w = input_len // 16
        macs += dense_mac(32 * w, 64) + dense_mac(64, num_class)
    elif arch == 'cnn_tiny_atc':
        w1 = input_len - 2
        macs += conv_mac(1, 24, 2, 3, 1, w1)
        macs += conv_mac(24, 24, 1, 3, 1, w1)
        w2 = w1 // 2
        macs += conv_mac(24, 24, 1, 3, 1, w2)
        w3 = w2 // 2
        macs += dense_mac(24 * w3, 64) + dense_mac(64, num_class)
    elif arch in ('cnn_b', 'cnn_b_nobn', 'cnn_b_feat', 'cnn_c'):
        c1, c2, fc = (64, 128, 192) if arch == 'cnn_c' else (32, 64, 128)
        in_rows = 4 if arch == 'cnn_b_feat' else 2
        w1 = input_len - 2
        w2 = w1 // 2
        w3 = w2 // 2
        w4 = w3 // 2
        macs += conv_mac(1, c1, in_rows, 3, 1, w1)
        macs += conv_mac(c1, c1, 1, 3, 1, w1)
        macs += conv_mac(c1, c2, 1, 3, 1, w2)
        macs += conv_mac(c2, c2, 1, 3, 1, w2)
        macs += conv_mac(c2, c2, 1, 3, 1, w3)
        macs += dense_mac(c2 * w4, fc) + dense_mac(fc, num_class)
    return macs / 1e6


# ============================================================ 实验矩阵
EXPERIMENTS = [
    # A 组：网络结构对比（L=128, iq, 同优化配方）
    {'exp_id': 'A1_mlp',          'group': 'A_arch',   'arch': 'mlp',          'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': False, 'desc': '全连接无卷积基线'},
    {'exp_id': 'A2_cnn_tiny',     'group': 'A_arch',   'arch': 'cnn_tiny',     'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': False, 'desc': '极小通道 16-16-32 无BN(显式pad)'},
    {'exp_id': 'A3_cnn_tiny_atc', 'group': 'A_arch',   'arch': 'cnn_tiny_atc', 'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': False, 'desc': '旧版轻量基线 24-24-24 无BN(ATC可转)'},
    {'exp_id': 'A4_cnn_b',        'group': 'A_arch',   'arch': 'cnn_b',        'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '主交付 cnn_b 32-64-64 + BN (锚点)'},
    {'exp_id': 'A5_cnn_b_nobn',   'group': 'A_arch',   'arch': 'cnn_b_nobn',   'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': False, 'desc': 'cnn_b 去掉全部 BN (单变量消融)'},
    {'exp_id': 'A6_cnn_c',        'group': 'A_arch',   'arch': 'cnn_c',        'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '加宽 cnn_c 64-128-128 + BN (容量对照)'},
    # B 组：输入长度对比（cnn_b, iq, 同优化配方）
    {'exp_id': 'B1_len32',        'group': 'B_length', 'arch': 'cnn_b',        'input_len': 32,  'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '居中裁剪 L=32 (4符号@sps=8)'},
    {'exp_id': 'B2_len64',        'group': 'B_length', 'arch': 'cnn_b',        'input_len': 64,  'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '居中裁剪 L=64 (8符号@sps=8)'},
    {'exp_id': 'B3_len96',        'group': 'B_length', 'arch': 'cnn_b',        'input_len': 96,  'feat': 'iq',          'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '居中裁剪 L=96 (12符号@sps=8)'},
    # C 组：特征与配方单变量消融（cnn_b, L=128）
    {'exp_id': 'C1_cnn_b_feat',   'group': 'C_recipe', 'arch': 'cnn_b_feat',   'input_len': 128, 'feat': 'iq_amp_dphi', 'aug': 1, 'ls': 0.05, 'use_bn': True,  'desc': '4行物理特征 [I,Q,|r|,Δφ/π]'},
    {'exp_id': 'C2_cnn_b_noaug',  'group': 'C_recipe', 'arch': 'cnn_b',        'input_len': 128, 'feat': 'iq',          'aug': 0, 'ls': 0.05, 'use_bn': True,  'desc': '去掉相位旋转+时移增强 (aug=0)'},
    {'exp_id': 'C3_cnn_b_nols',   'group': 'C_recipe', 'arch': 'cnn_b',        'input_len': 128, 'feat': 'iq',          'aug': 1, 'ls': 0.0,  'use_bn': True,  'desc': '去掉 Label Smoothing (ls=0)'},
]


# ============================================================ 数据处理
def load_split(data_dir, name):
    x = np.load(os.path.join(data_dir, f'X_{name}.npy')).astype(np.float32)
    y = np.load(os.path.join(data_dir, f'Y_{name}.npy')).astype(np.int32)
    s = np.load(os.path.join(data_dir, f'S_{name}.npy')).astype(np.int16)
    return x.reshape(-1, 1, 2, x.shape[-1]), y, s


def power_normalize(x):
    p = np.mean(np.square(x), axis=(1, 2, 3), keepdims=True) + 1e-12
    return (x / np.sqrt(p)).astype(np.float32)


def crop_length(x, target_len, mode='center'):
    """从 (N,1,2,L_full) 裁剪到 (N,1,2,target_len)，并重新按样本做功率归一化"""
    cur_len = x.shape[-1]
    if target_len == cur_len:
        return x
    if target_len > cur_len:
        raise ValueError(f'目标长度 {target_len} 大于原始长度 {cur_len}')
    if mode == 'center':
        start = (cur_len - target_len) // 2
    elif mode == 'head':
        start = 0
    elif mode == 'tail':
        start = cur_len - target_len
    else:
        raise ValueError(f'未知裁剪模式: {mode}')
    return power_normalize(np.ascontiguousarray(x[:, :, :, start:start + target_len]))


def augment_full(x, rng, mode=1):
    """在完整 128 点 IQ 上做物理等价增强（相位旋转 + 时移 ±6 点），再裁剪避免短窗回卷"""
    n = x.shape[0]
    iq = x[:, 0].astype(np.float32)
    r = iq[:, 0, :] + 1j * iq[:, 1, :]
    if mode >= 1:
        theta = rng.uniform(0, 2 * np.pi, size=(n, 1)).astype(np.float32)
        r = r * np.exp(1j * theta)
        shift = rng.integers(-6, 7, size=n)
        for k in np.unique(shift):
            if k != 0:
                r[shift == k] = np.roll(r[shift == k], int(k), axis=-1)
    if mode >= 2:
        df = rng.uniform(-0.008, 0.008, size=(n, 1)).astype(np.float32)
        t = np.arange(r.shape[-1], dtype=np.float32)[None, :]
        r = r * np.exp(1j * 2 * np.pi * df * t)
    out = np.stack([r.real, r.imag], axis=1)[:, None, :, :].astype(np.float32)
    return power_normalize(out)


def add_feat(x):
    """(N,1,2,L) -> (N,1,4,L): [I, Q, |r|, Δφ/π]"""
    i = x[:, 0, 0, :]
    q = x[:, 0, 1, :]
    r = i + 1j * q
    amp = np.abs(r).astype(np.float32)
    dphi = np.zeros_like(i)
    dphi[:, 1:] = np.angle(r[:, 1:] * np.conj(r[:, :-1])) / np.pi
    return np.stack([i, q, amp, dphi], axis=1)[:, None, :, :].astype(np.float32)


def prepare_input(x, input_len, crop_mode, feat):
    out = crop_length(x, input_len, crop_mode)
    if feat == 'iq_amp_dphi':
        out = add_feat(out)
    return out


# ============================================================ 评估指标
def predict(net, x, batch_size=512):
    net.set_train(False)
    outs = []
    for i in range(0, x.shape[0], batch_size):
        outs.append(net(Tensor(x[i:i + batch_size])).asnumpy())
    return np.concatenate(outs, axis=0)


def measure_cpu_latency_ms(net, x_sample, warmup=20, runs=100):
    """测量 CPU 单样本(batch=1)前向推理时延均值与 P99（单位 ms），仅供横向相对对比"""
    net.set_train(False)
    inp = Tensor(x_sample[:1])
    for _ in range(warmup):
        _ = net(inp).asnumpy()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = net(inp).asnumpy()
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times, dtype=np.float64)
    return float(arr.mean()), float(np.percentile(arr, 50)), float(np.percentile(arr, 99))


def confusion(true, pred, num_class=11):
    cm = np.zeros((num_class, num_class), dtype=np.int64)
    for t, p in zip(true, pred):
        cm[t, p] += 1
    return cm


def prf(cm):
    out = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        out.append([float(p), float(r), float(f1)])
    return out


def make_lr_array(total_steps, lr, min_lr, warmup_steps):
    lrs = np.empty(total_steps, dtype=np.float32)
    for i in range(total_steps):
        if i < warmup_steps:
            lrs[i] = lr * (i + 1) / max(warmup_steps, 1)
        else:
            k = (i - warmup_steps) / max(total_steps - warmup_steps, 1)
            lrs[i] = min_lr + 0.5 * (lr - min_lr) * (1 + np.cos(np.pi * k))
    return lrs


# ============================================================ 单组实验运行
def run_one(cfg, data_cache, args, mods):
    exp_id = cfg['exp_id']
    exp_dir = os.path.join(args.out, exp_id)
    metrics_path = os.path.join(exp_dir, 'metrics.json')
    if args.skip_existing and os.path.exists(metrics_path):
        print(f'[skip] {exp_id} 已有结果: {metrics_path}')
        with open(metrics_path, encoding='utf-8') as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    x_tr_full, y_tr, x_va_full, y_va, x_te_full, y_te, s_te = data_cache

    ms.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    L = cfg['input_len']
    feat = cfg['feat']
    aug = cfg['aug']
    ls = cfg['ls']

    x_va = prepare_input(x_va_full, L, args.crop, feat)
    x_te = prepare_input(x_te_full, L, args.crop, feat)
    x_tr_static = prepare_input(x_tr_full, L, args.crop, feat) if aug == 0 else None

    net, in_rows, atc_safe = build_net(cfg['arch'], input_len=L, keep_prob=args.dropout)
    n_params = int(sum(int(np.prod(p.shape)) for p in net.get_parameters()))
    macs_m = estimate_macs(cfg['arch'], input_len=L, num_class=len(mods))
    print(f'\n========== [{exp_id}] {cfg["desc"]} ==========')
    print(f'arch={cfg["arch"]}  L={L}  feat={feat}  aug={aug}  ls={ls}  '
          f'params={n_params/1e3:.1f}K  MACs={macs_m:.3f}M  ATC_safe={atc_safe}')

    steps_per_epoch = len(y_tr) // args.batch
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = steps_per_epoch * min(args.warmup, max(args.epochs // 5, 1))
    lrs = make_lr_array(total_steps, args.lr, args.min_lr, warmup_steps)
    opt = nn.AdamWeightDecay(net.trainable_params(),
                             learning_rate=Tensor(lrs), weight_decay=args.wd)
    loss_fn = nn.CrossEntropyLoss(reduction='mean', label_smoothing=ls)

    def forward(x, y):
        return loss_fn(net(x), y)

    grad_fn = ms.value_and_grad(forward, None, opt.parameters)

    best_acc, best_ep, curve = -1.0, 0, []
    best_ckpt = os.path.join(exp_dir, 'best.ckpt')
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        if aug > 0:
            xt_full = augment_full(x_tr_full, rng, mode=aug)
            xt = prepare_input(xt_full, L, args.crop, feat)
        else:
            xt = x_tr_static
        dataset = ds.NumpySlicesDataset({'data': xt, 'label': y_tr},
                                        column_names=['data', 'label'], shuffle=True)
        dataset = dataset.batch(args.batch, drop_remainder=True)
        net.set_train(True)
        loss_sum, n_step = 0.0, 0
        for item in dataset.create_dict_iterator(num_epochs=1):
            loss, grads = grad_fn(item['data'], item['label'])
            opt(grads)
            loss_sum += float(loss.asnumpy())
            n_step += 1
        net.set_train(False)
        pred_va = predict(net, x_va).argmax(axis=1)
        acc_va = float((pred_va == y_va).mean())
        ep_sec = round(time.time() - ep_t0, 2)
        curve.append({
            'epoch': ep,
            'train_loss': round(loss_sum / max(n_step, 1), 6),
            'val_acc': acc_va,
            'lr': float(lrs[(ep - 1) * steps_per_epoch]),
            'epoch_seconds': ep_sec,
        })
        mark = ''
        if acc_va > best_acc:
            best_acc = acc_va
            best_ep = ep
            ms.save_checkpoint(net, best_ckpt)
            mark = ' *'
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(f'  ep {ep:3d}/{args.epochs}  loss {curve[-1]["train_loss"]:.4f}  '
                  f'val_acc {acc_va:.4f}  ({ep_sec:.1f}s){mark}', flush=True)
    train_sec = time.time() - t0

    # 用 val 最优权重做最终测试
    ms.load_param_into_net(net, ms.load_checkpoint(best_ckpt))
    net.set_train(False)

    t_inf = time.perf_counter()
    logits_te = predict(net, x_te)
    batch_infer_ms = (time.perf_counter() - t_inf) * 1000.0 / len(y_te)
    lat_mean, lat_p50, lat_p99 = measure_cpu_latency_ms(net, x_te, warmup=15, runs=60)

    pred = logits_te.argmax(axis=1)
    test_acc = float((pred == y_te).mean())
    snr_vals = sorted(set(s_te.tolist()))
    snr_acc = {str(int(k)): float((pred[s_te == k] == y_te[s_te == k]).mean()) for k in snr_vals}

    m_high = s_te >= 8
    m_mid = (s_te >= 0) & (s_te <= 6)
    m_low = s_te <= -2
    acc_high = float((pred[m_high] == y_te[m_high]).mean())
    acc_mid = float((pred[m_mid] == y_te[m_mid]).mean())
    acc_low = float((pred[m_low] == y_te[m_low]).mean())

    cm = confusion(y_te, pred, len(mods))
    cls_prf = prf(cm)
    macro_p = float(np.mean([r[0] for r in cls_prf]))
    macro_r = float(np.mean([r[1] for r in cls_prf]))
    macro_f1 = float(np.mean([r[2] for r in cls_prf]))

    metrics = {
        'exp_id': exp_id,
        'group': cfg['group'],
        'desc': cfg['desc'],
        'data_kind': args.data_kind,
        'data_counts': {'train': int(len(y_tr)), 'val': int(len(y_va)), 'test': int(len(y_te))},
        'arch': cfg['arch'],
        'input_len': L,
        'in_rows': in_rows,
        'crop_mode': args.crop,
        'feat': feat,
        'use_bn': cfg['use_bn'],
        'atc_safe': atc_safe,
        'epochs': args.epochs,
        'batch': args.batch,
        'lr': args.lr,
        'min_lr': args.min_lr,
        'warmup': args.warmup,
        'wd': args.wd,
        'ls': ls,
        'aug': aug,
        'dropout': args.dropout,
        'seed': args.seed,
        'params': n_params,
        'params_M': round(n_params / 1e6, 6),
        'est_fp32_kb': round(n_params * 4 / 1024.0, 2),
        'macs_M': round(macs_m, 4),
        'train_seconds': round(train_sec, 2),
        'cpu_batch_infer_ms': round(batch_infer_ms, 4),
        'cpu_bs1_mean_ms': round(lat_mean, 4),
        'cpu_bs1_p50_ms': round(lat_p50, 4),
        'cpu_bs1_p99_ms': round(lat_p99, 4),
        'val_best_acc': best_acc,
        'val_best_epoch': best_ep,
        'test_acc': test_acc,
        'acc_high_snr_ge8': acc_high,
        'acc_mid_snr_0_6': acc_mid,
        'acc_low_snr_le_m2': acc_low,
        'acc_snr_0': snr_acc.get('0'),
        'acc_snr_10': snr_acc.get('10'),
        'acc_snr_18': snr_acc.get('18'),
        'macro_precision': macro_p,
        'macro_recall': macro_r,
        'macro_f1': macro_f1,
        'per_snr_acc': snr_acc,
        'confusion_matrix': cm.tolist(),
        'mods': mods,
        'per_class_prf': cls_prf,
        'curve': curve,
    }
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f'  -> [{exp_id}] test_acc={test_acc:.4f} (best_val={best_acc:.4f}@ep{best_ep})  '
          f'high={acc_high:.4f}  mid={acc_mid:.4f}  low={acc_low:.4f}  '
          f'macroF1={macro_f1:.4f}  train={train_sec:.1f}s  bs1={lat_mean:.3f}ms', flush=True)

    # 清理大 checkpoint 文件以保持仓库/磁盘清爽（若传 --keep-ckpt 则保留）
    if not args.keep_ckpt and os.path.exists(best_ckpt):
        os.remove(best_ckpt)

    return metrics


def save_summary_csvs(results, out_dir):
    """写出多组指标对比总表、分 SNR 对比表、分类别 F1 对比表"""
    if not results:
        return
    anchor = next((r for r in results if r['exp_id'] == 'A4_cnn_b'), None)
    anchor_acc = anchor['test_acc'] if anchor else None

    # 1) 总表 CSV
    summary_path = os.path.join(out_dir, 'ablation_summary.csv')
    fields = [
        'exp_id', 'group', 'desc', 'arch', 'input_len', 'in_rows', 'feat',
        'use_bn', 'atc_safe', 'aug', 'ls', 'params', 'params_M', 'est_fp32_kb',
        'macs_M', 'epochs', 'val_best_acc', 'val_best_epoch', 'test_acc',
        'delta_vs_A4', 'acc_high_snr_ge8', 'acc_mid_snr_0_6', 'acc_low_snr_le_m2',
        'acc_snr_0', 'acc_snr_10', 'acc_snr_18', 'macro_precision', 'macro_recall',
        'macro_f1', 'train_seconds', 'cpu_batch_infer_ms', 'cpu_bs1_mean_ms',
        'cpu_bs1_p50_ms', 'cpu_bs1_p99_ms', 'data_kind',
    ]
    with open(summary_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {k: r.get(k) for k in fields}
            if anchor_acc is not None:
                row['delta_vs_A4'] = round(r['test_acc'] - anchor_acc, 6)
            else:
                row['delta_vs_A4'] = ''
            w.writerow(row)

    # 2) 分 SNR 准确率对比表 CSV
    snr_keys = sorted(results[0]['per_snr_acc'].keys(), key=lambda v: int(v))
    snr_path = os.path.join(out_dir, 'ablation_per_snr.csv')
    with open(snr_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['snr_db'] + [r['exp_id'] for r in results])
        for k in snr_keys:
            w.writerow([k] + [f"{r['per_snr_acc'][k]:.4f}" for r in results])

    # 3) 分类别 F1 对比表 CSV
    mods = results[0]['mods']
    cls_path = os.path.join(out_dir, 'ablation_per_class_f1.csv')
    with open(cls_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['class'] + [r['exp_id'] for r in results])
        for i, m in enumerate(mods):
            w.writerow([m] + [f"{r['per_class_prf'][i][2]:.4f}" for r in results])

    print(f'\n[ok] 汇总 CSV 已写出：\n  - {summary_path}\n  - {snr_path}\n  - {cls_path}')


def main():
    ap = argparse.ArgumentParser(description='F(6) 消融对照实验脚本（网络结构、输入长度、特征/配方）')
    ap.add_argument('--data', default='data', help='数据目录（含 X/Y/S_train/val/test.npy 与 meta.json）')
    ap.add_argument('--data-kind', default='synthetic', choices=['real', 'synthetic'],
                    help='标记当前数据来源（写入指标 JSON 和汇总表，防止真实/仿真混用）')
    ap.add_argument('--out', default='out/f6', help='实验输出目录')
    ap.add_argument('--suite', default='all', choices=['all', 'arch', 'length', 'recipe'],
                    help='要运行的实验组')
    ap.add_argument('--only', default='', help='逗号分隔的实验 ID 列表（覆盖 --suite）')
    ap.add_argument('--crop', default='center', choices=['center', 'head', 'tail'],
                    help='短输入长度时的裁剪方式（默认居中裁剪 center）')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--min-lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='CPU', choices=['CPU', 'GPU', 'Ascend'])
    ap.add_argument('--skip-existing', action='store_true', help='跳过已存在 metrics.json 的实验')
    ap.add_argument('--keep-ckpt', action='store_true', help='保留每组实验的 best.ckpt')
    args = ap.parse_args()

    ms.set_context(device_target=args.device)
    os.makedirs(args.out, exist_ok=True)

    # 选择实验集合
    if args.only:
        wanted = {s.strip() for s in args.only.split(',') if s.strip()}
        selected = [c for c in EXPERIMENTS if c['exp_id'] in wanted]
        if not selected:
            raise SystemExit(f'未匹配到任何实验 ID: {wanted}')
    elif args.suite == 'all':
        selected = list(EXPERIMENTS)
    elif args.suite == 'arch':
        selected = [c for c in EXPERIMENTS if c['group'] == 'A_arch']
    elif args.suite == 'length':
        selected = [c for c in EXPERIMENTS if c['exp_id'] == 'A4_cnn_b' or c['group'] == 'B_length']
    else:
        selected = [c for c in EXPERIMENTS if c['exp_id'] == 'A4_cnn_b' or c['group'] == 'C_recipe']

    meta_path = os.path.join(args.data, 'meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            mods = json.load(f).get('mods', MODS)
    else:
        mods = MODS

    print(f'加载数据目录: {args.data} (data_kind={args.data_kind})')
    x_tr, y_tr, _ = load_split(args.data, 'train')
    x_va, y_va, _ = load_split(args.data, 'val')
    x_te, y_te, s_te = load_split(args.data, 'test')
    x_tr = power_normalize(x_tr)
    x_va = power_normalize(x_va)
    x_te = power_normalize(x_te)
    print(f'train={x_tr.shape}  val={x_va.shape}  test={x_te.shape}  计划实验数={len(selected)}')
    data_cache = (x_tr, y_tr, x_va, y_va, x_te, y_te, s_te)

    results = []
    for cfg in selected:
        results.append(run_one(cfg, data_cache, args, mods))
        # 每完成一组就刷新一次总表，防止中途中断丢失汇总
        save_summary_csvs(results, args.out)


if __name__ == '__main__':
    main()
