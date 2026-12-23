# -*- coding: utf-8 -*-
"""方案2 无线信号调制识别：数据 -> 训练 -> ONNX -> OM 一个文件跑完

用法（云端 ModelArts / 本地）
    python code/main.py --step all                                # 一条龙
    python code/main.py --step data --pkl RML2016.10a_dict.pkl    # 有真实 pkl 时
    python code/main.py --step train --arch cnn_tiny_atc --epochs 30
    python code/main.py --step svm                                # 手工特征基线
板端推理是另一个文件 code/infer_pyacl.py（在 200I DK A2 上跑）。
"""
import argparse
import json
import os
import pickle
import subprocess
import time

import numpy as np
import mindspore as ms
from mindspore import nn, Tensor
from mindspore import dataset as ds
from mindspore.train import Model, LossMonitor

ms.set_context(mode=ms.GRAPH_MODE)

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
SNRS = list(range(-20, 20, 2))
L = 128          # 每样本采样点数，与 RML 一致
SPS = 8          # 每符号采样数


# ============================================================ 网络
class ShallowCNN(nn.Cell):
    """O'Shea 2016 的轻量版，2x128 当单通道图"""

    def __init__(self, num_class=11, keep_prob=0.5):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 64, kernel_size=(2, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(64 * 1 * 32, 128, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(128, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class CnnAtcSafe(nn.Cell):
    """同 ShallowCNN，padding 全改成 same/valid，atc 才能转 OM"""

    def __init__(self, num_class=11, keep_prob=0.5):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 64, kernel_size=(2, 3), pad_mode='valid', has_bias=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=True),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(64 * 1 * 31, 128, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(128, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class TinyCNN(nn.Cell):
    """通道砍到 16/32 的消融版"""

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 16, kernel_size=(2, 3), pad_mode='pad', padding=(0, 0, 1, 1), has_bias=True),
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
            nn.Dense(32 * 1 * 8, 64, has_bias=True),
            nn.ReLU(),
            nn.Dense(64, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class TinyAtcCNN(nn.Cell):
    """tiny 的 atc 版：same 卷积 + 通道 24，参数约 5.4 万"""

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 24, kernel_size=(2, 3), pad_mode='valid', has_bias=True),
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
            nn.Dense(24 * 1 * 31, 64, has_bias=True),
            nn.ReLU(),
            nn.Dense(64, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class MLP(nn.Cell):
    """拉平 256 维全连接，无卷积的对照"""

    def __init__(self, num_class=11):
        super().__init__()
        self.net = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(256, 256, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Dense(256, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.net(x)


NETS = {'cnn_shallow': ShallowCNN, 'cnn_atc': CnnAtcSafe,
        'cnn_tiny': TinyCNN, 'cnn_tiny_atc': TinyAtcCNN, 'mlp': MLP}


# ============================================================ 仿真数据（没真实 pkl 时用）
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
    """(n, nsym) -> (n, L)，上采样 + RRC 成形，居中截取"""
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
    """(n, L) 复基带信号，含随机频偏/初相/幅度，未加噪"""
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
    s = x * np.exp(1j * (2 * np.pi * f0 * t[None, :] + phi))   # 保持复信号
    s = s * rng.uniform(0.5, 2.0, size=(n, 1))
    return s.astype(np.complex128)


def add_noise(s, snr_db, rng):
    """复高斯噪声，按复信号功率定 sigma"""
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
            # 与 RML 相同的存储约定：(n,2,128) complex64，通道0=I、通道1=Q
            data[(mod, snr)] = np.stack([s.real, s.imag], axis=1).astype(np.complex64)
        print('[ok] %-7s 完成' % mod)
    with open(out_pkl, 'wb') as f:
        pickle.dump(data, f, protocol=4)
    print('已写出 %s：%d 键，样本 %d' % (out_pkl, len(data), per_block * len(MODS) * len(SNRS)))


# ============================================================ pkl -> npy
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
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


# ============================================================ 训练 + 评估
def load_split(data_dir, name, limit=0):
    x = np.load(os.path.join(data_dir, 'X_%s.npy' % name))
    y = np.load(os.path.join(data_dir, 'Y_%s.npy' % name))
    s = np.load(os.path.join(data_dir, 'S_%s.npy' % name))
    if limit and limit < x.shape[0]:
        idx = np.arange(limit)
        x, y, s = x[idx], y[idx], s[idx]
    x = x.reshape(-1, 1, 2, 128)
    return np.ascontiguousarray(x, np.float32), y.astype(np.int32), s.astype(np.int16)


def predict(net, x, batch_size=512):
    net.set_train(False)
    outs = []
    for i in range(0, x.shape[0], batch_size):
        outs.append(net(Tensor(x[i:i + batch_size])).asnumpy())
    return np.concatenate(outs, axis=0)


def confusion(true, pred, num_class):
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
        out.append([float(p), float(r), 2 * p * r / max(p + r, 1e-9)])
    return out


def export_and_convert(net, out_dir, soc_version='Ascend310B4'):
    """训练完直接导 ONNX 并调 atc 转 OM；无 atc 时只导 ONNX 不崩"""
    prefix = os.path.join(out_dir, 'net')
    ms.export(net, Tensor(np.zeros((1, 1, 2, 128), np.float32)),
              file_name=prefix, file_format='ONNX')
    onnx_path = prefix + '.onnx'
    print('ONNX: %s (%.0f KB)' % (onnx_path, os.path.getsize(onnx_path) / 1024))

    om_prefix = os.path.join(out_dir, 'net_om')
    try:
        r = subprocess.run(['atc', '--model=' + onnx_path, '--framework=5',
                            '--output=' + om_prefix, '--soc_version=' + soc_version,
                            '--input_format=NCHW', '--output_type=FP32',
                            '--precision_mode=allow_fp32_to_fp16', '--log=error'],
                           capture_output=True, text=True)
    except FileNotFoundError:
        print('[warn] 当前环境无 atc，ONNX 已导出：%s，请到 CANN 环境转换' % onnx_path)
        return
    if os.path.exists(om_prefix + '.om'):
        print('OM: %s (%.0f KB)' % (om_prefix + '.om', os.path.getsize(om_prefix + '.om') / 1024))
    else:
        print('[warn] atc 转换失败：')
        print((r.stderr or r.stdout)[-800:])


def run_train(args):
    ms.set_context(device_target=args.device)
    out_dir = os.path.join(args.out, args.arch)
    os.makedirs(out_dir, exist_ok=True)

    x_tr, y_tr, _ = load_split(args.data, 'train', args.limit)
    x_va, y_va, _ = load_split(args.data, 'val')
    x_te, y_te, s_te = load_split(args.data, 'test')
    print('train %s  val %s  test %s' % (x_tr.shape, x_va.shape, x_te.shape))

    ds_train = ds.NumpySlicesDataset({'data': x_tr, 'label': y_tr},
                                     column_names=['data', 'label'], shuffle=True)
    ds_train = ds_train.batch(args.batch, drop_remainder=True)

    net = NETS[args.arch]()
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    opt = nn.AdamWeightDecay(net.trainable_params(), learning_rate=args.lr, weight_decay=args.wd)
    model = Model(net, loss_fn=loss_fn, optimizer=opt, metrics={'acc': nn.Accuracy()})
    n_params = int(sum(np.prod(p.shape) for p in net.get_parameters()))
    print('arch=%s 参数量 %.3f M' % (args.arch, n_params / 1e6))

    curve, best_acc, t0 = [], -1.0, time.time()
    for ep in range(1, args.epochs + 1):
        model.train(1, ds_train, callbacks=[LossMonitor(per_print_times=100)], dataset_sink_mode=False)
        pred_va = predict(net, x_va).argmax(axis=1)
        acc_va = float((pred_va == y_va).mean())
        curve.append({'epoch': ep, 'val_acc': acc_va})
        print('--- epoch %d  val_acc = %.4f' % (ep, acc_va))
        if acc_va > best_acc:
            best_acc = acc_va
            ms.save_checkpoint(net, os.path.join(out_dir, 'best.ckpt'))
    train_sec = time.time() - t0

    pred = predict(net, x_te).argmax(axis=1)
    acc = float((pred == y_te).mean())
    snr_acc = {str(int(k)): float((pred[s_te == k] == y_te[s_te == k]).mean())
               for k in sorted(set(s_te.tolist()))}
    cm = confusion(y_te, pred, 11)
    mods = json.load(open(os.path.join(args.data, 'meta.json'), encoding='utf-8'))['mods']
    print('测试集准确率 %.4f' % acc)
    for k in sorted(snr_acc, key=lambda v: int(v)):
        print('   SNR %4s dB : %.4f' % (k, snr_acc[k]))

    json.dump({'arch': args.arch, 'epochs': args.epochs, 'batch': args.batch,
               'lr': args.lr, 'weight_decay': args.wd, 'params_M': n_params / 1e6,
               'train_seconds': train_sec, 'test_acc': acc, 'val_best_acc': best_acc,
               'per_snr_acc': snr_acc, 'confusion_matrix': cm.tolist(),
               'mods': mods, 'per_class_prf': prf(cm), 'curve': curve},
              open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.plot([c['epoch'] for c in curve], [c['val_acc'] for c in curve], marker='o', ms=3)
        plt.xlabel('epoch'); plt.ylabel('val acc'); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'curve_val_acc.png'), dpi=150); plt.close()
        plt.figure(figsize=(6, 4))
        ks = sorted(snr_acc, key=lambda v: int(v))
        plt.plot([int(k) for k in ks], [snr_acc[k] for k in ks], marker='s', ms=3)
        plt.xlabel('SNR/dB'); plt.ylabel('acc'); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'curve_snr_acc.png'), dpi=150); plt.close()
    except Exception as e:
        print('[warn] 画图跳过:', e)

    net.set_train(False)
    ms.save_checkpoint(net, os.path.join(out_dir, 'net.ckpt'))
    export_and_convert(net, out_dir, args.soc_version)


# ============================================================ SVM 基线
def svm_features(x):
    """复基带 r = I + jQ 的 9 维手工特征：累积量/幅度/相位/谱对称"""
    r = x[:, 0, :] + 1j * x[:, 1, :]
    a = np.abs(r)
    m2 = np.mean(r ** 2, axis=1)
    m4 = np.mean(r ** 4, axis=1)
    c20 = np.abs(m2)
    c40 = np.abs(m4 - 3 * m2 ** 2)
    c42 = np.abs(np.mean(a ** 4, axis=1) - np.abs(m2) ** 2 - 2 * np.mean(a ** 2, axis=1) ** 2)
    a_std = np.std(a, axis=1)
    a_kurt = np.mean((a - a.mean(axis=1, keepdims=True)) ** 4, axis=1) / (a_std ** 4 + 1e-12)
    phi = np.unwrap(np.angle(r), axis=1)
    t = np.arange(phi.shape[1])[None, :]
    tc = t - t.mean()
    slope = (phi * tc).sum(axis=1, keepdims=True) / (tc ** 2).sum()
    phi_res = phi - phi.mean(axis=1, keepdims=True) - slope * tc
    phi_std = np.std(phi_res, axis=1)
    freq_std = np.std(np.diff(phi, axis=1), axis=1)
    spec = np.abs(np.fft.fft(r, axis=1)) ** 2
    half = spec.shape[1] // 2
    pl, pu = spec[:, :half].sum(axis=1), spec[:, half:].sum(axis=1)
    psd_sym = (pl - pu) / (pl + pu + 1e-12)
    feat = np.stack([np.log10(c20 + 1e-12), np.log10(c40 + 1e-12), np.log10(c42 + 1e-12),
                     c40 / (c42 + 1e-12), a_std, np.log10(a_kurt + 1e-12),
                     phi_std, freq_std, psd_sym], axis=1)
    return feat.astype(np.float32)


def run_svm(args):
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    out_dir = os.path.join(args.out, 'svm')
    os.makedirs(out_dir, exist_ok=True)
    x_tr = np.load(os.path.join(args.data, 'X_train.npy'))
    y_tr = np.load(os.path.join(args.data, 'Y_train.npy'))
    s_tr = np.load(os.path.join(args.data, 'S_train.npy'))
    x_te = np.load(os.path.join(args.data, 'X_test.npy'))
    y_te = np.load(os.path.join(args.data, 'Y_test.npy'))
    s_te = np.load(os.path.join(args.data, 'S_test.npy'))

    rng = np.random.RandomState(0)
    idx = []
    for k in sorted({(int(a), int(b)) for a, b in zip(y_tr, s_tr)}):
        cand = np.where((y_tr == k[0]) & (s_tr == k[1]))[0]
        if cand.size > args.per_block:
            cand = rng.choice(cand, args.per_block, replace=False)
        idx.append(cand)
    idx = np.sort(np.concatenate(idx))
    f_tr, f_te = svm_features(x_tr[idx]), svm_features(x_te)
    print('特征 %d 维，训练 %s' % (f_tr.shape[1], f_tr.shape))

    clf = make_pipeline(StandardScaler(), SVC(kernel=args.kernel, C=10.0, gamma='scale'))
    t0 = time.time()
    clf.fit(f_tr, y_tr[idx])
    train_sec = time.time() - t0
    t1 = time.time()
    pred = clf.predict(f_te)
    infer_sec = time.time() - t1

    acc = float((pred == y_te).mean())
    snr_acc = {str(int(k)): float((pred[s_te == k] == y_te[s_te == k]).mean())
               for k in sorted(set(s_te.tolist()))}
    print('SVM(%s) acc %.4f  训练 %.1fs  推理 %.1f ms/样本'
          % (args.kernel, acc, train_sec, infer_sec / len(y_te) * 1000))
    for k in sorted(snr_acc, key=lambda v: int(v)):
        print('   SNR %4s dB : %.4f' % (k, snr_acc[k]))
    json.dump({'model': 'svm-' + args.kernel, 'acc': acc, 'per_snr_acc': snr_acc,
               'train_seconds': train_sec, 'infer_ms_per_sample': infer_sec / len(y_te) * 1000},
              open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)


# ============================================================ 入口
def do_data(args):
    pkl = args.pkl
    if not pkl:
        pkl = os.path.join(args.data, 'RML2016.10a_synth.pkl')
        gen_synth_dataset(pkl, args.per_block, args.seed)
    prepare(pkl, args.data, args.n_train, args.n_val, args.max_per_block)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--step', default='all', choices=['all', 'data', 'train', 'svm'])
    ap.add_argument('--pkl', default='', help='真实 pkl 路径；空则生成仿真数据')
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='out')
    ap.add_argument('--arch', default='cnn_tiny_atc', choices=list(NETS))
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--device', default='Ascend', choices=['Ascend', 'CPU', 'GPU'])
    ap.add_argument('--soc-version', default='Ascend310B4',
                    help='ATC 目标芯片，以板端 npu-smi info 输出为准')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--per-block', type=int, default=120, help='仿真数据每个(调制,SNR)的样本数')
    ap.add_argument('--max-per-block', type=int, default=100, help='切分时每块最多取多少条')
    ap.add_argument('--n-train', type=int, default=700)
    ap.add_argument('--n-val', type=int, default=150)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--kernel', default='rbf', choices=['rbf', 'linear', 'poly'])
    args = ap.parse_args()

    if args.step in ('all', 'data'):
        do_data(args)
    if args.step in ('all', 'train'):
        run_train(args)
    if args.step == 'svm':
        run_svm(args)


if __name__ == '__main__':
    main()