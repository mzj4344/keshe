# -*- coding: utf-8 -*-
"""C(3) 模型训练与精度攻坚：训练脚本（MindSpore 2.7，CPU/Ascend 通用）

和原 code/main.py 的 --step train 相比，做了这些改动（每一项都有调参日志对照）：
  1. 模型：新增 cnn_b（BN + 64 通道三层卷积，约 15 万参数），保留 cnn_tiny_atc 复现基线；
  2. 优化：AdamW + warmup + cosine 退火（逐 step 学习率）；
  3. 正则：label smoothing、Dropout、按样本功率归一化；
  4. 数据增强（可选）：随机相位旋转、随机时移、随机频偏——都是接收机未知的物理量，
     属于"同一信号的不同观测等价类"，不改变调制方式标签；
  5. 训练过程：每个 epoch 在验证集上前向评估，保存 val 最优 ckpt，最后在测试集
     报告总准确率、分 SNR 准确率、混淆矩阵、每类 P/R/F1。

用法（在仓库根目录执行）：
    python code/train_c3.py --arch cnn_b --epochs 60 --lr 2e-3 --aug 1 --ls 0.05
    python code/train_c3.py --arch cnn_tiny_atc --epochs 30 --lr 1e-3 --aug 0 --ls 0
    # 导出 ONNX 给 D 组转 OM：
    python code/train_c3.py --arch cnn_b --epochs 60 --lr 2e-3 --aug 1 --ls 0.05 --export
"""
import argparse
import json
import os
import time

import numpy as np
import mindspore as ms
from mindspore import nn, Tensor, ops
from mindspore import dataset as ds

ms.set_context(mode=ms.GRAPH_MODE)

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
L = 128


# ============================================================ 网络（全部只含 ATC 可转算子：Conv/BN/ReLU/MaxPool/Dense）
class TinyAtcCNN(nn.Cell):
    """原 main.py 的 cnn_tiny_atc，原样保留用于对照（约 5.2 万参数）"""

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


class CnnB(nn.Cell):
    """C(3) 新结构：32→64→64 三层时间卷积 + BN + 两级池化，约 15 万参数

    输入 (B,1,2,128)：把 I/Q 两行当成 2x128 的单通道"图"。
    第一层核 (2,3) 同时跨 I/Q，把两路正交分量合成特征；
    后续 (1,3) 只在时间维滑动，等价于在复基带序列上做一维卷积。
    宽度 128 → valid 后 126 → pool 63 → pool 31 → pool 15。
    """

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 32, kernel_size=(2, 3), pad_mode='valid', has_bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(32, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(64 * 1 * 15, 128, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(128, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class CnnC(nn.Cell):
    """C(3) 加宽版：64→128→128，约 50 万参数，用来验证容量是不是瓶颈"""

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 64, kernel_size=(2, 3), pad_mode='valid', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(64, 128, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(128, 128, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(128 * 1 * 15, 192, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(192, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


class CnnBFeat(nn.Cell):
    """与 CnnB 同宽度，但输入多两行物理特征：4x128 = [I, Q, |r|, Δφ/π]

    |r| 反映包络起伏（区分恒包络的 BPSK/QPSK/8PSK 与有幅度的 QAM16/QAM64、AM）；
    Δφ 是相邻样点相位差（瞬时频率），载波频偏在 Δφ 上只表现为常数偏移，
    比原始 I/Q 更容易看出相位跳变分布。第一层卷积核 (4,3) 一次把 4 行融合。
    """

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.SequentialCell([
            nn.Conv2d(1, 32, kernel_size=(4, 3), pad_mode='valid', has_bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(32, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Conv2d(64, 64, kernel_size=(1, 3), pad_mode='same', has_bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
        ])
        self.classifier = nn.SequentialCell([
            nn.Flatten(),
            nn.Dense(64 * 1 * 15, 128, has_bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Dense(128, num_class, has_bias=True),
        ])

    def construct(self, x):
        return self.classifier(self.features(x))


NETS = {'cnn_tiny_atc': TinyAtcCNN, 'cnn_b': CnnB, 'cnn_c': CnnC, 'cnn_b_feat': CnnBFeat}


# ============================================================ 数据
def load_split(data_dir, name):
    x = np.load(os.path.join(data_dir, 'X_%s.npy' % name)).astype(np.float32)
    y = np.load(os.path.join(data_dir, 'Y_%s.npy' % name)).astype(np.int32)
    s = np.load(os.path.join(data_dir, 'S_%s.npy' % name)).astype(np.int16)
    x = x.reshape(-1, 1, 2, L)          # (N,2,128) -> (N,1,2,128)
    return x, y, s


def power_normalize(x):
    p = np.mean(np.square(x), axis=(1, 2, 3), keepdims=True) + 1e-12
    return (x / np.sqrt(p)).astype(np.float32)


def augment(x, rng, mode=1):
    """对 (N,1,2,128) 的已归一化 IQ 做物理等价增强（只在训练集上做）

    mode 1: 随机相位旋转 + 随机时移(±6 点)
    mode 2: 再叠加随机残余频偏(±0.008 cycle/sample)
    """
    n = x.shape[0]
    iq = x[:, 0].astype(np.complex64)              # (N,2,128)
    r = iq[:, 0, :] + 1j * iq[:, 1, :]             # 复基带 (N,128)
    if mode >= 1:
        theta = rng.uniform(0, 2 * np.pi, size=(n, 1)).astype(np.float32)
        r = r * np.exp(1j * theta)
        shift = rng.integers(-6, 7, size=n)
        for k in np.unique(shift):
            if k != 0:
                r[shift == k] = np.roll(r[shift == k], int(k), axis=-1)
    if mode >= 2:
        df = rng.uniform(-0.008, 0.008, size=(n, 1)).astype(np.float32)
        t = np.arange(L, dtype=np.float32)[None, :]
        r = r * np.exp(1j * 2 * np.pi * df * t)
    out = np.stack([r.real, r.imag], axis=1)[:, None, :, :].astype(np.float32)
    return power_normalize(out)


def add_feat(x):
    """(N,1,2,128) 已归一化 IQ -> (N,1,4,128)：[I, Q, |r|, Δφ/π]"""
    i = x[:, 0, 0, :]
    q = x[:, 0, 1, :]
    r = i + 1j * q
    amp = np.abs(r)
    dphi = np.zeros_like(i)
    dphi[:, 1:] = np.angle(r[:, 1:] * np.conj(r[:, :-1])) / np.pi
    out = np.stack([i, q, amp.astype(np.float32), dphi], axis=1)[:, None, :, :]
    return out.astype(np.float32)


def to_model_input(x, feat):
    return add_feat(x) if feat == 'iq_amp_dphi' else x


# ============================================================ 指标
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
        out.append([float(p), float(r), float(2 * p * r / max(p + r, 1e-9))])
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


# ============================================================ 训练主流程
def run(args):
    ms.set_context(device_target=args.device)
    torch_seed = args.seed
    ms.set_seed(torch_seed)
    rng = np.random.default_rng(torch_seed)

    out_dir = os.path.join(args.out, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    x_tr, y_tr, s_tr = load_split(args.data, 'train')
    x_va, y_va, _ = load_split(args.data, 'val')
    x_te, y_te, s_te = load_split(args.data, 'test')
    x_tr = power_normalize(x_tr)
    x_va = power_normalize(x_va)
    x_te = power_normalize(x_te)
    if args.min_snr > -100:
        keep = s_tr >= args.min_snr
        x_tr, y_tr = x_tr[keep], y_tr[keep]
        print('按 min_snr=%d 过滤后训练样本 %d（原 %d）' % (args.min_snr, len(y_tr), len(keep)))
    if args.feat == 'iq_amp_dphi' and args.arch != 'cnn_b_feat':
        raise SystemExit('feat=iq_amp_dphi 需要配 --arch cnn_b_feat')
    x_tr = to_model_input(x_tr, args.feat)
    x_va = to_model_input(x_va, args.feat)
    x_te = to_model_input(x_te, args.feat)
    print('train %s  val %s  test %s' % (x_tr.shape, x_va.shape, x_te.shape))

    net = NETS[args.arch](keep_prob=args.dropout)
    if args.resume:
        ms.load_param_into_net(net, ms.load_checkpoint(args.resume))
        print('从 %s 继续训练' % args.resume)
    n_params = int(sum(np.prod(p.shape) for p in net.get_parameters()))
    print('arch=%s 参数量 %.3f M  (%.1f K)' % (args.arch, n_params / 1e6, n_params / 1e3))

    steps_per_epoch = x_tr.shape[0] // args.batch
    total_steps = steps_per_epoch * args.epochs
    lrs = make_lr_array(total_steps, args.lr, args.min_lr, steps_per_epoch * args.warmup)
    opt = nn.AdamWeightDecay(net.trainable_params(),
                             learning_rate=Tensor(lrs), weight_decay=args.wd)
    loss_fn = nn.CrossEntropyLoss(reduction='mean', label_smoothing=args.ls)

    def forward(x, y):
        return loss_fn(net(x), y)

    grad_fn = ms.value_and_grad(forward, None, opt.parameters)

    best_acc, curve, t0 = -1.0, [], time.time()
    for ep in range(1, args.epochs + 1):
        ep_t0 = time.time()
        xt = augment(x_tr, rng, args.aug) if args.aug > 0 else x_tr
        xt = to_model_input(xt, args.feat)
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
        curve.append({'epoch': ep, 'train_loss': loss_sum / max(n_step, 1), 'val_acc': acc_va,
                      'lr': float(lrs[(ep - 1) * steps_per_epoch]),
                      'epoch_seconds': round(time.time() - ep_t0, 1)})
        tag = ''
        if acc_va > best_acc:
            best_acc = acc_va
            ms.save_checkpoint(net, os.path.join(out_dir, 'best.ckpt'))
            tag = ' *'
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print('epoch %3d  loss %.4f  val_acc %.4f  (%.1fs)%s'
                  % (ep, curve[-1]['train_loss'], acc_va, time.time() - ep_t0, tag))
    train_sec = time.time() - t0

    # 载入 val 最优权重做最终测试
    param_dict = ms.load_checkpoint(os.path.join(out_dir, 'best.ckpt'))
    ms.load_param_into_net(net, param_dict)
    net.set_train(False)
    pred = predict(net, x_te).argmax(axis=1)
    acc = float((pred == y_te).mean())
    snr_acc = {str(int(k)): float((pred[s_te == k] == y_te[s_te == k]).mean())
               for k in sorted(set(s_te.tolist()))}
    cm = confusion(y_te, pred, 11)
    print('=== %s  test_acc = %.4f  (best_val %.4f)  用时 %.1fs' % (args.tag, acc, best_acc, train_sec))
    for k in sorted(snr_acc, key=lambda v: int(v)):
        print('   SNR %4s dB : %.4f' % (k, snr_acc[k]))

    metrics = {'arch': args.arch, 'epochs': args.epochs, 'batch': args.batch,
               'lr': args.lr, 'min_lr': args.min_lr, 'warmup': args.warmup, 'wd': args.wd,
               'ls': args.ls, 'aug': args.aug, 'dropout': args.dropout, 'seed': args.seed,
               'min_snr': args.min_snr, 'feat': args.feat,
               'params_M': n_params / 1e6, 'train_seconds': train_sec,
               'test_acc': acc, 'val_best_acc': best_acc, 'per_snr_acc': snr_acc,
               'confusion_matrix': cm.tolist(), 'mods': MODS,
               'per_class_prf': prf(cm), 'curve': curve}
    with open(os.path.join(out_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 曲线
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        ep_x = [c['epoch'] for c in curve]
        plt.plot(ep_x, [c['val_acc'] for c in curve], marker='o', ms=3, label='val acc')
        plt.plot(ep_x, [c['train_loss'] for c in curve], marker='.', ms=2, label='train loss')
        plt.xlabel('epoch'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'curve_val_acc.png'), dpi=150); plt.close()
        plt.figure(figsize=(6, 4))
        ks = sorted(snr_acc, key=lambda v: int(v))
        plt.plot([int(k) for k in ks], [snr_acc[k] for k in ks], marker='s', ms=3)
        plt.xlabel('SNR/dB'); plt.ylabel('acc'); plt.ylim(0, 1); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'curve_snr_acc.png'), dpi=150); plt.close()
    except Exception as e:
        print('[warn] 画图跳过:', e)

    ms.save_checkpoint(net, os.path.join(out_dir, 'net.ckpt'))
    if args.export:
        from main import export_and_convert
        export_and_convert(net, out_dir, args.soc_version)
    print('产物目录：%s' % out_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--out', default='out/c3')
    ap.add_argument('--tag', default='')
    ap.add_argument('--arch', default='cnn_b', choices=list(NETS))
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--min-lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--ls', type=float, default=0.05, help='label smoothing')
    ap.add_argument('--aug', type=int, default=1, choices=[0, 1, 2])
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--min-snr', type=int, default=-100,
                    help='训练时丢弃低于该 SNR(dB) 的样本；-100 表示不丢')
    ap.add_argument('--feat', default='iq', choices=['iq', 'iq_amp_dphi'],
                    help='iq=原 2x128；iq_amp_dphi=4x128 加 |r| 和 Δφ')
    ap.add_argument('--resume', default='', help='从已有 ckpt 继续训练（微调用）')
    ap.add_argument('--device', default='CPU', choices=['Ascend', 'CPU', 'GPU'])
    ap.add_argument('--soc-version', default='Ascend310B4')
    ap.add_argument('--export', action='store_true', help='训练后导出 ONNX 并尝试 atc 转 OM')
    args = ap.parse_args()
    if not args.tag:
        args.tag = '%s_e%d_lr%s_aug%d_ls%s_s%d' % (args.arch, args.epochs, args.lr, args.aug, args.ls, args.seed)
    run(args)


if __name__ == '__main__':
    main()