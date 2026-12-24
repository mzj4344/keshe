# -*- coding: utf-8 -*-
"""加载 train_c3.py 保存的 ckpt，在测试集上按 SNR 区间打印混淆矩阵（只做诊断，不改模型）"""
import argparse
import os
import sys

import numpy as np
import mindspore as ms
from mindspore import Tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_c3 import NETS, MODS, load_split, power_normalize  # noqa: E402

ms.set_context(mode=ms.GRAPH_MODE, device_target='CPU')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--arch', default='cnn_b')
    ap.add_argument('--data', default='data')
    ap.add_argument('--snr-min', type=int, default=10)
    ap.add_argument('--snr-max', type=int, default=100)
    ap.add_argument('--dropout', type=float, default=0.3)
    args = ap.parse_args()

    x_te, y_te, s_te = load_split(args.data, 'test')
    x_te = power_normalize(x_te)
    net = NETS[args.arch](keep_prob=args.dropout)
    ms.load_param_into_net(net, ms.load_checkpoint(args.ckpt))
    net.set_train(False)

    outs = []
    for i in range(0, x_te.shape[0], 512):
        outs.append(net(Tensor(x_te[i:i + 512])).asnumpy())
    pred = np.concatenate(outs).argmax(1)

    m = (s_te >= args.snr_min) & (s_te <= args.snr_max)
    y, p = y_te[m], pred[m]
    cm = np.zeros((11, 11), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    print('SNR in [%d,%d]  acc=%.4f  n=%d' % (args.snr_min, args.snr_max, (y == p).mean(), m.sum()))
    print('%-8s' % '' + ' '.join('%7s' % s for s in MODS))
    for i in range(11):
        print('%-8s' % MODS[i] + ' '.join('%7d' % v for v in cm[i]) + '  recall=%.2f' % (cm[i, i] / max(cm[i].sum(), 1)))


if __name__ == '__main__':
    main()