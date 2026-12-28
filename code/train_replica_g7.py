# -*- coding: utf-8 -*-
"""G 任务辅助脚本 2/3：同分布复现模型（cnn_tiny_atc 结构的 PyTorch 复现 + 训练 + 导出 ONNX）

为什么需要它：
- 仓库交付主模型 cnn_b 只在真实 RML2016.10a 上训练（真实测试集尚未随仓库分发），
  唯一的本地测试集是仿真 3300 条，cnn_b 在它上面只有 ~0.16（跨分布，接近随机），
  用它测「量化前后精度差」信噪比太低。
- 所以按 repo/code/main.py 的 TinyAtcCNN 结构、训练配方（Adam lr=1e-3, wd=1e-4,
  batch=256, 30 epoch）和确定性仿真训练集 15400 条（由 prep_synth_g7.py 复现）训练一个
  同分布模型，作为「同分布辅助对照」，专门用来测 FP32→FP16/INT8 的精度敏感度。
- 该模型不是上板交付物，只作量化敏感度对照；上板口径仍以 D 的 board_cnn_tiny_atc.json 为准。

用法（在仓库根目录运行）：
    python code/train_replica_g7.py --data synth_data --out out/replica --epochs 30 --seed 2026
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn


class TinyAtcCNN(nn.Module):
    """与 repo/code/main.py 的 TinyAtcCNN（cnn_tiny_atc）逐层一致：
    Conv(1->24,k=(2,3),valid) -> ReLU -> Conv(24->24,k=(1,3),same) -> ReLU
    -> MaxPool(1,2) -> Dropout -> Conv(24->24,k=(1,3),same) -> ReLU -> MaxPool(1,2)
    -> Flatten(24*1*31) -> Dense(64) -> ReLU -> Dense(11)
    """

    def __init__(self, num_class=11, keep_prob=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=(2, 3), padding=0, bias=True),
            nn.ReLU(),
            nn.Conv2d(24, 24, kernel_size=(1, 3), padding=(0, 1), bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(p=keep_prob),
            nn.Conv2d(24, 24, kernel_size=(1, 3), padding=(0, 1), bias=True),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(24 * 1 * 31, 64, bias=True),
            nn.ReLU(),
            nn.Dropout(p=keep_prob),
            nn.Linear(64, num_class, bias=True),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def load_split(data_dir, name):
    x = np.load(os.path.join(data_dir, 'X_%s.npy' % name))
    y = np.load(os.path.join(data_dir, 'Y_%s.npy' % name))
    s = np.load(os.path.join(data_dir, 'S_%s.npy' % name))
    x = x.reshape(-1, 1, 2, 128).astype(np.float32)
    return x, y.astype(np.int64), s.astype(np.int16)


@torch.no_grad()
def predict(net, x, bs=512):
    net.eval()
    outs = []
    for i in range(0, len(x), bs):
        outs.append(net(torch.from_numpy(x[i:i + bs])).numpy())
    return np.concatenate(outs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='synth_data')
    ap.add_argument('--out', default='out/replica')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    x_tr, y_tr, _ = load_split(args.data, 'train')
    x_va, y_va, _ = load_split(args.data, 'val')
    x_te, y_te, s_te = load_split(args.data, 'test')
    print('train %s val %s test %s' % (x_tr.shape, x_va.shape, x_te.shape), flush=True)

    net = TinyAtcCNN()
    n_params = sum(p.numel() for p in net.parameters())
    print('参数量 %d (%.3f M)' % (n_params, n_params / 1e6), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.wd)
    loss_fn = nn.CrossEntropyLoss()

    rng = np.random.default_rng(args.seed)
    n = len(x_tr)
    curve, best_acc, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        idx = rng.permutation(n)
        tot, cnt = 0.0, 0
        for i in range(0, n - args.batch + 1, args.batch):
            b = idx[i:i + args.batch]
            xb = torch.from_numpy(x_tr[b])
            yb = torch.from_numpy(y_tr[b])
            opt.zero_grad()
            out = net(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(b)
            cnt += len(b)
        logits = predict(net, x_va)
        acc_va = float((logits.argmax(1) == y_va).mean())
        curve.append({'epoch': ep, 'train_loss': tot / cnt, 'val_acc': acc_va})
        if acc_va > best_acc:
            best_acc = acc_va
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        print('epoch %2d  loss %.4f  val_acc %.4f' % (ep, tot / cnt, acc_va), flush=True)
    train_sec = time.time() - t0

    net.load_state_dict(best_state)
    logits = predict(net, x_te)
    pred = logits.argmax(1)
    acc = float((pred == y_te).mean())
    snr_acc = {str(int(k)): float((pred[s_te == k] == y_te[s_te == k]).mean())
               for k in sorted(set(s_te.tolist()))}
    cm = np.zeros((11, 11), dtype=np.int64)
    for t, p in zip(y_te, pred):
        cm[t, p] += 1
    print('best val %.4f | test_acc %.4f | %.1fs' % (best_acc, acc, train_sec), flush=True)

    torch.save({'state_dict': net.state_dict(), 'val_best_acc': best_acc},
               os.path.join(args.out, 'best.pt'))
    # 导出 ONNX（opset 13，与量化脚本口径一致；输入 x (1,1,2,128) float32）
    onnx_path = os.path.join(args.out, 'net.onnx')
    dummy = torch.zeros(1, 1, 2, 128, dtype=torch.float32)
    torch.onnx.export(net, dummy, onnx_path, input_names=['x'], output_names=['logits'],
                      opset_version=13, do_constant_folding=True, dynamo=False)
    import onnx
    onnx.checker.check_model(onnx.load(onnx_path))

    json.dump({'arch': 'cnn_tiny_atc (PyTorch replica)', 'params': n_params,
               'epochs': args.epochs, 'batch': args.batch, 'lr': args.lr, 'wd': args.wd,
               'seed': args.seed, 'train_seconds': train_sec, 'val_best_acc': best_acc,
               'test_acc': acc, 'per_snr_acc': snr_acc,
               'confusion_matrix': cm.tolist(), 'curve': curve,
               'onnx_bytes': os.path.getsize(onnx_path)},
              open(os.path.join(args.out, 'metrics.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
