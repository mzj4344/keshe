# -*- coding: utf-8 -*-
"""把 train_c3.py 训好的 ckpt 导成 ONNX（给 D 转 OM）

用法（仓库根目录）：
    python code/export_c3.py --arch cnn_b --ckpt out/c3/<tag>/best.ckpt --out out/c3/<tag> --data data
    # 再单独复核（纯 onnxruntime 进程，不 import mindspore）：
    python code/verify_onnx_c3.py --onnx out/c3/<tag>/net.onnx --data data --ms-logits out/c3/<tag>/logits_ms500.npy

本脚本输出：
    <out>/net.onnx              输入 (1,1,2,128) float32，输出 (1,11) logits，类别顺序 = meta.json mods
    <out>/logits_ms500.npy      测试集前 N 条 MindSpore logits，供 verify_onnx_c3.py 做数值对比
    <out>/onnx_info.json        文件大小 / md5 / 输入输出规格 / 类别顺序
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import mindspore as ms
from mindspore import Tensor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_c3 import NETS, load_split, power_normalize  # noqa: E402

ms.set_context(mode=ms.GRAPH_MODE, device_target='CPU')


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='cnn_b')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data', default='data')
    ap.add_argument('--dropout', type=float, default=0.3)
    ap.add_argument('--verify-n', type=int, default=500)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    net = NETS[args.arch](keep_prob=args.dropout)
    ms.load_param_into_net(net, ms.load_checkpoint(args.ckpt))
    net.set_train(False)

    prefix = os.path.join(args.out, 'net')
    ms.export(net, Tensor(np.zeros((1, 1, 2, 128), np.float32)),
              file_name=prefix, file_format='ONNX')
    onnx_path = prefix + '.onnx'

    x_te, y_te, _ = load_split(args.data, 'test')
    x_te = power_normalize(x_te)
    n = min(args.verify_n, x_te.shape[0])
    logits = net(Tensor(x_te[:n])).asnumpy().astype(np.float32)
    np.save(os.path.join(args.out, 'logits_ms%d.npy' % n), logits)

    info = {'arch': args.arch, 'ckpt': os.path.basename(args.ckpt), 'onnx': onnx_path,
            'onnx_bytes': os.path.getsize(onnx_path), 'onnx_md5': md5(onnx_path),
            'input_shape': [1, 1, 2, 128], 'input_dtype': 'float32', 'output_shape': [1, 11],
            'class_order': json.load(open(os.path.join(args.data, 'meta.json'), encoding='utf-8'))['mods']}
    with open(os.path.join(args.out, 'onnx_info.json'), 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print('ONNX: %s  %.0f KB  md5=%s' % (onnx_path, info['onnx_bytes'] / 1024, info['onnx_md5']))
    print('已存 test 前 %d 条 MindSpore logits 供数值复核' % n)


if __name__ == '__main__':
    main()