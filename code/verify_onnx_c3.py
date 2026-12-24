# -*- coding: utf-8 -*-
"""只用 onnxruntime + numpy 复核导出的 ONNX（不 import mindspore，避免两个推理库 DLL 冲突）

用法：
    python code/verify_onnx_c3.py --onnx out/c3/<tag>/net.onnx --data data [--ms-logits out/c3/<tag>/logits_ms500.npy]
输出/更新：<onnx 同目录>/onnx_info.json
"""
import argparse
import hashlib
import json
import os

import numpy as np


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--data', default='data')
    ap.add_argument('--ms-logits', default='', help='MindSpore 对测试集前 N 条的 logits npy（可选，用于数值对比）')
    ap.add_argument('--verify-n', type=int, default=500)
    args = ap.parse_args()

    import onnxruntime as ort
    sess = ort.InferenceSession(args.onnx, providers=['CPUExecutionProvider'])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print('ORT 输入: %s %s %s' % (inp.name, inp.shape, inp.type))
    print('ORT 输出: %s %s %s' % (out.name, out.shape, out.type))

    x = np.load(os.path.join(args.data, 'X_test.npy')).astype(np.float32).reshape(-1, 1, 2, 128)
    y = np.load(os.path.join(args.data, 'Y_test.npy')).astype(np.int64)
    s = np.load(os.path.join(args.data, 'S_test.npy')).astype(np.int64)
    # 与训练一致：按样本功率归一化（B 的数据本身已是 1，这里再做一次是无害的）
    p = np.mean(np.square(x), axis=(1, 2, 3), keepdims=True) + 1e-12
    x = (x / np.sqrt(p)).astype(np.float32)

    # ms.export 默认把 batch 维固定成 1；只有模型声明了动态 batch 才用 512 打包跑
    dyn = isinstance(inp.shape[0], str) or inp.shape[0] is None
    bs = 512 if dyn else int(inp.shape[0])
    preds = []
    for i in range(0, x.shape[0], bs):
        preds.append(sess.run(None, {inp.name: x[i:i + bs]})[0].argmax(1))
    pred = np.concatenate(preds)
    acc = float((pred == y).mean())
    snr_acc = {str(int(k)): float((pred[s == k] == y[s == k]).mean()) for k in sorted(set(s.tolist()))}
    print('onnxruntime 全测试集 test_acc = %.4f  (n=%d)' % (acc, len(y)))
    print('分 SNR: ' + '  '.join('%s:%.3f' % (k, v) for k, v in snr_acc.items()))

    info_path = os.path.join(os.path.dirname(args.onnx), 'onnx_info.json')
    info = json.load(open(info_path, encoding='utf-8')) if os.path.exists(info_path) else {}
    info.update({'onnx': args.onnx, 'onnx_bytes': os.path.getsize(args.onnx), 'onnx_md5': md5(args.onnx),
                 'input_name': inp.name, 'input_shape': list(inp.shape),
                 'onnx_test_acc': acc, 'onnx_per_snr_acc': snr_acc})

    if args.ms_logits and os.path.exists(args.ms_logits):
        ms_logits = np.load(args.ms_logits)
        n = ms_logits.shape[0]
        ort_logits = np.concatenate([sess.run(None, {inp.name: x[i:i + bs]})[0] for i in range(0, n, bs)])
        diff = float(np.max(np.abs(ms_logits - ort_logits)))
        agree = float((ms_logits.argmax(1) == ort_logits.argmax(1)).mean())
        print('MindSpore vs onnxruntime（前 %d 条）：最大绝对差 %.3e，预测一致率 %.4f' % (n, diff, agree))
        info.update({'max_abs_diff': diff, 'pred_agree': agree})

    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print('已更新 %s' % info_path)


if __name__ == '__main__':
    main()