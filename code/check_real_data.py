# -*- coding: utf-8 -*-
"""校验真实 RML2016.10a 测试分片（GitHub Release data-v1 附件）

用法：
    python code/check_real_data.py --data data_real
    python code/check_real_data.py --data data_real --sha256

依赖：numpy（本机 Windows 或板端均可；板端先 source CANN 环境）
期望目录里有 4 个文件：X_test.npy / Y_test.npy / S_test.npy / meta.json
    X_test.npy  (33000, 2, 128) float32  —— channel0=I, channel1=Q，已做功率归一化
    Y_test.npy  (33000,)         int32    —— 调制类别序号（对应 meta.json 的 mods）
    S_test.npy  (33000,)         int16    —— SNR
    meta.json                            —— mods / snrs / counts

全部通过返回 0，否则返回 1 并列出失败项。
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

# B 的 prepare_data.py 按 sorted() 排出的类别顺序；也是 cnn_b ONNX 输出的维度顺序
EXPECT_MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
               'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
EXPECT_N = 33000
EXPECT_CLASSES = 11
EXPECT_SNRS = 20
FILES = ['X_test.npy', 'Y_test.npy', 'S_test.npy', 'meta.json']


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data_real', help='放 4 个文件的目录')
    ap.add_argument('--sha256', action='store_true', help='打印每个文件的 sha256（和 Release 说明对比）')
    args = ap.parse_args()

    errors = []

    def check(cond, ok_msg, bad_msg):
        if cond:
            print('  [PASS] ' + ok_msg)
        else:
            print('  [FAIL] ' + bad_msg)
            errors.append(bad_msg)

    print('== 0. 文件齐全 ==')
    for fn in FILES:
        p = os.path.join(args.data, fn)
        check(os.path.isfile(p), '%s 存在 (%d B)' % (fn, os.path.getsize(p) if os.path.isfile(p) else 0),
              '%s 缺失：%s' % (fn, p))
    if errors:
        print('\n结论：文件不全，先把 Release data-v1 的 4 个附件放到 %s' % args.data)
        return 1

    if args.sha256:
        print('\n== sha256 ==')
        for fn in FILES:
            print('  %s  %s' % (sha256(os.path.join(args.data, fn)), fn))

    print('\n== 1. meta.json ==')
    with open(os.path.join(args.data, 'meta.json'), 'r', encoding='utf-8') as f:
        meta = json.load(f)
    mods = meta.get('mods', [])
    check(mods == EXPECT_MODS, 'mods 顺序正确：%s' % ', '.join(mods),
          'mods 顺序不对：%r（期望 %r）' % (mods, EXPECT_MODS))
    check(len(meta.get('snrs', [])) == EXPECT_SNRS, 'snrs %d 档' % len(meta.get('snrs', [])),
          'snrs 数量不对：%d' % len(meta.get('snrs', [])))
    counts = meta.get('counts', {})
    check(counts.get('test') == EXPECT_N, 'counts.test = %s' % counts.get('test'),
          'counts.test 应为 %d，实际 %s' % (EXPECT_N, counts.get('test')))
    print('  (meta.counts = %s)' % counts)

    print('\n== 2. X_test.npy ==')
    x = np.load(os.path.join(args.data, 'X_test.npy'))
    check(x.shape == (EXPECT_N, 2, 128), 'shape %s' % (x.shape,), 'shape 应为 (33000, 2, 128)，实际 %s' % (x.shape,))
    check(x.dtype == np.float32, 'dtype %s' % x.dtype, 'dtype 应为 float32，实际 %s' % x.dtype)
    if x.shape == (EXPECT_N, 2, 128):
        p = np.mean(np.square(x.astype(np.float64)), axis=(1, 2))
        ok_norm = abs(float(p.mean()) - 1.0) < 0.02 and float(p.min()) > 0.98 and float(p.max()) < 1.02
        check(ok_norm, '每条样本功率≈1（min %.5f / mean %.5f / max %.5f）' % (p.min(), p.mean(), p.max()),
              '功率归一化异常：min %.4f / mean %.4f / max %.4f（应≈1）' % (p.min(), p.mean(), p.max()))

    print('\n== 3. Y_test.npy ==')
    y = np.load(os.path.join(args.data, 'Y_test.npy'))
    check(y.shape == (EXPECT_N,), 'shape %s' % (y.shape,), 'shape 应为 (33000,)，实际 %s' % (y.shape,))
    if y.shape == (EXPECT_N,):
        vals, cnt = np.unique(y, return_counts=True)
        check(list(vals) == list(range(EXPECT_CLASSES)), '类别 0..10 齐全', '类别不是 0..10：%s' % vals.tolist())
        check(bool(np.all(cnt == EXPECT_N // EXPECT_CLASSES)),
              '每类 %d 条' % (EXPECT_N // EXPECT_CLASSES), '每类条数不均：%s' % cnt.tolist())
        print('  每类条数：%s' % cnt.tolist())

    print('\n== 4. S_test.npy ==')
    s = np.load(os.path.join(args.data, 'S_test.npy'))
    check(s.shape == (EXPECT_N,), 'shape %s' % (s.shape,), 'shape 应为 (33000,)，实际 %s' % (s.shape,))
    if s.shape == (EXPECT_N,):
        vals, cnt = np.unique(s, return_counts=True)
        check(len(vals) == EXPECT_SNRS, 'SNR %d 档（%d .. %d dB）' % (len(vals), vals.min(), vals.max()),
              'SNR 档数不对：%d' % len(vals))
        check(bool(np.all(cnt == EXPECT_N // EXPECT_SNRS)),
              '每档 SNR %d 条' % (EXPECT_N // EXPECT_SNRS), '每档 SNR 条数不均：%s' % cnt.tolist())

    print('\n================ 结论 ================')
    if errors:
        print('FAIL：%d 项不通过，请对照上面 [FAIL] 行。' % len(errors))
        for e in errors:
            print('  - ' + e)
        return 1
    print('PASS：这就是 cnn_b 训练/评估用的那份真实测试集（33000 条，与云侧 test_acc 0.6088 同源）。')
    print('下一步（板端 7041）：')
    print('  source /usr/local/Ascend/cann-9.1.0/set_env.sh')
    print('  python3 code/infer_pyacl.py --model models/cnn_b/net_om.om --data %s --runs 200 --demo 10' % args.data)
    return 0


if __name__ == '__main__':
    sys.exit(main())
