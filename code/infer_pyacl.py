# -*- coding: utf-8 -*-
"""Atlas 200I DK A2 板端推理：pyACL 直接加载 OM 模型

为什么用 pyACL 而不是 MindSpore Lite
    OM 模型是 CANN 的离线模型，板端镜像自带 CANN 运行库和 pyACL，直接用 acl 接口
    加载即可，不依赖 MindSpore Lite 的 Ascend 后端版本匹配问题，链路最稳。
    （若组内想用 MindSpore Lite，也可用 mindspore_lite.Model 加 Ascend device 加载 OM，
      接口不同但指标口径一致。）

用法（板端）
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
    python3 infer_pyacl.py --model ../out/cnn_shallow_om.om --data ../data
    python3 infer_pyacl.py --model ../out/cnn_shallow_om.om --data ../data --runs 200 --demo 10
    python3 infer_pyacl.py --model ../out/cnn_shallow_om.om --bin sample.bin   # 单条 bin 演示

输出
    板端总体准确率、分 SNR 准确率、时延统计（均值/P50/P99）、吞吐；
    --demo N 打印前 N 条逐样本结果，用于录制演示视频。
"""
import argparse
import json
import os
import statistics
import time

import numpy as np

try:
    import acl
except ImportError:
    raise SystemExit('未找到 acl 模块，先执行：source /usr/local/Ascend/ascend-toolkit/set_env.sh')

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def _ptr(arr):
    """numpy -> host 指针"""
    try:
        return acl.util.numpy_to_ptr(arr)
    except AttributeError:
        return arr.ctypes.data


def _check(ret, what):
    if ret != 0:
        raise RuntimeError('%s 失败，错误码 %s' % (what, ret))


class OmModel(object):
    def __init__(self, model_path, device_id=0):
        _check(acl.init(), 'acl.init')
        _check(acl.rt.set_device(device_id), 'set_device')
        self.context, ret = acl.rt.create_context(device_id)
        _check(ret, 'create_context')
        self.model_id, ret = acl.mdl.load_from_file(model_path)
        _check(ret, 'load_from_file')
        self.desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(self.desc, self.model_id), 'get_desc')

        # 输入数据集
        self.in_ds = acl.mdl.create_dataset()
        self.in_size = acl.mdl.get_input_size_by_index(self.desc, 0)
        self.in_buf, ret = acl.rt.malloc(self.in_size, ACL_MEM_MALLOC_HUGE_FIRST)
        _check(ret, 'malloc input')
        data = acl.create_data_buffer(self.in_buf, self.in_size)
        _check(acl.mdl.add_dataset_buffer(self.in_ds, data), 'add input buffer')

        # 输出数据集
        self.out_ds = acl.mdl.create_dataset()
        self.out_size = acl.mdl.get_output_size_by_index(self.desc, 0)
        self.out_buf, ret = acl.rt.malloc(self.out_size, ACL_MEM_MALLOC_HUGE_FIRST)
        _check(ret, 'malloc output')
        data = acl.create_data_buffer(self.out_buf, self.out_size)
        _check(acl.mdl.add_dataset_buffer(self.out_ds, data), 'add output buffer')

        self.input_num = acl.mdl.get_num_inputs(self.desc)
        self.output_num = acl.mdl.get_num_outputs(self.desc)
        print('[acl] 模型 %s 输入 %d 个(%d B) 输出 %d 个(%d B)'
              % (os.path.basename(model_path), self.input_num, self.in_size,
                 self.output_num, self.out_size))

    def infer(self, sample):
        """sample: (1,1,2,128) 或 (2,128) 的 float32 数组，返回 logits"""
        x = np.ascontiguousarray(sample, dtype=np.float32)
        if x.nbytes != self.in_size:
            raise ValueError('输入字节数 %d 与模型要求 %d 不符' % (x.nbytes, self.in_size))
        _check(acl.rt.memcpy(self.in_buf, self.in_size, _ptr(x), x.nbytes,
                             ACL_MEMCPY_HOST_TO_DEVICE), 'memcpy H2D')
        _check(acl.mdl.execute(self.model_id, self.in_ds, self.out_ds), 'execute')
        # 输出位宽按字节数自动判断（11 类，44 B 为 fp32，22 B 为 fp16）
        dtype = np.float16 if (self.out_size // 11) == 2 else np.float32
        out = np.empty(self.out_size // np.dtype(dtype).itemsize, dtype=dtype)
        _check(acl.rt.memcpy(_ptr(out), out.nbytes, self.out_buf, self.out_size,
                             ACL_MEMCPY_DEVICE_TO_HOST), 'memcpy D2H')
        return out.astype(np.float32)

    def close(self):
        for fn in (lambda: acl.mdl.destroy_dataset(self.in_ds),
                   lambda: acl.mdl.destroy_dataset(self.out_ds),
                   lambda: acl.rt.free(self.in_buf),
                   lambda: acl.rt.free(self.out_buf),
                   lambda: acl.mdl.unload(self.model_id),
                   lambda: acl.mdl.destroy_desc(self.desc),
                   lambda: acl.rt.destroy_context(self.context),
                   lambda: acl.rt.reset_device(0),
                   acl.finalize):
            try:
                fn()
            except Exception:
                pass


def pct(vals, q):
    vals = sorted(vals)
    if not vals:
        return float('nan')
    k = min(len(vals) - 1, int(round(q * (len(vals) - 1))))
    return vals[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='.om 模型路径')
    ap.add_argument('--data', default='../data', help='含 X_test.npy / Y_test.npy / S_test.npy 的目录')
    ap.add_argument('--bin', default='', help='单条输入 bin（1x1x2x128 float32，共 1024 个 float）')
    ap.add_argument('--runs', type=int, default=200, help='时延测量样本数')
    ap.add_argument('--limit', type=int, default=0, help='只测前 N 条（0 表示整个测试集）')
    ap.add_argument('--demo', type=int, default=0, help='打印前 N 条逐样本结果')
    ap.add_argument('--json-out', default='', help='把板端指标写到 json')
    args = ap.parse_args()

    net = OmModel(args.model)
    mods = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
            'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
    if os.path.exists(os.path.join(args.data, 'meta.json')):
        mods = json.load(open(os.path.join(args.data, 'meta.json'), encoding='utf-8'))['mods']

    # 单条 bin 演示
    if args.bin:
        x = np.fromfile(args.bin, dtype=np.float32).reshape(1, 1, 2, 128)
        t0 = time.perf_counter()
        logits = net.infer(x)
        dt = (time.perf_counter() - t0) * 1000
        prob = np.exp(logits - logits.max())
        prob = prob / prob.sum()
        print('输入 %s -> 预测 %s  置信度 %.4f  单次时延 %.3f ms'
              % (args.bin, mods[int(logits.argmax())], float(prob.max()), dt))
        net.close()
        return

    x = np.load(os.path.join(args.data, 'X_test.npy'))
    y = np.load(os.path.join(args.data, 'Y_test.npy'))
    s = np.load(os.path.join(args.data, 'S_test.npy'))
    if args.limit:
        x, y, s = x[:args.limit], y[:args.limit], s[:args.limit]
    x = x.reshape(-1, 1, 2, 128).astype(np.float32)

    # 预热（首帧包含算子初始化，不参与统计）
    for i in range(min(20, x.shape[0])):
        net.infer(x[i:i + 1])

    lat, preds = [], np.empty(x.shape[0], dtype=np.int64)
    t_start = time.perf_counter()
    for i in range(x.shape[0]):
        t0 = time.perf_counter()
        logits = net.infer(x[i:i + 1])
        lat.append((time.perf_counter() - t0) * 1000)
        preds[i] = int(logits.argmax())
    total = time.perf_counter() - t_start

    acc = float((preds == y).mean())
    snr_acc = {}
    for snr in sorted(set(s.tolist())):
        m = s == snr
        snr_acc[str(int(snr))] = float((preds[m] == y[m]).mean())

    print('=' * 60)
    print('板端测试集准确率 : %.4f  (%d 条)' % (acc, x.shape[0]))
    print('单次推理时延     : 均值 %.3f ms | P50 %.3f ms | P99 %.3f ms | 最小值 %.3f ms'
          % (statistics.mean(lat), pct(lat, .5), pct(lat, .99), min(lat)))
    print('吞吐             : %.1f 样本/s（端到端，含 host-device 拷贝）'
          % (x.shape[0] / total))
    print('分 SNR 准确率    :')
    for k in sorted(snr_acc, key=lambda v: int(v)):
        print('   %4s dB : %.4f' % (k, snr_acc[k]))
    if args.demo:
        print('-' * 60)
        for i in range(min(args.demo, x.shape[0])):
            print('#%03d 真实 %-7s 预测 %-7s SNR %4d dB  %.3f ms'
                  % (i, mods[int(y[i])], mods[int(preds[i])], int(s[i]), lat[i]))

    if args.json_out:
        json.dump({'model': os.path.basename(args.model), 'acc': acc,
                   'latency_ms': {'mean': statistics.mean(lat),
                                  'p50': pct(lat, .5), 'p99': pct(lat, .99),
                                  'min': min(lat)},
                   'throughput': x.shape[0] / total,
                   'per_snr_acc': snr_acc, 'n': int(x.shape[0])},
                  open(args.json_out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print('已写出', args.json_out)

    net.close()


if __name__ == '__main__':
    main()
