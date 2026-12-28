# -*- coding: utf-8 -*-
"""Atlas 200I DK A2 板端推理：pyACL 直接加载 OM 模型

用法（板端）
    source /usr/local/Ascend/cann-9.1.0/set_env.sh   # 必须 source 与驱动配套的这套 CANN。
    # 7041 实测：驱动 25.5.0 只有 /dev/svm0，旧的 ascend-toolkit(7.0.RC1) 找不到 /dev/devmm_svm，
    # set_device 会返回 507033；换 cann-9.1.0 的 set_env.sh 后 set_device=0。先跑 bash code/board_check.sh 确认。
    python3 infer_pyacl.py --model net_om.om --data data
    python3 infer_pyacl.py --model net_om.om --data data --runs 200 --demo 10
    python3 infer_pyacl.py --model net_om.om --bin sample.bin
"""
import argparse
import hashlib
import json
import os
import statistics
import time

import numpy as np

try:
    import acl
except ImportError:
    raise SystemExit('未找到 acl 模块，先 source 与驱动配套的 CANN 环境（7041 上是 /usr/local/Ascend/cann-9.1.0/set_env.sh），'
                     '可先跑 bash code/board_check.sh 看哪套 CANN 能 set_device=0')

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def md5sum(path, chunk=1 << 20):
    """模型文件 md5：写进 json，区分同一模型的不同 OM（FP16 主用 / FP32 对照）"""
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _ptr(arr):
    """numpy -> host 指针"""
    try:
        return acl.util.numpy_to_ptr(arr)
    except AttributeError:
        return arr.ctypes.data


def _check(ret, what):
    """检查返回码。兼容两种 pyACL 形态：
    - 旧版（CANN 7.x）：直接返回 int 错误码
    - 新版（CANN 9.x）：有些接口返回 (value/ptr, ret)，错误码是元组最后一个元素
      （实测 9.1.0 的 create_context / load_from_file / malloc / add_dataset_buffer 都是元组）
    """
    if isinstance(ret, tuple):
        ret = ret[-1]
    if ret != 0:
        raise RuntimeError('%s 失败，错误码 %s' % (what, ret))


def _unwrap(ret):
    """兼容 pyACL 返回值形态：单值 或 (value, ret)"""
    if isinstance(ret, tuple) and len(ret) == 2:
        return ret[0], ret[1]
    return ret, 0


class OmModel(object):
    def __init__(self, model_path, device_id=0):
        ret = acl.init()
        _check(ret, 'acl.init')
        ret = acl.rt.set_device(device_id)
        _check(ret, 'set_device')

        ctx, ret = _unwrap(acl.rt.create_context(device_id))
        _check(ret, 'create_context')
        self.context = ctx
        try:
            acl.rt.set_context(ctx)      # 9.x 需要显式设置当前 context；旧版没有也能跑
        except Exception:
            pass

        model_id, ret = _unwrap(acl.mdl.load_from_file(model_path))
        _check(ret, 'load_from_file')
        self.model_id = model_id

        self.desc = acl.mdl.create_desc()
        _check(acl.mdl.get_desc(self.desc, self.model_id), 'get_desc')

        # 输入数据集
        self.in_ds = acl.mdl.create_dataset()
        self.in_size = acl.mdl.get_input_size_by_index(self.desc, 0)
        in_buf, ret = _unwrap(acl.rt.malloc(self.in_size, ACL_MEM_MALLOC_HUGE_FIRST))
        _check(ret, 'malloc input')
        self.in_buf = in_buf
        data = acl.create_data_buffer(self.in_buf, self.in_size)
        _check(acl.mdl.add_dataset_buffer(self.in_ds, data), 'add input buffer')

        # 输出数据集
        self.out_ds = acl.mdl.create_dataset()
        self.out_size = acl.mdl.get_output_size_by_index(self.desc, 0)
        out_buf, ret = _unwrap(acl.rt.malloc(self.out_size, ACL_MEM_MALLOC_HUGE_FIRST))
        _check(ret, 'malloc output')
        self.out_buf = out_buf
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
    ap.add_argument('--data', default='data', help='含 X_test.npy / Y_test.npy / S_test.npy 的目录')
    ap.add_argument('--bin', default='', help='单条输入 bin（1x1x2x128 float32）')
    ap.add_argument('--runs', type=int, default=200, help='时延统计样本数（默认 200；0 表示用整个测试集）')
    ap.add_argument('--limit', type=int, default=0, help='只测前 N 条（0 表示整个测试集）')
    ap.add_argument('--demo', type=int, default=0, help='打印前 N 条逐样本结果')
    ap.add_argument('--json-out', default='', help='把板端指标写到 json')
    args = ap.parse_args()

    net = OmModel(args.model)
    mods = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
            'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
    if os.path.exists(os.path.join(args.data, 'meta.json')):
        mods = json.load(open(os.path.join(args.data, 'meta.json'), encoding='utf-8'))['mods']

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
    # 时延统计只用前 --runs 条（默认 200），避免把 3300 条的抖动混进「单次时延」
    lat_stat = lat[:args.runs] if 0 < args.runs < len(lat) else lat

    acc = float((preds == y).mean())
    snr_acc = {}
    for snr in sorted(set(s.tolist())):
        m = s == snr
        snr_acc[str(int(snr))] = float((preds[m] == y[m]).mean())

    print('=' * 60)
    print('板端测试集准确率 : %.4f  (%d 条)' % (acc, x.shape[0]))
    print('单次推理时延     : 均值 %.3f ms | P50 %.3f ms | P99 %.3f ms | 最小值 %.3f ms（%d 条）'
          % (statistics.mean(lat_stat), pct(lat_stat, .5), pct(lat_stat, .99), min(lat_stat), len(lat_stat)))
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
        out_dir = os.path.dirname(os.path.abspath(args.json_out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        json.dump({'model': os.path.basename(args.model),
                   'model_md5': md5sum(args.model),
                   'model_bytes': os.path.getsize(args.model),
                   'data': args.data, 'limit': int(args.limit), 'n': int(x.shape[0]),
                   'acc': acc,
                   'latency_ms': {'mean': statistics.mean(lat_stat),
                                  'p50': pct(lat_stat, .5), 'p99': pct(lat_stat, .99),
                                  'min': min(lat_stat), 'n_latency': len(lat_stat)},
                   'throughput': x.shape[0] / total,
                   'per_snr_acc': snr_acc},
                  open(args.json_out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
        print('已写出', args.json_out)

    net.close()


if __name__ == '__main__':
    main()