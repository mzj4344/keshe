# -*- coding: utf-8 -*-
"""G 任务主脚本（第 7 部分）：量化评估 —— 精度 / 模型大小 / 推理耗时 权衡分析

做什么：
  1. 对两个 ONNX 模型做多方案量化，并在同一测试集 3300 条上评估精度、体积、CPU 单样本时延：
       - cnn_b（交付主模型，真实 RML 训练，仓库 models/cnn_b/net.onnx）
       - cnn_tiny_atc 复现模型（同分布辅助对照，out/replica/net.onnx，由 train_replica_g7.py 产出）
     量化方案：
       fp32             原模型（基线）
       fp16             onnxconverter-common float16 转换（模拟 NPU FP16 权重/激活）
       int8_dynamic     ORT quantize_dynamic（Conv->ConvInteger, Gemm->MatMulInteger）
       int8_static_qdq_minmax   静态 QDQ，QUInt8 激活 / QInt8 权重，per-channel，MinMax 标定
       int8_static_qdq_entropy  同上，Entropy 标定
       int8_static_qdq_pertensor 同上，per-tensor 权重（对照 per-channel 的作用）
       int8_static_qop_minmax   静态 QOperator（QLinearConv），MinMax 标定
  2. 指标：总体 acc、≥8dB / 0dB / 18dB acc、20 档 SNR acc、Macro-F1、11 类 F1、
          与 FP32 的预测一致率 / 翻转样本数 / McNemar 精确检验 p 值；
          文件大小、相对 FP32 体积比；单样本时延 mean/P50/P99、吞吐。
  3. 校准集规模敏感性（静态 INT8 MinMax）：每 (调制,SNR) 格取 k=1..5 条标定（220~1100 条），
     评估固定用测试集 3300 条。
  4. 输出 JSON / CSV / Excel / 图表，供量化评估对比表与风险说明直接引用。

数据口径（重要）：
  - 测试集：仓库仿真数据 3300 条（11 类 × 20 SNR × 15），已由 prep_synth_g7.py 核对与板端包
    board_pkg.tar.gz 里的 data/X_test.npy 逐元素一致（max|diff|=0）。
  - 标定集：仿真训练集 15400 条里按 (调制,SNR) 每格取 5 条 = 1100 条，与测试集严格隔离。
  - 12-28 增补：提交仓库后，用 --data <真实数据目录> --models cnn_b 可在真实
    RML2016.10a 测试集（33000 条，Release data-v1）上重跑同一套 7 方案量化，
    校准集取真实训练集 154000 条中每 (调制,SNR) 格 5 条 = 1100 条（--calib-k 可调）。

用法：
    python code/quant_eval_g7.py                      # 默认：仿真 3300 × 两个模型
    python code/quant_eval_g7.py --data ../真实数据/data --models cnn_b \
        --out out/g7_quant_eval_real                # 真实 33000 口径（仅 cnn_b）
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

# 路径约定：脚本位于仓库 code/，从仓库根目录运行（python code/quant_eval_g7.py）时
# ROOT = 仓库根目录；也兼容原先「G任务_量化评估/code」的独立目录布局。
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT if (ROOT / 'models' / 'cnn_b').exists() else (
    ROOT.parent / 'repo' if (ROOT.parent / 'repo' / 'models').exists() else ROOT)
DATA = ROOT / 'synth_data'
OUT = ROOT / 'out' / 'g7_quant_eval'
QMODELS = ROOT / 'out' / 'quant_models'

MODS = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK',
        'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
SNRS = list(range(-20, 20, 2))

QUANT_VARIANTS = [
    ('fp32', 'FP32（基线）'),
    ('fp16', 'FP16 权重/激活'),
    ('int8_dynamic', 'INT8 动态（权重静态+激活运行时）'),
    ('int8_static_qdq_minmax', 'INT8 静态 QDQ · MinMax · per-channel'),
    ('int8_static_qdq_entropy', 'INT8 静态 QDQ · Entropy · per-channel'),
    ('int8_static_qdq_pertensor', 'INT8 静态 QDQ · MinMax · per-tensor'),
    ('int8_static_qop_minmax', 'INT8 静态 QOperator · MinMax · per-channel'),
]


# ------------------------------------------------------------------ 基础工具
def make_session(path, threads=1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so,
                                providers=['CPUExecutionProvider'])


def ensure_opset13(src_path, dst_path):
    """ORT 静态量化 QDQ 需要 opset>=13（DequantizeLinear 的 axis 属性）；升级前后数值一致。"""
    m = onnx.load(str(src_path))
    if m.opset_import[0].version < 13:
        m.opset_import[0].version = 13
    onnx.save(m, str(dst_path))
    return dst_path


def quantize_fp16(src_path, dst_path):
    from onnxconverter_common import float16
    m = onnx.load(str(src_path))
    m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, str(dst_path))
    return dst_path


def quantize_dynamic(src_path, dst_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(str(src_path), str(dst_path), weight_type=QuantType.QInt8,
                     per_channel=True, op_types_to_quantize=['Conv', 'Gemm', 'MatMul'])
    return dst_path


def _calib_reader(xs, input_name='x'):
    from onnxruntime.quantization import CalibrationDataReader

    class R(CalibrationDataReader):
        def __init__(self):
            self.i = 0

        def get_next(self):
            if self.i >= len(xs):
                return None
            d = {input_name: xs[self.i]}
            self.i += 1
            return d

    return R()


def quantize_static(src13_path, dst_path, calib_x, fmt='qdq', method='minmax',
                    per_channel=True):
    from onnxruntime.quantization import (quantize_static, QuantFormat, QuantType,
                                         CalibrationMethod)
    fmt_map = {'qdq': QuantFormat.QDQ, 'qop': QuantFormat.QOperator}
    method_map = {'minmax': CalibrationMethod.MinMax, 'entropy': CalibrationMethod.Entropy,
                  'percentile': CalibrationMethod.Percentile}
    xs = [calib_x[i].reshape(1, 1, 2, 128).astype(np.float32) for i in range(len(calib_x))]
    quantize_static(str(src13_path), str(dst_path), calibration_data_reader=_calib_reader(xs),
                    quant_format=fmt_map[fmt],
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=per_channel, calibrate_method=method_map[method],
                    op_types_to_quantize=['Conv', 'Gemm', 'MatMul'])
    return dst_path


def onnx_op_stats(path):
    m = onnx.load(str(path))
    from collections import Counter
    c = Counter(n.op_type for n in m.graph.node)
    return dict(c)


def infer_all(sess, X, input_name='x'):
    """逐样本推理（batch=1，与板端单样本口径一致），返回 (N,11) logits float32。"""
    n = X.shape[0]
    out = np.empty((n, 11), dtype=np.float32)
    for i in range(n):
        x = X[i].reshape(1, 1, 2, 128)
        out[i] = sess.run(None, {input_name: x})[0][0]
    return out


def latency_stats(sess, X, input_name='x', warmup=30, timed=400):
    """单样本端到端 CPU 时延（含 ORT run 调用开销）：mean / P50 / P99 / min。"""
    for i in range(min(warmup, len(X))):
        sess.run(None, {input_name: X[i].reshape(1, 1, 2, 128)})
    ms = np.empty(timed, dtype=np.float64)
    for i in range(timed):
        x = X[i].reshape(1, 1, 2, 128)
        t0 = time.perf_counter_ns()
        sess.run(None, {input_name: x})
        ms[i] = (time.perf_counter_ns() - t0) / 1e6
    return {
        'mean': float(ms.mean()), 'p50': float(np.percentile(ms, 50)),
        'p99': float(np.percentile(ms, 99)), 'min': float(ms.min()),
        'max': float(ms.max()), 'n': int(timed), 'warmup': int(warmup),
    }


def throughput(sess, X, input_name='x', warmup=20):
    for i in range(warmup):
        sess.run(None, {input_name: X[i].reshape(1, 1, 2, 128)})
    t0 = time.perf_counter()
    for i in range(len(X)):
        sess.run(None, {input_name: X[i].reshape(1, 1, 2, 128)})
    dt = time.perf_counter() - t0
    return float(len(X) / dt), float(dt)


def evaluate(logits, y, s, ref_pred=None):
    pred = logits.argmax(1)
    res = {'test_acc': float((pred == y).mean())}
    res['high_snr_acc'] = float((pred[s >= 8] == y[s >= 8]).mean())
    res['low_snr_acc'] = float((pred[s <= -8] == y[s <= -8]).mean())
    per_snr = {str(int(k)): float((pred[s == k] == y[s == k]).mean()) for k in SNRS}
    res['per_snr_acc'] = per_snr
    # Macro-F1 / 每类 F1
    f1s = []
    per_class = {}
    for c in range(11):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        f1s.append(f1)
        per_class[MODS[c]] = {'p': float(p), 'r': float(r), 'f1': float(f1)}
    res['macro_f1'] = float(np.mean(f1s))
    res['per_class'] = per_class
    if ref_pred is not None:
        from scipy.stats import binomtest
        b = int(((ref_pred == y) & (pred != y)).sum())   # FP32 对、量化错
        c = int(((ref_pred != y) & (pred == y)).sum())   # FP32 错、量化对
        n = b + c
        pval = 1.0 if n == 0 else float(binomtest(min(b, c), n, 0.5).pvalue)
        res['agree_with_fp32'] = float((pred == ref_pred).mean())
        res['n_flip'] = int((pred != ref_pred).sum())
        res['n_correct_to_wrong'] = b
        res['n_wrong_to_correct'] = c
        res['mcnemar_p'] = pval
        res['retention_of_fp32_correct'] = float((pred[ref_pred == y] == y[ref_pred == y]).mean())
    return res, pred


def stratified_calib_indices(y_train, s_train, k_per_cell, seed=2026):
    """从训练集里按 (类别, SNR) 每格确定性地取前 k 条（先按 seed 打乱格内顺序）。"""
    rng = np.random.default_rng(seed)
    idx = []
    for c in range(11):
        for snr in SNRS:
            cand = np.where((y_train == c) & (s_train == snr))[0]
            cand = cand[rng.permutation(len(cand))]
            idx.extend(cand[:k_per_cell].tolist())
    return np.array(sorted(idx))


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--qmodels', default=str(QMODELS))
    ap.add_argument('--data', default=str(DATA),
                    help='测试/训练分片目录（X_test/Y_test/S_test/X_train/Y_train/S_train.npy）；'
                         '真实口径传 Release data-v1 解压目录')
    ap.add_argument('--models', default='cnn_b,replica_tiny_atc',
                    help='逗号分隔：cnn_b / replica_tiny_atc（真实口径只跑 cnn_b）')
    ap.add_argument('--calib-k', type=int, default=5,
                    help='标定集每 (调制,SNR) 格取 k 条，默认 5（=1100 条）')
    ap.add_argument('--calib-sens', choices=['on', 'off'], default='on',
                    help='是否跑校准集规模敏感性 k=1..5，默认 on')
    args = ap.parse_args()
    data_dir = Path(args.data).resolve()   # 后面会 chdir 到 qdir，先转绝对路径
    out_dir = Path(args.out).resolve()
    qdir = Path(args.qmodels).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'raw').mkdir(parents=True, exist_ok=True)
    qdir.mkdir(parents=True, exist_ok=True)
    os.chdir(qdir)   # ORT 量化 shape-inference 需要 ASCII 相对路径

    X_test = np.load(data_dir / 'X_test.npy').astype(np.float32)
    Y_test = np.load(data_dir / 'Y_test.npy').astype(np.int64)
    S_test = np.load(data_dir / 'S_test.npy').astype(np.int64)
    X_train = np.load(data_dir / 'X_train.npy').astype(np.float32)
    Y_train = np.load(data_dir / 'Y_train.npy').astype(np.int64)
    S_train = np.load(data_dir / 'S_train.npy').astype(np.int64)
    print('data_dir %s  test %s  train %s' % (data_dir, X_test.shape, X_train.shape), flush=True)

    # 标定集：每格 k 条（默认 5 → 1100 条；训练集切出，测试集完全不参与标定）
    calib_idx = stratified_calib_indices(Y_train, S_train, args.calib_k)
    calib_x = X_train[calib_idx]
    print('calibration %d 条（11 类 × 20 SNR × %d）' % (len(calib_x), args.calib_k), flush=True)

    cand_models = {
        'cnn_b': REPO / 'models' / 'cnn_b' / 'net.onnx',
        'replica_tiny_atc': ROOT / 'out' / 'replica' / 'net.onnx',
    }
    models = {}
    for mn in [x.strip() for x in args.models.split(',') if x.strip()]:
        if mn not in cand_models:
            raise SystemExit('未知模型名: %s（可选 %s）' % (mn, list(cand_models)))
        if not cand_models[mn].exists():
            print('跳过 %s：%s 不存在' % (mn, cand_models[mn]), flush=True)
            continue
        models[mn] = cand_models[mn]
    if not models:
        raise SystemExit('没有可评估的模型文件')

    all_results = {'meta': {}, 'models': {}}
    all_results['meta'] = {
        'date': time.strftime('%Y-%m-%d %H:%M:%S'),
        'python': sys.version.split()[0], 'platform': platform.platform(),
        'processor': platform.processor(), 'cpu_count': os.cpu_count(),
        'onnx': onnx.__version__, 'onnxruntime': ort.__version__,
        'numpy': np.__version__,
        'test_set': '%s/X_test.npy（%d 条）' % (args.data, X_test.shape[0]),
        'calib_set': '%s/X_train.npy 中每 (调制,SNR) 格 %d 条 = %d 条（与测试集隔离）'
                     % (args.data, args.calib_k, len(calib_x)),
        'latency_caliber': 'onnxruntime CPUExecutionProvider, intra/inter_op=1 线程, batch=1, '
                           'warmup 30 + 计时 400 次, 含 run 调用开销；吞吐=全量 %d 条循环'
                           % X_test.shape[0],
        'variants': dict(QUANT_VARIANTS),
    }

    for mname, mpath in models.items():
        print('\n==================== %s ====================' % mname, flush=True)
        mres = {'onnx_path': str(mpath), 'variants': {}}
        # ORT 量化接口的 shape-inference 在非 ASCII 路径下会失败：
        # 统一 chdir 到 qdir 并用 ASCII 相对文件名调用（前面已 os.chdir(qdir)）。
        import shutil
        fp32_rel = '%s_fp32.onnx' % mname
        shutil.copyfile(str(mpath), fp32_rel)
        op13_rel = '%s_opset13.onnx' % mname
        ensure_opset13(fp32_rel, op13_rel)

        # 生成各方案模型文件（相对 qdir 的 ASCII 文件名）
        variant_rels = {'fp32': fp32_rel}
        variant_rels['fp16'] = '%s_fp16.onnx' % mname
        quantize_fp16(fp32_rel, variant_rels['fp16'])
        variant_rels['int8_dynamic'] = '%s_int8_dynamic.onnx' % mname
        quantize_dynamic(fp32_rel, variant_rels['int8_dynamic'])
        variant_rels['int8_static_qdq_minmax'] = '%s_int8_static_qdq_minmax.onnx' % mname
        quantize_static(op13_rel, variant_rels['int8_static_qdq_minmax'], calib_x,
                        fmt='qdq', method='minmax', per_channel=True)
        variant_rels['int8_static_qdq_entropy'] = '%s_int8_static_qdq_entropy.onnx' % mname
        quantize_static(op13_rel, variant_rels['int8_static_qdq_entropy'], calib_x,
                        fmt='qdq', method='entropy', per_channel=True)
        variant_rels['int8_static_qdq_pertensor'] = '%s_int8_static_qdq_pertensor.onnx' % mname
        quantize_static(op13_rel, variant_rels['int8_static_qdq_pertensor'], calib_x,
                        fmt='qdq', method='minmax', per_channel=False)
        variant_rels['int8_static_qop_minmax'] = '%s_int8_static_qop_minmax.onnx' % mname
        quantize_static(op13_rel, variant_rels['int8_static_qop_minmax'], calib_x,
                        fmt='qop', method='minmax', per_channel=True)
        variant_files = {k: str(qdir / v) for k, v in variant_rels.items()}

        ref_pred = None
        ref_size = os.path.getsize(variant_files['fp32'])
        ref_acc = None
        fp32_logits = None
        for key, label in QUANT_VARIANTS:
            f = variant_files[key]
            sess = make_session(f)
            logits = infer_all(sess, X_test)
            if key == 'fp32':
                fp32_logits = logits
            metrics, pred = evaluate(logits, Y_test, S_test,
                                     None if key == 'fp32' else ref_pred)
            if key == 'fp32':
                ref_pred = pred
                ref_acc = metrics['test_acc']
            lat = latency_stats(sess, X_test)
            thr, thr_s = throughput(sess, X_test)
            size_b = os.path.getsize(f)
            rec = {
                'label': label,
                'file': os.path.relpath(f, str(ROOT)),
                'size_bytes': int(size_b), 'size_kb': round(size_b / 1024, 1),
                'size_ratio_vs_fp32': round(size_b / ref_size, 4),
                'size_reduction_pct': round((1 - size_b / ref_size) * 100, 1),
                'latency_ms': lat, 'throughput_sps': round(thr, 1),
                'throughput_total_s': round(thr_s, 4),
                'ops': onnx_op_stats(f),
                **metrics,
            }
            if key != 'fp32':
                rec['acc_delta_pp'] = round((metrics['test_acc'] - ref_acc) * 100, 3)
                rec['acc_relative_change_pct'] = round(
                    (metrics['test_acc'] - ref_acc) / max(ref_acc, 1e-9) * 100, 2)
            else:
                rec['acc_delta_pp'] = 0.0
                rec['acc_relative_change_pct'] = 0.0
            mres['variants'][key] = rec
            print('%-28s size %7.1f KB | acc %.4f (%+.2f pp) | ≥8dB %.4f | p50 %.3f ms | thr %.0f/s'
                  % (key, rec['size_kb'], rec['test_acc'], rec['acc_delta_pp'],
                     rec['high_snr_acc'], lat['p50'], rec['throughput_sps']), flush=True)

        # 保存 logits 便于复核
        np.save(out_dir / 'raw' / ('%s_logits_fp32.npy' % mname), fp32_logits)

        # ---------- 校准集规模敏感性（MinMax QDQ per-channel；--calib-sens off 可跳过）
        sens = []
        for k in ([1, 2, 3, 4, 5] if args.calib_sens == 'on' else []):
            ci = stratified_calib_indices(Y_train, S_train, k)
            dst_rel = '%s_int8_calib%d.onnx' % (mname, len(ci))
            quantize_static(op13_rel, dst_rel, X_train[ci], fmt='qdq', method='minmax',
                            per_channel=True)
            dst = qdir / dst_rel
            sess = make_session(dst)
            logits = infer_all(sess, X_test)
            em, _ = evaluate(logits, Y_test, S_test, ref_pred)
            sens.append({'k_per_cell': k, 'calib_n': int(len(ci)),
                         'size_kb': round(os.path.getsize(dst) / 1024, 1),
                         'test_acc': em['test_acc'],
                         'acc_delta_pp': round((em['test_acc'] - ref_acc) * 100, 3),
                         'high_snr_acc': em['high_snr_acc'],
                         'n_flip': em['n_flip']})
            print('  calib %4d 条 → acc %.4f (%+.2f pp)' % (len(ci), em['test_acc'], sens[-1]['acc_delta_pp']),
                  flush=True)
        mres['calib_sensitivity'] = sens
        all_results['models'][mname] = mres

    with open(out_dir / 'quant_eval_g7.json', 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print('\nJSON 已写出: %s' % (out_dir / 'quant_eval_g7.json'))


if __name__ == '__main__':
    main()
