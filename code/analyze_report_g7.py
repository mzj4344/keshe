# -*- coding: utf-8 -*-
"""G 任务汇总脚本：把 quant_eval_g7.json + 板端/云侧记录 整理成
   - 量化评估对比表（CSV / Excel 多 sheet / Markdown 片段）
   - 精度-体积-时延权衡图、分 SNR 曲线、板端对照、校准敏感性、类别 F1、翻转-边际分析图

用法：
    python code/analyze_report_g7.py
输出：
    out/g7_quant_eval/tables/*
    out/g7_quant_eval/charts/*
"""
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

# 路径约定：脚本位于仓库 code/，从仓库根目录运行（python code/analyze_report_g7.py）时
# ROOT = 仓库根目录；也兼容原先「G任务_量化评估/code」的独立目录布局。
ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT if (ROOT / 'models' / 'cnn_b').exists() else (
    ROOT.parent / 'repo' if (ROOT.parent / 'repo' / 'models').exists() else ROOT)
EVAL = ROOT / 'out' / 'g7_quant_eval'
TAB = EVAL / 'tables'
FIG = EVAL / 'charts'
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 160
plt.rcParams['savefig.dpi'] = 160

COLORS = {
    'fp32': '#5D6D7E', 'fp16': '#2E86DE', 'int8_dynamic': '#E67E22',
    'int8_static_qdq_minmax': '#27AE60', 'int8_static_qop_minmax': '#8E44AD',
    'int8_static_qdq_pertensor': '#16A085',
}
SHORT = {
    'fp32': 'FP32', 'fp16': 'FP16', 'int8_dynamic': 'INT8动态',
    'int8_static_qdq_minmax': 'INT8静态QDQ', 'int8_static_qop_minmax': 'INT8静态QOp',
    'int8_static_qdq_pertensor': 'INT8 per-tensor',
}
ORDER_MAIN = ['fp32', 'fp16', 'int8_static_qdq_minmax', 'int8_static_qop_minmax',
              'int8_static_qdq_pertensor', 'int8_dynamic']
MODELS = [('replica_tiny_atc', 'cnn_tiny_atc 复现模型（同分布辅助对照）'),
          ('cnn_b', 'cnn_b 交付主模型（跨分布参考）')]
MOD_CN = {'replica_tiny_atc': '复现tiny_atc', 'cnn_b': 'cnn_b'}


# ------------------------------------------------------------------ 读取
def load():
    d = json.load(open(EVAL / 'quant_eval_g7.json', encoding='utf-8'))
    board = json.load(open(REPO / 'docs' / '实验结果' / 'board_cnn_tiny_atc.json', encoding='utf-8'))
    cloud = json.load(open(REPO / 'docs' / '实验结果' / 'cnn_tiny_atc_metrics.json', encoding='utf-8'))
    rep = json.load(open(ROOT / 'out' / 'replica' / 'metrics.json', encoding='utf-8'))
    return d, board, cloud, rep


def ztest_prop(k1, n1, k2, n2):
    """两独立比例 z 检验（双尾），用于板端 vs 云侧精度差显著性。"""
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    z = (p1 - p2) / se
    pval = math.erfc(abs(z) / math.sqrt(2))
    return z, pval


def build_main_df(d, model):
    rows = []
    variants = d['models'][model]['variants']
    fp32 = variants['fp32']
    for k in ORDER_MAIN:
        v = variants[k]
        lat = v['latency_ms']
        rows.append({
            '方案': k,
            '方案说明': v['label'],
            '模型文件大小(KB)': v['size_kb'],
            '相对FP32体积比': v['size_ratio_vs_fp32'],
            '体积减小(%)': v['size_reduction_pct'],
            '总体准确率': round(v['test_acc'], 4),
            'Δ准确率(pp)': v['acc_delta_pp'],
            '相对精度变化(%)': v['acc_relative_change_pct'],
            '≥8dB准确率': round(v['high_snr_acc'], 4),
            '0dB准确率': round(v['per_snr_acc']['0'], 4),
            '18dB准确率': round(v['per_snr_acc']['18'], 4),
            'Macro-F1': round(v['macro_f1'], 4),
            '与FP32预测一致率(%)': round(v.get('agree_with_fp32', 1.0) * 100, 2),
            '翻转样本数(/3300)': int(v.get('n_flip', 0)),
            '对→错': int(v.get('n_correct_to_wrong', 0)),
            '错→对': int(v.get('n_wrong_to_correct', 0)),
            'McNemar p': round(v.get('mcnemar_p', 1.0), 4),
            '时延mean(ms)': round(lat['mean'], 4),
            '时延P50(ms)': round(lat['p50'], 4),
            '时延P99(ms)': round(lat['p99'], 4),
            '吞吐(样本/s)': round(v['throughput_sps'], 1),
        })
    return pd.DataFrame(rows)


def main():
    d, board, cloud, rep = load()
    meta = d['meta']
    v_repo = d['models']['replica_tiny_atc']['variants']
    v_cnnb = d['models']['cnn_b']['variants']

    # ================================================== 表1/表2 主表
    df_rep = build_main_df(d, 'replica_tiny_atc')
    df_cnnb = build_main_df(d, 'cnn_b')
    note_rep = ('口径：同分布仿真测试集（3300 条 = 11 类×20 SNR×15，与板端包 X_test 逐元素一致）；'
                '标定集来自仿真训练集每格 5 条=1100 条，与测试集隔离；复现模型 FP32 test_acc=0.3473，'
                '与组内云侧 cnn_tiny_atc 0.2955 / 板端 0.2691 同量级。')
    note_cnnb = ('口径：cnn_b 的真实训练/测试集是真实 RML2016.10a，但真实测试分片尚未随仓库 Release 分发；'
                 '本表精度列为它在仿真 3300 条上的跨分布参考值（FP32 仅 0.1576，接近随机 0.0909），'
                 '仅用于量化前后相对对比；真实口径 FP32 test_acc=0.6088 引用仓库记录，量化后需待真实数据复测。'
                 '体积、时延、翻转率不受此影响。')
    df_rep.to_csv(TAB / '表1_量化评估对比表_复现tiny_atc.csv', index=False, encoding='utf-8-sig')
    df_cnnb.to_csv(TAB / '表2_量化评估对比表_cnn_b.csv', index=False, encoding='utf-8-sig')

    # ================================================== 表3 板端实测对照
    snr_keys = sorted(cloud['per_snr_acc'], key=int)
    cloud_snr = [cloud['per_snr_acc'][k] for k in snr_keys]
    board_snr = [board['per_snr_acc'][k] for k in snr_keys]
    n_cell = 150  # 3300/22? -> 20 档 × 165 条? 实际 3300/20 = 165
    n_snr = 3300 // len(snr_keys)
    # 板端 vs 云侧显著性（总体 + 高 SNR 段）
    z_all, p_all = ztest_prop(round(board['acc'] * 3300), 3300, round(cloud['test_acc'] * 3300), 3300)
    hi_idx = [i for i, k in enumerate(snr_keys) if int(k) >= 8]
    hi_cloud = float(np.mean([cloud_snr[i] for i in hi_idx]))
    hi_board = float(np.mean([board_snr[i] for i in hi_idx]))
    n_hi = len(hi_idx) * n_snr
    z_hi, p_hi = ztest_prop(round(hi_board * n_hi), n_hi, round(hi_cloud * n_hi), n_hi)
    b18 = board['per_snr_acc']['18']
    c18 = cloud['per_snr_acc']['18']
    z_18, p_18 = ztest_prop(round(b18 * n_snr), n_snr, round(c18 * n_snr), n_snr)

    board_rows = [
        {'阶段/精度': '云侧 FP32（MindSpore 训练评估）', '模型': 'cnn_tiny_atc', '参数量(M)': cloud['params_M'],
         '文件': 'ONNX 209,650 B（204.7 KB）', 'test_acc': round(cloud['test_acc'], 4),
         '0dB': round(cloud['per_snr_acc']['0'], 4), '18dB': round(cloud['per_snr_acc']['18'], 4),
         '≥8dB': round(hi_cloud, 4), '单样本时延 mean/P50/P99(ms)': '—（云侧未记录）',
         '吞吐(样本/s)': '—'},
        {'阶段/精度': '板端 OM FP16（allow_fp32_to_fp16，Atlas 200I DK A2 / 310B4）', '模型': 'cnn_tiny_atc',
         '参数量(M)': cloud['params_M'], '文件': 'OM 216,745 B（211.7 KB）', 'test_acc': round(board['acc'], 4),
         '0dB': round(board['per_snr_acc']['0'], 4), '18dB': round(board['per_snr_acc']['18'], 4),
         '≥8dB': round(hi_board, 4),
         '单样本时延 mean/P50/P99(ms)': '%.3f / %.3f / %.3f' % (
             board['latency_ms']['mean'], board['latency_ms']['p50'], board['latency_ms']['p99']),
         '吞吐(样本/s)': round(board['throughput'], 1)},
        {'阶段/精度': '差值（板端 FP16 − 云侧 FP32）', '模型': 'cnn_tiny_atc', '参数量(M)': cloud['params_M'],
         '文件': '+7,095 B（+3.4%）', 'test_acc': round(board['acc'] - cloud['test_acc'], 4),
         '0dB': round(board['per_snr_acc']['0'] - cloud['per_snr_acc']['0'], 4),
         '18dB': round(b18 - c18, 4), '≥8dB': round(hi_board - hi_cloud, 4),
         '单样本时延 mean/P50/P99(ms)': '板端 0.192 ms vs 云侧未记录', '吞吐(样本/s)': '—'},
    ]
    df_board = pd.DataFrame(board_rows)
    df_board.to_csv(TAB / '表3_板端FP16对照_云侧FP32.csv', index=False, encoding='utf-8-sig')

    # 板端分 SNR 对照表 + 差值
    df_snr_board = pd.DataFrame({
        'SNR(dB)': [int(k) for k in snr_keys],
        '云侧FP32_acc': [round(x, 4) for x in cloud_snr],
        '板端FP16_acc': [round(x, 4) for x in board_snr],
        '差值(pp)': [round((b - c) * 100, 2) for b, c in zip(board_snr, cloud_snr)],
    })
    df_snr_board.to_csv(TAB / '表3b_板端分SNR差值.csv', index=False, encoding='utf-8-sig')

    # ================================================== 表4 校准集规模敏感性
    sens_rows = []
    sens_cb = {x['k_per_cell']: x for x in d['models']['cnn_b']['calib_sensitivity']}
    for x in d['models']['replica_tiny_atc']['calib_sensitivity']:
        y = sens_cb[x['k_per_cell']]
        sens_rows.append({
            '每(调制,SNR)标定条数k': x['k_per_cell'], '标定集总数': x['calib_n'],
            '复现模型_acc': round(x['test_acc'], 4), '复现模型_Δ(pp)': x['acc_delta_pp'],
            '复现模型_≥8dB': round(x['high_snr_acc'], 4), '复现模型_翻转数': x['n_flip'],
            'cnn_b_acc(跨分布参考)': round(y['test_acc'], 4), 'cnn_b_Δ(pp)': y['acc_delta_pp'],
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(TAB / '表4_校准集规模敏感性.csv', index=False, encoding='utf-8-sig')

    # ================================================== 分SNR / 分类别 明细表（复现模型）
    snr_tbl = {'SNR(dB)': [int(k) for k in snr_keys]}
    for k in ORDER_MAIN:
        snr_tbl[SHORT[k]] = [round(v_repo[k]['per_snr_acc'][s], 4) for s in snr_keys]
    df_snr = pd.DataFrame(snr_tbl)
    df_snr.to_csv(TAB / '表5_分SNR准确率_复现模型.csv', index=False, encoding='utf-8-sig')

    mods = ['8PSK', 'AM-DSB', 'AM-SSB', 'BPSK', 'CPFSK', 'GFSK', 'PAM4', 'QAM16', 'QAM64', 'QPSK', 'WBFM']
    cls_tbl = {'调制类别': mods}
    for k in ['fp32', 'fp16', 'int8_static_qdq_minmax', 'int8_dynamic']:
        cls_tbl[SHORT[k] + '_F1'] = [round(v_repo[k]['per_class'][m]['f1'], 4) for m in mods]
    cls_tbl['INT8静态QDQ_ΔF1(pp)'] = [round((v_repo['int8_static_qdq_minmax']['per_class'][m]['f1']
                                        - v_repo['fp32']['per_class'][m]['f1']) * 100, 2) for m in mods]
    cls_tbl['FP16_ΔF1(pp)'] = [round((v_repo['fp16']['per_class'][m]['f1']
                                   - v_repo['fp32']['per_class'][m]['f1']) * 100, 2) for m in mods]
    df_cls = pd.DataFrame(cls_tbl)
    df_cls.to_csv(TAB / '表6_分类别F1_复现模型.csv', index=False, encoding='utf-8-sig')

    # ================================================== 翻转-决策边际分析（复现模型）
    import onnxruntime as ort
    X_test = np.load(ROOT / 'synth_data' / 'X_test.npy').astype(np.float32)

    def _preds(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        s = ort.InferenceSession(str(path), sess_options=so, providers=['CPUExecutionProvider'])
        return np.concatenate([s.run(None, {'x': X_test[i:i + 1].reshape(1, 1, 2, 128)})[0]
                               for i in range(len(X_test))]).argmax(1)

    p_fp32 = _preds(ROOT / 'out' / 'replica' / 'net.onnx')
    qdir = ROOT / 'out' / 'quant_models'
    margin_logits = np.load(EVAL / 'raw' / 'replica_tiny_atc_logits_fp32.npy')
    srt = np.sort(margin_logits, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    edges = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 99]
    labels = ['[0,0.02)', '[0.02,0.05)', '[0.05,0.1)', '[0.1,0.2)', '[0.2,0.5)', '≥0.5']
    flip_rows, flip_summary = [], {}
    bins = [(margin >= lo) & (margin < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    for k in ['fp16', 'int8_dynamic', 'int8_static_qdq_minmax']:
        p = _preds(qdir / ('replica_tiny_atc_%s.onnx' % k))
        flip = p != p_fp32
        rates = [float(flip[b].mean()) if b.sum() else 0.0 for b in bins]
        flip_rows.append(pd.Series(rates, name=SHORT[k]))
        flip_summary[k] = {'n_flip': int(flip.sum()), 'flip_rate': round(float(flip.mean()) * 100, 2),
                           'flip_rate_margin_lt_0.1': round(float(flip[margin < 0.1].mean()) * 100, 1),
                           'n_margin_lt_0.1': int((margin < 0.1).sum()),
                           'flip_rate_margin_ge_0.2': round(float(flip[margin >= 0.2].mean()) * 100, 2) if (margin >= 0.2).any() else 0.0}
    flip_cols = {'FP32决策边际(概率差)': labels,
                 '样本数': [int(b.sum()) for b in bins],
                 '样本占比(%)': [round(float(b.mean()) * 100, 1) for b in bins]}
    for i, k in enumerate(['fp16', 'int8_dynamic', 'int8_static_qdq_minmax']):
        flip_cols[SHORT[k]] = [round(r * 100, 1) for r in flip_rows[i]]
    df_flip = pd.DataFrame(flip_cols)
    df_flip.to_csv(TAB / '表7_翻转率_按FP32决策边际.csv', index=False, encoding='utf-8-sig')

    # ================================================== 风险清单
    board_drop = (board['acc'] - cloud['test_acc']) * 100
    risk_rows = [
        ['R1', '板端实测精度损失大于云侧模拟', '高',
         f'板端 OM(FP16) test_acc 0.2691 vs 云侧 FP32 0.2955：-2.64pp（-8.9%，z=2.38, p={p_all:.3f}）；'
         '而本机 ONNX FP16 模拟仅 +0.03pp / INT8 静态 -0.18pp，完全预测不到这个量级。',
         '仅凭云侧 FP16/INT8 模拟结果不能作为上板验收依据；直接上板可能出现数个百分点掉点。',
         '上板前必须做板端实测（infer_pyacl.py 全量 3300/33000 条）；保留 FP32 兜底（must_keep_origin_dtype）；'
         '先定位 12-24 的 -2.64pp 来源（BN 折叠/FP16 累加/前处理）再决定主用 OM 版本。'],
        ['R2', '高 SNR 段掉点更集中，影响工程可用门限', '高',
         f'板端 vs 云侧：≥8dB 段 {hi_cloud:.4f}→{hi_board:.4f}（-{(hi_cloud - hi_board) * 100:.2f}pp, p={p_hi:.3f}）；'
         f'18dB {c18:.4f}→{b18:.4f}（-{(c18 - b18) * 100:.2f}pp, p={p_18:.3f}）；'
         '0dB 反而 +1.82pp（低 SNR 波动，无统计意义）。',
         '高 SNR 是接收机最该可靠工作的区间，掉点集中在高 SNR 会直接抬高可用 SNR 门限要求。',
         '验收必须分 SNR 段看（总体 + ≥8dB + 18dB 三条线），不能只看总体 acc；若 ≥8dB 掉点 >1pp 不放行。'],
        ['R3', '真实 RML2016.10a 数据缺失，绝对精度结论悬空', '高',
         '仓库 Release data-v1 目前为空（releases=[]）；本地唯一测试集是仿真 3300 条；'
         'cnn_b 真实口径 FP32 test_acc=0.6088 引用仓库记录，量化后未在真实测试集上测过。',
         'cnn_b 量化后的真实精度下降幅度未知；仿真集上的 Δ 只能当相对敏感度参考。',
         'Release 数据到位后，把 quant_eval_g7.py 的测试集/标定集换为真实 test（33000）与真实 train 标定，一键重跑；'
         '报告与答辩口径必须注明数据来源。'],
        ['R4', '跨分布标定/评估失配（仿真标定 → 真实数据）', '中',
         'cnn_b 在仿真测试集只有 0.1576（随机=0.0909），说明两套分布差异显著；'
         'INT8 静态量化的激活截断范围由标定集决定，分布偏移会使 scale 失配。',
         '若用仿真数据标定真实部署模型，INT8 精度可能明显差于本表（本表已损失 0.18~0.36pp，跨分布会更大）。',
         'INT8 标定必须用与部署同分布的真实训练样本（建议 ≥1100 条，按 11 类×20 SNR 分层）；'
         '若拿不到真实标定集，不启用 INT8。'],
        ['R5', 'INT8 OM 在 Ascend 310B 上尚未验证', '中高',
         '当前唯一上板 OM 是 allow_fp32_to_fp16 的 FP16 模型；INT8 需要 AMCT/ATC 支持，仓库无 INT8 OM；'
         '本地 QDQ 图里 BN 仍是 FP32、未折叠，与 ATC 图优化后的图不同。',
         'INT8 可能转换失败（类似 E10042）、算子回退 FP32、或实测精度与本地模拟不一致。',
         '列为后续优化项：先在该云侧 CANN 环境用 AMCT 量化 cnn_b 并 ATC 转 OM，再上板实测；'
         '在验证通过前不作为交付方案。'],
        ['R6', 'INT8 判决翻转与类别级 F1 重排（总体 acc 会掩盖）', '中',
         '复现模型 INT8 静态量化翻转 684/3300（20.7%），净精度 -0.18pp（McNemar p=0.73）；'
         '翻转率随 FP32 决策边际单调下降：边际<0.02 时 64.3%，[0.02,0.05) 50.8%，≥0.2 为 0%；'
         'FP16 翻转仅 4 条，动态 INT8 95 条。类别级 Macro-F1 -0.64pp，但各类 F1 重排 3~5pp：'
         'QAM64 -5.10pp、WBFM -4.31pp、QPSK -3.78pp、8PSK -3.28pp，QAM16 +4.18pp（QAM16/QAM64 边界被推移）。',
         '个体判决可解释性/可追溯性变差；若应用对某类（如 QAM64）敏感，总体 acc 不变会掩盖该类退化；'
         '若下游用置信度做拒识，量化后置信度刻度会漂移。',
         '主用 FP16（几乎零翻转，类别 F1 变化 ≤0.4pp）；若用 INT8，必须同时看分类别 F1 与翻转率，'
         '并在量化模型上重新标定拒识/复核阈值；高风险场景保留 FP32/FP16 复核通道。'],
        ['R7', 'CPU 量化加速收益不能外推 NPU', '中',
         '单线程 CPU 上 INT8 静态未变快（复现 0.031→0.032ms；cnn_b 0.045→0.078ms），动态 INT8 慢 3.7~12 倍（0.120/0.549ms）；'
         'INT8 静态体积只有 FP16 的 0.57~0.60 倍。板端 FP16 OM 已实测 0.192ms/样本、4785.8 样本/s，'
         '小模型端到端时延主要被 H2D/D2H 与调度开销占据，算力减半不会线性折算成时延减半。',
         '若为了时延上 INT8，可能既拿不到预期加速，又引入精度与工程复杂度。',
         '以板端实测时延为准做决策；当前 0.192ms 已满足实时（<<1ms/样本），量化收益边际小；'
         '优先保精度（FP16），INT8 仅作为体积敏感场景备选。'],
        ['R8', '工具链/环境风险（CANN 版本、OM 转换约束）', '低中',
         '7041 同时装 CANN 7.0.RC1 与 9.1.0，驱动 25.5.0 必须 source cann-9.1.0，选错报 507033；'
         'ATC 只接受 ONNX framework=5（MindIR 报 E10041）且显式 padding 卷积极易 E10042；'
         '本脚本 QDQ 量化需 opset≥13（opset11 下 DequantizeLinear 带 axis 报 InvalidGraph）。',
         '换机器/换环境重转 OM 或重新量化时容易踩坑，导致返工。',
         '沿用 docs/板端部署记录.md 的转换参数与排障清单；量化产物（opset13 QDQ）单独归档，不覆盖原始 opset11 ONNX。'],
        ['R9', '校准集规模与方法的影响有限，但仍有下限', '低',
         '复现模型 MinMax QDQ：标定 220/440/660/880/1100 条时 acc 0.3424/0.3448/0.3479/0.3455/0.3455（波动 ≤0.55pp）；'
         'Entropy 与 MinMax 生成文件 md5 完全相同（激活无长尾离群）。',
         '标定方法不是敏感因素；但 220 条时已出现 -0.48pp 的抖动，标定集过小会放大随机性。',
         '标定集按 11 类×20 SNR 分层、总数 ≥1100 条（每格 ≥5 条），优先用真实训练集样本。'],
        ['R10', '测试口径与批量场景未覆盖', '低',
         '时延为 CPU 单线程 batch=1（warmup30+计时400，含 run 调用），吞吐为逐条循环 3300 条；'
         '未测 batch>1、未测板端 INT8、板端时延数据引用 D 的 12-24 记录（OM 为 board_pkg 版 216,745 B）。',
         '批量吞吐与并发场景下的相对排序可能不同。',
         '报告引用本表数字时注明口径；若后续做批量推理再补 batch=8/32 时延曲线。'],
    ]
    df_risk = pd.DataFrame(risk_rows, columns=['编号', '风险项', '等级', '现象/实测证据', '影响', '缓解措施/回退方案'])
    df_risk.to_csv(TAB / '表8_风险清单.csv', index=False, encoding='utf-8-sig')

    # ================================================== Excel
    xlsx = TAB / '量化评估对比表.xlsx'
    with pd.ExcelWriter(xlsx, engine='openpyxl') as xw:
        df_rep.to_excel(xw, sheet_name='表1_复现模型_量化对比', index=False)
        df_cnnb.to_excel(xw, sheet_name='表2_cnn_b_量化对比', index=False)
        df_board.to_excel(xw, sheet_name='表3_板端FP16_云FP32', index=False)
        df_snr_board.to_excel(xw, sheet_name='表3b_板端分SNR差值', index=False)
        df_sens.to_excel(xw, sheet_name='表4_校准集规模敏感性', index=False)
        df_snr.to_excel(xw, sheet_name='表5_分SNR_复现模型', index=False)
        df_cls.to_excel(xw, sheet_name='表6_分类别F1_复现模型', index=False)
        df_flip.to_excel(xw, sheet_name='表7_翻转率_按边际', index=False)
        df_risk.to_excel(xw, sheet_name='表8_风险清单', index=False)
        pd.DataFrame([{'项目': k, '值': v} for k, v in meta.items() if k != 'variants']).to_excel(
            xw, sheet_name='附_环境与口径', index=False)

    # 样式
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    wb = load_workbook(xlsx)
    thin = Side(style='thin', color='BFBFBF')
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill('solid', fgColor='1F3864')
    head_font = Font(bold=True, color='FFFFFF', size=10, name='微软雅黑')
    body_font = Font(size=10, name='微软雅黑')
    for ws in wb.worksheets:
        ws.freeze_panes = 'A2'
        for row in ws.iter_rows():
            for cell in row:
                cell.border = border
                cell.font = body_font
                cell.alignment = Alignment(vertical='center', wrap_text=True)
        for cell in ws[1]:
            cell.fill = head_fill
            cell.font = head_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
        ws.row_dimensions[1].height = 28
        for j, col in enumerate(ws.iter_cols(min_row=1, max_row=ws.max_row), start=1):
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[get_column_letter(j)].width = min(max(10, width * 1.25 + 2), 46)
        for r in range(2, ws.max_row + 1):
            ws.row_dimensions[r].height = None
    wb.save(xlsx)

    # ================================================== Markdown 表格片段
    def md(df):
        cols = list(df.columns)
        lines = ['| ' + ' | '.join(str(c) for c in cols) + ' |',
                 '|' + '|'.join(['---'] * len(cols)) + '|']
        for _, r in df.iterrows():
            lines.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
        return '\n'.join(lines)

    with open(TAB / 'tables_md.md', 'w', encoding='utf-8') as f:
        f.write('## 表1 cnn_tiny_atc 复现模型（同分布，仿真测试集 3300 条）\n\n' + note_rep + '\n\n' + md(df_rep))
        f.write('\n\n## 表2 cnn_b 交付主模型（跨分布参考；体积/时延有效）\n\n' + note_cnnb + '\n\n' + md(df_cnnb))
        f.write('\n\n## 表3 板端 FP16 OM vs 云侧 FP32（cnn_tiny_atc，引用 D 记录）\n\n' + md(df_board))
        f.write('\n\n## 表3b 板端分 SNR 对照\n\n' + md(df_snr_board))
        f.write('\n\n## 表4 校准集规模敏感性（MinMax QDQ per-channel）\n\n' + md(df_sens))
        f.write('\n\n## 表5 分 SNR 准确率（复现模型）\n\n' + md(df_snr))
        f.write('\n\n## 表6 分类别 F1（复现模型）\n\n' + md(df_cls))
        f.write('\n\n## 表7 翻转率-决策边际（复现模型）\n\n' + md(df_flip))
        f.write('\n\n## 表8 风险清单\n\n' + md(df_risk))
        f.write('\n')

    # ================================================== 图表
    snrs = [int(k) for k in snr_keys]

    # 图1 分 SNR 准确率（复现模型）
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for k in ['fp32', 'fp16', 'int8_static_qdq_minmax', 'int8_static_qop_minmax', 'int8_dynamic']:
        mk = {'fp32': 'o', 'fp16': 's', 'int8_static_qdq_minmax': '^',
              'int8_static_qop_minmax': 'v', 'int8_dynamic': 'D'}[k]
        ax.plot(snrs, [v_repo[k]['per_snr_acc'][str(s)] for s in snrs], marker=mk, ms=4,
                lw=1.8 if k != 'fp32' else 2.4, color=COLORS[k], label=SHORT[k],
                ls='-' if k != 'int8_static_qop_minmax' else '--', alpha=0.95)
    ax.axvspan(8, 18, color='#27AE60', alpha=0.06)
    ax.text(13, 0.10, '高 SNR 段（≥8 dB）', fontsize=8, color='#1E8449')
    ax.set_xlabel('SNR / dB'); ax.set_ylabel('准确率'); ax.set_ylim(0.0, 0.75)
    ax.set_title('图1 量化前后分 SNR 准确率（cnn_tiny_atc 复现模型，同分布仿真测试集 3300 条）', fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=3, loc='upper left')
    fig.tight_layout(); fig.savefig(FIG / 'fig1_分SNR准确率_复现模型.png'); plt.close(fig)

    # 图2 精度-体积-时延权衡 2x2
    markers = {'fp32': 'o', 'fp16': 's', 'int8_static_qdq_minmax': '^',
               'int8_static_qop_minmax': 'D', 'int8_static_qdq_pertensor': 'P',
               'int8_dynamic': 'X'}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    for r, (mkey, mtitle) in enumerate([('replica_tiny_atc', 'cnn_tiny_atc 复现模型（同分布）'),
                                        ('cnn_b', 'cnn_b 交付主模型（跨分布参考）')]):
        vv = d['models'][mkey]['variants']
        for c, (xkey, xlabel, xtag) in enumerate([('size_kb', '模型文件大小 (KB，对数轴)', '体积'),
                                                  ('p50', '单样本时延 P50 (ms，CPU 单线程)', '时延')]):
            ax = axes[r][c]
            for k in ORDER_MAIN:
                v = vv[k]
                x = v['size_kb'] if xkey == 'size_kb' else v['latency_ms']['p50']
                y = v['test_acc']
                ax.scatter(x, y, s=105, marker=markers[k], color=COLORS[k], edgecolor='white',
                           linewidth=0.8, zorder=3, label=SHORT[k], alpha=0.92)
            if xkey == 'size_kb':
                ax.set_xscale('log')
            ax.set_xlabel(xlabel)
            ax.set_ylabel('总体准确率')
            ax.set_title('%s · 准确率 vs %s' % (mtitle, xtag), fontsize=9.5)
            ax.grid(alpha=0.3)
            ax.margins(x=0.28, y=0.30)
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc='lower center', ncol=6, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, 0.006))
    fig.suptitle('图2 精度—体积—时延权衡（同一测试集 3300 条；越靠左上越优）', fontsize=11, y=0.985)
    fig.tight_layout(rect=[0, 0.05, 1, 0.955]); fig.savefig(FIG / 'fig2_精度-体积-时延权衡.png'); plt.close(fig)

    # 图3 板端 FP16 vs 云侧 FP32 分 SNR
    diff_pp = [(b - c) * 100 for b, c in zip(board_snr, cloud_snr)]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True,
                                   gridspec_kw={'height_ratios': [2.4, 1.1]})
    ax1.plot(snrs, cloud_snr, marker='o', ms=4, lw=2, color='#2E86DE', label='云侧 FP32（test_acc %.4f）' % cloud['test_acc'])
    ax1.plot(snrs, board_snr, marker='s', ms=4, lw=2, color='#E74C3C', label='板端 OM FP16（test_acc %.4f）' % board['acc'])
    ax1.axvspan(8, 18, color='#E67E22', alpha=0.07)
    ax1.set_ylabel('准确率'); ax1.set_ylim(0, 0.65); ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5, loc='upper left')
    ax1.set_title('图3 cnn_tiny_atc：云侧 FP32 vs 板端 FP16 OM 分 SNR 对照（同一仿真 3300 条）', fontsize=10)
    ax2.bar(snrs, diff_pp, width=1.4, color=['#C0392B' if x < 0 else '#27AE60' for x in diff_pp])
    ax2.axhline(0, color='#333333', lw=0.8)
    ax2.set_xlabel('SNR / dB'); ax2.set_ylabel('板端−云侧 (pp)')
    ax2.grid(alpha=0.3, axis='y')
    ax2.set_ylim(min(diff_pp) - 3.5, max(diff_pp) + 2.5)
    ax2.annotate('18dB: %.2f pp' % diff_pp[-1], (18, diff_pp[-1]), textcoords='offset points',
                 xytext=(-58, -12), fontsize=8, color='#C0392B')
    fig.tight_layout(); fig.savefig(FIG / 'fig3_板端FP16_vs_云FP32_分SNR.png'); plt.close(fig)

    # 图4 校准集规模敏感性
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    xs = df_sens['标定集总数'].tolist()
    ys = df_sens['复现模型_acc'].tolist()
    ax.plot(xs, ys, marker='o', color='#27AE60', lw=2, label='INT8 静态 QDQ（MinMax）')
    ax.axhline(v_repo['fp32']['test_acc'], color='#5D6D7E', ls='--', lw=1.3,
               label='FP32 基线 %.4f' % v_repo['fp32']['test_acc'])
    for x, y, dlt in zip(xs, ys, df_sens['复现模型_Δ(pp)']):
        ax.annotate('%+.2fpp' % dlt, (x, y), textcoords='offset points', xytext=(0, 8),
                    ha='center', fontsize=8, color='#1E8449')
    ax.set_xlabel('标定集样本数（每类每 SNR 取 k 条 × 220 格）'); ax.set_ylabel('测试集准确率')
    ax.set_title('图4 校准集规模敏感性（复现模型，测试集固定 3300 条）', fontsize=10)
    ax.set_xticks(xs); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc='lower right')
    ax.set_ylim(min(ys + [v_repo['fp32']['test_acc']]) - 0.012, max(ys + [v_repo['fp32']['test_acc']]) + 0.012)
    fig.tight_layout(); fig.savefig(FIG / 'fig4_校准集规模敏感性.png'); plt.close(fig)

    # 图5 分类别 F1
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    xx = np.arange(len(mods)); w = 0.2
    for i, k in enumerate(['fp32', 'fp16', 'int8_static_qdq_minmax', 'int8_dynamic']):
        vals = [v_repo[k]['per_class'][m]['f1'] for m in mods]
        ax.bar(xx + (i - 1.5) * w, vals, width=w, color=COLORS[k], label=SHORT[k], alpha=0.92)
    ax.set_xticks(xx); ax.set_xticklabels(mods, rotation=0, fontsize=8.5)
    ax.set_ylabel('F1'); ax.set_ylim(0, 0.85); ax.grid(alpha=0.3, axis='y')
    ax.set_title('图5 量化前后各类别 F1（cnn_tiny_atc 复现模型，全 SNR 混合）', fontsize=10)
    ax.legend(fontsize=8, ncol=4, loc='upper center')
    fig.tight_layout(); fig.savefig(FIG / 'fig5_分类别F1_复现模型.png'); plt.close(fig)

    # 图6 翻转率 vs 决策边际
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xx = np.arange(len(labels)); w = 0.26
    for i, k in enumerate(['fp16', 'int8_dynamic', 'int8_static_qdq_minmax']):
        ax.bar(xx + (i - 1) * w, df_flip[SHORT[k]].tolist(), width=w, color=COLORS[k], label=SHORT[k])
    ax.set_xticks(xx)
    ax.set_xticklabels(['%s\nn=%d (%.1f%%)' % (lab, n, pct) for lab, n, pct in
                        zip(labels, df_flip['样本数'], df_flip['样本占比(%)'])], fontsize=8)
    ax.set_xlabel('FP32 决策边际（top1−top2 logit 差）'); ax.set_ylabel('预测翻转率 (%)')
    ax.set_title('图6 量化后预测翻转率随 FP32 决策边际的分布（复现模型）', fontsize=10)
    ax.set_ylim(0, 75); ax.grid(alpha=0.3, axis='y'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / 'fig6_翻转率_决策边际.png'); plt.close(fig)

    # 图7 相对 FP32 的收益-代价（三个子图各自量纲）
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9))
    ks = ['fp16', 'int8_static_qdq_minmax', 'int8_static_qop_minmax', 'int8_dynamic']
    names = ['FP16', 'INT8静态\nQDQ', 'INT8静态\nQOp', 'INT8\n动态']
    size_red = [v_repo[k]['size_reduction_pct'] for k in ks]
    lat_red = [(1 - v_repo[k]['latency_ms']['p50'] / v_repo['fp32']['latency_ms']['p50']) * 100 for k in ks]
    acc_chg = [v_repo[k]['acc_delta_pp'] for k in ks]
    panels = [('体积减小 (%)  ↑ 越好', size_red, '#2E86DE'),
              ('时延降低 (%)  ↑ 越好（负=变慢）', lat_red, '#8E44AD'),
              ('精度变化 (pp)  ↑ 越好', acc_chg, '#27AE60')]
    for ax, (title, vals, color) in zip(axes, panels):
        ax.bar(range(len(ks)), vals, color=color, width=0.62, alpha=0.9)
        ax.axhline(0, color='#333333', lw=0.8)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(alpha=0.3, axis='y')
        for i2, val in enumerate(vals):
            txt = ('%.1f' % val) if abs(val) >= 1 else ('%+.2f' % val)
            ax.text(i2, val + (2.5 if val >= 0 else -2.5), txt, ha='center',
                    va='bottom' if val >= 0 else 'top', fontsize=8)
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * 0.22, 1.0)
        ax.set_ylim(min(lo - pad, -pad), hi + pad)
    fig.suptitle('图7 相对 FP32 的收益—代价（cnn_tiny_atc 复现模型，仿真测试集 3300 条，CPU 单线程）',
                 fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92]); fig.savefig(FIG / 'fig7_收益-代价条形.png'); plt.close(fig)

    # ================================================== 控制台摘要
    print('=== 表1 复现模型 ===')
    print(df_rep.to_string(index=False))
    print('\n=== 表2 cnn_b ===')
    print(df_cnnb.to_string(index=False))
    print('\n=== 表3 板端 ===')
    print(df_board.to_string(index=False))
    print('\n板端 vs 云侧显著性: 总体 z=%.3f p=%.4f | ≥8dB z=%.3f p=%.4f | 18dB z=%.3f p=%.4f'
          % (z_all, p_all, z_hi, p_hi, z_18, p_18))
    print('\n=== 表4 校准敏感性 ===')
    print(df_sens.to_string(index=False))
    print('\n=== 表7 翻转率-边际 ===')
    print(df_flip.to_string(index=False))
    print('\nflip summary:', json.dumps(flip_summary, ensure_ascii=False))
    print('\n输出目录:', TAB, '|', FIG)


if __name__ == '__main__':
    main()
