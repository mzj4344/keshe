# 无线信号调制识别（课程设计 方案二）

第 7 组

要做的事：接收机在不知道对方用什么调制的情况下，自己把调制方式认出来（BPSK/QPSK/16QAM…）。
数据用 RadioML2016.10a，模型训完要能放到 Atlas 200I DK A2 上跑，看板端精度和单次时延能不能接受。

## 现在到哪一步

- 交付主模型 **cnn_b**（C，真实 RML2016.10a 训练）：真实 test 33,000 条 **test_acc 0.6088**（≥8 dB 0.9145、0 dB 0.8782），
  ONNX 已入库 `models/cnn_b/net.onnx`（640,949 B，md5 `d2a9b339…`）；**OM 待转、板端待实测**（第 4 部分下一步）
- 旧链路（仿真集）已跑通：cnn_tiny_atc 云侧 0.2955 → OM 216 KB（`models/cnn_tiny_atc/net_om.om`）、
  cnn_atc 688 KB（备用）；板端（第 4 部分牵头，2026-12-24，7041）在 3300 条仿真集 acc 0.2691、+18 dB 0.4303、
  时延 mean 0.192 ms / P50 0.191 / P99 0.218、吞吐 4785.8 样本/s；
  之前 507033 的根因是 CANN 环境选错（驱动 25.5.0 用 `/dev/svm0`，要 `source /usr/local/Ascend/cann-9.1.0/set_env.sh`），
  不是驱动坏。详见 `docs/板端部署记录.md`
- 真实测试分片（33,000 条：`X/Y/S_test.npy` + `meta.json`）还没随 Release `data-v1` 分发（附件待补）；
  C 的真实集指标见 `docs/实验结果/cnn_b_real_metrics.json`

## 目录

```
code/
  main.py            一个文件：生成/切分数据、训练评估、导 ONNX、atc 转 OM、SVM 基线
  convert_om.py      独立 ONNX -> OM 转换脚本（带转换记录）
  infer_pyacl.py     板端推理，测精度和时延
  board_check.sh     板端环境自检（设备节点 / 驱动 / CANN / pyACL）
models/              板端 OM 模型（白名单入库，见 models/README.md）
docs/实验结果/        各组实验的 metrics 和曲线、转换记录
docs/板端部署记录.md  第 4 部分：转换、板端推理、排错与录制计划
docs/真实数据说明.md  真实 RML2016.10a 测试分片（Release data-v1）下载、校验与用法
notebooks/           实验记录.ipynb
code/check_real_data.py  校验真实测试分片（形状/类别/SNR/功率归一化/sha256）
data/  out/          数据和产物，不进仓库（真实 test 分片 34MB 放 Release `data-v1`）
```

## 怎么跑

```bash
# 真实测试集（RML2016.10a test 33000 条）：GitHub Release `data-v1` 的 4 个附件，
# 下载到任意目录后校验：python code/check_real_data.py --data data_real --sha256
# （详见 docs/真实数据说明.md）

# 数据：没有真实 pkl 时先生成仿真数据再切分；拿到真实 pkl 就加 --pkl 路径
python code/main.py --step data
python code/main.py --step data --pkl RML2016.10a_dict.pkl

# 训练（训练完自动导 ONNX、调 atc 转 OM，上板用 cnn_tiny_atc）
python code/main.py --step train --arch cnn_tiny_atc --epochs 30

# SVM 基线（手工特征，用来跟 CNN 对比）
python code/main.py --step svm

# 只转 OM（云侧 CANN 环境；不重训，从已有 ONNX 直接转）
python3 code/convert_om.py --onnx out/cnn_tiny_atc/net.onnx --soc-version Ascend310B4

# 主模型 cnn_b 转 OM（真实集）：输出 models/cnn_b/net_om.om + docs/实验结果/convert_cnn_b.json
python3 code/convert_om.py --onnx models/cnn_b/net.onnx --soc-version Ascend310B4 \
    --out models/cnn_b/net_om --name cnn_b

# G 的 R1/R2 归因对照：同模型 FP32 执行（must_keep_origin_dtype）
# （注意脚本参数是 --precision-mode 连字符；12-28 实测 310B 上该模式转换失败：MaxPoolV3 只支持 FP16 输入，见 convert_cnn_b_origin.json）
python3 code/convert_om.py --onnx models/cnn_b/net.onnx --soc-version Ascend310B4 \
    --precision-mode must_keep_origin_dtype \
    --out models/cnn_b/net_om_origin --name cnn_b_origin

# 板端环境自检（Atlas 200I DK A2，普通账号可跑；会逐个试候选 CANN 环境）
bash code/board_check.sh

# 板端推理（7041 上先 source 与驱动 25.5.0 配套的 CANN；旧 ascend-toolkit 会报 507033）
source /usr/local/Ascend/cann-9.1.0/set_env.sh
# 主模型 cnn_b（真实测试集 data_real，33,000 条；OM 转好后）
python3 code/infer_pyacl.py --model models/cnn_b/net_om.om --data data_real --runs 200 --demo 10
# 旧仿真集口径（cnn_tiny_atc）
python3 code/infer_pyacl.py --model out/cnn_tiny_atc/net_om.om --data data --runs 200 --demo 10
```

## 说明

- 数据集 640 MB、切出来的 npy 也有几十 MB，都没进仓库，要用自己下或者问组里要。
- 远程开发板是第 7 组那台（7041），入口和账号看课程通知，不写在仓库里。
- `--arch` 现在有这几个：`cnn_shallow`（论文结构，转 OM 失败）、
  `cnn_atc`（转 OM 备用）、`cnn_tiny_atc`（旧主用，仿真集）、`cnn_tiny` / `mlp`（对比用）。
- 主模型 `cnn_b` 不在 `main.py` 里：训练/导出用 `code/train_c3.py --arch cnn_b ... --export`
  （交付 ONNX 来自 C 的真实集训练，见 `docs/给成员D的交接内容.md`）。
