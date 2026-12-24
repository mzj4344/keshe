# 给 D 的交接内容（C → D）

> 按 D 的表逐条对应：① 最终版 ONNX ② 该模型 metrics.json ③ 统一数字（找组长） ④ ONNX 规格确认

## ① 最终版 ONNX（对应你表里的第 1 条）

- 文件：`models/cnn_b/net.onnx`（仓库里已放；本地在 `out/c3/exp04_real_cnnb_30e_aug1/net.onnx`）
- 大小 **640,949 B**，md5 **`d2a9b339523666dc3e116b5c7637200a`**
- 训练命令 / 随机种子（要复现就用这个）：
  ```bash
  python code/train_c3.py --arch cnn_b --epochs 30 --batch 256 --lr 2e-3 --min-lr 1e-5 \
      --warmup 3 --wd 1e-4 --ls 0.05 --aug 1 --dropout 0.3 --seed 2026 --device CPU \
      --tag exp04_real_cnnb_30e_aug1
  ```
- 对应 ckpt：`out/c3/exp04_real_cnnb_30e_aug1/best.ckpt`（结构 `cnn_b`，`keep_prob=0.3`，参数量 159,435）
- 转换命令（按你第 1 条的提醒，不再手写）：
  ```bash
  python3 code/convert_om.py --onnx out/cnn_b/net.onnx --soc-version Ascend310B4
  ```
  （ONNX 是 MindSpore 2.7.2 在 CPU 上 `ms.export(..., file_format='ONNX')` 导出的，全部 `valid/same` 卷积 + BN + ReLU + MaxPool + Dense，没有显式 padding，沿用你之前验证过能转的算子集；本机 Windows 没有 atc，转 OM 这一步要你在有 CANN 的环境跑）

## ② 该模型的 metrics.json（对应第 2 条）

- `docs/实验结果/cnn_b_real_metrics.json`（就是 `out/c3/exp04_real_cnnb_30e_aug1/metrics.json` 的原样拷贝）
- 关键数字（**真实 RML2016.10a，B 切分的 test 33000 条**）：`test_acc = 0.6088`，`val_best_acc = 0.6117`（epoch 29），0 dB 0.878，-4 dB 0.691，18 dB 0.912，≥8 dB 整体 0.9145
- 板端记录里"云侧 test_acc"这一列请用 **0.6088（真实数据，cnn_b）**，跟旧版 0.2955 / 0.3324（仿真数据）不是同一份数据，别混

## ③ 统一采用哪一版数字（对应第 3 条，给组长）

建议全组统一采用：**cnn_b，真实 RML2016.10a，test_acc 0.6088，val 最优 0.6117，val/test = 33000/33000**。README 的"0.2955"和截图"0.3409"都是仿真数据旧版本，由组长 mzj4344 统一改。

## ④ ONNX 输入规格确认（对应第 4 条）

- 输入名 **`x`**，形状 **[1, 1, 2, 128]**，float32（batch 维固定为 1，和 `infer_pyacl.py` 单样本推理一致）；通道 0 = I，通道 1 = Q
- 输入就是 `data/X_test.npy` 里的一条 reshape 成 (1,1,2,128)，**不需要额外预处理**（测试集已按样本功率归一化）
- 输出名 `22`，形状 [1, 11] logits；第 i 维 = `meta.json.mods[i]` 的顺序：`8PSK, AM-DSB, AM-SSB, BPSK, CPFSK, GFSK, PAM4, QAM16, QAM64, QPSK, WBFM`
- 已用 onnxruntime 在全测试集 33000 条复核：**test_acc = 0.6088 与 MindSpore 完全一致**；前 500 条 logits 最大绝对差 1.31e-6、预测一致率 1.0000（`code/verify_onnx_c3.py`），所以只要 OM 转换不改变数值，板端应能复现同一精度
- 推理脚本无需改：`python3 code/infer_pyacl.py --model models/cnn_b/net_om.om --data data --runs 200 --demo 10`