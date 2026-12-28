# models/ 板端 OM 模型（第 4 部分交付物）

> 12-28 状态：主用模型已切到 **cnn_b**（真实集 test_acc 0.6088），输入 `cnn_b/net.onnx`
> （640,949 B，md5 `d2a9b339523666dc3e116b5c7637200a`）。**主用 OM 已转好**：`models/cnn_b/net_om.om`
> （`allow_fp32_to_fp16`，12-28 ModelArts，98.8 s）。G 的 R1/R2 所设想 FP32 对照 `net_om_origin.om`
> 在 310B 上转不出来（`must_keep_origin_dtype` 报 `MaxPoolV3` 只支持 FP16 输入，见 `docs/实验结果/convert_cnn_b_origin.json`），
> 故仓库无此文件；R1/R2 归因改用云侧模拟 + 板端 FP16 实测对比。

| 文件 | 大小 | md5 | 来源 | 对应模型 |
|---|---|---|---|---|
| `cnn_b/net_om.om` | 447,279 B（约 436.8 KiB） | `333f7041b0ebd185fe11bf0d7da6c0ba` | 12-28 ModelArts Notebook（CANN 8.2.RC1，`allow_fp32_to_fp16`，98.8 s，`status=ok`） | `cnn_b`，真实集 test_acc 0.6088 |
| `cnn_tiny_atc/net_om.om` | 216,745 B（约 212 KiB） | `e9b7eda87b888ca54f8849cda6a8f5ef` | 从 `board_pkg.tar.gz` 提取（云侧 12-23 21:19 生成） | `cnn_tiny_atc`，30 epoch，云侧 test_acc 0.2955 |

> 备注（12-24）：在 ModelArts 上复现同一链路（数据 15400/3300/3300 → 30 epoch，test_acc 0.3324 / +18 dB 0.6182）后重转一版 OM：
> 216,685 B，md5 `b0428b9fb9f8b0e7faa25f2d75def7`，转换记录见 `docs/实验结果/convert_cnn_tiny_atc.json`。
> 与上表这份同脚本、同种子、不同机器，仅差 60 B，功能等价；仓库保留板端包这份作为上板主用。
>
> 备注（12-28，`cnn_b_origin` 失败）：`--precision-mode must_keep_origin_dtype` 在同一次 ModelArts 实例上 22.3 s 失败
> （rc=255，`EZ3002: Optype [MaxPoolV3] ... 不支持 data type DT_FLOAT ... only DT_FLOAT16`），未产出 OM；
> 日志 `docs/实验结果/convert_cnn_b_origin_atc.log`。结论：**Apollo 310B 算子库的 MaxPoolV3 无 FP32 内核，板端纯 FP32 对照不可行**。
>
> 备注（12-28，`cnn_b/net_om.om` 板端真实集实测）：7041 上用 Release `data-v1` 的 33,000 条真实测试集（`~/data_real`）跑
> `infer_pyacl.py --model models/cnn_b/net_om.om --data data_real --runs 200 --demo 10`：
> **板端 acc 0.608909 vs 云侧 0.608818（+0.0091pp，+3 条/33,000）**，0/8/18 dB 0.8782/0.9164/0.9121 与云侧一致，
> 时延 mean 0.211 / P50 0.204 / P99 0.334 ms，吞吐 4507.0 样本/s；json `docs/实验结果/board_cnn_b.json`（`model_md5=333f7041…`）。

说明：

- `.gitignore` 默认忽略 `*.om`，这里对 `models/**/*.om` 开了白名单，交付用的 OM 才入库。
- 重新转换（例如 C 换达标模型后）：
  ```bash
  python3 code/convert_om.py --onnx models/<arch>/net.onnx --out models/<arch>/net_om --soc-version Ascend310B4
  ```
  成功后把新 OM 拷到 `models/<arch>/net_om.om`，更新上表 md5，并在 `docs/板端部署记录.md` 记一笔。
- 转换记录（命令/耗时/大小/md5）在 `docs/实验结果/convert_<name>.json`。
