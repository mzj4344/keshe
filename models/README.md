# models/ 板端 OM 模型（第 4 部分交付物）

| 文件 | 大小 | md5 | 来源 | 对应模型 |
|---|---|---|---|---|
| `cnn_tiny_atc/net_om.om` | 216,745 B（约 212 KiB） | `e9b7eda87b888ca54f8849cda6a8f5ef` | 从 `board_pkg.tar.gz` 提取（云侧 12-23 21:19 生成） | `cnn_tiny_atc`，30 epoch，云侧 test_acc 0.2955 |

说明：

- `.gitignore` 默认忽略 `*.om`，这里对 `models/**/*.om` 开了白名单，交付用的 OM 才入库。
- 重新转换（例如 C 换达标模型后）：
  ```bash
  python3 code/convert_om.py --onnx out/<arch>/net.onnx --out out/<arch>/net_om --soc-version Ascend310B4
  ```
  成功后把新 OM 拷到 `models/<arch>/net_om.om`，更新上表 md5，并在 `docs/板端部署记录.md` 记一笔。
- 转换记录（命令/耗时/大小/md5）在 `docs/实验结果/convert_<name>.json`。
