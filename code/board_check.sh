#!/usr/bin/env bash
# 板端环境冒烟自检（Atlas 200I DK A2 / Ascend 310B，普通账号可跑，不需要 root）
# 用途：第 4 部分「板端连通性 + soc_version 冒烟测试」第一步，一次性采集
#       设备节点、驱动模块、CANN 版本、npu-smi、pyACL 可用性，输出到日志文件，
#       方便贴给老师/助教排查（如 /dev/devmm_svm 缺失 → ACL 507033）。
#
# 用法（板端）：
#   bash code/board_check.sh                 # 写到 ./board_env_<时间>.log
#   bash code/board_check.sh /tmp/env.log    # 指定日志路径

OUT="${1:-board_env_$(date +%Y%m%d_%H%M%S).log}"
set +e
exec > >(tee "$OUT") 2>&1

hr() { echo; echo "===== $* ====="; }
ok() { echo "  [PASS] $*"; PASS=$((PASS + 1)); }
bad() { echo "  [FAIL] $*"; FAIL=$((FAIL + 1)); }
PASS=0
FAIL=0

hr "0. 基本信息"
date '+%Y-%m-%d %H:%M:%S %Z'
echo "host: $(hostname)  user: $(whoami)  id: $(id)"
uname -a
grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release 2>/dev/null

hr "1. NPU 设备节点"
ls -l /dev/devmm_svm /dev/davinci* /dev/davinci_manager /dev/hisi_hdc 2>&1
if [ -e /dev/devmm_svm ]; then ok "/dev/devmm_svm 存在"; else bad "/dev/devmm_svm 不存在（常见于驱动未就绪，会导致 ACL 报 507033）"; fi
if ls /dev/davinci[0-9]* >/dev/null 2>&1; then ok "存在 /dev/davinci* 设备节点"; else bad "没有 /dev/davinci* 设备节点"; fi

hr "2. 驱动模块与内核日志"
echo "--- lsmod（drv/svm/ascend/hdc/devmm） ---"
lsmod 2>/dev/null | grep -iE 'drv|svm|ascend|hdc|devmm' || echo "(无匹配)"
echo "--- /proc/devices（devmm/svm/davinci） ---"
grep -iE 'devmm|svm|davinci' /proc/devices || echo "(无匹配)"
echo "--- dmesg 末尾 20 行（无权限时可能为空） ---"
dmesg 2>&1 | tail -20

hr "3. CANN 环境"
ls -d /usr/local/Ascend/* 2>&1
cat /etc/ascend_install.info 2>&1 | head -10
if command -v npu-smi >/dev/null 2>&1; then
  echo "--- npu-smi info ---"
  npu-smi info 2>&1 | head -30
  npu-smi info >/dev/null 2>&1 && ok "npu-smi info 可执行" || bad "npu-smi info 执行失败"
else
  bad "找不到 npu-smi 命令（PATH 里没有，先 source set_env.sh）"
fi

hr "4. pyACL / python"
python3 -V 2>&1
python3 -c "import acl, inspect; print('acl:', acl.__file__); print('has numpy_to_ptr:', hasattr(acl.util, 'numpy_to_ptr'))" 2>&1 \
  && ok "python3 可 import acl（若上面有报错则以报错为准）" || bad "python3 无法 import acl（先 source /usr/local/Ascend/ascend-toolkit/set_env.sh）"
echo "--- 相关环境变量 ---"
env | grep -iE '^(ASCEND|LD_LIBRARY_PATH|PYTHONPATH|PATH)=' | head -10

hr "5. 小结"
echo "PASS=$PASS  FAIL=$FAIL"
echo "日志已保存: $OUT"
if [ "$FAIL" -gt 0 ]; then
  echo "结论：环境未就绪，把本日志发给老师/助教（需要 root 处理驱动，普通账号无法 modprobe/修 /dev 节点）。"
  exit 1
fi
echo "结论：环境检查全部通过，可以跑：bash code/board_check.sh 同目录下继续做 OM 推理冒烟。"
exit 0
