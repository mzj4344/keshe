#!/usr/bin/env bash
# 板端环境冒烟自检（Atlas 200I DK A2 / Ascend 310B，普通账号可跑，不需要 root）
# 用途：第 4 部分「板端连通性 + soc_version 冒烟测试」第一步，一次性采集
#       设备节点、驱动模块、CANN 版本、npu-smi、pyACL 可用性，输出到日志文件。
#
# 重要（2026-12-24 实测，7041）：ACL 报 507033 不一定是驱动坏了。
#   本板驱动 25.5.0 暴露的是 /dev/svm0（新），没有 /dev/devmm_svm（旧）；
#   装了两套 CANN：/usr/local/Ascend/ascend-toolkit（7.0.RC1，旧，找 devmm_svm）
#   和 /usr/local/Ascend/cann-9.1.0（新，配套驱动 25.5.0）。
#   source 旧 set_env.sh → set_device 返回 507033；改 source cann-9.1.0/set_env.sh → set_device=0。
#   所以本脚本会逐个尝试候选 CANN 环境，报告哪个能用。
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
ls -l /dev/devmm_svm /dev/svm0 /dev/davinci* /dev/davinci_manager /dev/hisi_hdc 2>&1
if [ -e /dev/devmm_svm ] || [ -e /dev/svm0 ]; then
  ok "内存管理设备节点存在（devmm_svm 或 svm0，新旧驱动二选一）"
else
  bad "既没有 /dev/devmm_svm 也没有 /dev/svm0（驱动未就绪，ACL 会报 507033）"
fi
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
echo "--- 安装的 CANN 组件 / 版本 ---"
for d in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann /usr/local/Ascend/cann-9.1.0; do
  if [ -e "$d/version.cfg" ]; then echo "$d: $(sed -n '2p' "$d/version.cfg" 2>/dev/null)"; fi
done
[ -f /var/davinci/driver/version.info ] && echo "驱动: $(head -1 /var/davinci/driver/version.info 2>/dev/null)"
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
echo "（默认环境未 source set_env 时 import acl 会失败，属正常，看 4.1 的逐个尝试结果）"
python3 -c "import acl; print('acl:', acl.__file__)" 2>&1 | tail -2
echo "--- 相关环境变量 ---"
env | grep -iE '^(ASCEND|LD_LIBRARY_PATH|PYTHONPATH|PATH)=' | head -10

hr "4.1 逐个尝试候选 CANN 环境（看哪个 set_device 能成功）"
GOOD_ENV=""
for e in /usr/local/Ascend/cann-9.1.0/set_env.sh /usr/local/Ascend/cann/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
  [ -f "$e" ] || { echo "  [skip] $e 不存在"; continue; }
  r=$(bash -c "source '$e' >/dev/null 2>&1; python3 -c \"import acl; acl.init(); r=acl.rt.set_device(0); print('set_device=%d' % r); acl.rt.reset_device(0); acl.finalize()\"" 2>&1 | tail -1)
  echo "  $e -> $r"
  if echo "$r" | grep -q "set_device=0"; then [ -z "$GOOD_ENV" ] && GOOD_ENV="$e"; fi
done
if [ -n "$GOOD_ENV" ]; then ok "可用 CANN 环境: $GOOD_ENV（后续命令先 source 它）"; else bad "没有 set_device=0 的 CANN 环境（把本日志发给老师/助教）"; fi

hr "5. 小结"
echo "PASS=$PASS  FAIL=$FAIL"
echo "日志已保存: $OUT"
if [ "$FAIL" -gt 0 ]; then
  echo "结论：环境未就绪，把本日志发给老师/助教（需要 root 处理驱动，普通账号无法 modprobe/修 /dev 节点）。"
  exit 1
fi
echo "结论：环境检查全部通过。后续先执行：source ${GOOD_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
echo "      再跑板端推理冒烟：python3 code/infer_pyacl.py --model models/cnn_b/net_om.om --data data --runs 50 --limit 100 --demo 3"
echo "      （若板上只有旧模型，把 --model 换回 models/cnn_tiny_atc/net_om.om）"
exit 0
