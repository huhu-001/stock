#!/bin/bash
# 工作日 14:30 尾盘选股，次日 09:31 盯盘冲高卖出
#   安装:  bash scripts/install_rally_schedule.sh
#   卸载:  bash scripts/install_rally_schedule.sh uninstall
set -e
DIR="$(cd "$(dirname "$0")/.." && pwd)"
PY="$(command -v python3)"
UID_NUM="$(id -u)"
AGENT="$HOME/Library/LaunchAgents"

if [ "$1" = "uninstall" ]; then
  for LABEL in com.stock.rally com.stock.rally.watch; do
    launchctl bootout "gui/$UID_NUM/$LABEL" 2>/dev/null || true
    rm -f "$AGENT/$LABEL.plist"
  done
  echo "已卸载尾盘冲高定时任务。"
  exit 0
fi

if ! "$PY" -c "import pandas, sklearn, requests, joblib" 2>/dev/null; then
  echo "❌ $PY 中缺少依赖，请先执行: pip install -r requirements.txt"; exit 1
fi
mkdir -p "$DIR/output/rally" "$AGENT"

weekdays() {
  local hour="$1" minute="$2" intervals=""
  for d in 1 2 3 4 5; do
    intervals="$intervals<dict><key>Weekday</key><integer>$d</integer><key>Hour</key><integer>$hour</integer><key>Minute</key><integer>$minute</integer></dict>"
  done
  printf '%s' "$intervals"
}

write_plist() {
  local label="$1" hour="$2" minute="$3" logfile="$4"
  shift 4
  local args=""
  for arg in "$@"; do
    args="$args<string>$arg</string>"
  done
  cat > "$AGENT/$label.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array>
    <string>$PY</string><string>$DIR/main.py</string>$args
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>StartCalendarInterval</key><array>$(weekdays "$hour" "$minute")</array>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin</string>
    <key>PYTHONIOENCODING</key><string>utf-8</string>
  </dict>
  <key>StandardOutPath</key><string>$DIR/output/$logfile</string>
  <key>StandardErrorPath</key><string>$DIR/output/$logfile</string>
</dict></plist>
PL
  launchctl bootout "gui/$UID_NUM/$label" 2>/dev/null || true
  launchctl bootstrap "gui/$UID_NUM" "$AGENT/$label.plist"
}

write_plist com.stock.rally 14 30 rally_schedule.log rally --refresh
write_plist com.stock.rally.watch 9 31 rally_watch.log rally --watch
printf '✅ 已安装：工作日 14:30 尾盘选股，09:31 盯盘冲高卖出\n'
echo "   Python: $PY"
echo "   日志:   $DIR/output/rally_schedule.log"
echo "           $DIR/output/rally_watch.log"
