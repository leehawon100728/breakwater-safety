#!/bin/bash
# 더블클릭: 설치 확인 → 모형을 비추는 웹캠 자동 선택 → AI 서버 실행 → 관제 화면 열기
# git pull 뒤 바로 실행. 이 창을 닫으면 서버가 꺼진다.
# 부저: 자동 인식(2대 가능). 안 되면 BUZZER_PORT=/dev/cu.usbmodemA,/dev/cu.usbmodemB bash "Wave On 시작.command"
fail() { echo; echo "⚠ $1"; read -r -p "Enter 를 누르면 닫힙니다."; exit 1; }
cd "$(dirname "$0")/ai_server" || fail "ai_server 폴더가 없습니다. 이 파일은 프로젝트 폴더 안에서 실행해야 합니다."

URL="http://127.0.0.1:5050/"
if lsof -nP -iTCP:5050 -sTCP:LISTEN >/dev/null 2>&1; then
  open "http://127.0.0.1:8000/index.html"; fail "AI 서버가 이미 켜져 있습니다. 새로 켜려면 기존 터미널 창을 먼저 닫으세요."
fi

# 원래의 'Wave On 시작.command'·run.sh 와 같은 위치라서 설치 한 번으로 모두 동작
VENV="$HOME/Library/Application Support/BuusanAI/venv"
PY="$VENV/bin/python"
# 예전 setup.sh 로 만든 환경(다른 ultralytics 버전, pip 없음)도 여기서 맞춰짐
if ! "$PY" -c "import ultralytics, cv2, flask, serial, lap; assert ultralytics.__version__ == '8.4.216'" 2>/dev/null; then
  echo "처음 한 번 설치합니다 (몇 분 걸림, 인터넷 필요)..."
  { [ -x "$PY" ] || python3 -m venv "$VENV"; } \
    && { "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip; } \
    && "$PY" -m pip install ultralytics==8.4.216 opencv-python flask pyserial lap \
    || fail "설치에 실패했습니다. 위의 오류를 확인하세요. (python3 가 없으면: xcode-select --install)"
fi

OUT="$HOME/Library/Application Support/BuusanAI"; mkdir -p "$OUT"
export AI_CONFIG="$OUT/config_auto.json" PYTHONDONTWRITEBYTECODE=1
echo "모형을 비추는 웹캠을 찾는 중... (카메라 접근 창이 뜨면 '허용')"
"$PY" - <<'PY' || fail "모형이 보이는 카메라가 없습니다. 웹캠 연결과 방향을 확인하고, 시스템 설정 > 개인정보 보호 > 카메라에서 터미널을 허용하세요."
import json, os, sys, time, cv2
from camera import try_open, mac_camera_names
names = mac_camera_names()
found = []
for attempt in range(3):   # 처음 실행은 권한 허용 전이라 실패할 수 있음
    for i in range(5):
        # 맥북 내장·아이폰 연속성 카메라는 모형을 비추는 웹캠이 아니므로 이름으로 제외
        if i < len(names) and any(k in names[i] for k in ("MacBook", "iPhone", "iphone")):
            continue
        cap, info = try_open(i, 1280, 720, timeout=4)
        if not cap:
            continue
        for _ in range(15):
            ok, f = cap.read()
        cap.release()
        if not ok:
            continue
        # 하늘색 테트라포드가 보이는 화면만 선택 → 맥북 내장·아이폰 카메라 제외
        blue = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), (90, 70, 80), (110, 255, 255)).mean() / 255
        print(f"  카메라 {i}: {'모형 보임' if blue > 0.03 else '모형 아님'}")
        if blue > 0.03:
            found.append(i)
    if found:
        break
    time.sleep(5)
if not found:
    sys.exit(1)
c = json.load(open("config.json", encoding="utf-8"))
c["cameras"] = [{"id": f"CAM-0{n}", "device": d, "fallback": False, "width": 1280, "height": 720}
                for n, d in enumerate(found[:2], 1)]
json.dump(c, open(os.environ["AI_CONFIG"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"웹캠 {len(found[:2])}대 선택")
PY

# 화면 서버(8000): 관제 페이지 제공 + 부저 우노에 위험 신호 전송
PAGE="http://127.0.0.1:8000/index.html"
lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1 || "$PY" page_server.py &

( for _ in $(seq 60); do curl -s -o /dev/null "$URL" && { open "$PAGE"; break; }; sleep 1; done ) &
echo "관제 화면: $PAGE  (열리면 'AI 서버' → '연결')"
. ./serve.sh   # 카메라가 15초 넘게 끊기면 서버를 자동으로 다시 켬
URL="$URL" PY="$PY" serve_with_recovery || fail "서버가 오류로 꺼졌습니다."
