"""실기 시험 안내: 화면에 나오는 문장을 따라 치기만 하면 KeyGuard를 실제 장치로 돌리고 판정까지 한다.

    .venv/bin/python src/live_test.py

1. KeyGuard를 켠다(마이크 → KeyGuard → 가상 마이크, 기록 저장).
2. 10초 가만히(배경 소리 재기) → 말없이 문장 5개 → 소리 내 읽으면서 문장 5개 → 5초 가만히.
3. KeyGuard를 끄고 live_check.py로 판정한다.
"""
import argparse
import re
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUIET = ["the quick brown fox jumps over the lazy dog", "korea2026", "pack my box with five dozen liquor jugs",
         "0123456789", "korea2026"]
TALK = ["the quick brown fox jumps over the lazy dog", "how vexingly quick daft zebras jump", "korea2026",
        "sphinx of black quartz judge my vow", "0123456789"]


def countdown(sec, msg):
    for s in range(sec, 0, -1):
        print(f"\r  {msg}  {s}초 ", end="", flush=True)
        time.sleep(1)
    print(f"\r  {msg}  끝   ", flush=True)


def keys_so_far(log):
    m = re.findall(r"키 (\d+)타", log.read_text(errors="ignore")) if log.exists() else []
    return int(m[-1]) if m else 0


def type_lines(lines, first=1, total=None):
    for i, s in enumerate(lines, first):
        print(f"\n  [{i}/{total or len(lines)}]  {s}", flush=True)
        input("   > ")


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-key-check", action="store_true", help="키 입력 감지 확인을 건너뛴다(시험용)")
    a = ap.parse_args()
    mac = sys.platform == "darwin"
    out = ROOT / "results" / f"live_{datetime.now():%m%d_%H%M%S}"
    log = out.with_suffix(".log")
    out.parent.mkdir(exist_ok=True)
    cmd = [sys.executable, str(ROOT / "src" / "guard.py"), "live", "--out-device", "BlackHole" if mac else "CABLE Input",
           "--save", str(out)]
    if mac:
        cmd[3:3] = ["--in-device", "MacBook Pro"]  # 에어팟·아이폰 마이크로 잡히지 않게 내장 마이크를 쓴다

    print("\nKeyGuard 실기 시험. 화면에 나오는 대로만 하면 됩니다.\n")
    p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while "KeyGuard 실행 중" not in log.read_text(errors="ignore"):
        if p.poll() is not None or time.time() - t0 > 60:
            stop(p)
            print(log.read_text(errors="ignore")[-1500:])
            sys.exit("KeyGuard가 켜지지 않았습니다. 위 메시지를 그대로 붙여 주세요.")
        time.sleep(0.3)

    try:
        print("[준비] 키보드에서 손을 떼고 조용히 계세요.", flush=True)
        countdown(10, "배경 소리 재는 중")

        print("\n[1단계] 말하지 말고, 아래 문장을 그대로 치고 Enter. (평소 속도)")
        print(f"\n  [1/{len(QUIET)}]  {QUIET[0]}")
        input("   > ")
        time.sleep(1.5)
        if not a.skip_key_check and keys_so_far(log) == 0:
            print("\n키 입력이 KeyGuard에 안 잡힙니다. 터미널에 '입력 모니터링' 권한이 필요합니다.")
            print("시스템 설정 → 개인정보 보호 및 보안 → 입력 모니터링 → 터미널 켜기 → 터미널을 완전히 껐다 다시 열고 처음부터.")
            return
        type_lines(QUIET[1:], first=2, total=len(QUIET))

        print("\n[2단계] 이번엔 화면 문장을 소리 내어 읽으면서 치고 Enter. (평소 말하는 크기로)")
        type_lines(TALK)

        print("\n[마무리] 키보드에서 손을 떼고 조용히 계세요.")
        countdown(5, "마무리 중")
    except KeyboardInterrupt:
        print("\n중단했습니다. 여기까지 기록으로 판정합니다.")
    finally:
        stop(p)

    print("\n판정 결과 (이 아래를 그대로 복사해서 붙여 주세요)\n" + "-" * 60, flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / "live_check.py"), str(out)])
    print("-" * 60 + f"\n기록: {out}")


if __name__ == "__main__":
    main()
