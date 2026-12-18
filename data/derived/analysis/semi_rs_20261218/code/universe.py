"""반도체 상대강도 연구(2026-12-18) 종목표. 정본 분류 watchlist.AI_UNIVERSE에서 미국 상장분만 뽑는다(BRIEF §2)."""
import os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../.."))
sys.path.insert(0, ROOT)
import watchlist  # noqa: E402

GROUPS = {  # (대분류, 소분류) — 본 유니버스에 넣는 소분류
    "칩 설계": None,                       # 전부
    "파운드리·후공정": None,
    "메모리·스토리지": None,
    "장비·소재·테스트": None,
    "네트워크·광통신": ["광 전송·광모듈", "광섬유·케이블"],   # 스위치·네트워크 장비(ANET·CSCO)는 반도체가 아니라 뺀다
}
CORE_EXCLUDE_SUB = {"광 전송·광모듈", "광섬유·케이블", "HDD"}   # 보조 '핵심 반도체' 유니버스에서 뺄 소분류
CORE_EXCLUDE_SYM = {"KEYS"}                                     # 계측기(반도체 매출 비중 낮음)


def universe(core=False):
    out = {}
    for big, subs in watchlist.AI_UNIVERSE.items():
        if big not in GROUPS:
            continue
        for sub, syms in subs.items():
            if GROUPS[big] is not None and sub not in GROUPS[big]:
                continue
            if core and sub in CORE_EXCLUDE_SUB:
                continue
            for s in syms:
                if "." in s or (core and s in CORE_EXCLUDE_SYM):
                    continue
                out[s] = sub
    return out


BENCH = ["SOXX", "SPY", "QQQ"]

if __name__ == "__main__":
    u, c = universe(), universe(core=True)
    print(len(u), sorted(u))
    print(len(c), sorted(set(u) - set(c)))
