"""거래량 평균의 준비 구간: 2026-06-01~06-30 첫 3분 1분봉(멤버 합집합). 출력 ../../cache/exit/bars1m_open_june.parquet"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "exit", "code"))
import fetch_exit as f  # noqa: E402

mem = json.load(open(os.path.join(f.F, "exit", "results", "members_h2.json"), encoding="utf-8"))
uni = sorted({m for v in mem.values() for m in v["members"]})
days = [d.date().isoformat() for d in f.CAL.sessions_in_range("2026-06-01", "2026-06-30")]
f.run("bars1m_open_june", [(uni, f.at(d, "09:30"), f.at(d, "09:32")) for d in days], "1Min")
