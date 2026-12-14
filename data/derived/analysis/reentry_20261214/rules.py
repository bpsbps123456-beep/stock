"""One common exit clock and 30 possible ways to start each re-entry."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

LABELS = [
    "원본", "하루 대기", "이틀 대기", "종가 2일", "종가 3일", "2일과 종가 상승",
    "전일 고가 돌파", "5일 고가 돌파", "당일 상단 30%", "거래량 1.2배",
    "0.25 ATR 돌파", "1 ATR 이내", "돌파 후 눌림", "EMA20 상승", "EMA10 우위",
    "QQQ 대비 강세", "QQQ 20선 위", "SOXX 20선 위", "EMA20 약할 때만 2일",
    "QQQ 약할 때만 2일", "2일과 상단 절반", "전일 고가 또는 2일", "급등한 날만 2일",
    "마지막 한 시간 상승", "장중 주의 없음", "09:45 대조", "15분 종가 방어",
    "15분 저가 방어", "첫 15분 양봉", "첫 15분 양봉과 선 방어", "월별 일봉 선택", "월별 장 초반 선택"]
FAMILIES = {"daily": list(range(25)), "opening": [0,25,26,27,28,29]}
TEST_START = "2026-07-01"
LAST = "2026-12-11"
PERIODS = {
    "q3": (TEST_START,"2026-09-30"),
    "q4": ("2026-10-01",LAST),
    "jul": (TEST_START,LAST),
    "nov": ("2026-11-02",LAST),
    "release": ("2026-11-23",LAST),
    "oct_only": ("2026-10-01","2026-10-31"),
    "nov_only": ("2026-11-01","2026-11-30"),
    "dec_only": ("2026-12-01",LAST),
}
TRAIN = {10: PERIODS["q3"], 11: ("2026-08-01","2026-10-31"), 12: ("2026-09-01","2026-11-30")}


def lag(a, n=1, fill=False):
    x = np.empty_like(a)
    x[..., :n] = fill
    x[..., n:] = a[..., :-n]
    return x


def decide(values, names):
    """Inputs are [symbol, session]. Output is permission on the possible fill date.
    Only the five 09:45 variants depend on anything from that morning.
    """
    v = values
    c,h,l = v["c"], v["h"], v["l"]
    red,green = v["red"],v["green"]
    p = v["pos"].astype(bool)
    above = c > green
    twice = above & lag(above)
    rising = v["up20"].astype(bool)
    q, s = names.index("QQQ"), names.index("SOXX")
    q_ok = c[q] > v["a20"][q]
    s_ok = c[s] > v["a20"][s]
    high = c > lag(h,fill=np.nan)
    brk = c - green
    upper = (h>l) & ((c-l) >= .7*(h-l))
    fresh = p & ~v["first_prev"].astype(bool)
    ok = np.empty((30, *p.shape), dtype=bool)
    ok[0] = p
    ok[1] = p & ~fresh
    ok[2] = ok[1] & ~lag(fresh)
    close_filters = [
        twice, twice & lag(above,2), twice & (c>lag(c,fill=np.nan)),
        high, c>v["top5"], upper, v["volume"] >= 1.2*v["vol20"],
        brk >= .25*v["atr"], brk <= v["atr"], p & (l<=green),
        rising, v["a10"]>v["a20"], v["strength5"]>v["strength5"][q],
        q_ok, s_ok, rising | twice, q_ok | twice, twice & (h>l) & ((c-l)>=.5*(h-l)),
        high | twice, (brk <= v["atr"]) | twice, c>v["last_hour"],
        (v["orange"]<=red) | (l>v["orange"]),
    ]
    assert len(close_filters) == 22
    for i, condition in enumerate(close_filters,3):
        ok[i] = p & lag(above & condition)
    complete = (v["opening_bars"] == 3) & np.isfinite(v["p585"])
    ready = p & lag(above) & complete
    above15 = v["last15"] > green
    up15 = v["last15"] > v["p570"]
    ok[25:30] = np.stack([ready, ready & above15, ready & (v["low15"]>green),
                          ready & up15, ready & up15 & above15])
    return positions(ok,p), ok


def positions(ok,p):
    # The last qualified event must occur after the most recent baseline cash session.
    t = np.arange(1, p.shape[1]+1, dtype=np.int32)
    last_entry = np.maximum.accumulate(np.where(ok, t, 0), axis=-1)
    last_exit = np.maximum.accumulate(np.where(~p,t,0), axis=-1)
    pos = last_entry > last_exit
    assert np.array_equal(pos[0], p)
    assert not (pos & ~p).any()
    assert not (lag(pos) & ~pos & p).any()
    return pos


@dataclass
class Market:
    names: list
    groups: np.ndarray
    dates: pd.DatetimeIndex
    v: dict
    pos: np.ndarray
    allowed: np.ndarray

    @classmethod
    def make(cls, frame):
        z = frame.sort_values(["sym","date"])
        names = sorted(z.sym.unique().tolist())
        dates = pd.DatetimeIndex(sorted(z.date.unique()))
        shape = (len(names),len(dates))
        assert not z.duplicated(["sym","date"]).any() and len(z)==np.prod(shape)
        v = {k:z[k].to_numpy(float).reshape(shape) for k in frame if k not in ("date","sym","group")}
        groups = z.groupby("sym").group.first().reindex(names).to_numpy()
        pos, allowed = decide(v,names)
        return cls(names,groups,dates,v,pos,allowed)

    def window(self, a, b, inherited=False, rolling=None):
        i = self.dates.searchsorted(pd.Timestamp(a))
        j = self.dates.searchsorted(pd.Timestamp(b),side="right")
        assert 0 < i < j
        dates = self.dates[i:j]
        pos = self.pos[:,:,i:j].copy()
        v = {k:x[:,i:j] for k,x in self.v.items()}
        fresh = pos[0] & ~v["first_prev"].astype(bool)
        if not inherited:
            # Same opening holding for a pre-window episode. Keep it only until the common exit.
            carry = np.logical_and.accumulate(pos[0],axis=1) & ~fresh[:,:1]
            pos |= carry
        entry = pos & ~lag(pos)
        entry[:,:,0] &= ~self.pos[:,:,i-1] if inherited else fresh[:,0]
        late = entry & (np.arange(len(pos))[:,None,None]>=25)
        locked = []
        if rolling is not None:
            # A new month can select a new filter only on a *new* baseline opportunity.
            cols = np.arange(len(dates))
            idx = np.maximum.accumulate(np.where(fresh,cols,0),axis=1)
            for family in FAMILIES:
                by_day = np.array([rolling[int(m)][family] for m in dates.month],int)
                locked.append(by_day[idx])
            ids = np.stack(locked)
            pos = np.concatenate((pos,np.take_along_axis(pos,ids,axis=0)))
            late = np.concatenate((late,np.take_along_axis(late,ids,axis=0)))
        assert not (lag(pos) & ~pos & pos[0]).any()
        return Window(self.names,self.groups,dates,v,pos,late,fresh,locked)


@dataclass
class Window:
    names: list
    groups: np.ndarray
    dates: pd.DatetimeIndex
    v: dict
    pos: np.ndarray
    late: np.ndarray
    fresh: np.ndarray
    locks: list

    def fills(self, minutes=0):
        """Delay actual in-window changes only. Missing delayed fills remain missing."""
        switch = self.pos != lag(self.pos)
        switch[:,:,0] &= self.fresh[:,0]
        p = self.v["o"] if minutes == 0 else self.v[f"p{570+minutes}"]
        ordinary = np.where(switch,p,self.v["o"])
        return np.where(self.late,self.v[f"p{585+minutes}"],ordinary) if self.late.any() else ordinary

    def rule(self, k, symbols, starts):
        if k < 30:
            return np.full(len(symbols),k)
        return self.locks[k-30][symbols,starts]
