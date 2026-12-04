"""Draw the November 23 QQQ recovery using completed SIP five-minute bars."""

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
import pandas as pd

from study import HERE, STEP, base


def main():
    prices = pd.read_csv(HERE / 'prices.csv').set_index(['symbol', 'date'])
    previous = prices.at[('QQQ', '2026-11-20'), 'close']
    bars = base.read_feed('sip')['QQQ'].close.tz_convert(base.ET)
    bars = bars.loc['2026-11-23 04:00':'2026-11-23 15:55'].copy()
    bars.index += STEP
    returns = 100 * (bars / previous - 1)
    hours = returns.index.hour + returns.index.minute / 60
    turns = pd.read_csv(HERE / 'turns.csv').query("trough == '2026-11-20'").set_index('rule')
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for family in ('Malgun Gothic', 'Noto Sans CJK KR', 'NanumGothic'):
        if family in fonts:
            plt.rcParams['font.family'] = family
            break

    fig, ax = plt.subplots(figsize=(9.6, 4.5))
    fig.subplots_adjust(left=.075, right=.95, bottom=.22, top=.83)
    ax.axvspan(4, 9.5, facecolor='#e9f2f7')
    ax.plot(hours, returns, color='#205575', linewidth=1.75)
    ax.axhline(0, color='#858d91', lw=.8)
    ax.axvline(9.5, color='#7f888b', lw=1, linestyle='--')
    for key, label, offset in (('half1', '절반 회복', (-34, -43)), ('high1', '원점 회복', (-55, 12)),
                                ('close1', '종가 확인', (-61, -40))):
        when = pd.Timestamp(turns.at[key, 'at']).tz_convert(base.ET)
        x, y = when.hour + when.minute / 60, returns.at[when]
        ax.scatter(x, y, s=37, color='#c66b36', zorder=4)
        ax.annotate(f'{label} {when:%H:%M}\n{y:+.2f}%', (x, y), xytext=offset,
                    textcoords='offset points', color='#753815', fontsize=10,
                    arrowprops={'arrowstyle': '-', 'color': '#aa7556', 'lw': .85})
    ax.set(xlim=(4, 16.2), ylim=(-.25, 9.1), yticks=[0, 2, 4, 6, 8],
           xticks=[4, 6, 9.5, 12, 14, 16], xticklabels=['04:00', '06:00', '09:30', '12:00', '14:00', '16:00'])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}%'))
    ax.grid(axis='y', alpha=.19)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=7)
    fig.suptitle('11월 23일 QQQ, 회복을 언제 알아볼 수 있었나', x=.075, y=.97,
                 ha='left', fontsize=17, fontweight='bold')
    fig.text(.075, .08, '11월 20일 정규장 종가 대비 등락률  ·  미 동부시각  ·  음영은 프리장  ·  Alpaca SIP 5분봉',
             fontsize=10, color='#414a50')
    fig.savefig(HERE / 'nov23.png', dpi=145, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
