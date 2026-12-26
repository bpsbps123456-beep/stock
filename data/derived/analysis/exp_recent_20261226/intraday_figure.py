"""12월 연속 전환일의 17시 전후 SOXL 수익률을 그림으로 비교한다."""
import os
from pathlib import Path
import tempfile

from followup import check_extra, R, read, np, Switch


def draw():
    check_extra()
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gbrc-mpl'))
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font
    from matplotlib.ticker import FuncFormatter

    font = next((s.name for s in sorted(font_manager.fontManager.ttflist,
                 key=lambda x: (x.name != 'Malgun Gothic', x.name != 'NanumGothic', x.name != 'Noto Sans KR', x.name))
                 if FT2Font(s.fname).get_char_index(ord('흐'))), None)
    if not font:
        raise RuntimeError('그림을 다시 만들려면 한글을 표시하는 글꼴이 필요합니다.')
    mpl.rcParams.update({'font.family': font, 'svg.hashsalt': 'GBRC-20261226', 'text.color': '#142c46'})
    p = read(R/'sessions.csv').set_index('day')
    lab = Switch('lag1')
    np.testing.assert_array_equal(lab.d, p.index)
    mask = p.index >= '2026-12-10'
    assert dict(lab.signals())['10_50_loss'][mask].all()
    p = p.loc[mask]
    x = np.arange(len(p))
    up, down = '#06796F', '#B34328'
    fig = plt.figure(figsize=(12.6, 7.3), facecolor='white')
    fig.text(.06,.923,'같은 전환 신호 속에서 달라진 오후 흐름',size=23,weight='bold')
    fig.text(.06,.865,'SOXL 가격 수익률   /   2026년 12월 10~24일   /   한국 시각   /   비용 0%',size=12,color='#53667c')
    for y0, title, z in [(.54, '첫 거래부터 17시까지', p.pm/p['first']-1),
                          (.167, '17시 1분부터 미국 개장 10분 뒤인 23시 40분까지', p.ten/p.pm_1-1)]:
        ax=fig.add_axes([.087,y0,.874,.244])
        ax.set_title(title,fontsize=14,fontweight='bold',loc='left',pad=12)
        ax.axvspan(6.5,9.5,color='#fff1e9',linewidth=0,zorder=0)
        ax.set_xlim(-.55,10.55)
        ax.set_ylim(-10.7,11.3)
        ax.set_yticks([-10,-5,0,5,10])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:g}%'))
        ax.tick_params(length=0,colors='#53667c',labelsize=10,pad=5)
        ax.grid(axis='y',color='#dee5ec',linewidth=.7,zorder=1)
        ax.axhline(0,color='#8e9dae',linewidth=1,zorder=2)
        ax.set_xticks(x, [day[-2:]+'일' for day in p.index])
        for side in ax.spines.values():
            side.set_visible(False)
        values = z.to_numpy()*100
        ax.bar(x,values,width=.56,color=[up if a>0 else down for a in values],zorder=3)
        for xi, a in zip(x, values):
            ax.text(xi,a+(.38 if a>=0 else -.38),f'{a:+.2f}',ha='center',
                    va='bottom' if a>0 else 'top',color=up if a>0 else down,size=10,weight='bold',
                    bbox=dict(facecolor='#fff1e9' if 7<=xi<=9 else 'white', edgecolor='none', pad=.1))
    fig.text(.087,.071,'21일에는 17시까지 +6.75% 오른 뒤, 17시 1분부터 5.35% 하락했다.',size=13,weight='bold')
    fig.text(.087,.029,'두 구간 사이에는 판단과 체결을 위해 1분을 두었다. 주황색 배경은 오후 수익률이 음수였던 21~23일이다.',size=10,color='#53667c')
    svg = R/'intraday_phase.svg'
    fig.savefig(svg, metadata={'Date': None, 'Title': 'SOXL 12월 전환일의 17시 전후 수익률'})
    svg.write_bytes(('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines()).rstrip()+'\n').encode())
    if 'GBRC_FIGURE_PREVIEW' in os.environ:
        fig.savefig(Path(tempfile.gettempdir())/'gbrc-exp-20261226-phase.png',dpi=100)
    plt.close(fig)


if __name__ == '__main__':
    draw()
