"""Use the canonical estimate. Effective counts below two have no DSR."""

from gbrc import overfit


def describe(x, index, generation):
    try:
        return overfit.report_line(x, index, generation)
    except ValueError:
        n = overfit.effective_trials(x)
        if n != 1:
            raise
        p = overfit.cscv_pbo(x)
        return f"PBO {p['pbo']:.0%} · 유효 시행 1/{x.shape[1]} · DSR 미정의(유효 시행 1) · 같은 창 탐색 {generation}세대"
