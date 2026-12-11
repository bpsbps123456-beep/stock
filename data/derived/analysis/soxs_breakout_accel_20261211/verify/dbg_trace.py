import sys, numpy as np, pandas as pd
sys.path.insert(0, '.')
import reimpl as R
days = R.load_days()
D, a, f = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
d = pd.Timestamp(sys.argv[1]); dd = days[d]
k0 = R.crash_bar(dd, D); print('k0', k0, 'HM', np.maximum.accumulate(dd['h'])[k0])
end = int(sys.argv[5]) if len(sys.argv) > 5 else k0 + 60
for i in range(max(k0-2,0), min(end, len(dd['c']))):
    print(i, dd['o'][i], dd['h'][i], dd['l'][i], dd['c'][i])
print(R.line_a_events(dd, D, a, f))
