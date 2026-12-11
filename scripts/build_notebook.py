"""분석 노트북(seoul_consumer_segments.ipynb)을 만든다. 실행은 nbconvert --execute 로."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 서울의 지갑은 누가 여는가: 상권 매출로 본 소비자 세그먼트
서울시 상권분석서비스 추정매출(상권 1,600여 곳 × 63개 업종 × 분기, 2021년 1분기~2026년 2분기)로
**누가, 언제, 어디서 쓰는지** 바뀐 모습을 찾고, 상권을 소비자 유형으로 나눠 마케팅 타깃과 실행안을 도출합니다.

**순서**: 데이터 불러오기 → 검증 → 가설 1~4 → 상권 세그먼트(군집 분석) → 페르소나와 제안
""")
code("""
import json, os, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY = '#191919', '#666666', '#b9b9b9'
# 연령대 색 고정: 60대 이상 = 파랑, 20대 이하 = 주황, 나머지는 회색 계열 (모든 차트 공통)
AGE_LB = ['20대 이하', '30대', '40대', '50대', '60대 이상']
AGE_COL = {'20대 이하': '#f47230', '30대': '#8f99a3', '40대': '#b3bbc3', '50대': '#d3d8dd', '60대 이상': '#257de0'}
# 세그먼트 색 고정
SEG_COL = {'시장·장보기형': '#00a383', '오피스 외식형': '#6a5acd', '학원가 가족형': '#f2a600',
           '2030 나이트형': '#e0475b', '병원·생활형': '#4aa3df', '쇼핑·카페형': '#ee7fac'}
ROOT = '..' if os.path.exists('../data') else '.'
DATA, FIG, OUT = f'{ROOT}/data/', f'{ROOT}/figures/', f'{ROOT}/portfolio_data/'
ST = {}
def save(fig, name): fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
""")
md("""
## 1. 데이터 불러오기
- **추정매출-상권**: 서울시가 카드사 결제 자료로 추정한 상권별·업종별 분기 매출. 요일·시간대·성별·연령대별 금액이 따로 들어 있습니다.
- **길단위인구(유동인구)**: 같은 서비스의 통신사 기반 유동인구. 연령대별로 '거리에 있는 사람' 비중을 구해 매출 비중과 비교합니다.
- **영역-상권**: 상권의 중심 좌표와 자치구.
- 모두 `scripts/collect_seoul.py`로 서울 열린데이터광장에서 내려받았습니다(인증키 불필요).
""")
code("""
df = pd.read_parquet(DATA + 'sales_trdar.parquet')
area = pd.read_csv(DATA + 'trdar_area.csv', dtype={'TRDAR_CD': str}).set_index('TRDAR_CD')
flo = pd.read_csv(DATA + 'floating_seoul.csv').sort_values('기준_년분기_코드').set_index('기준_년분기_코드')
Q = '기준_년분기_코드'
AGE = ['연령대_10_매출_금액', '연령대_20_매출_금액', '연령대_30_매출_금액', '연령대_40_매출_금액', '연령대_50_매출_금액', '연령대_60_이상_매출_금액']
TM = ['시간대_00~06_매출_금액', '시간대_06~11_매출_금액', '시간대_11~14_매출_금액', '시간대_14~17_매출_금액', '시간대_17~21_매출_금액', '시간대_21~24_매출_금액']
TM_LB = ['0~6시', '6~11시', '11~14시', '14~17시', '17~21시', '21~24시']
def age5(frame):
    # 10대 매출은 0.5% 안팎이라 20대와 묶어 '20대 이하'로 본다
    out = pd.DataFrame({'20대 이하': frame[AGE[0]] + frame[AGE[1]]}, index=frame.index)
    for c, lb in zip(AGE[2:], AGE_LB[1:]): out[lb] = frame[c]
    return out
print(df.shape, '상권', df['상권_코드'].nunique(), '업종', df['서비스_업종_코드_명'].nunique(),
      '기간', df[Q].min(), '~', df[Q].max())
df.head(3)
""")
md("## 2. 검증: 숫자가 서로 맞는가")
code("""
g = df.groupby(Q)[['당월_매출_금액', '주중_매출_금액', '주말_매출_금액', '남성_매출_금액', '여성_매출_금액'] + AGE + TM].sum()
chk = pd.DataFrame({
    '총매출(조원)': g['당월_매출_금액'] / 1e12,
    '주중+주말=총매출': np.isclose(g['주중_매출_금액'] + g['주말_매출_금액'], g['당월_매출_금액'], rtol=1e-3),
    '시간대 합=총매출': np.isclose(g[TM].sum(axis=1), g['당월_매출_금액'], rtol=1e-3),
    '성별 확인 비율': (g['남성_매출_금액'] + g['여성_매출_금액']) / g['당월_매출_금액'],
    '연령 확인 비율': g[AGE].sum(axis=1) / g['당월_매출_금액']})
ST['coverage'] = float(chk['연령 확인 비율'].mean())
ST['n_rows'] = int(len(df)); ST['n_trdar'] = int(df['상권_코드'].nunique()); ST['n_ind'] = int(df['서비스_업종_코드_명'].nunique())
chk.round(3)
""")
md("""
- 요일·시간대 합계는 총매출과 일치합니다.
- **성별·연령이 확인되는 매출은 전체의 약 89%** 입니다(법인카드 등 개인 정보가 없는 결제 제외). 그래서 연령·성별 **비중**은 이 89% 안에서 계산합니다.
- 금액은 명목 금액(물가 반영 전)입니다.
""")
md("""
## 3. 분석 기준과 그렇게 정한 이유
| 기준 | 정한 값 | 이유 |
|---|---|---|
| 비교 기간 | 2023년(4개 분기) vs 최근 4개 분기(2025년 3분기~2026년 2분기) | 2021~2022년은 영업시간 제한 등 코로나19 영향이 남아 있어, 제한이 모두 풀린 첫해인 2023년을 기준으로 삼음. 최근은 계절이 섞이지 않게 4개 분기를 묶음 |
| 연령 묶음 | 10대는 20대와 합쳐 '20대 이하' | 10대 매출 비중이 0.5% 안팎이라 따로 보면 잡음만 커짐 |
| 지표 | 금액 비중(%), 비중 차이(%p) | 물가 상승과 상권 수 변화 영향을 줄이려고 절대 금액보다 구성비로 비교 |
| 소비 지수 | 연령대 매출 비중 ÷ 연령대 유동인구 비중 | 1보다 크면 '거리에 있는 비중보다 더 많이 쓴다'. 인구 변화와 지갑 변화를 가르기 위해 |
| 세그먼트 단위 | 상권(1,500여 곳) | 업종보다 '장소'가 마케팅 실행(출점·옥외광고·제휴) 단위이기 때문 |
| 군집 변수 | 연령 비중, 여성 비중, 시간대 비중, 주말 비중, 업종군 비중 | 누가(연령·성별), 언제(시간·요일), 무엇을(업종) 사는지를 함께 담기 위해 |
""")
code("""
df['기간'] = np.where(df[Q].between(20231, 20234), '2023', np.where(df[Q] >= 20253, '최근', None))
P = df[df['기간'].notna()]
ST['period_base'] = '2023년'; ST['period_last'] = '2025년 3분기~2026년 2분기'
""")
md("""
## 4. 가설 1: 서울 상권 지갑의 주인이 바뀌었다 (60대 이상 ↑, 20대 ↓)
""")
code("""
a = age5(g[AGE]); sh = a.div(a.sum(axis=1), axis=0) * 100
x = np.arange(len(sh)); lab = [f"{str(q)[2:4]}.{str(q)[4]}Q" for q in sh.index]
fig, ax = plt.subplots(figsize=(10, 4.6))
for lb in AGE_LB:
    lw = 2.6 if lb in ('20대 이하', '60대 이상') else 1.4
    ax.plot(x, sh[lb], color=AGE_COL[lb], lw=lw, marker='o' if lw > 2 else None, ms=3.5)
    ax.text(x[-1] + .4, sh[lb].iloc[-1], f"{lb} {sh[lb].iloc[-1]:.1f}%", color=AGE_COL[lb] if lw > 2 else INK2,
            va='center', fontsize=10, fontweight='bold' if lw > 2 else 'normal')
ax.set_xticks(x[::2]); ax.set_xticklabels(lab[::2], fontsize=9); ax.set_xlim(-.5, len(x) + 4.5)
ax.set_ylabel('연령 확인 매출 중 비중(%)')
ax.set_title('60대 이상이 서울 상권 매출 1위 연령대가 됐다')
ax.text(0, 26.2, f"2021년 1분기 60대 이상 {sh['60대 이상'].iloc[0]:.1f}%, 20대 이하 {sh['20대 이하'].iloc[0]:.1f}%", fontsize=9, color=INK2)
save(fig, 'fig1_age_trend.png'); plt.show()
sl = stats.linregress(x, sh['60대 이상']); sl20 = stats.linregress(x, sh['20대 이하'])
ST.update({'s60_q0': sh['60대 이상'].iloc[0], 's60_qN': sh['60대 이상'].iloc[-1], 's20_q0': sh['20대 이하'].iloc[0], 's20_qN': sh['20대 이하'].iloc[-1],
           's60_slope_y': sl.slope * 4, 's60_p': sl.pvalue, 's20_slope_y': sl20.slope * 4, 's20_p': sl20.pvalue,
           'rank1_last': sh.iloc[-1].idxmax()})
print(f"60대 이상 비중 기울기 연 {sl.slope*4:+.2f}%p (p={sl.pvalue:.1e}), 20대 이하 연 {sl20.slope*4:+.2f}%p (p={sl20.pvalue:.1e})")
sh.round(1).tail(6)
""")
md("""
**해석.** 60대 이상 매출 비중은 2021년 1분기 19.3%에서 2026년 2분기 26.7%로 올라 **40대·50대를 제치고 가장 큰 연령대**가 됐습니다.
같은 기간 20대 이하는 13.6%에서 10.1%로 내려왔습니다. 22개 분기 추세선 기울기는 60대 이상 연 +1.5%p, 20대 이하 연 −1.0%p로 둘 다 우연으로 보기 어렵습니다(p < 0.001).
매년 1분기에 계단처럼 뛰는 이유는 해가 바뀌면 나이가 한 살씩 올라 연령대가 다시 나뉘기 때문으로 보입니다.
""")
md("### 인구가 늙어서일까, 지갑이 바뀐 걸까: 유동인구 대비 소비 지수")
code("""
# 10대는 유동인구의 15%를 차지하지만 카드 결제가 거의 없어(매출 0.5%) 지수를 왜곡하므로, 소비 지수는 20세 이상만으로 계산한다
IDX_LB = ['20대', '30대', '40대', '50대', '60대 이상']
IDX_COL = {**AGE_COL, '20대': AGE_COL['20대 이하']}
fa = flo[[c for c in flo.columns if c.startswith('연령대_')]].iloc[:, 1:]; fa.columns = IDX_LB
sa = g[AGE[1:]].copy(); sa.columns = IDX_LB
def period_share(frame, qs): s = frame.loc[frame.index.isin(qs)].sum(); return s / s.sum() * 100
QB = [20231, 20232, 20233, 20234]; QL = [20253, 20254, 20261, 20262]
idx = pd.DataFrame({'매출_2023': period_share(sa, QB), '매출_최근': period_share(sa, QL),
                    '유동_2023': period_share(fa, QB), '유동_최근': period_share(fa, QL)})
idx['지수_2023'] = idx['매출_2023'] / idx['유동_2023']; idx['지수_최근'] = idx['매출_최근'] / idx['유동_최근']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.1, 1]})
ax = axes[0]; w = .38; xx = np.arange(5)
ax.bar(xx - w/2, idx['유동_최근'], w, color='#e3e6ea', label='유동인구 비중')
ax.bar(xx + w/2, idx['매출_최근'], w, color=[IDX_COL[l] for l in IDX_LB], label='매출 비중')
for i, l in enumerate(IDX_LB):
    ax.text(i - w/2, idx['유동_최근'][l] + .4, f"{idx['유동_최근'][l]:.0f}", ha='center', fontsize=9, color=INK2)
    ax.text(i + w/2, idx['매출_최근'][l] + .4, f"{idx['매출_최근'][l]:.0f}", ha='center', fontsize=9, fontweight='bold')
ax.set_xticks(xx); ax.set_xticklabels(IDX_LB); ax.set_ylabel('%'); ax.legend(loc='upper left', fontsize=9)
ax.set_title('거리에 있는 비중 vs 지갑을 여는 비중 (20세 이상, 최근 4분기)')
ax = axes[1]
for i, l in enumerate(IDX_LB):
    ax.plot([idx['지수_2023'][l], idx['지수_최근'][l]], [i, i], color=IDX_COL[l], lw=2.4)
    ax.scatter(idx['지수_2023'][l], i, color='white', edgecolor=IDX_COL[l], s=55, zorder=3, lw=2)
    ax.scatter(idx['지수_최근'][l], i, color=IDX_COL[l], s=55, zorder=3)
    ax.text(max(idx['지수_2023'][l], idx['지수_최근'][l]) + .04, i, f"{idx['지수_2023'][l]:.2f} → {idx['지수_최근'][l]:.2f}", va='center', fontsize=9)
ax.axvline(1, color=GRAY, ls='--', lw=1); ax.set_yticks(range(5)); ax.set_yticklabels(IDX_LB); ax.invert_yaxis()
ax.set_xlim(.4, 1.85); ax.set_xlabel('소비 지수 (매출 비중 ÷ 유동인구 비중)')
ax.set_title('소비 지수: 빈 원 2023년 → 찬 원 최근')
fig.tight_layout(); save(fig, 'fig2_wallet_index.png'); plt.show()
for l in IDX_LB: ST[f'idx23_{l}'] = idx['지수_2023'][l]; ST[f'idxL_{l}'] = idx['지수_최근'][l]; ST[f'flo_d_{l}'] = idx['유동_최근'][l] - idx['유동_2023'][l]
ST['flo60_23'] = idx['유동_2023']['60대 이상']; ST['flo60_L'] = idx['유동_최근']['60대 이상']
idx.round(2)
""")
md("""
**해석.** 거리의 연령 구성(유동인구)은 거의 그대로인데, 매출 구성만 크게 움직였습니다.
60대 이상은 유동인구 비중이 오히려 조금 줄었지만 소비 지수가 0.87에서 1.06으로 올라 1을 넘은 **'거리에 있는 만큼보다 더 쓰는' 연령대**가 됐습니다.
20대는 거리 비중이 거의 그대로인데 지수가 0.65에서 0.53으로 떨어졌습니다. 고령화로 사람 수가 늘어난 효과만으로는 설명되지 않는다는 뜻입니다.
1960년대 출생 세대(해마다 90만~100만 명이 태어난 큰 세대)가 차례로 60대에 들어서며, 경제력 있는 '새로운 60대'가 이 연령대를 채우고 있는 것으로 해석합니다.

**검정 결과: ✅ 채택**
""")
md("## 5. 가설 2: 60대 이상은 '어르신 업종'만이 아니라 2030의 업종에서도 늘었다")
code("""
gi = P.groupby(['서비스_업종_코드_명', '기간'])[AGE + ['당월_매출_금액']].sum()
s = age5(gi).div(age5(gi).sum(axis=1), axis=0) * 100
s60 = s['60대 이상'].unstack(); s20 = s['20대 이하'].unstack(); tot = gi['당월_매출_금액'].unstack()
big = tot['최근'] >= tot['최근'].quantile(.2)
ST['ind_up'] = int((s60['최근'] > s60['2023'])[big].sum()); ST['ind_n'] = int(big.sum())
YOUNG = ['커피-음료', '호프-간이주점', '양식음식점', '패스트푸드점', '일식음식점', '편의점', '분식전문점', '스포츠클럽', '제과점', '한식음식점', '일반의류', '화장품']
d2 = pd.DataFrame({'b': s60.loc[YOUNG, '2023'], 'l': s60.loc[YOUNG, '최근'], 'y': s20.loc[YOUNG, '최근']}).sort_values('y')
fig, ax = plt.subplots(figsize=(9.5, 5.2))
for i, (k, r) in enumerate(d2.iterrows()):
    ax.plot([r.b, r.l], [i, i], color='#9cc3ef', lw=3, solid_capstyle='round')
    ax.scatter(r.b, i, color='white', edgecolor=AGE_COL['60대 이상'], s=60, lw=2, zorder=3)
    ax.scatter(r.l, i, color=AGE_COL['60대 이상'], s=60, zorder=3)
    ax.text(r.l + .5, i, f"{r.b:.1f}% → {r.l:.1f}%  (+{r.l-r.b:.1f}%p)", va='center', fontsize=9)
ax.set_yticks(range(len(d2))); ax.set_yticklabels([f"{k}  · 20대 이하 {v:.0f}%" for k, v in d2.y.items()], fontsize=9.5)
ax.set_xlabel('업종 매출 중 60대 이상 비중(%)\\n빈 원 2023년 → 찬 원 최근 4분기 · 위로 갈수록 20대 이하 비중이 큰 업종'); ax.set_xlim(4, 32)
ax.set_title('카페·주점·패스트푸드에서도 60대 이상 비중이 커졌다')
save(fig, 'fig3_industry_dumbbell.png'); plt.show()
for k in ['커피-음료', '호프-간이주점', '패스트푸드점']: ST[f's60b_{k}'] = s60.loc[k, '2023']; ST[f's60l_{k}'] = s60.loc[k, '최근']
d2.round(1)
""")
code("""
# 매출 증감을 연령대별로 쪼개 보기: 전체 업종 vs 카페
def growth_by_age(frame):
    t = age5(frame.groupby('기간')[AGE].sum()); return (t.loc['최근'] / t.loc['2023'] - 1) * 100
g_all = growth_by_age(P); g_cafe = growth_by_age(P[P['서비스_업종_코드_명'] == '커피-음료'])
g_pub = growth_by_age(P[P['서비스_업종_코드_명'] == '호프-간이주점'])
fig, ax = plt.subplots(figsize=(9.5, 4))
xx = np.arange(5); w = .27
for j, (nm, ser, al) in enumerate([('서울 상권 전체', g_all, .45), ('커피-음료', g_cafe, 1), ('호프-간이주점', g_pub, .75)]):
    bars = ax.bar(xx + (j - 1) * w, ser[AGE_LB], w, color=[AGE_COL[l] for l in AGE_LB], alpha=al, edgecolor='white')
    for i, v in enumerate(ser[AGE_LB]):
        ax.text(i + (j - 1) * w, v + (1.2 if v >= 0 else -3.5), f"{v:+.0f}", ha='center', fontsize=8.5)
ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(xx); ax.set_xticklabels(AGE_LB); ax.set_ylabel('2023년 대비 매출 증감률(%)')
ax.set_title(f"카페에서 20대 이하 매출은 {g_cafe['20대 이하']:.0f}%, 60대 이상은 +{g_cafe['60대 이상']:.0f}%")
ax.text(-.45, ax.get_ylim()[1] * .92, '막대 순서: 서울 상권 전체(연하게) · 커피-음료(진하게) · 호프-간이주점', fontsize=8.5, color=INK2)
save(fig, 'fig4_growth_by_age.png'); plt.show()
ST.update({'g_all_60': g_all['60대 이상'], 'g_all_20': g_all['20대 이하'], 'g_cafe_60': g_cafe['60대 이상'], 'g_cafe_20': g_cafe['20대 이하'],
           'g_pub_60': g_pub['60대 이상'], 'g_pub_20': g_pub['20대 이하'],
           'g_total': (P.loc[P['기간'] == '최근', '당월_매출_금액'].sum() / P.loc[P['기간'] == '2023', '당월_매출_금액'].sum() - 1) * 100})
pd.DataFrame({'전체': g_all, '카페': g_cafe, '호프': g_pub}).round(1)
""")
md("""
**해석.** 매출 상위 업종 49개 중 46개에서 60대 이상 비중이 커졌습니다. 눈여겨볼 곳은 20대 이하 비중이 가장 큰 '젊은 업종'입니다.
카페(커피-음료)의 60대 이상 비중은 7.7%에서 10.5%로, 호프·간이주점은 8.0%에서 11.3%로 올랐습니다.
카페 전체 매출은 2023년과 거의 같지만 속을 보면 **20대 이하 매출이 19% 줄고 60대 이상 매출이 34% 늘어 서로 상쇄**한 결과입니다.
즉 '젊은 업종'의 성장 동력이 이미 시니어 쪽으로 옮겨 가고 있습니다.

**검정 결과: ✅ 채택**
""")
md("## 6. 가설 3: 하루 소비 시간이 앞당겨졌다 (밤 ↓, 아침 ↑)")
code("""
def tshare(frame): t = frame.groupby('기간')[TM].sum(); return t.div(t.sum(axis=1), axis=0) * 100
rows = {'서울 상권 전체': P, '한식음식점': P[P['서비스_업종_코드_명'] == '한식음식점'],
        '호프-간이주점': P[P['서비스_업종_코드_명'] == '호프-간이주점'], '커피-음료': P[P['서비스_업종_코드_명'] == '커피-음료']}
dt = pd.DataFrame({k: (tshare(v).loc['최근'] - tshare(v).loc['2023']).values for k, v in rows.items()}, index=TM_LB)
fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.6), sharey=True)
for ax, k in zip(axes, dt.columns):
    v = dt[k]; cols = ['#257de0' if t > 0 else '#f47230' for t in v]
    ax.bar(range(6), v, color=cols)
    for i, t in enumerate(v): ax.text(i, t + (.08 if t >= 0 else -.28), f"{t:+.1f}", ha='center', fontsize=8)
    ax.axhline(0, color=INK2, lw=.8); ax.set_xticks(range(6)); ax.set_xticklabels([t.replace('시', '') for t in TM_LB], fontsize=8, rotation=0)
    ax.set_title(k, fontsize=11)
axes[0].set_ylabel('시간대 매출 비중 변화(%p)')
fig.suptitle('밤 9시 이후 비중은 줄고 오전 비중은 늘었다 (2023년 → 최근 4분기)', x=.01, ha='left', fontsize=13, fontweight='bold')
fig.tight_layout(); save(fig, 'fig5_time_shift.png'); plt.show()
ts = tshare(P)
ST.update({'t06_23': ts.loc['2023', TM[1]], 't06_L': ts.loc['최근', TM[1]], 't21_23': ts.loc['2023', TM[5]], 't21_L': ts.loc['최근', TM[5]],
           'pub21_d': dt.loc['21~24시', '호프-간이주점']})
# 상권 단위: 60대 이상 비중이 높은 상권일수록 오전 비중이 높은가
ga = P[P['기간'] == '최근'].groupby('상권_코드')[AGE + TM].sum()
lv = pd.DataFrame({'s60': ga[AGE[-1]] / ga[AGE].sum(axis=1), 'morning': ga[TM[1]] / ga[TM].sum(axis=1)}).dropna()
r, p = stats.spearmanr(lv.s60, lv.morning); ST['rho_60_morning'] = r
print(f"상권별 60대 이상 비중 vs 오전(6~11시) 비중 스피어만 상관 {r:.2f} (p={p:.1e})")
dt.round(2)
""")
md("""
**해석.** 서울 전체로 오전 6~11시 매출 비중은 11.1%에서 11.9%로 늘고, 밤 9~12시는 8.1%에서 7.5%로 줄었습니다.
호프·간이주점은 밤 9시 이후 비중이 3.7%p 빠지고 저녁 이른 시간으로 옮겨 갔습니다. 회식·2차 문화가 줄어든 흐름과 맞습니다.
상권 단위로 보면 60대 이상 비중이 높은 상권일수록 오전 매출 비중도 높아(스피어만 상관 0.30), **시니어 소비가 커질수록 하루 소비 시간표가 앞당겨진다**고 볼 수 있습니다.
다만 자료가 연령과 시간대를 따로 주기 때문에(교차표 없음) '60대가 오전에 쓴다'를 직접 확인한 것은 아닙니다.

**검정 결과: ✅ 채택** (변화 폭은 1%p 미만으로 작음)
""")
md("## 7. 가설 4: 20대 소비는 사라진 게 아니라 일부 상권으로 몰렸다")
code("""
gb = P.groupby(['상권_코드', '기간'])[AGE].sum()
y20 = (gb[AGE[0]] + gb[AGE[1]]).unstack().fillna(0)
def top_share(v, frac=.1): v = v.sort_values(ascending=False); return v.iloc[:int(len(v) * frac)].sum() / v.sum() * 100
ST['top10_20_23'] = top_share(y20['2023']); ST['top10_20_L'] = top_share(y20['최근'])
ST['grow_share_20'] = float((y20['최근'] > y20['2023'])[y20['2023'] > 0].mean() * 100)
big20 = y20[y20['2023'] >= y20['2023'].quantile(.75)].copy()   # 20대 매출이 큰 상위 25% 상권
big20['g'] = (big20['최근'] / big20['2023'] - 1) * 100
big20 = big20.join(area[['TRDAR_CD_N', 'XCNTS_VALU', 'YDNTS_VALU', 'SIGNGU_CD_']], how='inner')
fig, ax = plt.subplots(figsize=(9.5, 7.2))
allp = area[['XCNTS_VALU', 'YDNTS_VALU']]
ax.scatter(allp.XCNTS_VALU, allp.YDNTS_VALU, s=3, color='#e6e6e6', zorder=1)
c = np.clip(big20.g, -50, 50)
sc = ax.scatter(big20.XCNTS_VALU, big20.YDNTS_VALU, c=c, cmap='RdBu_r', vmin=-50, vmax=50,
                s=np.sqrt(big20['최근'] / 1e8) * 2.5 + 5, edgecolor='white', lw=.4, zorder=2, alpha=.9)
LABELS = {'경수초등학교': ('성수 경수초 일대', (12, -14)), '한강로동땡땡거리(은행나무길)': ('용산 땡땡거리', (-20, -22)), '뚝섬역상점가': ('뚝섬역 상점가', (12, 6)),
          '동묘앞역(동묘)': ('동묘', (-10, 16)), '동대문패션타운 관광특구': ('동대문패션타운', (14, 2)), '영등포청과시장(조광시장)': ('영등포 청과시장', (-30, 14))}
for _, r_ in big20[big20.TRDAR_CD_N.isin(LABELS)].iterrows():
    t, off = LABELS[r_.TRDAR_CD_N]
    ax.annotate(f"{t} {r_.g:+.0f}%", (r_.XCNTS_VALU, r_.YDNTS_VALU), xytext=off, textcoords='offset points', fontsize=9, color='#b2182b', fontweight='bold',
                arrowprops=dict(arrowstyle='-', color='#b2182b', lw=.6))
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for sp in ax.spines.values(): sp.set_visible(False)
cb = fig.colorbar(sc, ax=ax, shrink=.5, pad=.01); cb.set_label('20대 이하 매출 증감률(%), ±50% 이상은 끝 색')
ax.set_title(f"20대 이하 매출이 큰 상권 {len(big20)}곳 중 늘어난 곳은 {(big20.g > 0).mean()*100:.0f}% (빨강 = 증가)")
ST['big20_n'] = int(len(big20)); ST['big20_up'] = float((big20.g > 0).mean() * 100)
save(fig, 'fig6_youth_map.png'); plt.show()
grow20 = big20.sort_values('g', ascending=False)
# +300% 넘는 곳은 상권 경계·추정 방식 변화 가능성이 있어 목록에서 뺀다
ST['youth_excluded'] = grow20.loc[grow20.g > 300, 'TRDAR_CD_N'].tolist()
grow20 = grow20[(grow20['최근'] >= grow20['최근'].quantile(.5)) & (grow20.g <= 300)].head(10)
ST['youth_hot'] = [{'name': n, 'gu': gname, 'g': float(gv), 'sales_eok': float(sv / 1e8)} for n, gname, gv, sv in zip(grow20.TRDAR_CD_N, grow20.SIGNGU_CD_, grow20.g, grow20['최근'])]
print(f"20대 이하 매출 상위 10% 상권 점유율 {ST['top10_20_23']:.1f}% → {ST['top10_20_L']:.1f}%, 20대 매출이 늘어난 상권 {ST['grow_share_20']:.0f}%")
grow20[['TRDAR_CD_N', 'SIGNGU_CD_', 'g', '최근']].round(1)
""")
md("""
**해석.** 20대 이하 매출이 늘어난 상권은 전체의 약 19%뿐이고, 상위 10% 상권이 차지하는 비중은 74.8%에서 76.1%로 1.3%p 커지는 데 그쳤습니다.
'몰렸다'기보다는 **대부분 상권에서 줄었고, 일부 상권만 버텼다**에 가깝습니다. 그 일부는 성수(경수초등학교 일대)·뚝섬, 용산 땡땡거리, 동묘처럼 '로컬 핫플'로 불리는 곳과 동대문 일대입니다.
2030 타깃 마케팅이라면 서울 전역보다 이런 성장 상권에 예산을 모으는 편이 효율적입니다.

**검정 결과: 🔶 부분 채택** (집중도 증가는 작고, 감소가 더 넓게 퍼짐)
""")
md("""
## 8. 상권 세그먼트: 서울 상권을 6가지 소비자 유형으로
최근 4분기 자료로 상권마다 '누가·언제·무엇을' 사는지 20개 지표를 만들고, 표준화한 뒤 K-평균 군집으로 묶었습니다.
매출 하위 5% 상권은 비중이 불안정해 뺐습니다.
""")
GRP = """GRP = {'외식': ['한식음식점', '중식음식점', '일식음식점', '양식음식점', '분식전문점', '패스트푸드점', '치킨전문점', '제과점'], '카페': ['커피-음료'],
       '주점': ['호프-간이주점', '노래방'], '장보기': ['슈퍼마켓', '편의점', '청과상', '수산물판매', '육류판매', '반찬가게', '미곡판매'],
       '의료': ['일반의원', '치과의원', '한의원', '의약품', '의료기기', '안경'],
       '패션뷰티': ['일반의류', '신발', '가방', '화장품', '시계및귀금속', '미용실', '네일숍', '피부관리실'],
       '교육': ['일반교습학원', '외국어학원', '예술학원', '스포츠 강습']}"""
code(GRP + """
GMAP = {v: k for k, vs in GRP.items() for v in vs}
df['업종군'] = df['서비스_업종_코드_명'].map(GMAP).fillna('기타')
def features(frame):
    a_ = frame.groupby('상권_코드')[AGE + TM + ['남성_매출_금액', '여성_매출_금액', '주말_매출_금액', '당월_매출_금액']].sum()
    F = pd.DataFrame(index=a_.index)
    a5 = age5(a_); F[[f'연령_{l}' for l in AGE_LB]] = a5.div(a5.sum(axis=1), axis=0).values
    F[[f'시간_{t}' for t in TM_LB]] = a_[TM].div(a_[TM].sum(axis=1), axis=0).values
    F['여성 비중'] = a_['여성_매출_금액'] / (a_['남성_매출_금액'] + a_['여성_매출_금액'])
    F['주말 비중'] = a_['주말_매출_금액'] / a_['당월_매출_금액']
    gi_ = frame.pivot_table(index='상권_코드', columns='업종군', values='당월_매출_금액', aggfunc='sum').fillna(0)
    F = F.join(gi_.div(gi_.sum(axis=1), axis=0).drop(columns='기타').add_prefix('업종_'))
    F['매출'] = a_['당월_매출_금액']; return F.dropna()
F = features(df[df[Q] >= 20253])
F = F[F['매출'] >= F['매출'].quantile(.05)]
X = F.drop(columns=['매출']); Z = StandardScaler().fit_transform(X)
sil = {k: silhouette_score(Z, KMeans(k, n_init=20, random_state=42).fit_predict(Z)) for k in range(3, 9)}
print('실루엣 계수', {k: round(v, 3) for k, v in sil.items()})
km = KMeans(6, n_init=50, random_state=42).fit(Z); F['군집'] = km.labels_
ST['sil6'] = sil[6]; ST['n_clustered'] = int(len(F))
""")
code("""
prof = F.groupby('군집').mean()
# 군집 이름은 프로파일에서 가장 두드러진 특징으로 붙인다 (실행할 때마다 번호가 바뀌어도 이름은 같게)
name = {}
rules = [('업종_장보기', '시장·장보기형'), ('업종_교육', '학원가 가족형'), ('업종_패션뷰티', '쇼핑·카페형'), ('업종_의료', '병원·생활형')]
left = list(prof.index)
for col, nm in rules:
    c = prof.loc[left, col].idxmax(); name[c] = nm; left.remove(c)
c = prof.loc[left, '시간_21~24시'].idxmax(); name[c] = '2030 나이트형'; left.remove(c)
name[left[0]] = '오피스 외식형'
F['세그먼트'] = F['군집'].map(name)
SEG = list(SEG_COL)
pr = F.groupby('세그먼트').mean().loc[SEG]
pr['상권 수'] = F.groupby('세그먼트').size(); pr['매출 비중'] = F.groupby('세그먼트')['매출'].sum() / F['매출'].sum()
show = ['연령_20대 이하', '연령_30대', '연령_40대', '연령_50대', '연령_60대 이상', '여성 비중', '주말 비중',
        '시간_6~11시', '시간_11~14시', '시간_17~21시', '시간_21~24시', '업종_외식', '업종_카페', '업종_주점', '업종_장보기', '업종_의료', '업종_패션뷰티', '업종_교육']
V = pr[show] * 100; Zs = (pr[show] - F[show].mean()) / F[show].std()
fig, ax = plt.subplots(figsize=(13, 4.6))
im = ax.imshow(Zs.values, cmap='RdBu_r', vmin=-2, vmax=2, aspect='auto')
for i in range(len(SEG)):
    for j in range(len(show)):
        ax.text(j, i, f"{V.values[i, j]:.0f}", ha='center', va='center', fontsize=8.5, color='white' if abs(Zs.values[i, j]) > 1.2 else INK)
ax.set_xticks(range(len(show))); ax.set_xticklabels([s.split('_')[-1] for s in show], fontsize=9, rotation=40, ha='right')
ax.set_yticks(range(len(SEG))); ax.set_yticklabels([f"{s} ({pr.loc[s, '상권 수']:.0f}곳)" for s in SEG], fontsize=10)
for t, s in zip(ax.get_yticklabels(), SEG): t.set_color(SEG_COL[s])
ax.grid(False); ax.set_title('세그먼트별 프로파일: 숫자 = 비중(%), 색 = 서울 평균보다 높으면 빨강·낮으면 파랑')
for xv in [4.5, 6.5, 10.5]: ax.axvline(xv, color='white', lw=3)
save(fig, 'fig7_segment_profile.png'); plt.show()
pr[['상권 수', '매출 비중']].assign(**{'매출 비중': lambda d: (d['매출 비중'] * 100).round(1)})
""")
code("""
fig, ax = plt.subplots(figsize=(9.5, 7.2))
ax.scatter(area.XCNTS_VALU, area.YDNTS_VALU, s=3, color='#eeeeee')
M = F.join(area[['XCNTS_VALU', 'YDNTS_VALU', 'TRDAR_CD_N', 'SIGNGU_CD_']], how='inner')
for s_ in SEG:
    m = M[M['세그먼트'] == s_]
    ax.scatter(m.XCNTS_VALU, m.YDNTS_VALU, s=np.sqrt(m['매출'] / 1e8) * 2.2 + 4, color=SEG_COL[s_], alpha=.8, edgecolor='white', lw=.3, label=s_)
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for sp in ax.spines.values(): sp.set_visible(False)
ax.legend(handles=[mpl.lines.Line2D([], [], marker='o', ls='', color=SEG_COL[s_], ms=9, label=s_) for s_ in SEG], loc='lower left', fontsize=9.5, ncol=2)
ax.set_title('서울 상권 세그먼트 지도 (점 크기 = 최근 4분기 매출)')
save(fig, 'fig8_segment_map.png'); plt.show()
""")
code("""
# 세그먼트별 2023년 → 최근 4분기 변화 (같은 상권 구성으로 비교)
seg_of = F['세그먼트']
P2 = P[P['상권_코드'].isin(seg_of.index)].assign(세그먼트=lambda d: d['상권_코드'].map(seg_of))
gs = P2.groupby(['세그먼트', '기간'])[AGE + ['당월_매출_금액']].sum()
gr = (gs['당월_매출_금액'].unstack()['최근'] / gs['당월_매출_금액'].unstack()['2023'] - 1) * 100
s60s = (gs[AGE[-1]] / gs[AGE].sum(axis=1)).unstack() * 100
s20s = ((gs[AGE[0]] + gs[AGE[1]]) / gs[AGE].sum(axis=1)).unstack() * 100
SG = pd.DataFrame({'매출 증감률': gr, '60대 이상 비중 변화': s60s['최근'] - s60s['2023'], '20대 이하 비중 변화': s20s['최근'] - s20s['2023'],
                   '60대 이상 비중': s60s['최근'], '20대 이하 비중': s20s['최근']}).loc[SEG]
fig, ax = plt.subplots(figsize=(9, 4.6))
for s_ in SEG:
    r_ = SG.loc[s_]; ax.scatter(r_['60대 이상 비중 변화'], r_['매출 증감률'], s=pr.loc[s_, '매출 비중'] * 3000, color=SEG_COL[s_], alpha=.85, edgecolor='white')
    ax.annotate(s_, (r_['60대 이상 비중 변화'], r_['매출 증감률']), xytext=(np.sqrt(pr.loc[s_, '매출 비중'] * 3000) / 2 + 5, -4), textcoords='offset points', fontsize=10, color=SEG_COL[s_], fontweight='bold')
ax.axhline(ST['g_total'], color=GRAY, ls='--', lw=1); ax.text(ax.get_xlim()[0], ST['g_total'] + .4, f"서울 전체 {ST['g_total']:+.1f}%", fontsize=8.5, color=INK2)
ax.set_xlabel('60대 이상 매출 비중 변화(%p, 2023년 → 최근)'); ax.set_ylabel('매출 증감률(%, 명목)')
ax.set_title('매출이 늘어난 곳은 쇼핑·카페형과 시장·장보기형 (원 크기 = 매출 비중)')
save(fig, 'fig9_segment_growth.png'); plt.show()
ST['seg'] = {s_: {'n': int(pr.loc[s_, '상권 수']), 'sales_share': float(pr.loc[s_, '매출 비중']), 'growth': float(SG.loc[s_, '매출 증감률']),
                  'd60': float(SG.loc[s_, '60대 이상 비중 변화']), 's60': float(SG.loc[s_, '60대 이상 비중']), 's20': float(SG.loc[s_, '20대 이하 비중']),
                  'female': float(pr.loc[s_, '여성 비중']), 'weekend': float(pr.loc[s_, '주말 비중']),
                  'peak': max(TM_LB, key=lambda t: pr.loc[s_, f'시간_{t}']),
                  'top_ind': [k.replace('업종_', '') for k in pr.loc[s_, [c for c in pr.columns if c.startswith('업종_')]].sort_values(ascending=False).index[:3]],
                  'examples': [area.loc[t, 'TRDAR_CD_N'] for t in F[F['세그먼트'] == s_]['매출'].nlargest(4).index if t in area.index]} for s_ in SEG}
SG.round(1)
""")
md("""
**해석.** 여섯 세그먼트는 '누가·언제·무엇을'이 뚜렷하게 다릅니다(히트맵).
실루엣 계수가 0.13 수준이라 경계가 칼같이 나뉘는 군집은 아니어서, 상권을 단정하는 꼬리표가 아니라 **대표 유형**으로 읽어야 합니다.
2023년 대비 매출(명목)은 쇼핑·카페형(+8.8%)과 시장·장보기형(+5.5%)만 서울 평균(+2.1%)을 넘었고, 20대 의존도가 가장 높은 2030 나이트형은 −2.8%로 가장 약했습니다.
모든 세그먼트에서 60대 이상 비중이 커졌고, 이미 시니어 비중이 가장 높던 시장·장보기형에서 +6.6%p로 가장 빨리 커졌습니다.
""")
code("""
# 웹 페이지와 PDF가 쓰는 집계 파일 저장
os.makedirs(OUT, exist_ok=True)
sh.round(2).to_csv(OUT + 'age_share_quarterly.csv'); idx.round(3).to_csv(OUT + 'wallet_index.csv')
pd.DataFrame({'60대 이상_2023': s60['2023'], '60대 이상_최근': s60['최근'], '20대 이하_최근': s20['최근'], '매출_최근_억원': tot['최근'] / 1e8}).round(2).to_csv(OUT + 'industry_age.csv')
pd.DataFrame({'전체': g_all, '커피-음료': g_cafe, '호프-간이주점': g_pub}).round(2).to_csv(OUT + 'growth_by_age.csv')
dt.round(3).to_csv(OUT + 'time_shift.csv')
pr[show + ['상권 수', '매출 비중']].round(4).to_csv(OUT + 'segment_profile.csv'); Zs.round(3).to_csv(OUT + 'segment_z.csv'); SG.round(2).to_csv(OUT + 'segment_change.csv')
M[['TRDAR_CD_N', 'SIGNGU_CD_', 'XCNTS_VALU', 'YDNTS_VALU', '세그먼트', '매출']].to_csv(OUT + 'segment_map.csv')
big20[['TRDAR_CD_N', 'SIGNGU_CD_', 'XCNTS_VALU', 'YDNTS_VALU', 'g', '최근']].round(2).to_csv(OUT + 'youth_change.csv')
def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 4)
    if isinstance(o, np.integer): return int(o)
    return o
json.dump(clean(ST), open(OUT + 'stats.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(clean({k: v for k, v in ST.items() if k not in ('seg', 'youth_hot')}), ensure_ascii=False)[:1500])
""")
md("""
## 9. 결론
| # | 가설 | 결과 | 근거 |
|---|---|---|---|
| H1 | 상권 지갑의 주인이 60대 이상으로 바뀌었다 | ✅ 채택 | 60대 이상 매출 비중 19.3% → 26.7%로 1위, 유동인구 비중은 그대로인데 소비 지수 0.87 → 1.06 |
| H2 | 60대 이상이 2030 업종에서도 늘었다 | ✅ 채택 | 매출 상위 49개 업종 중 46개에서 비중 증가, 카페 60대 이상 매출 +34% · 20대 이하 −19% |
| H3 | 하루 소비 시간이 앞당겨졌다 | ✅ 채택 | 오전 비중 11.1% → 11.9%, 밤 9시 이후 8.1% → 7.5%, 호프 밤 시간 −3.7%p |
| H4 | 20대 소비가 일부 상권으로 몰렸다 | 🔶 부분 채택 | 상위 10% 집중도 +1.3%p에 그침, 20대 매출이 늘어난 상권은 약 19% |

세그먼트·페르소나·제안은 README와 웹 페이지에 정리했습니다.
""")
nb['cells'] = C
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'seoul_consumer_segments.ipynb')
print('cells', len(C))
