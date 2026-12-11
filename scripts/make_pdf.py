"""웹 페이지(page/index.html) 본문에 숫자를 채우고 차트를 PNG로 바꿔 요약 PDF를 만든다."""
import re, json, sys
from weasyprint import HTML
ROOT = sys.argv[1] if len(sys.argv) > 1 else '.'
s = open(f'{ROOT}/page/index.html', encoding='utf-8').read()
body = s[s.index('<div class="pf" data-read'):s.index('<script>')]
st = json.load(open(f'{ROOT}/portfolio_data/stats.json'))
seg = {r['segment']: r for r in json.load(open(f'{ROOT}/portfolio_data/web/segments.json'))}
hot = json.load(open(f'{ROOT}/portfolio_data/web/youth_hot.json'))
p1 = lambda v: f"{v:.1f}%"; s0 = lambda v: f"{v:+.0f}%"; f1 = lambda v: f"{v:.1f}"; f2 = lambda v: f"{v:.2f}"; i_ = lambda v: f"{int(v):,}"
S = {'s-60q0': ('s60_q0', p1), 's-60qN': ('s60_qN', p1), 's-20q0': ('s20_q0', p1), 's-20qN': ('s20_qN', p1), 's-cafe20': ('g_cafe_20', s0),
     's-cafe60': ('g_cafe_60', s0), 's-grow20': ('grow_share_20', lambda v: f"{v:.0f}%"), 'k-60': ('s60_qN', p1), 'k-60b': ('s60_q0', p1),
     'k-idx': ('idxL_60대 이상', f2), 'k-idxb': ('idx23_60대 이상', f2), 'k-ind': ('ind_up', i_), 'k-indn': ('ind_n', i_), 'k-night': ('t21_L', p1),
     'k-nightb': ('t21_23', p1), 'h-sl': ('s60_slope_y', f1), 'h-f0': ('flo60_23', p1), 'h-f1': ('flo60_L', p1), 'h-c0': ('s60b_커피-음료', p1),
     'h-c1': ('s60l_커피-음료', p1), 'h-p0': ('s60b_호프-간이주점', p1), 'h-p1': ('s60l_호프-간이주점', p1), 'h-m0': ('t06_23', p1), 'h-m1': ('t06_L', p1),
     'h-rho': ('rho_60_morning', f2), 'h-t0': ('top10_20_23', p1), 'h-t1': ('top10_20_L', p1), 'sil': ('sil6', f2), 'lim-g': ('g_total', f1)}
def fill(m):
    tag, attrs, name = m.group(1), m.group(2), re.search(r'data-draw="([^"]+)"', m.group(2)).group(1)
    if name in S:
        f, fmt = S[name]; v = fmt(st[f])
    else:
        w = re.search(r'data-where="segment=([^"]+)"', attrs); fld = re.search(r'data-field="([^"]+)"', attrs).group(1)
        x = seg[w.group(1)][fld]; v = f"{x:+.1f}" if fld == 'growth' else f"{x:.1f}"
    return f'<{tag}{attrs}>{v}</{tag}>'
body = re.sub(r'<(span|div|b)((?:(?!>).)*?data-draw="[^"]+"(?:(?!>).)*)>—</\1>', fill, body)
assert '>—<' not in body, re.findall(r'data-draw="[^"]+"[^>]*>—', body)[:5]
FIG = {'age': 'fig1_age_trend', 'wallet': 'fig2_wallet_index', 'industry': 'fig3_industry_dumbbell', 'growth': 'fig4_growth_by_age', 'time': 'fig5_time_shift',
       'youth': 'fig6_youth_map', 'seg-heat': 'fig7_segment_profile', 'seg-map': 'fig8_segment_map', 'seg-growth': 'fig9_segment_growth'}
for k, f in FIG.items():
    body = re.sub(rf'<div class="pf-chart[^"]*" data-draw="{k}"[^>]*></div>', f'<img class="pf-img" src="file://{ROOT}/figures/{f}.png">', body)
body = re.sub(r'<div class="pf-legend" data-draw="[^"]+"></div>\n?', '', body)
rows = ''.join(f"<tr><td>{h['name']}</td><td>{h['gu']}</td><td>{h['growth']:+.0f}</td><td>{h['sales_eok']:,.0f}</td></tr>" for h in hot)
body = body.replace('<tbody data-draw="hot"></tbody>', f'<tbody>{rows}</tbody>')
# 두 칸 배치는 PDF에서 한 칸으로
body = body.replace('<div class="pf-two">', '<div>')
# PNG에 제목이 있으므로 차트 카드의 h3는 뺀다
body = re.sub(r'(<div class="pf-card pf-chart-card"[^>]*>)\s*<h3>.*?</h3>', r'\1', body, flags=re.S)
body = body.replace('<details>', '<div class="pf-appendix">').replace('</details>', '</div>').replace('<summary>분석에 쓴 방법 풀이</summary>', '<h3>분석에 쓴 방법 풀이</h3>')
assert not re.search(r'class="pf-chart( pf-map)?" data-draw', body)
css = '''
@page { size: A4; margin: 15mm 14mm; @bottom-center { content: counter(page) " / " counter(pages); font-size: 8pt; color: #888; } }
body { font-family: "NanumBarunGothic", sans-serif; color: #191919; font-size: 9.4pt; line-height: 1.6; }
.pf-kicker { font-size: 8.5pt; color: #666; } .pf-title { font-size: 21pt; line-height: 1.25; margin: 4px 0 8px; font-weight: 700; }
.pf-lede { font-size: 10.5pt; margin: 0 0 8px; } .pf-meta span { display: block; font-size: 8.5pt; color: #555; } .pf-meta b { color: #191919; }
h2 { font-size: 13pt; margin: 18px 0 6px; border-bottom: 1px solid #ddd; padding-bottom: 3px; } h3 { font-size: 10.5pt; margin: 6px 0 4px; }
.pf-card { border: 1px solid #e3e3e3; border-radius: 6px; padding: 9px 12px; margin: 8px 0; break-inside: avoid; }
.pf-kpis { display: flex; gap: 6px; } .pf-kpis .pf-card { flex: 1; } .pf-kpi-label, .pf-kpi-sub { font-size: 7.6pt; color: #666; } .pf-kpi-value { font-size: 15pt; font-weight: 700; }
table { border-collapse: collapse; width: 100%; font-size: 8.4pt; } th, td { text-align: left; padding: 4px 6px; border-bottom: 1px solid #e5e5e5; vertical-align: top; }
th { color: #666; } td.pf-k { font-weight: 700; white-space: nowrap; } .pf-badge { border: 1px solid currentColor; border-radius: 99px; padding: 0 6px; font-size: 7.6pt; white-space: nowrap; }
.pf-ok { color: #1a7f37; } .pf-warn { color: #b26b00; } .pf-bad { color: #c62828; }
.pf-img { width: 100%; margin: 4px 0; } .pf-chart-note, .pf-cap, .pf-muted { font-size: 8.2pt; color: #555; } .pf-cap { margin: 4px 0 0; }
.pf-personas { font-size: 0; } .pf-persona { display: inline-block; width: 48%; margin: 0 1% 8px 0; vertical-align: top; font-size: 9.4pt; box-sizing: border-box; } .pf-persona p { margin: 2px 0; } .pf-seg-name { font-size: 8pt; font-weight: 700; }
.pf-section-lede { color: #555; } .pf-appendix dt { font-weight: 700; margin-top: 4px; } .pf-appendix dd { margin: 0 0 0 0; color: #555; }
#segments, #proposals { break-before: page; }
'''
html = f'<html lang="ko"><head><meta charset="utf-8"><style>{css}</style></head><body>{body}<p class="pf-cap">자료: 서울 열린데이터광장 서울시 상권분석서비스 (2021년 1분기~2026년 2분기). 분석 코드와 노트북은 GitHub 저장소에 있습니다.</p></body></html>'
out = f'{ROOT}/서울_상권_소비자_세그먼트_포트폴리오.pdf'
HTML(string=html, base_url=ROOT).write_pdf(out); print(out)
