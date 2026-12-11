"""노트북이 만든 집계(portfolio_data/*.csv, stats.json)를 웹 페이지용 JSON(행 목록)으로 바꾼다."""
import json, os, pandas as pd
P = 'portfolio_data/'; W = P + 'web/'; os.makedirs(W, exist_ok=True)
def dump(name, df): df.to_json(W + name, orient='records', force_ascii=False)
st = json.load(open(P + 'stats.json'))
flat = {k: v for k, v in st.items() if not isinstance(v, (dict, list))}
json.dump([flat], open(W + 'stats.json', 'w'), ensure_ascii=False)
a = pd.read_csv(P + 'age_share_quarterly.csv')
a['label'] = a['기준_년분기_코드'].astype(str).map(lambda q: f"{q[:4]}년 {q[4]}분기")
dump('age_trend.json', a.rename(columns={'기준_년분기_코드': 'quarter'}).melt(['quarter', 'label'], var_name='age', value_name='share'))
w = pd.read_csv(P + 'wallet_index.csv', index_col=0).reset_index(names='age')
dump('wallet.json', w.rename(columns={'매출_2023': 'sales_2023', '매출_최근': 'sales_last', '유동_2023': 'flo_2023', '유동_최근': 'flo_last', '지수_2023': 'idx_2023', '지수_최근': 'idx_last'}).round(3))
YOUNG = ['커피-음료', '호프-간이주점', '양식음식점', '패스트푸드점', '일식음식점', '편의점', '분식전문점', '스포츠클럽', '제과점', '한식음식점', '일반의류', '화장품']
ind = pd.read_csv(P + 'industry_age.csv', index_col=0).loc[YOUNG].reset_index(names='industry')
ind.columns = ['industry', 's60_2023', 's60_last', 's20_last', 'sales_last_eok']
dump('industry.json', ind.sort_values('s20_last', ascending=False).round(2))
g = pd.read_csv(P + 'growth_by_age.csv', index_col=0).reset_index(names='age').melt('age', var_name='group', value_name='growth')
g['group'] = g.group.replace({'전체': '서울 상권 전체'}); dump('growth.json', g.round(1))
t = pd.read_csv(P + 'time_shift.csv', index_col=0).reset_index(names='slot').melt('slot', var_name='group', value_name='change_pp')
dump('time.json', t.round(2))
y = pd.read_csv(P + 'youth_change.csv', dtype={'상권_코드': str}).rename(columns={'TRDAR_CD_N': 'name', 'SIGNGU_CD_': 'gu', 'XCNTS_VALU': 'x', 'YDNTS_VALU': 'y', 'g': 'growth', '최근': 'sales_last'})
y = y.rename(columns={y.columns[0]: 'code'}); y['sales_last_eok'] = (y.sales_last / 1e8).round(1)
dump('youth.json', y[['code', 'name', 'gu', 'x', 'y', 'growth', 'sales_last_eok']])
hot = pd.DataFrame(st['youth_hot']).rename(columns={'g': 'growth'}); hot['growth'] = hot.growth.round(0); hot['sales_eok'] = hot.sales_eok.round(0)
dump('youth_hot.json', hot)
pr = pd.read_csv(P + 'segment_profile.csv', index_col=0); z = pd.read_csv(P + 'segment_z.csv', index_col=0)
feat = [c for c in pr.columns if c not in ('상권 수', '매출 비중')]
rows = [{'segment': s, 'feature': f.split('_')[-1], 'group': f.split('_')[0] if '_' in f else '고객', 'value': round(pr.loc[s, f] * 100, 1), 'z': round(z.loc[s, f], 2)} for s in pr.index for f in feat]
dump('seg_profile.json', pd.DataFrame(rows))
m = pd.read_csv(P + 'segment_map.csv', dtype={'상권_코드': str}); m = m.rename(columns={m.columns[0]: 'code', 'TRDAR_CD_N': 'name', 'SIGNGU_CD_': 'gu', 'XCNTS_VALU': 'x', 'YDNTS_VALU': 'y', '세그먼트': 'segment', '매출': 'sales'})
m['sales_eok'] = (m.sales / 1e8).round(1); dump('seg_map.json', m[['code', 'name', 'gu', 'x', 'y', 'segment', 'sales_eok']])
seg = pd.DataFrame([{'segment': k, 'n': v['n'], 'sales_share': round(v['sales_share'] * 100, 1), 'growth': round(v['growth'], 1), 'd60': round(v['d60'], 1),
                     's60': round(v['s60'], 1), 's20': round(v['s20'], 1), 'female': round(v['female'] * 100, 1), 'weekend': round(v['weekend'] * 100, 1),
                     'peak': v['peak'], 'examples': ', '.join(e.split('(')[0] for e in v['examples'][:3])} for k, v in st['seg'].items()])
dump('segments.json', seg)
print(sorted(os.listdir(W)))
