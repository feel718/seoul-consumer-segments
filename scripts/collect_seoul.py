"""서울 열린데이터광장에서 상권분석서비스 자료를 내려받아 data/ 에 저장한다 (인증키 불필요).

- 추정매출-상권(OA-15572): 연도별 zip 파일(2021~2025) + 시트 다운로드(2026년 분기)
- 길단위인구(유동인구)-서울시(OA-22180), 길단위인구-상권(OA-15568): 시트 다운로드
- 영역-상권(OA-15560): 상권 위치·자치구 (shapefile)
"""
import io, zipfile, sys, requests, pandas as pd, shapefile, tempfile, os, glob

OUT = sys.argv[1] if len(sys.argv) > 1 else 'data'
FILE_URL = 'https://datafile.seoul.go.kr/bigfile/iot/inf/nio_download.do?&useCache=false'
SHEET_URL = 'https://datafile.seoul.go.kr/bigfile/iot/sheet/csv/download.do'
H = {'Referer': 'https://data.seoul.go.kr/'}

def file_download(inf_id, seq, inf_seq):
    r = requests.post(FILE_URL, data={'infId': inf_id, 'seq': seq, 'infSeq': inf_seq, 'seqNo': ''}, headers=H, timeout=600)
    r.raise_for_status(); return r.content

def sheet_download(inf_id):
    r = requests.post(SHEET_URL, data={'srvType': 'S', 'infId': inf_id, 'serviceKind': 1, 'pageNo': 1,
                      'ssUserId': 'SAMPLE_VIEW', 'strWhere': '', 'strOrderby': 'STDR_YYQU_CD DESC'}, headers=H, timeout=900)
    r.raise_for_status(); return pd.read_csv(io.BytesIO(r.content), encoding='cp949', dtype={'상권_코드': str})

def main():
    os.makedirs(OUT, exist_ok=True)
    # 1) 추정매출: 연도별 zip (seq 47=2021 … 51=2025)
    parts = []
    for seq in [47, 48, 49, 50, 51]:
        z = zipfile.ZipFile(io.BytesIO(file_download('OA-15572', seq, 3)))
        name = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
        parts.append(pd.read_csv(z.open(name), encoding='cp949', dtype={'상권_코드': str}))
        print('추정매출 연도 파일', seq, len(parts[-1]))
    # 2) 2026년 분기는 아직 연도 파일이 없어 시트 다운로드(전체 기간)에서 가져온다
    sheet = sheet_download('OA-15572')
    parts.append(sheet[sheet['기준_년분기_코드'] >= 20261])
    sales = pd.concat(parts, ignore_index=True).drop_duplicates()
    # 용량을 줄이려고 요일·시간대별 '건수' 열은 버린다 (금액 열과 연령대 건수만 분석에 사용)
    sales = sales[[c for c in sales.columns if not (c.endswith('_건수') and not (c.startswith('연령대_') or c == '당월_매출_건수'))]]
    sales.to_parquet(f'{OUT}/sales_trdar.parquet', compression='zstd', compression_level=19, index=False); print('추정매출', sales.shape)
    # 3) 유동인구
    sheet_download('OA-22180').to_csv(f'{OUT}/floating_seoul.csv', index=False)
    sheet_download('OA-15568').to_parquet(f'{OUT}/floating_trdar.parquet')
    # 4) 상권 영역 (중심 좌표·자치구)
    z = zipfile.ZipFile(io.BytesIO(file_download('OA-15560', 5, 3)))
    with tempfile.TemporaryDirectory() as t:
        z.extractall(t)
        shp = glob.glob(f'{t}/*.shp')[0]
        r = shapefile.Reader(shp, encoding='utf-8')
        cols = [f[0] for f in r.fields[1:]]
        pd.DataFrame(r.records(), columns=cols).to_csv(f'{OUT}/trdar_area.csv', index=False)
    print('완료')

if __name__ == '__main__':
    main()
