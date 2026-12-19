# Lending Club 신용평가 + 강화학습 (LendSure Model Reissue)

Lending Club 2007–2020Q3 대출 데이터로 두 가지를 만든다.

- **C2**: 부도를 구분하는 신용평가 모형
- **C1**: 월별 포트폴리오 Sharpe 계열 목적함수로 학습한 대출 승인 강화학습 정책(금액 볼륨 80% 유지 조건)

평가는 발행월 기준 walk-forward와 엄격한 36개월 엠바고로 하고, test 기간(2014-01~2017-04, 40개월)은 최종 평가 명령으로 한 번만 연다.

- 요구사항: [`docs/spec.md`](docs/spec.md)
- 설계 결정 기록(근거, 버린 대안, 다시 열 조건): [`docs/decisions.md`](docs/decisions.md)
- 진행 상황: `reports/`의 마일스톤 요약(M0, M1a 완료. 다음은 M1b)

## 환경

- Windows, NVIDIA GPU(드라이버의 CUDA 13.4 이상, CUDA Toolkit 별도 설치 불필요)
- [uv](https://docs.astral.sh/uv/) (Python 3.14.10은 uv가 자동으로 받는다)

```powershell
git clone <this repository>
cd <repository folder>
uv sync
uv run lcrl check_gpu --profile laptop   # 또는 desktop
```

## 데이터

원본 데이터는 저장소에 포함하지 않는다(이용 조건 불명확). Kaggle의 Lending Club 2007–2020Q3 통합본 `Loan_status_2007-2020Q3.gzip`(확장자는 .gzip이지만 압축되지 않은 CSV, 1,773,470,505 바이트)과 `LCDataDictionary.xlsx`를 받아 `data/raw/`에 둔다.

```powershell
uv run lcrl data --profile laptop   # 원본 → data/interim/loans_by_year/issue_year=YYYY (parquet)
uv run pytest
```

`reports/m0_data_check.md`에 원본 SHA-256이 있으니 같은 파일인지 확인할 수 있다.

## 명령

| 명령 | 단계 | 내용 |
| --- | --- | --- |
| `check_gpu` | M0 | 패키지 버전, GPU 인식 확인 |
| `data` | M0 | 원본 → 연도별 parquet, `loan_status` 전수표 |
| `eda` | M1a | ~2013 발행분 탐색 |
| `prepare` | M1b | label, 변수 레지스트리, fold·엠바고 분할, 전처리 |
| `check` | M1b | 레지스트리·분할·엠바고 검사 |
| `baselines` | M3 | 기준선, 신용평가 모형 |
| `train --fold N --seed K` | M4 | RL 학습 |
| `final_eval` | M6 | test 평가(한 번만) |
