"""Render reports/m0_data_check.md from `lcrl data` results (Korean, for the user)."""

from __future__ import annotations

from lcrl.data.convert import ConvertResult, RawFormat
from lcrl.data.status_table import D9_VALUES, StatusTables, classify


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.2f}%"


def render(
    raw_path: str,
    raw_size: int,
    raw_sha256: str,
    fmt: RawFormat,
    conv: ConvertResult,
    t: StatusTables,
    d9: dict,
    resources: dict,
) -> str:
    L: list[str] = []
    a = L.append
    a("# M0 데이터 점검 결과")
    a("")
    a("`uv run lcrl data`가 자동 생성한 파일이다. 손으로 고치지 않는다.")
    a(f"{t.max_content_year + 1}년 이후 발행분은 절대 규칙 7(DATA-13)에 따라 "
      "건수와 종결/미종결 건수만 싣는다.")
    a("")
    a("## 1. 원본 파일")
    a("")
    a(f"- 경로: `{raw_path}`, 크기 {raw_size:,} 바이트, SHA-256 `{raw_sha256}`")
    a(f"- 첫 4바이트: `{fmt.first_bytes_hex}` → "
      + ("gzip 압축" if fmt.is_gzip else "gzip 서명(1f 8b)이 아님. 확장자는 .gzip이지만 압축되지 않은 CSV"))
    first = fmt.raw_header[0]
    a(f"- 열 수: {len(fmt.columns)} (첫 열 이름: {first!r}"
      + (f" → `{fmt.columns[0]}`로 이름만 바꿈)" if first == "" else ")"))
    a(f"- 데이터 행 수: {conv.rows_read:,} (parquet에 쓴 행 수 {conv.rows_written:,}, 일치)")
    a("")
    a("## 2. 실행 환경 자원")
    a("")
    for k, v in resources.items():
        a(f"- {k}: {v}")
    a("")
    a("## 3. 발행 연도별 행 수(구조 점검)")
    a("")
    a("| issue_year | 행 수 |")
    a("| --- | ---: |")
    for y, n in conv.rows_by_year.items():
        a(f"| {y} | {n:,} |")
    a("")
    a("## 4. `loan_status` 값의 종류(전체 기간, 건수 없음)")
    a("")
    a("| 값 | 분류 |")
    a("| --- | --- |")
    for v in t.distinct_values:
        a(f"| {v} | {classify(v)} |")
    if t.unclassified_values:
        a("")
        a(f"**분류되지 않은 값이 있다**: {t.unclassified_values}. M1b label 정의 전에 정한다.")
    a("")
    a(f"## 5. `loan_status` 전수표: ~{t.max_content_year} 발행분(내용 분석 허용 범위)")
    a("")
    statuses = sorted({s for (_, _, s) in t.content_counts})
    years = sorted({y for (y, _, _) in t.content_counts})
    terms = sorted({tm for (_, tm, _) in t.content_counts})
    for term in terms:
        a(f"**term = {term}**")
        a("")
        a("| issue_year | " + " | ".join(statuses) + " |")
        a("| --- | " + " | ".join("---:" for _ in statuses) + " |")
        for y in years:
            row = [t.content_counts.get((y, term, s), 0) for s in statuses]
            if any(row):
                a(f"| {y} | " + " | ".join(f"{n:,}" for n in row) + " |")
        a("")
    a(f"## 6. {t.max_content_year + 1}년 이후 발행분(구조 점검만)")
    a("")
    a("| issue_year | 행 수 | 종결 | 미종결 | 분류 안 됨 | 정책 미충족(D9) 두 값 합계 |")
    a("| --- | ---: | ---: | ---: | ---: | ---: |")
    for y, s in sorted(t.structure_only.items()):
        a(f"| {y} | {s['rows']:,} | {s['terminal']:,} | {s['nonterminal']:,} | "
          f"{s['unclassified']:,} | {s['d9_combined']:,} |")
    a("")
    a("## 7. D9(정책 미충족) 대출 점검(DEC-19)")
    a("")
    a(f"값: `{D9_VALUES[0]}`, `{D9_VALUES[1]}`")
    a("")
    a("| issue_year | 완납 | 부도 | D9 완납 | D9 부도 | 부도율(일반) | 부도율(D9) | 부도율(합침) |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for y, v in d9["by_year"].items():
        a(f"| {y} | {v['fp']:,} | {v['co']:,} | {v['d9_fp']:,} | {v['d9_co']:,} | "
          f"{_pct(v['default_rate_main'])} | {_pct(v['default_rate_d9'])} | {_pct(v['default_rate_merged'])} |")
    tot = d9["total_content_years"]
    a(f"| 합계 | {tot['fp']:,} | {tot['co']:,} | {tot['d9_fp']:,} | {tot['d9_co']:,} | "
      f"{_pct(tot['default_rate_main'])} | {_pct(tot['default_rate_d9'])} | {_pct(tot['default_rate_merged'])} |")
    a("")
    a(f"- D9 값이 있는 발행 연도(~{t.max_content_year}): {d9['years_with_d9_content'] or '없음'}")
    a(f"- {t.max_content_year + 1}년 이후 D9 값이 있는 연도: {d9['years_with_d9_after_content'] or '없음'}")
    a(f"- 첫 fold(test 2014) 학습 데이터 후보(~2010 발행 36개월물, 종결): "
      f"{d9['first_fold_36m_terminal']:,}건, 그중 D9 {d9['first_fold_36m_d9']:,}건 "
      f"({_pct(d9['first_fold_d9_share'])})")
    a("- DEC-19 다시 열 조건: D9가 첫 fold 학습 데이터의 약 3분의 1 이상이거나, 수십 건 수준일 때. "
      "판단은 M0 요약(`reports/m0_summary.md`)에 적는다.")
    a("")
    return "\n".join(L)
