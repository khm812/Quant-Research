# Gravity — Qlib-Benchmarked Upbit Quant Trading Bot

**Gravity**는 [Microsoft Qlib](https://github.com/microsoft/qlib)의 AI 퀀트 파이프라인 아키텍처(`DataHandler` → `Alpha Factors` → `DatasetH` → `Model` → `TopkDropoutStrategy` → `Backtester` → `Recorder` → `qrun`)를 벤치마킹하여 **업비트(Upbit) 24/7 원화(KRW) 현물 마켓**에 맞게 설계한 엔드투엔드 퀀트 리서치 및 자동매매 프레임워크입니다.

## 주요 기능

1. **Qlib 스타일 모듈형 아키텍처 (`configs/*.yaml` 단일 설정 구동)**
   - YAML 파일 하나로 데이터 수집, 피처 엔지니어링, LightGBM 학습, IC/RankIC 분석, 백테스트, 페이퍼/실전 리밸런싱까지 일관되게 실행합니다.
2. **Upbit 24/7 데이터 레이어 & `CryptoAlpha` 팩터 엔진 (`120+` 알파 팩터)**
   - 캔들 기하학(KBar), 다중 윈도우 수익률/추세/변동성/상관관계/매수·매도 압력, 원화 거래대금 유동성, VWAP 괴리율, `KRW-BTC` 대비 초과수익률(상대강도)을 벡터화 연산으로 생성합니다.
   - `RobustZScoreNorm`, `CSRankNorm`(시점별 횡단면 순위 정규화), `DropnaLabel` 및 `embargo_bars`로 미래 데이터 누수(Lookahead Bias)를 차단합니다.
3. **모델 플러그인 레지스트리 (`@register_model`)**
   - `LGBModel` (LightGBM 회귀/횡단면 예측 + Early Stopping + 피처 중요도) 및 `LinearAlphaModel` 기본 탑재, 커스텀 모델(PyTorch/CatBoost 등) 손쉬운 확장 지원.
4. **포트폴리오 전략 & 업비트 정밀 백테스터**
   - `TopkDropoutStrategy`로 알파 상위 $K$개 코인 보유 및 리밸런싱 시 최대 $n_{\text{drop}}$개만 교체하여 회전율·수수료 절감.
   - BTC 시장 레짐 현금 비중 조절, 종목별 손절, 포트폴리오 최대 낙폭(MDD) 킬스위치 내장.
   - 업비트 원화 호가단위(Tick Size), 매매 수수료(`0.05%`), 슬리피지, 최소 주문 금액(`5,000 KRW`), 매도 우선 현금 결제 시뮬레이션 반영.
5. **모의투자(Paper) · 업비트 실전매매(Live) · 알림 · 웹 대시보드**
   - 업비트 실시간 시세 연동 모의투자(`PaperBroker`) 및 JWT 인증 실전 브로커(`UpbitLiveBroker`, `UPBIT_LIVE_TRADING=true` 이중 안전장치).
   - **텔레그램 봇 / 디스코드 웹훅** 실시간 체결 및 리스크 알림.
   - **FastAPI 웹 대시보드**: 누적 수익률, 벤치마크(`KRW-BTC`·유니버스 균등비중) 비교, IC/RankIC, 5분위(Quantile) 수익률, 피처 중요도, 실시간 포지션 시각화.

## 빠른 시작 — Windows 실행파일(`Gravity.exe`) 버전

Python이나 터미널 명령어 없이 **더블클릭 한 번**으로 바로 실행할 수 있습니다.

1. 프로젝트 폴더의 **`Gravity.exe`** (또는 `dist\Gravity.exe`)를 더블클릭합니다.
2. 한국어 대화형 런처 메뉴가 열리면 원하는 번호(`1`~`9`)를 입력하고 `Enter`를 누릅니다:
   - **`1`**: 웹 대시보드 서버 시작 + 기본 브라우저(`http://127.0.0.1:8000`) 자동 열기
   - **`2` ~ `4`**: 전체 파이프라인 실행 (4시간봉 기본 / 1시간봉 / 4시간봉 다중 호라이즌 앙상블·워크포워드)
   - **`5` ~ `6`**: 실시간 모의투자 (1회 즉시 리밸런싱 / 상시 자동 루프)
   - **`7`**: 웹 대시보드 + 실시간 모의투자 동시 실행
   - **`8`**: 실전매매 실행 (`.env` 미설정 시 파일 자동 생성 및 메모장 열기 지원)
3. 터미널에서 직접 인자를 넘겨 실행하는 것도 동일하게 지원합니다 (`.\Gravity.exe dashboard`, `.\Gravity.exe run configs/upbit_4h_lgbm.yaml` 등).
4. 소스 수정 후 실행파일 재빌드 시: `.\.venv\Scripts\python.exe scripts\build_exe.py`

## 빠른 시작 — CLI (가상환경 기준)

```powershell
# 1. 가상환경 활성화 (패키지 설치 완료 기준)
.\.venv\Scripts\Activate.ps1

# 2. (최신 권장 v0.3) CryptoAlpha158 + 5모델 다중 호라이즌 IC 적응형 앙상블 실행
gravity run configs/upbit_4h_ensemble.yaml --offline

# 3. 실시간 업비트 호가창(L2) 잔량불균형 & 체결강도(Ticks) 스냅샷 수집
gravity collect-micro configs/upbit_4h_ensemble.yaml --once
# (상시 적재 데몬 실행 시: gravity collect-micro configs/upbit_4h_ensemble.yaml --interval-sec 60)

# 4. 실험 결과 비교 및 실시간 포지션·호가창 웹 대시보드 실행 (http://127.0.0.1:8000)
gravity runs
gravity dashboard

# 5. 실시간 L2 호가 보정 + 스프레드 가드가 적용된 모의투자(Paper Trading) 실행
gravity trade configs/upbit_4h_ensemble.yaml --mode paper --once

# 6. 실전매매 (.env에 UPBIT_ACCESS_KEY, UPBIT_SECRET_KEY, UPBIT_LIVE_TRADING=true 설정 후)
gravity trade configs/upbit_4h_ensemble.yaml --mode live
```
