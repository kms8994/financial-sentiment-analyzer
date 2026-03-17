# Financial Sentiment Analyzer

회사 티커를 입력하면 최신 뉴스 5개를 AI로 분석해
Fear & Greed 방식으로 시장 심리 지수를 시각화하는 로컬 AI 금융 분석 도구입니다.

## 주요 기능

- yfinance로 최신 뉴스 5개 자동 수집
- 기사별 호재 / 악재 / 중립 자동 판정
- 판정 결과를 0~100점 지수로 환산 (Extreme Fear ~ Extreme Greed)
- 실제 CNN Fear & Greed Index와 나란히 비교
- 본문 수집 실패 시 수동 입력으로 보완 가능

## 기술 스택

- Python / Streamlit
- yfinance
- LangChain + Ollama (gemma3:1b) - 로컬 LLM
- BeautifulSoup4 - 기사 본문 스크래핑
- requests

## 실행 방법

### 사전 준비
1. Ollama 설치 후 실행
ollama serve
ollama pull gemma3:1b

2. 패키지 설치
pip install -r requirements.txt

### 실행
streamlit run app.py

## 사용 예시

| 입력 | 결과 |
|------|------|
| 005930.KS (삼성전자) | Greed / 70점 |
| TSLA (테슬라) | Fear / 35점 |

## 주의사항

- 로컬 환경에서 Ollama가 실행 중이어야 합니다
- 일부 언론사는 본문 자동 수집이 차단될 수 있습니다
- 투자 조언이 아닌 정보 제공 목적입니다