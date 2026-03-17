# test_yfinance.py
import yfinance as yf
import json

t = yf.Ticker("TSLA")
news = t.news or []
print(f"뉴스 개수: {len(news)}")
if news:
    print("첫 번째 뉴스 전체 필드:")
    print(json.dumps(news[0], indent=2, ensure_ascii=False))
else:
    print("뉴스가 비어있음 — yfinance 자체 문제")