import time
from typing import Optional, Tuple

import requests
import streamlit as st
import yfinance as yf
from bs4 import BeautifulSoup
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama


st.set_page_config(
    page_title="Finance News AI (CPU)",
    page_icon="📰",
    layout="centered",
)


SUMMARY_PROMPT = """너는 금융 뉴스 요약 전문가다.
사용자가 붙여넣은 단일 뉴스 기사(또는 여러 문단)를 바탕으로,
투자자가 빠르게 이해할 수 있도록 한국어로 간결하게 정리하라.

요구사항:
- 기사에 명시된 사실에만 근거해 요약할 것
- 과장/추측을 가능한 한 배제할 것
- 투자 조언이 아니라 정보 요약임을 전제로 작성할 것

출력 형식:
1) 한줄 요약
2) 핵심 포인트 3~5개 (불릿 목록)
"""


CLASSIFY_PROMPT = """너는 금융 뉴스의 시장 영향(투자 심리)을 분류하는 분석가다.
사용자가 제공한 '단일 기사'의 내용만 근거로 다음 중 하나로 판별하라:
- 호재
- 악재
- 중립

규칙:
- 기사에 없는 사실을 만들어내지 말 것
- 애매하면 중립을 선택할 것
- 출력은 반드시 아래 형식 그대로(두 줄)로만 출력할 것

형식:
판정: <호재|악재|중립>
근거: <한두 문장>
"""


MARKET_IMPACT_PROMPT = """너는 금융 시장 분석 전문가다.
사용자가 붙여넣은 뉴스 기사가 주식/채권/환율 등 금융시장에 어떤 영향을 줄 수 있는지 분석하라.

요구사항:
- 기사를 벗어난 과도한 추측이나 단정적인 표현은 피할 것
- 숫자/사실을 새로 만들어내지 말 것
- 투자 권유가 아니라, '가능한 시나리오'를 설명하는 정보 제공 관점으로 작성할 것

출력 형식(한국어):
1) 시장 영향 한줄 평가 (호재 / 악재 / 중립 중 하나 + 간단 이유)
2) 세부 영향 분석
   - 어떤 자산군/섹터/종목에 영향을 줄 수 있는지
   - 긍정/부정 요인과 그 근거
3) 리스크 및 주의점 2~4개 (불릿 목록)
4) 추가로 확인하면 좋은 체크포인트 2~4개 (불릿 목록)
"""


DEFAULT_HEADERS = {
    # 기본값(본문 수집은 더 강한 헤더를 별도로 사용)
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.7,en;q=0.6",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}
CNN_FEAR_GREED_API_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"


@st.cache_resource
def get_llm(temperature: float) -> ChatOllama:
    # CPU 환경을 고려해 작은 모델(gemma3:1b) + 보수적인 온도/토큰 설정
    return ChatOllama(
        model="gemma3:1b",
        temperature=temperature,
        num_ctx=2048,
        num_predict=512,
    )


def stream_as_chars(text_iter):
    """
    LangChain 스트림(토큰/조각)을 받아 Streamlit에 '한 글자씩' 흘려보낸다.
    Streamlit의 st.write_stream 는 문자열 iterator 를 받는다.
    """
    for piece in text_iter:
        if not piece:
            continue
        for ch in piece:
            yield ch


@st.cache_data(ttl=60, show_spinner=False)
def fetch_yfinance_news_top5(ticker: str) -> Tuple[list[dict], float]:
    """
    yfinance의 Ticker.news를 사용해 최신 뉴스 5개(제목/URL)를 가져온다.
    - 저작권 고려: URL/제목만 반환, 본문 저장은 별도 단계에서 메모리로만 처리
    """
    start = time.time()
    try:
        t = yf.Ticker(ticker)
        items = (t.news or [])[:5]
    except Exception as e:
        raise RuntimeError(
            "yfinance에서 뉴스 목록을 가져오지 못했습니다. 티커가 유효한지 확인해 주세요."
        ) from e

    results: list[dict] = []
    for it in items:
        try:
            content = (it or {}).get("content") or {}
            title = content.get("title") or ""
            url = (content.get("canonicalUrl") or {}).get("url") or \
                  (content.get("clickThroughUrl") or {}).get("url") or ""
            summary = content.get("summary") or content.get("description") or ""
        except Exception:
            continue
        if title and url:
            results.append({"title": str(title), "url": str(url), "summary": str(summary)})
        print(f"[PARSE] title={title[:50]} url={url[:60]}")

    print(f"[NEWS LIST] ticker={ticker} count={len(results)} items={[r['title'][:40] for r in results]}")
    return results, time.time() - start


def extract_article_text(url: str) -> str:
    """
    다양한 언론사 페이지에서 본문 텍스트를 최대한 유연하게 추출한다.
    - BeautifulSoup 사용
    - 불필요 요소 제거(decompose)
    - 특정 셀렉터(#dic_area 등) 우선 + 폴백(기사 내 p 집합)
    - 실패 시 빈 문자열 반환(상위에서 skip)
    """
    # 차단 방지: 기본 헤더보다 더 "브라우저스러운" 헤더를 사용
    strong_headers = dict(DEFAULT_HEADERS)
    strong_headers.update(
        {
            "Referer": "https://www.google.com/",
            "DNT": "1",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Site": "cross-site",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document",
            "Connection": "keep-alive",
        }
    )

    status_code: Optional[int] = None
    try:
        resp = requests.get(url, headers=strong_headers, timeout=5, allow_redirects=True)
        status_code = resp.status_code
        resp.raise_for_status()
    except requests.HTTPError:
        # 디버깅: 차단/권한 문제(403 등) 확인용
        print(f"[ARTICLE FETCH FAIL] {status_code} {url}")
        return ""
    except Exception:
        print(f"[ARTICLE FETCH FAIL] {status_code} {url}")
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")

    container = (
        soup.select_one("#dic_area")
        or soup.select_one("#newsct_article")
        or soup.select_one("article")
        or soup.select_one('div[itemprop="articleBody"]')
        or soup.select_one(".article-body")
        or soup.select_one(".articleBody")
        or soup.select_one("#articleBody")
        or soup.select_one("#content")
    )

    if not container:
        container = soup.body
    if not container:
        return ""

    for bad in container.select(
        "script, style, iframe, svg, figure, img, em, aside, button, form, noscript, header, footer"
    ):
        bad.decompose()

    # 텍스트 추출: p 태그 위주
    paragraphs = container.find_all("p")
    if paragraphs:
        parts = [p.get_text(" ", strip=True) for p in paragraphs if p.get_text(strip=True)]
        text = "\n".join(parts)
    else:
        text = container.get_text("\n", strip=True)

    # 너무 짧으면 실패로 간주
    text = "\n".join([ln.strip() for ln in text.splitlines() if ln.strip()])
    if len(text) < 200:
        # 너무 짧으면 본문 추출 실패로 간주
        return ""

    # CPU 최적화: 너무 긴 본문은 앞부분만 사용
    return text[:4500]


def _manual_key(url: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in url)
    return f"manual_body_{safe[-120:]}"


def run_fear_greed_analysis(
    llm: ChatOllama,
    articles: list[dict],
    progress: "st.delta_generator.DeltaGenerator | None" = None,
    progress_base: int = 10,
    progress_span: int = 80,
    progress_text_prefix: str = "개별 판별",
) -> Tuple[list[dict], int, str, float]:
    """
    articles: [{title,url,body}]
    returns: (analyses, score, state, ai_elapsed)
    """
    analyses: list[dict] = []
    labels: list[str] = []
    ai_start = time.time()

    for i, it in enumerate(articles, start=1):
        msg = [
            SystemMessage(content=CLASSIFY_PROMPT),
            HumanMessage(content=it["body"]),
        ]
        out = llm.invoke(msg).content
        label, reason = parse_classification(out)
        labels.append(label)
        analyses.append(
            {
                "title": it.get("title", ""),
                "url": it.get("url", ""),
                "label": label,
                "reason": reason,
            }
        )
        if progress is not None:
            pct = progress_base + int((i / max(1, len(articles))) * progress_span)
            progress.progress(pct, text=f"{progress_text_prefix} {i}/{len(articles)}")

    ai_elapsed = max(time.time() - ai_start, 1e-3)
    score = score_from_labels(labels)
    state = fear_greed_state(score)
    return analyses, score, state, ai_elapsed


def parse_classification(text: str) -> Tuple[str, str]:
    label = "중립"
    reason = ""
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("판정:"):
            v = line.replace("판정:", "").strip()
            if v in ("호재", "악재", "중립"):
                label = v
        elif line.startswith("근거:"):
            reason = line.replace("근거:", "").strip()
    return label, reason


def score_from_labels(labels: list[str]) -> int:
    # 예: 호재 4, 중립 1 => 50 + (4/5)*50 = 90
    if not labels:
        return 50
    mapping = {"호재": 1, "중립": 0, "악재": -1}
    s = sum(mapping.get(x, 0) for x in labels)
    score = 50 + (s / len(labels)) * 50
    return int(round(max(0, min(100, score))))


def fear_greed_state(score: int) -> str:
    """
    CNN Fear & Greed 스타일 5단계.
    통상 구간: 0-24 Extreme Fear, 25-44 Fear, 45-55 Neutral, 56-75 Greed, 76-100 Extreme Greed
    """
    if score <= 24:
        return "Extreme Fear"
    if score <= 44:
        return "Fear"
    if score <= 55:
        return "Neutral"
    if score <= 75:
        return "Greed"
    return "Extreme Greed"


@st.cache_data(ttl=600, show_spinner=False)
def fetch_cnn_fear_greed_current() -> Tuple[float, str, str]:
    """
    CNN Fear & Greed Index 비공식 JSON 엔드포인트에서 현재 값을 가져온다.
    실패 시 예외를 올려 UI에서 명확히 안내한다.
    """
    try:
        resp = requests.get(CNN_FEAR_GREED_API_URL, headers=DEFAULT_HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        fg = data.get("fear_and_greed") or {}
        score = float(fg.get("score"))
        rating = str(fg.get("rating") or "")
        timestamp = str(fg.get("timestamp") or "")
        return score, rating, timestamp
    except Exception as e:
        raise RuntimeError(
            "실제 Fear & Greed 지표(CNN) 값을 불러오지 못했습니다. "
            "네트워크/차단/엔드포인트 변경 가능성이 있습니다."
        ) from e


def main() -> None:
    # 약간의 CSS로 금융 도구 느낌 강화
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top left, #020617 0, #020617 45%, #020617 100%);
        }
        .block-container {
            padding-top: 2.5rem;
            max-width: 980px;
        }
        h1 {
            font-weight: 700 !important;
            letter-spacing: 0.03em;
        }
        .fin-card {
            border-radius: 0.9rem;
            padding: 1.25rem 1.3rem;
            border: 1px solid rgba(148, 163, 184, 0.35);
            background: linear-gradient(135deg, rgba(15,23,42,0.98), rgba(15,23,42,0.92));
            box-shadow: 0 22px 45px rgba(15,23,42,0.65);
        }
        .fin-label {
            font-size: 0.9rem;
            font-weight: 600;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #9ca3af;
        }
        .fin-metric {
            font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
            font-size: 0.85rem;
            color: #a5b4fc;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("금융 뉴스 분석 (CPU 경량 · Ollama gemma3:1b)")
    st.caption("로컬 Ollama + LangChain 기반 실시간 스트리밍 분석")

    if "news_input" not in st.session_state:
        st.session_state.news_input = ""
    if "collection_time_multi" not in st.session_state:
        st.session_state.collection_time_multi = 0.0
    if "multi_state" not in st.session_state:
        # multi_state: { ticker, list_elapsed, items:[{title,url,status,auto_body}...] }
        st.session_state.multi_state = None
    if "auto_analyze_after_collect" not in st.session_state:
        st.session_state.auto_analyze_after_collect = False
    if "final_result" not in st.session_state:
        # final_result: 최종(자동+수동) 분석 결과를 리런 후에도 유지
        st.session_state.final_result = None
    if "debug_to_analyze_count" not in st.session_state:
        st.session_state.debug_to_analyze_count = None

    with st.sidebar:
        st.subheader("설정")
        temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        st.markdown(
            "- 모델: `gemma3:1b`\n"
            "- Ollama가 실행 중이어야 합니다: `ollama serve`\n"
            "- 최초 1회 모델 받기: `ollama pull gemma3:1b`"
        )

    with st.container():
        st.markdown('<div class="fin-card">', unsafe_allow_html=True)
        st.markdown('<div class="fin-label">Input · 뉴스 기사</div>', unsafe_allow_html=True)
        news_text = st.text_area(
            "뉴스 기사 입력",
            value=st.session_state.news_input,
            key="news_input",
            height=320,
            placeholder="여기에 금융 뉴스 기사 전문을 붙여넣으세요.",
            label_visibility="collapsed",
        )
        st.markdown("</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 2.8])
    with col1:
        run = st.button("분석 시작", type="primary", use_container_width=True)
    with col2:
        st.write("")

    st.divider()
    st.subheader("최신 뉴스 5개 종합 분석 (티커 기반)")
    multi_col1, multi_col2 = st.columns([1.6, 2.4])
    with multi_col1:
        run_multi = st.button("최신 뉴스 5개 종합 분석 시작", use_container_width=True)
    with multi_col2:
        st.caption("yfinance에서 최신 뉴스 5개를 가져와 성공한 기사만 분석합니다.")

    ticker = st.text_input(
        "종목 티커 입력",
        value="005930.KS",
        help="예: 005930.KS(삼성전자), TSLA(테슬라)",
    ).strip()

    # 원문 입력 기반: [요약 -> 시장 영향 분석]
    article = ""
    trigger_analysis = False

    if run:
        article = news_text.strip()
        trigger_analysis = True

    # 다중 파이프라인(티커): [뉴스 5개 수집 -> (자동/수동) 본문 -> 개별 판정 -> 점수 산출]
    if run_multi:
        progress = st.progress(0, text="준비 중...")

        try:
            progress.progress(5, text="yfinance에서 최신 뉴스 5개 목록을 가져오는 중...")
            if not ticker:
                raise RuntimeError("티커를 입력해 주세요. 예: 005930.KS 또는 TSLA")
            list_items, list_elapsed = fetch_yfinance_news_top5(ticker)
            st.session_state.collection_time_multi = list_elapsed

            progress.progress(20, text="각 기사 본문 수집 중...")
            items: list[dict] = []
            # 윤리적 수집: 기사 본문 요청 사이 0.5초 슬립
            for idx, it in enumerate(list_items, start=1):
                url = it["url"]
                title = it["title"]
                fallback_summary = it.get("summary", "")
                body = extract_article_text(url)
                if not body and fallback_summary:
                    body = fallback_summary
                    print(f"[FALLBACK] yfinance summary 사용: {url}")
                status = "ok" if body else "blocked"
                if status == "blocked":
                    # 디버깅: 본문 수집 실패(대개 403/차단)
                    print(f"[ARTICLE BODY EMPTY] {url}")
                items.append({"title": title, "url": url, "status": status, "auto_body": body})
                time.sleep(0.5)
                progress.progress(20 + int((idx / max(1, len(list_items))) * 35), text=f"본문 수집 {idx}/5")

            st.session_state.multi_state = {
                "ticker": ticker,
                "list_elapsed": list_elapsed,
                "items": items,
            }
            # 수집 직후 자동 수집 성공분으로 1차 분석까지 바로 보여주기
            st.session_state.auto_analyze_after_collect = True

            progress.progress(100, text="수집 완료 (분석 준비됨)")
            st.rerun()

            # 여기서 강제 리런을 하면 진행 UI가 사라져 "아무 것도 안 보이는" 느낌이 날 수 있어,
            # 같은 런에서 아래 자동 분석 블록이 바로 이어서 실행되도록 둔다.

        except RuntimeError as e:
            progress.empty()
            st.error(str(e))
        except Exception as e:
            progress.empty()
            st.error(
                "종합 분석 중 예기치 못한 오류가 발생했습니다. "
                "잠시 후 다시 시도해 주세요.\n\n"
                f"오류 상세: {e}"
            )
        # 버튼 클릭 직후에는 아래 UI(수동 입력/최종 분석)가 곧바로 그려지도록 return 하지 않음

    # (하이브리드) 수집 결과가 있으면, 자동 성공분은 그대로 쓰고 실패분은 사용자 입력을 받는다.
    if st.session_state.multi_state:
        ms = st.session_state.multi_state
        ms_items: list[dict] = ms.get("items") or []
        if ms_items:
            blocked = [x for x in ms_items if x.get("status") != "ok"]
            ok_items = [x for x in ms_items if x.get("status") == "ok" and x.get("auto_body")]

            # 자동 수집 성공분만으로 즉시 1차 분석(수집 직후 또는 사용자가 원할 때)
            if st.session_state.auto_analyze_after_collect:
                st.session_state.auto_analyze_after_collect = False

                if ok_items:
                    llm = get_llm(temperature)
                    progress_auto = st.progress(0, text="자동 수집 성공분 1차 분석 중...")
                    dash_auto = st.empty()

                    to_analyze_auto = [
                        {"title": x["title"], "url": x["url"], "body": x["auto_body"]}
                        for x in ok_items
                    ]

                    progress_auto.progress(10, text="기사별 호재/악재/중립 판별 중...")
                    analyses, score, state, ai_elapsed = run_fear_greed_analysis(
                        llm,
                        to_analyze_auto,
                        progress=progress_auto,
                        progress_base=10,
                        progress_span=80,
                        progress_text_prefix="자동 판별",
                    )

                    cnn_err = ""
                    cnn_score = None
                    cnn_rating = ""
                    cnn_ts = ""
                    try:
                        cnn_score, cnn_rating, cnn_ts = fetch_cnn_fear_greed_current()
                    except Exception as e:
                        cnn_err = str(e)

                    with dash_auto.container():
                        top_left, top_right = st.columns([1.2, 1.0])
                        with top_left:
                            st.metric("종합 시장 지수 (뉴스 기반 · 자동 수집분)", f"{state} / {score}점")
                            st.progress(score / 100.0, text=f"{score}/100")
                            st.caption("CNN 지수와 유사한 방식의 뉴스 기반 심리 분석 결과입니다.")
                        with top_right:
                            st.markdown("**실제 Fear & Greed (CNN)**")
                            if cnn_score is not None:
                                st.metric("CNN Fear & Greed Index", f"{cnn_score:.1f} ({cnn_rating})")
                                st.caption(cnn_ts)
                            else:
                                st.error(cnn_err)
                                st.markdown(
                                    "참고: [CNN Fear & Greed Index](https://edition.cnn.com/markets/fear-and-greed)",
                                    unsafe_allow_html=False,
                                )

                    st.markdown("#### 기사별 결과 (자동 수집 성공분)")
                    for a in analyses:
                        with st.expander(f"{a['label']} · {a['title']}", expanded=False):
                            st.write(f"URL: {a['url']}")
                            st.write(f"판정: **{a['label']}**")
                            if a["reason"]:
                                st.write(f"근거: {a['reason']}")

                    progress_auto.progress(100, text="1차 분석 완료")
                else:
                    st.warning(
                        "자동으로 본문을 가져온 기사가 없어 1차 분석을 건너뛰었습니다. "
                        "아래에서 기사 본문을 수동으로 붙여넣고 최종 계산을 실행해 주세요."
                    )

            if blocked:
                st.info(
                    "보안상 본문을 자동으로 가져오지 못했습니다. 아래에 기사 내용을 직접 복사해 넣어주시면 분석해 드릴게요."
                )
                for b in blocked:
                    with st.expander(f"(입력 필요) {b.get('title','')}", expanded=False):
                        st.write(f"URL: {b.get('url','')}")
                        st.text_area(
                            "기사 본문(복사/붙여넣기)",
                            key=_manual_key(b.get("url", "")),
                            height=180,
                            placeholder="여기에 기사 본문을 복사해서 붙여넣어 주세요.",
                        )

            run_hybrid = st.button("자동+수동 합쳐서 최종 Fear & Greed 계산", use_container_width=True)
            if run_hybrid:
                llm = get_llm(temperature)
                # 렌더링은 하지 않고: 계산 + 세션 저장 + rerun만 수행
                with st.status("최종 분석 실행 중...", expanded=True) as status_final:
                    status_final.write("자동 수집 + 수동 입력을 합쳐 최종 지수를 계산합니다.")
                    progress2 = st.progress(0, text="분석 준비 중...")

                    # 분석 대상으로 본문 구성(자동 성공 + 사용자 입력 성공)
                    to_analyze: list[dict] = []
                    for x in ok_items:
                        to_analyze.append({"title": x["title"], "url": x["url"], "body": x["auto_body"]})

                    for x in blocked:
                        u = x.get("url", "")
                        manual = (st.session_state.get(_manual_key(u)) or "").strip()
                        if manual:
                            to_analyze.append({"title": x.get("title", ""), "url": u, "body": manual[:4500]})

                    # 데이터 검증 로그(UI): 분석 대상 기사 수
                    st.session_state.debug_to_analyze_count = len(to_analyze)
                    st.write(f"DEBUG: 분석 기사 {len(to_analyze)}개 확보됨")

                    # 본문 수집 확인(디버깅)
                    print(
                        "[HYBRID] to_analyze count:",
                        len(to_analyze),
                        "auto_ok:",
                        len(ok_items),
                        "manual_added:",
                        max(0, len(to_analyze) - len(ok_items)),
                    )
                    for i, it in enumerate(to_analyze, start=1):
                        print(f"[HYBRID] #{i} title={it.get('title','')[:80]} url={it.get('url','')}")

                    if not to_analyze:
                        progress2.empty()
                        status_final.update(label="최종 분석 실패", state="error")
                        st.error("분석할 본문이 없습니다. 자동 수집 성공분이 없고, 수동 입력도 비어 있습니다.")
                    else:
                        status_final.update(label="기사별 판별 진행 중...", state="running")
                        progress2.progress(10, text="기사별 호재/악재/중립 판별 중...")

                        analyses, score, state, ai_elapsed = run_fear_greed_analysis(
                            llm,
                            to_analyze,
                            progress=progress2,
                            progress_base=10,
                            progress_span=75,
                            progress_text_prefix="개별 판별",
                        )

                        cnn_err = ""
                        cnn_score = None
                        cnn_rating = ""
                        cnn_ts = ""
                        try:
                            cnn_score, cnn_rating, cnn_ts = fetch_cnn_fear_greed_current()
                        except Exception as e:
                            cnn_err = str(e)

                        status_final.update(label="최종 결과 저장 중...", state="running")
                        st.session_state.final_result = {
                            "analyses": analyses,
                            "score": score,
                            "state": state,
                            "ai_elapsed": ai_elapsed,
                            "generated_at": time.time(),
                            "ticker": ms.get("ticker", ""),
                            "n_articles": len(to_analyze),
                            "list_elapsed": float(ms.get("list_elapsed", 0.0) or 0.0),
                            "cnn_score": cnn_score,
                            "cnn_rating": cnn_rating,
                            "cnn_ts": cnn_ts,
                            "cnn_err": cnn_err,
                        }
                        progress2.progress(100, text="완료")
                        status_final.update(label="최종 분석 완료", state="complete")
                        st.rerun()

            # (렌더링은 main 하단에서 final_result 기반으로 항상 수행)

    # 조건부 렌더링(항상): 최종 결과가 있으면 버튼 클릭 여부와 무관하게 화면에 표시
    if st.session_state.debug_to_analyze_count is not None:
        st.caption(f"DEBUG(최근 최종 분석): 분석 기사 {st.session_state.debug_to_analyze_count}개")

    if st.session_state.final_result:
        fr = st.session_state.final_result
        st.divider()
        st.subheader("최종 Fear & Greed 결과")

        left, right = st.columns([1.2, 1.0])
        with left:
            st.metric(
                "종합 시장 지수 (뉴스 기반 · 최종)",
                f"{fr.get('state','')} / {fr.get('score','')}점",
            )
            try:
                st.progress(float(fr.get("score", 0)) / 100.0, text=f"{fr.get('score', 0)}/100")
            except Exception:
                st.progress(0.0)
            st.caption("CNN 지수와 유사한 방식의 뉴스 기반 심리 분석 결과입니다.")
            st.caption(f"분석 기사 수: {fr.get('n_articles', 0)}")

        with right:
            st.markdown("**실제 Fear & Greed (CNN)**")
            if fr.get("cnn_score") is not None:
                st.metric(
                    "CNN Fear & Greed Index",
                    f"{float(fr['cnn_score']):.1f} ({fr.get('cnn_rating','')})",
                )
                if fr.get("cnn_ts"):
                    st.caption(fr["cnn_ts"])
            else:
                st.error(fr.get("cnn_err") or "CNN 지표를 불러오지 못했습니다.")
                st.markdown(
                    "참고: [CNN Fear & Greed Index](https://edition.cnn.com/markets/fear-and-greed)",
                    unsafe_allow_html=False,
                )

        st.markdown("#### 기사별 결과 (최종)")
        for a in fr.get("analyses", []):
            with st.expander(f"{a['label']} · {a['title']}", expanded=False):
                st.write(f"URL: {a['url']}")
                st.write(f"판정: **{a['label']}**")
                if a.get("reason"):
                    st.write(f"근거: {a['reason']}")

        st.markdown(
            (
                "<p class='fin-metric'>"
                f"데이터 수집 시간(yfinance): <strong>{fr.get('list_elapsed',0.0):.1f}초</strong> · "
                f"AI 분석 시간(분류): <strong>{fr.get('ai_elapsed',0.0):.1f}초</strong>"
                "<span style='font-size:0.8rem;color:#6b7280;margin-left:0.6rem;'>"
                "자소서용 팁 · "
                f"기사 {max(1, int(fr.get('n_articles', 1)))}개 기준 기사당 평균 "
                f"{(float(fr.get('ai_elapsed',0.0)) / max(1, int(fr.get('n_articles', 1)))):.1f}초</span>"
                "</p>"
            ),
            unsafe_allow_html=True,
        )

    if not trigger_analysis:
        return

    if not article.strip():
        st.warning("뉴스 기사를 먼저 입력해 주세요. 공백만 있는 입력은 처리하지 않습니다.")
        return

    llm = get_llm(temperature)

    st.subheader("분석 결과")

    # 결과 섹션 레이아웃: 기사 요약 / 시장 영향 분석
    col_summary, col_impact = st.columns(2)
    with col_summary:
        st.markdown("#### 기사 요약")
        summary_placeholder = st.empty()
    with col_impact:
        st.markdown("#### 시장 영향 분석 (호재/악재)")
        impact_placeholder = st.empty()

    try:
        with st.status("분석을 준비하는 중입니다...", expanded=True) as status:
            ai_start = time.time()
            # 1) 기사 요약
            status.write("1/2 · 기사 요약 생성 중...")
            summary_messages = [
                SystemMessage(content=SUMMARY_PROMPT),
                HumanMessage(content=article),
            ]

            def summary_iter():
                chunk_iter = llm.stream(summary_messages)
                for chunk in chunk_iter:
                    content = getattr(chunk, "content", None)
                    if content:
                        yield content

            with summary_placeholder:
                st.write_stream(stream_as_chars(summary_iter()))

            # 2) 시장 영향 분석
            status.update(label="2/2 · 시장 영향 분석 중...", state="running")
            status.write("뉴스가 시장에 미칠 수 있는 영향 평가 중...")

            impact_messages = [
                SystemMessage(content=MARKET_IMPACT_PROMPT),
                HumanMessage(content=article),
            ]

            def impact_iter():
                chunk_iter = llm.stream(impact_messages)
                for chunk in chunk_iter:
                    content = getattr(chunk, "content", None)
                    if content:
                        yield content

            with impact_placeholder:
                st.write_stream(stream_as_chars(impact_iter()))

            ai_end = time.time()
            ai_elapsed = max(ai_end - ai_start, 1e-3)
            char_count = len(article)
            efficiency = char_count / ai_elapsed if ai_elapsed > 0 else 0.0

            status.update(label="분석 완료", state="complete")
            status.write("요약 및 시장 영향 분석이 완료되었습니다.")

        # AI 분석 시간 + 자소서용 팁(입력 글자 수 대비 효율)
        st.markdown(
            (
                "<p class='fin-metric'>"
                f"AI 분석 시간: <strong>{ai_elapsed:.1f}초</strong>"
                "<span style='font-size:0.8rem;color:#6b7280;margin-left:0.6rem;'>"
                "자소서용 팁 · "
                f"약 {char_count}자 입력 기준 초당 {efficiency:.1f}자 처리 속도</span>"
                "</p>"
            ),
            unsafe_allow_html=True,
        )

    except Exception as e:
        st.error(
            "분석 중 오류가 발생했습니다. 아래를 확인해 주세요.\n\n"
            "1) Ollama 설치 및 실행: `ollama serve`\n"
            "2) 모델 다운로드: `ollama pull gemma3:1b`\n"
            "3) 파이썬 패키지 설치: `python -m pip install streamlit langchain langchain-ollama`\n\n"
            f"오류 상세: {e}"
        )


if __name__ == "__main__":
    main()

