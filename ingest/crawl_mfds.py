"""식약처 민원인 안내서 게시판에서 의료기기 분야 PDF를 내려받는다.

1) 의료기기 분야(C1004) 목록을 여러 페이지 읽어 게시글과 첨부 PDF를 모은다.
2) PLAN.md의 우선순위(등급 분류 → 허가 절차 → 소프트웨어 → 전기·기계 안전 → 임상)로 제목에 점수를 매긴다.
3) 점수가 높은 순서로 max_docs개를 받아 data/raw/에 저장하고 manifest.json에 출처를 기록한다.

실행: python ingest/crawl_mfds.py --pages 30 --max-docs 40
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

HEADERS = {"User-Agent": "Mozilla/5.0 (MediReg-Agent student project crawler)"}
REQUEST_DELAY = 1.5  # 서버 부담을 줄이기 위한 요청 간격(초)

# 제목 키워드별 점수 (PLAN.md 데이터 수집 우선순위)
PRIORITY_KEYWORDS = {
    "등급": 10, "품목분류": 10, "분류": 8,
    "허가": 6, "인증": 6, "신고": 6, "기술문서": 6, "심사": 4,
    "소프트웨어": 5, "디지털의료기기": 5, "사이버보안": 4,
    "전기": 4, "전자파": 4, "기계적": 4, "안전": 3, "성능": 2,
    "임상": 3,
    "저주파": 8, "자극": 5,  # 시연 시나리오(저주파 자극기)
}
LOW_PRIORITY_KEYWORDS = ["체외진단", "질문집", "사례집", "영문", "English"]
EXCLUDE_KEYWORDS = ["폐지"]   # 폐지 알림 공지는 내용이 없음
MAX_FILE_MB = 30             # 스캔 이미지 위주의 초대형 PDF는 텍스트가 적어 제외


def fetch(session, url, **kwargs):
    response = session.get(url, headers=HEADERS, timeout=30, **kwargs)
    response.raise_for_status()
    time.sleep(REQUEST_DELAY)
    return response


def download_pdf(session, url):
    """용량이 MAX_FILE_MB를 넘으면 받지 않고 None을 돌려준다."""
    with session.get(url, headers=HEADERS, timeout=60, stream=True) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0))
        if size > MAX_FILE_MB * 1024 * 1024:
            return None
        data = response.content
    time.sleep(REQUEST_DELAY)
    return data


def parse_list_page(html):
    """목록 페이지에서 게시글(제목, 등록번호, 날짜, PDF 링크)을 뽑는다."""
    soup = BeautifulSoup(html, "html.parser")
    posts = []
    for li in soup.select("li"):
        center = li.find("div", class_="center_column", recursive=False)
        title_tag = center.select_one("a.title") if center else None
        if not title_tag:
            continue
        seq = re.search(r"seq=(\d+)", title_tag.get("href", ""))
        reg_no = ""
        for p in center.select("div.winfo p"):
            text = " ".join(p.get_text(" ", strip=True).split())
            if text.startswith("등록번호"):
                reg_no = text.split("|")[-1].strip()
        date = li.select_one("div.right_column")
        pdfs = []
        for file_li in center.select("ul.bbs_file_list li"):
            name = file_li.select_one(".bbs_file_list_header span")
            link = file_li.select_one("a.bbs_icon_filedown")
            if name and link and name.get_text(strip=True).lower().endswith(".pdf"):
                pdfs.append({"file_name": name.get_text(strip=True), "href": link["href"]})
        if seq and pdfs:
            posts.append({
                "seq": seq.group(1),
                "title": title_tag.get_text(" ", strip=True),
                "reg_no": reg_no,
                "date": date.get_text(strip=True) if date else "",
                "pdfs": pdfs,
            })
    return posts


def score(title):
    s = sum(w for kw, w in PRIORITY_KEYWORDS.items() if kw in title)
    if any(kw in title for kw in LOW_PRIORITY_KEYWORDS):
        s -= 5
    return s


def safe_filename(text, limit=60):
    text = re.sub(r'[\\/:*?"<>|\s]+', "_", text).strip("_")
    return text[:limit]


def collect_posts(session, pages):
    posts = {}
    for page in range(1, pages + 1):
        url = f"{config.MFDS_BOARD_URL}/list.do"
        params = {"data_stts_gubun": config.MFDS_DEVICE_CATEGORY, "page": page}
        try:
            html = fetch(session, url, params=params).text
        except requests.RequestException as e:
            print(f"  목록 {page}페이지 실패: {e}")
            continue
        found = parse_list_page(html)
        new = [p for p in found if p["seq"] not in posts]
        for p in new:
            posts[p["seq"]] = p
        print(f"  목록 {page}페이지: 게시글 {len(found)}개 (새 글 {len(new)}개)")
        if not new and page > 1:
            break  # 마지막 페이지를 넘어감
    return list(posts.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=30, help="읽을 목록 페이지 수 (페이지당 약 10건)")
    parser.add_argument("--max-docs", type=int, default=40, help="내려받을 문서 수")
    args = parser.parse_args()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(config.MANIFEST_PATH.read_text()) if config.MANIFEST_PATH.exists() else []
    done = {m["seq"] for m in manifest}

    session = requests.Session()
    print(f"[1] 의료기기 분야 목록 수집 (최대 {args.pages}페이지)")
    posts = collect_posts(session, args.pages)
    posts = [p for p in posts if not any(kw in p["title"] for kw in EXCLUDE_KEYWORDS)]
    posts.sort(key=lambda p: (score(p["title"]), p["date"]), reverse=True)  # 같은 점수면 최신 글 우선
    print(f"    후보 {len(posts)}개, 점수 높은 순으로 {args.max_docs}개까지 받음")

    print("[2] PDF 다운로드")
    titles = {m["title"] for m in manifest}
    for post in posts:
        if len(manifest) >= args.max_docs:
            break
        if post["seq"] in done:
            continue
        if post["title"] in titles:  # 같은 안내서의 이전 판은 건너뜀
            continue
        pdf = post["pdfs"][0]  # 게시글당 대표 PDF 1개
        file_path = config.RAW_DIR / f"{post['seq']}_{safe_filename(post['title'])}.pdf"
        try:
            data = download_pdf(session, urljoin(f"{config.MFDS_BOARD_URL}/", pdf["href"]))
        except requests.RequestException as e:
            print(f"  실패: {post['title']} ({e})")
            continue
        if data is None:
            print(f"  {MAX_FILE_MB}MB 초과, 건너뜀: {post['title']}")
            continue
        if not data.startswith(b"%PDF"):
            print(f"  PDF 아님, 건너뜀: {post['title']}")
            continue
        file_path.write_bytes(data)
        manifest.append({
            "seq": post["seq"],
            "title": post["title"],
            "reg_no": post["reg_no"],
            "date": post["date"],
            "file": file_path.name,
            "original_file_name": pdf["file_name"],
            "source_url": f"{config.MFDS_BOARD_URL}/view.do?seq={post['seq']}",
            "score": score(post["title"]),
        })
        titles.add(post["title"])
        config.MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f"  저장: [{score(post['title'])}점] {post['title']} ({len(data) // 1024}KB)")

    print(f"완료: data/raw/ 에 문서 {len(manifest)}개, 목록은 {config.MANIFEST_PATH.name}")


if __name__ == "__main__":
    main()
