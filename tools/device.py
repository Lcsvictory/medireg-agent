"""허가 제품 도구: 공공데이터포털 식약처 의료기기 품목허가 API를 조회한다."""
import requests
from langchain_core.tools import tool

import config

# 응답 필드 중 답변에 필요한 것 (필드명이 확인되지 않은 항목은 원본 그대로 넘긴다)
MAX_ITEMS = 10
MAX_VALUE_CHARS = 200


def _call_api(params):
    query = {
        "serviceKey": config.DATA_GO_KR_SERVICE_KEY,
        "type": "json",
        "pageNo": 1,
        "numOfRows": MAX_ITEMS,
        **params,
    }
    response = requests.get(config.DEVICE_API_URL, params=query, timeout=15)
    response.raise_for_status()
    return response.json()


def _extract_items(data):
    """data.go.kr 응답 형식 {"header":..., "body": {"items": ...}} 에서 품목 리스트를 꺼낸다."""
    header = data.get("header") or data.get("response", {}).get("header", {})
    body = data.get("body") or data.get("response", {}).get("body", {})
    if header and str(header.get("resultCode", "00")) not in ("00", "0"):
        raise RuntimeError(f"{header.get('resultCode')} {header.get('resultMsg')}")
    items = body.get("items", [])
    if isinstance(items, dict):           # XML→JSON 변환형: {"item": [...]}
        items = items.get("item", [])
    if isinstance(items, dict):
        items = [items]
    items = [i.get("item", i) if isinstance(i, dict) else i for i in items]
    return items, body.get("totalCount", len(items))


def _compact(item):
    """빈 값은 빼고 긴 값(사용목적 등)은 잘라서 토큰을 아낀다."""
    out = {}
    for key, value in item.items():
        if value in (None, "", "null"):
            continue
        value = str(value)
        out[key] = value if len(value) <= MAX_VALUE_CHARS else value[:MAX_VALUE_CHARS] + "…"
    return out


@tool
def search_device_approval(product_name: str = "", company_name: str = "") -> str:
    """식약처 의료기기 품목허가 데이터에서 실제 허가된 제품을 조회한다.
    품목명, 등급, 허가번호, 허가일자, 업체명, 사용목적을 돌려준다.
    유사 제품의 등급을 확인할 때 쓴다. product_name에는 품목명 키워드(예: 저주파자극기)를,
    company_name에는 업체명을 넣는다. 결과가 없으면 더 짧은 키워드로 다시 검색한다.
    """
    if not config.DATA_GO_KR_SERVICE_KEY:
        return "허가 제품 조회 불가: DATA_GO_KR_SERVICE_KEY가 설정되지 않았습니다."
    params = {}
    if product_name:
        params["prduct"] = product_name
    if company_name:
        params["entrps"] = company_name
    if not params:
        return "product_name이나 company_name 중 하나는 넣어야 합니다."

    try:
        items, total = _extract_items(_call_api(params))
    except Exception as e:
        return f"허가 제품 조회 실패: {e}"
    if not items:
        return f"'{product_name or company_name}' 허가 제품을 찾지 못함. 더 짧은 키워드로 다시 시도할 것."

    lines = [f"출처: 공공데이터포털 식약처 의료기기 품목허가 정보 (전체 {total}건 중 {len(items)}건)"]
    for i, item in enumerate(items, 1):
        lines.append(f"{i}. {_compact(item)}")
    return "\n".join(lines)
