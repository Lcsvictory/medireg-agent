"""국가법령정보센터 법령 MCP 연결 테스트 (인증 불필요).

실행: python scripts/test_law_mcp.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.law import get_law_tools


async def main():
    tools = await get_law_tools()
    print("에이전트에 연결할 법령 도구:", [t.name for t in tools])
    by_name = {t.name: t for t in tools}

    print("\n[1] search_law_name(query='의료기기', ministry='식품의약품안전처')")
    print(await by_name["search_law_name"].ainvoke({"query": "의료기기", "ministry": "식품의약품안전처"}))

    print("\n[2] get_article(law_name='의료기기법', no=3)")
    print(await by_name["get_article"].ainvoke({"law_name": "의료기기법", "no": 3}))


if __name__ == "__main__":
    asyncio.run(main())
