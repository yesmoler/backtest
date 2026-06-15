"""
批量预加载常用市场数据到 data/ 目录。

用途：部署到云端前先把常用标的的历史数据缓存到仓库，
减少线上首次访问时 AKShare 下载等待时间。

用法：
    # 推荐：只预加载基金+ETF（速度更稳）
    python preload_data.py

    # 包含股票（可能较慢，且受网络环境影响）
    python preload_data.py --with-stocks
"""

import argparse
from datetime import datetime

from data_fetcher import fetch_asset_data


# 可根据实际需要继续扩展
PRELOAD_CODES = {
    "fund": [
        "000001", "002001", "110011", "161725", "005827",
        "007994", "013706", "050026", "519674", "320007",
    ],
    "stock": [
        "000001", "000858", "002594", "300750", "600036",
        "600519", "601318", "601398", "601899", "603259",
    ],
    "etf": [
        "159915", "159919", "159928", "510050", "510300",
        "510500", "510880", "511260", "511880", "512100",
        "512660", "512880", "513100", "515790", "518880",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="预加载基金/ETF/股票历史数据")
    parser.add_argument("--start-date", default="2015-01-01", help="起始日期，默认 2015-01-01")
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y-%m-%d"), help="结束日期，默认今天")
    parser.add_argument(
        "--with-stocks",
        action="store_true",
        help="包含股票数据（默认不包含，避免慢和超时）",
    )
    args = parser.parse_args()

    start_date = args.start_date
    end_date = args.end_date

    selected = ["fund", "etf"]
    if args.with_stocks:
        selected.append("stock")

    all_codes = []
    for category in selected:
        all_codes.extend(PRELOAD_CODES[category])

    ok = 0
    failed = []

    print("=" * 72)
    print(
        f"开始预加载 {len(all_codes)} 个标的，分类: {','.join(selected)}，"
        f"区间: {start_date} -> {end_date}"
    )
    print("=" * 72)

    for idx, code in enumerate(all_codes, 1):
        print(f"[{idx:02d}/{len(all_codes)}] 拉取 {code} ...", end=" ")
        try:
            fetch_asset_data(
                code,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq",
                force_refresh=False,
            )
            ok += 1
            print("OK")
        except Exception as e:
            failed.append((code, str(e)))
            print(f"FAILED: {e}")

    print("\n" + "=" * 72)
    print(f"完成: 成功 {ok} 个, 失败 {len(failed)} 个")
    if failed:
        print("失败列表:")
        for code, err in failed:
            print(f"- {code}: {err}")
    print("=" * 72)


if __name__ == "__main__":
    main()
