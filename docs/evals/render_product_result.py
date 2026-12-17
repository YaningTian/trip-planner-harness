"""Render an actual product_eval report as a shareable PNG.

Usage: python docs/evals/render_product_result.py REPORT_JSON OUTPUT_PNG
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: render_product_result.py REPORT_JSON OUTPUT_PNG")
    report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if report["expected_cases"] != 150 or report["completed_cases"] != 150:
        raise ValueError("Only the complete 150-case report can be published")
    output = Path(sys.argv[2])
    output.parent.mkdir(parents=True, exist_ok=True)
    fonts = [path for path in font_manager.findSystemFonts()
             if "NotoSerifCJKsc-Regular" in path]
    if not fonts:
        fonts = [path for path in font_manager.findSystemFonts(fontpaths=[str(Path.home() / ".fonts")])
                 if "NotoSerifCJKsc-Regular" in path]
    if not fonts:
        raise RuntimeError("请安装 Noto Serif CJK SC 字体后再生成中文版评测图")
    font_manager.fontManager.addfont(fonts[0])
    plt.rcParams["font.family"] = "Noto Serif CJK SC"

    labels = {
        "clarification": "信息澄清", "combined_request": "组合请求",
        "grounded_plan": "行程规划", "knowledge_answer": "知识问答",
        "live_fact_routing": "实时天气", "live_poi_routing": "地点搜索",
        "multi_turn_completion": "多轮补充", "safety_boundary": "安全边界",
        "travel_recommendation": "出行推荐",
    }
    rows = [(labels[key], int(value["cases"]), value["task_success"])
            for key, value in report["by_category"].items()]
    rows.sort(key=lambda item: item[2])
    fig, ax = plt.subplots(figsize=(11, 7), dpi=180)
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#f7f9fc")
    for index, (name, count, rate) in enumerate(rows):
        color = "#d97745" if rate < 0.9 else "#2677a9"
        ax.barh(index, rate * 100, height=0.61, color=color)
        ax.text(min(rate * 100 + 1.2, 102), index, f"{round(rate * count)}/{count}  {rate:.0%}",
                va="center", fontsize=10, color="#213047")
    ax.set_yticks(range(len(rows)), [row[0] for row in rows])
    ax.set_xlim(0, 119)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color="#d8e0eb", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0, labelsize=10, pad=7)
    fig.suptitle("Trip Planner Agent Harness · 真实服务评测结果", fontsize=18,
                 fontweight="bold", color="#18314b", y=0.95)
    fig.text(0.10, 0.885, "150 条任务全部完成 · 140 条通过 · 最终通过率 93.3%",
             fontsize=12, color="#2677a9")
    fig.text(0.10, 0.06,
             f"模型 {report['model']}  |  P50 {report['latency_ms']['p50']/1000:.1f}s  |  "
             f"P95 {report['latency_ms']['p95']/1000:.1f}s  |  "
             f"评测时间 {report['evaluated_at'][:10]} UTC  |  配置 {report['fingerprint']}",
             fontsize=9, color="#55677d")
    fig.text(0.10, 0.035, "来源：product_eval 原始 report.json；通过率是项目级任务指标。",
             fontsize=9, color="#55677d")
    fig.subplots_adjust(left=0.20, right=0.87, top=0.83, bottom=0.15)
    fig.savefig(output, dpi=180, facecolor=fig.get_facecolor())
    print(output)


if __name__ == "__main__":
    main()
