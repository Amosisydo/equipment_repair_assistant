#!/usr/bin/env python3
"""
设备故障报修智能引导助手 — 全量测试运行器
运行所有单元测试 + 性能测试，生成 HTML 测试报告
"""

import sys
import os
import time
import json
import importlib
import traceback
from pathlib import Path
from datetime import datetime

REPORT_FILE = Path(__file__).parent / "test_report.html"


def discover_tests():
    """自动发现 test_*.py 文件中的所有测试类和方法"""
    test_dir = Path(__file__).parent
    test_files = sorted(test_dir.glob("test_*.py"))
    tests = []

    for f in test_files:
        if f.name == "run_tests.py":
            continue
        mod_name = f.stem
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            tests.append((f.stem, None, None, f"MODULE_IMPORT_ERROR: {e}"))
            continue

        for attr_name in dir(mod):
            obj = getattr(mod, attr_name)
            if not isinstance(obj, type):
                continue
            if not attr_name.startswith("Test"):
                continue
            for method_name in dir(obj):
                if not method_name.startswith("test_"):
                    continue
                tests.append((f.stem, attr_name, method_name, obj))

    return tests


def run_single_test(test_class, method_name) -> dict:
    """运行单个测试方法，返回结果"""
    result = {
        "name": f"{test_class.__name__}.{method_name}",
        "status": "PASS",
        "duration_ms": 0,
        "error": "",
        "traceback": "",
    }

    start = time.perf_counter()
    try:
        obj = test_class()
        setup = getattr(obj, "setup_method", None)
        teardown = getattr(obj, "teardown_method", None)

        if setup:
            setup()

        getattr(obj, method_name)()

        if teardown:
            teardown()

        elapsed = (time.perf_counter() - start) * 1000
        result["duration_ms"] = round(elapsed, 2)

    except AssertionError as e:
        elapsed = (time.perf_counter() - start) * 1000
        result["status"] = "FAIL"
        result["duration_ms"] = round(elapsed, 2)
        result["error"] = str(e)[:200]
        result["traceback"] = traceback.format_exc()
    except Exception as e:
        elapsed = (time.perf_counter() - start) * 1000
        result["status"] = "ERROR"
        result["duration_ms"] = round(elapsed, 2)
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()

    return result


def categorize_tests(tests):
    """按功能模块分类"""
    categories = {
        "intent_router": {"label": "意图识别模块", "tests": []},
        "rag_engine": {"label": "RAG 知识库模块", "tests": []},
        "dialogue_manager": {"label": "多轮对话管理", "tests": []},
        "api": {"label": "Flask API 接口", "tests": []},
        "performance": {"label": "性能基准测试", "tests": []},
    }

    for filename, class_name, method_name, obj in tests:
        if class_name is None:
            continue
        for key in categories:
            if key in filename:
                categories[key]["tests"].append((class_name, method_name, obj))
                break
        else:
            categories.setdefault("other", {"label": "其他", "tests": []})
            categories["other"]["tests"].append((class_name, method_name, obj))

    return {k: v for k, v in categories.items() if v["tests"] or k == "other"}


def build_html_report(all_results: dict, summary: dict) -> str:
    """生成 HTML 测试报告"""
    total = summary["total"]
    passed = summary["passed"]
    failed = summary["failed"]
    errors = summary["errors"]
    duration = summary["total_duration"]
    pass_rate = round(passed / total * 100, 1) if total else 0

    rows_html = ""
    for module_key, module_data in all_results.items():
        label = module_data["label"]
        tests = module_data.get("results", [])

        rows_html += f"""
        <tr class="module-header">
            <td colspan="5"><strong>{label}</strong> ({len(tests)} 个测试)</td>
        </tr>"""

        for t in tests:
            status_class = t["status"].lower()
            icon = "PASS" if t["status"] == "PASS" else ("FAIL" if t["status"] == "FAIL" else "ERROR")
            error_detail = ""
            if t["status"] != "PASS":
                error_detail = (
                    f'<div class="error-detail">'
                    f'  <pre>{t["error"]}</pre>'
                    f'  <details><summary>完整 Traceback</summary>'
                    f'    <pre>{t["traceback"]}</pre>'
                    f'  </details>'
                    f'</div>'
                )
            rows_html += f"""
            <tr class="{status_class}">
                <td>{icon}</td>
                <td>{t["name"]}</td>
                <td>{t["status"]}</td>
                <td>{t["duration_ms"]}ms</td>
                <td>{error_detail}</td>
            </tr>"""

    report = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>设备故障报修智能助手 — 测试报告</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, 'Segoe UI', Arial, sans-serif; background: #f5f7fa; color: #333; padding: 24px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin-bottom: 8px; }}
  .subtitle {{ color: #666; margin-bottom: 24px; font-size: 14px; }}
  .summary {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 28px; }}
  .summary-card {{ background: #fff; border-radius: 10px; padding: 16px; text-align: center; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  .summary-card .num {{ font-size: 32px; font-weight: 700; }}
  .summary-card .label {{ font-size: 13px; color: #888; margin-top: 4px; }}
  .card-pass .num {{ color: #22c55e; }}
  .card-fail .num {{ color: #ef4444; }}
  .card-error .num {{ color: #f59e0b; }}
  .card-rate .num {{ color: #3b82f6; }}
  .card-time .num {{ color: #8b5cf6; font-size: 24px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border-radius: 10px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,.08); }}
  th {{ background: #f8fafc; padding: 10px 14px; text-align: left; font-weight: 600; font-size: 13px; color: #555; border-bottom: 2px solid #e2e8f0; }}
  td {{ padding: 8px 14px; border-bottom: 1px solid #f1f5f9; font-size: 13px; }}
  .module-header td {{ background: #eef2ff; font-size: 14px; padding: 10px 14px; }}
  tr.pass td:nth-child(3) {{ color: #22c55e; font-weight: 600; }}
  tr.fail td:nth-child(3) {{ color: #ef4444; font-weight: 600; }}
  tr.error td:nth-child(3) {{ color: #f59e0b; font-weight: 600; }}
  .error-detail {{ margin-top: 4px; }}
  .error-detail pre {{ background: #fef2f2; border: 1px solid #fecaca; border-radius: 4px; padding: 8px; font-size: 12px; white-space: pre-wrap; }}
  details {{ margin-top: 4px; }}
  details summary {{ cursor: pointer; color: #666; font-size: 12px; }}
  details pre {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px; font-size: 11px; max-height: 200px; overflow: auto; }}
  .bar {{ height: 8px; border-radius: 4px; background: #e2e8f0; margin-top: 16px; margin-bottom: 28px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; background: linear-gradient(90deg, #22c55e, #3b82f6); transition: width .5s; }}
</style>
</head>
<body>
<div class="container">
  <h1>&#127991; 设备故障报修智能助手 — 测试报告</h1>
  <div class="subtitle">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | 测试环境: Python {sys.version.split()[0]} | 平台: {sys.platform}</div>

  <div class="summary">
    <div class="summary-card card-pass">
      <div class="num">{passed}</div>
      <div class="label">通过</div>
    </div>
    <div class="summary-card card-fail">
      <div class="num">{failed}</div>
      <div class="label">失败</div>
    </div>
    <div class="summary-card card-error">
      <div class="num">{errors}</div>
      <div class="label">错误</div>
    </div>
    <div class="summary-card card-rate">
      <div class="num">{pass_rate}%</div>
      <div class="label">通过率</div>
    </div>
    <div class="summary-card card-time">
      <div class="num">{duration}s</div>
      <div class="label">总耗时</div>
    </div>
  </div>

  <div class="bar">
    <div class="bar-fill" style="width:{pass_rate}%"></div>
  </div>

  <table>
    <thead>
      <tr>
        <th style="width:30px"></th>
        <th>测试用例</th>
        <th style="width:80px">状态</th>
        <th style="width:90px">耗时</th>
        <th>详细信息</th>
      </tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>

  <div class="subtitle" style="margin-top:24px; text-align:center; color:#999; font-size:12px;">
    设备故障报修智能引导助手 · 测试报告 · 自动生成
  </div>
</div>
</body>
</html>"""
    return report


def main():
    # 设置国内镜像（避免 HuggingFace 下载超时）
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    # 减少 HuggingFace 重试次数
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "10")

    print("=" * 60)
    print("  设备故障报修智能引导助手 — 全量测试")
    print("=" * 60)
    print()

    # 发现测试
    sys.path.insert(0, str(Path(__file__).parent))
    sys.path.insert(0, str(Path(__file__).parent.parent))

    raw_tests = discover_tests()
    categories = categorize_tests(raw_tests)

    total_count = sum(len(v["tests"]) for v in categories.values())

    print(f"  发现 {total_count} 个测试用例，分布在 {len(categories)} 个模块\n")

    all_results = {}
    summary = {"total": total_count, "passed": 0, "failed": 0, "errors": 0,
               "total_duration": 0}

    # 按模块运行
    for module_key, module_info in categories.items():
        module_results = []
        print(f"  [{module_info['label']}]")

        for class_name, method_name, test_class in module_info["tests"]:
            result = run_single_test(test_class, method_name)
            module_results.append(result)

            icon = "[OK]" if result["status"] == "PASS" else "[FAIL]"
            print(f"    {icon} {result['name']} ({result['duration_ms']}ms)")
            if result["status"] == "FAIL":
                summary["failed"] += 1
                print(f"      → {result['error']}")
            elif result["status"] == "ERROR":
                summary["errors"] += 1
                print(f"      → {result['error']}")
            else:
                summary["passed"] += 1

            summary["total_duration"] += result["duration_ms"]

        all_results[module_key] = {**module_info, "results": module_results}
        print()

    # 汇总
    total_s = round(summary["total_duration"] / 1000, 2)
    print(f"  {'=' * 40}")
    print(f"  总计: {summary['total']} 测试 | "
          f"通过: {summary['passed']} | "
          f"失败: {summary['failed']} | "
          f"错误: {summary['errors']} | "
          f"耗时: {total_s}s")
    print()

    # 生成 HTML 报告
    html = build_html_report(all_results, {**summary, "total_duration": total_s})
    REPORT_FILE.write_text(html, encoding="utf-8")
    print(f"  [REPORT] 测试报告已生成: {REPORT_FILE}")
    print()

    # 返回退出码
    return 0 if summary["failed"] == 0 and summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
