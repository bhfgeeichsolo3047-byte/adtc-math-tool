# -*- coding: utf-8 -*-
"""ADTC v3.0 Lean 4 形式化机器验证审计脚本。

执行步骤：
1. 调用 ``lake build`` 完整编译 ``ADTC`` 库并记录耗时与退出码；
2. 扫描全部 ``.lean`` 源文件，零容忍检查 ``sorry`` / ``admit`` / ``axiom ``；
3. 调用 ``lake env lean ADTC/CheckAxioms.lean`` 解析每条定理依赖的公理集合；
4. 严格校验所有定理均仅依赖 Lean 4 标准内核公理（子集于 ``{propext, Classical.choice, Quot.sound}``）；
5. 输出严格 JSON 报告 ``lean4_verification_report.json``（``allow_nan=False``）。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
REPORT_PATH = HERE / "lean4_verification_report.json"

ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

MODULE_PROBLEM_MAP = {
    "ADTC.NumberTheory": "Q1: 数论算术几何与有限域轨道",
    "ADTC.Complexity": "Q2: 复杂度公理化与相位代理盲区",
    "ADTC.InverseGeometry": "Q3: 离散断层与射影几何不变性",
    "ADTC.DynamicsPDE": "Q4: 扩散耗散与非线性 PDE 临界标度",
}


def get_env() -> Dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
    return env


def run_cmd(cmd: List[str], env: Dict[str, str]) -> tuple[int, str, str, float]:
    elan_bin = Path.home() / ".elan" / "bin"
    resolved = list(cmd)
    cand = elan_bin / (cmd[0] + ".exe")
    if cand.exists():
        resolved[0] = str(cand)
    t0 = time.perf_counter()
    proc = subprocess.run(
        resolved,
        cwd=str(HERE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dt = time.perf_counter() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def strip_lean_comments(src: str) -> str:
    """剔除 Lean 4 块注释 /- ... -/ 与行注释 -- ...，避免注释文字误判。"""
    src = re.sub(r"/-.*?-/", " ", src, flags=re.S)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def scan_forbidden_tokens(files: List[Path]) -> Dict[str, List[Dict[str, object]]]:
    patterns = {
        "sorry": re.compile(r"\bsorry\b"),
        "admit": re.compile(r"\badmit\b"),
        "custom_axiom": re.compile(r"\baxiom\s+"),
    }
    hits: Dict[str, List[Dict[str, object]]] = {k: [] for k in patterns}
    for p in files:
        raw = p.read_text(encoding="utf-8")
        cleaned = strip_lean_comments(raw)
        rel = p.relative_to(HERE).as_posix()
        for key, pat in patterns.items():
            for m in pat.finditer(cleaned):
                hits[key].append({"file": rel, "match": m.group(0)})
    return hits


def parse_axioms(output: str) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    # 格式1：'ADTC.Foo.bar' depends on axioms: [propext, Quot.sound]
    # 格式2：'ADTC.Foo.bar' does not depend on any axioms
    rx_dep = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")
    rx_none = re.compile(r"'([^']+)'\s+does not depend on any axioms")

    for line in output.splitlines():
        line = line.strip()
        m1 = rx_dep.match(line)
        if m1:
            name = m1.group(1)
            axs = [x.strip() for x in m1.group(2).split(",") if x.strip()]
            ns = ".".join(name.split(".")[:2])
            ok = all(a in ALLOWED_AXIOMS for a in axs) and ("sorryAx" not in axs)
            results.append({
                "name": name,
                "module": ns,
                "problem": MODULE_PROBLEM_MAP.get(ns, "其他"),
                "axioms": axs,
                "non_standard_axioms": [a for a in axs if a not in ALLOWED_AXIOMS],
                "passed": ok,
            })
            continue
        m2 = rx_none.match(line)
        if m2:
            name = m2.group(1)
            ns = ".".join(name.split(".")[:2])
            results.append({
                "name": name,
                "module": ns,
                "problem": MODULE_PROBLEM_MAP.get(ns, "其他"),
                "axioms": [],
                "non_standard_axioms": [],
                "passed": True,
            })
    return results


def main() -> None:
    env = get_env()
    lean_rc, lean_ver_out, _, _ = run_cmd(["lean", "--version"], env)
    lake_rc, lake_ver_out, _, _ = run_cmd(["lake", "--version"], env)
    if lean_rc != 0 or lake_rc != 0:
        raise SystemExit("Lean 4 toolchain not available in PATH or ~/.elan/bin")

    lean_files = sorted(
        [HERE / "ADTC.lean"] + [p for p in (HERE / "ADTC").glob("*.lean") if p.name != "CheckAxioms.lean"]
    )

    print("=== [1/3] lake build ===")
    build_rc, build_out, build_err, build_sec = run_cmd(["lake", "build"], env)
    print(f"exit={build_rc} elapsed={build_sec:.2f}s")
    if build_out.strip():
        print(build_out.strip())
    if build_err.strip():
        print(build_err.strip())
    if build_rc != 0:
        raise SystemExit(build_rc)

    print("=== [2/3] 禁令词扫描 (sorry / admit / custom axiom) ===")
    scan_hits = scan_forbidden_tokens(lean_files)
    total_hits = sum(len(v) for v in scan_hits.values())
    print(f"hits={scan_hits}")

    print("=== [3/3] #print axioms 内核公理审计 ===")
    ax_rc, ax_out, ax_err, ax_sec = run_cmd(["lake", "env", "lean", "ADTC/CheckAxioms.lean"], env)
    combined = (ax_out + "\n" + ax_err).strip()
    print(f"exit={ax_rc} elapsed={ax_sec:.2f}s")
    theorems = parse_axioms(combined)
    if ax_rc != 0:
        print(combined)
        raise SystemExit(ax_rc)

    all_theorems_ok = len(theorems) > 0 and all(t["passed"] for t in theorems)
    sorry_ax_count = sum(1 for t in theorems if "sorryAx" in t["axioms"])
    warnings_count = len(re.findall(r"\bwarning:", build_out + "\n" + build_err))

    by_module: Dict[str, Dict[str, object]] = {}
    for mod, prob in MODULE_PROBLEM_MAP.items():
        items = [t for t in theorems if t["module"] == mod]
        zero_ax = sum(1 for t in items if len(t["axioms"]) == 0)
        by_module[mod] = {
            "problem": prob,
            "count": len(items),
            "passed": sum(1 for t in items if t["passed"]),
            "zero_axiom_count": zero_ax,
        }

    all_passed = (
        build_rc == 0
        and ax_rc == 0
        and total_hits == 0
        and sorry_ax_count == 0
        and all_theorems_ok
    )

    report = {
        "schema_version": "1.0",
        "project": "adtc_verify",
        "lean_version": lean_ver_out.strip(),
        "lake_version": lake_ver_out.strip(),
        "toolchain_file": (HERE / "lean-toolchain").read_text(encoding="utf-8").strip(),
        "external_dependencies": "none (pure Lean 4.16.0 Init/Std)",
        "build": {
            "exit_code": build_rc,
            "elapsed_sec": round(build_sec, 4),
            "warnings_count": warnings_count,
        },
        "axiom_audit": {
            "exit_code": ax_rc,
            "elapsed_sec": round(ax_sec, 4),
            "allowed_axioms": sorted(ALLOWED_AXIOMS),
            "sorry_ax_count": sorry_ax_count,
        },
        "source_scan": {
            "files_scanned": [p.relative_to(HERE).as_posix() for p in lean_files],
            "forbidden_hits": scan_hits,
            "total_forbidden_hits": total_hits,
        },
        "summary": {
            "total_theorems": len(theorems),
            "passed_theorems": sum(1 for t in theorems if t["passed"]),
            "zero_axiom_theorems": sum(1 for t in theorems if len(t["axioms"]) == 0),
            "by_module": by_module,
        },
        "theorems": theorems,
        "all_passed": all_passed,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"AUDIT SUMMARY: total={len(theorems)} passed={report['summary']['passed_theorems']} "
          f"zero_axiom={report['summary']['zero_axiom_theorems']} warnings={warnings_count} "
          f"forbidden_hits={total_hits} all_passed={all_passed}")
    print(f"Report written to {REPORT_PATH}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
