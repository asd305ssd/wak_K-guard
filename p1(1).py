# -*- coding: utf-8 -*-
"""
Food Delivery 并单上限 k —— Lite 版
目标：最少产物，直接给出可落地的小论文式结论
输出：
  - core_rule.csv（仅样本达标且建议降 k 的情境）
  - penalty_top10.png、最多3张 CDF_*.png
  - mini_report.md（小论文式报告，非学术口吻）
  - RUN_REPORT.txt（运行清单）
"""

import os, sys, glob, re, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# ===== 参数（可按需微调）=====
BASE_DIRS = [r"F:\onedrive\Desktop", r"F:\OneDrive\Desktop"]
OUT_ROOT_NAME = "out_fd_k_rule"

# 判定阈值（满足任一即可触发“建议降 k”）
K_PENALTY_MINUTES = 5.0     # 绝对中位数差 ≥ 5 分钟
K_PENALTY_RATIO   = 0.10    # 或相对中位数差 ≥ 10%

# 样本量门槛（情境内 k=1 与 k≥2 同时达标才允许触发）
MIN_N1 = 30
MIN_N2 = 30

# 代表性 CDF 图数量上限
CDF_TOP_K = 3

# 如需手工映射列名（左=你的原列名，右=标准名）
# 标准名固定为：Time_taken(min) / multiple_deliveries / Weatherconditions / Road_traffic_density / City(可选)
MANUAL_COL_MAP = {
    # "Time taken (minutes)": "Time_taken(min)",
    # "Multiple Deliveries": "multiple_deliveries",
    # "Weather_Conditions": "Weatherconditions",
    # "Traffic Density": "Road_traffic_density",
}

# ===== 工具函数 =====
def now_str(fmt="%Y%m%d_%H%M%S"): return datetime.now().strftime(fmt)
def ensure_dir(p): os.makedirs(p, exist_ok=True); return p
def open_explorer(path):
    try: os.startfile(path)
    except: pass

def safe_read_csv(path, **kw):
    try:
        return pd.read_csv(path, **kw)
    except UnicodeDecodeError:
        for enc in ["utf-8-sig","gbk","cp1252"]:
            try: return pd.read_csv(path, encoding=enc, **kw)
            except Exception: pass
        raise

def find_base_dir():
    for d in BASE_DIRS:
        if os.path.isdir(d): return d
    return None

def scan_food_csv(basedir):
    if len(sys.argv) >= 2 and os.path.isfile(sys.argv[1]):
        return sys.argv[1]
    cands = glob.glob(os.path.join(basedir, "*.csv")) if basedir else []
    for f in cands:
        nm = os.path.basename(f).lower()
        if "food" in nm and "deliver" in nm: return f
    for f in cands:
        try:
            dfh = safe_read_csv(f, nrows=200)
            cols = "|".join(dfh.columns.astype(str).str.lower())
            if all(k in cols for k in ["multi","weather","traffic"]): return f  # time 可能缺，后续计算
        except: pass
    if len(cands)==1: return cands[0]
    return None

def _norm(s: str) -> str:
    return ''.join(ch for ch in str(s).lower() if ch.isalnum())

def _detect_dayfirst(date_series: pd.Series) -> bool:
    s = date_series.astype(str).str.strip()
    m = s.str.extract(r'^\s*(\d{1,2})[-/](\d{1,2})[-/](\d{4})\s*$', expand=True)
    try:
        return (m[0].astype(float) > 12).any()
    except Exception:
        return False

def map_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    # 手工映射优先
    if MANUAL_COL_MAP:
        df = df.rename(columns=MANUAL_COL_MAP)

    # 自动映射 multi/weather/traffic/city
    normed = {c: _norm(c) for c in df.columns}
    def find_contains(*tokens):
        for c, nc in normed.items():
            if all(tok in nc for tok in tokens): return c
        return None

    col_multi = (find_contains("multiple","deliver") or find_contains("num","order") or
                 find_contains("batch") or find_contains("bundle"))
    col_weath = (find_contains("weather") or find_contains("condition"))
    col_traf  = (find_contains("traffic","density") or find_contains("traffic"))
    col_city  = (find_contains("city") or find_contains("zone") or find_contains("region") or find_contains("area"))

    ren = {}
    if col_multi and "multiple_deliveries" not in df.columns: ren[col_multi] = "multiple_deliveries"
    if col_weath and "Weatherconditions" not in df.columns:   ren[col_weath] = "Weatherconditions"
    if col_traf  and "Road_traffic_density" not in df.columns:ren[col_traf]  = "Road_traffic_density"
    if col_city  and "City" not in df.columns:                ren[col_city]  = "City"
    if ren: df = df.rename(columns=ren)

    # Time_taken(min)：若无，则用 Order_Date+Time_Orderd → Time_Order_picked 计算
    if "Time_taken(min)" in df.columns:
        s = df["Time_taken(min)"].astype(str).str.extract(r'([0-9]+(?:\.[0-9]+)?)', expand=False)
        df["Time_taken(min)"] = pd.to_numeric(s, errors="coerce")
    else:
        c_date = "Order_Date" if "Order_Date" in df.columns else find_contains("order","date")
        c_ord  = "Time_Orderd" if "Time_Orderd" in df.columns else find_contains("time","order")
        c_pick = "Time_Order_picked" if "Time_Order_picked" in df.columns else find_contains("time","picked")
        if not (c_date and c_ord and c_pick):
            raise RuntimeError("缺 Time_taken(min)，也找不到可计算的 Order_Date/Time_Orderd/Time_Order_picked。")
        dayfirst = _detect_dayfirst(df[c_date])
        ord_dt  = pd.to_datetime(df[c_date].astype(str) + " " + df[c_ord].astype(str),
                                 errors="coerce", dayfirst=dayfirst)
        pick_dt = pd.to_datetime(df[c_date].astype(str) + " " + df[c_pick].astype(str),
                                 errors="coerce", dayfirst=dayfirst)
        neg = (pick_dt < ord_dt) & ord_dt.notna() & pick_dt.notna()
        pick_dt.loc[neg] = pick_dt.loc[neg] + pd.Timedelta(days=1)
        diff_min = (pick_dt - ord_dt).dt.total_seconds()/60.0
        df["Time_taken(min)"] = np.where((diff_min>=1)&(diff_min<=240), diff_min, np.nan)

    # 必需列检查
    need = {"Time_taken(min)","multiple_deliveries","Weatherconditions","Road_traffic_density"}
    missing = need - set(df.columns)
    if missing: raise RuntimeError(f"缺少必要列：{missing}")

    return df

def clean_categories(df: pd.DataFrame):
    for c in ["Weatherconditions","Road_traffic_density","City"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip().str.lower()
    df.replace({"nan": np.nan, "none": np.nan, "": np.nan}, inplace=True)
    if "Weatherconditions" in df.columns:
        df["Weatherconditions"] = df["Weatherconditions"].str.replace(r"^conditions\s*", "", regex=True)
    if "City" in df.columns:
        df["City"] = df["City"].replace({
            "metropolitian": "metropolitan",
            "semi-urban": "semiurban"
        })

def compute_rule(df: pd.DataFrame, use_city: bool=True) -> pd.DataFrame:
    d = df.copy()
    d = d.dropna(subset=["Time_taken(min)","multiple_deliveries","Weatherconditions","Road_traffic_density"])
    d = d[(d["Time_taken(min)"]>=1)&(d["Time_taken(min)"]<=240)]
    clean_categories(d)
    d["k_ge2"] = (pd.to_numeric(d["multiple_deliveries"], errors="coerce") >= 2).fillna(False)

    gkeys = ["Weatherconditions","Road_traffic_density"] + (["City"] if use_city and "City" in d.columns else [])
    p50 = d.groupby(gkeys+["k_ge2"])["Time_taken(min)"].median().rename("p50").reset_index()
    stat = p50.pivot_table(index=gkeys, columns="k_ge2", values="p50")
    # 保证两边都有列
    if False not in stat.columns: stat[False]=np.nan
    if True  not in stat.columns: stat[True] =np.nan
    stat = stat.rename(columns={False:"p50_k1", True:"p50_kge2"}).reset_index()

    cnt = d.groupby(gkeys+["k_ge2"]).size().unstack(fill_value=0).rename(columns={False:"n_k1", True:"n_kge2"}).reset_index()
    out = stat.merge(cnt, on=gkeys, how="left")
    out["n_k1"]   = out["n_k1"].fillna(0).astype(int)
    out["n_kge2"] = out["n_kge2"].fillna(0).astype(int)
    out["enough_data"] = (out["n_k1"]>=MIN_N1) & (out["n_kge2"]>=MIN_N2)

    out["penalty_p50"] = out["p50_kge2"] - out["p50_k1"]
    ratio = (out["penalty_p50"] / out["p50_k1"]).replace([np.inf,-np.inf], np.nan)
    out["need_lower_k"] = out["enough_data"] & (
        (out["penalty_p50"]>=K_PENALTY_MINUTES) | (ratio>=K_PENALTY_RATIO)
    )
    out["建议"] = np.where(out["need_lower_k"], "降至 k=1（暂停并单）", "保留当前k（允许并单）")

    out = out.rename(columns={"Weatherconditions":"weather","Road_traffic_density":"traffic","City":"city"})
    return out, d

def export_figs(rule: pd.DataFrame, df_raw: pd.DataFrame, outdir: str):
    sub = rule[rule["enough_data"]].copy()
    sub = sub[np.isfinite(sub["penalty_p50"])]
    sub["scene"] = sub["weather"] + " | " + sub["traffic"] + ((" | "+sub["city"]) if "city" in sub.columns else "")
    sub_top = sub.sort_values("penalty_p50", ascending=False).head(10)

    # Top10 图
    fig1 = "(未生成)"
    if not sub_top.empty:
        plt.figure(figsize=(10,6))
        plt.barh(sub_top["scene"], sub_top["penalty_p50"])
        plt.xlabel("Penalty (minutes, p50)")
        plt.title("Top-10 Scenes: Penalty of k≥2")
        plt.tight_layout()
        fig1 = os.path.join(outdir, "penalty_top10.png")
        plt.savefig(fig1, dpi=150); plt.close()

    # CDF 图（最多3个）
    cdf_files = []
    if not sub_top.empty:
        d = df_raw.copy()
        clean_categories(d)
        d["k_ge2"] = (pd.to_numeric(d["multiple_deliveries"], errors="coerce") >= 2).fillna(False)
        for sc in sub_top["scene"].head(CDF_TOP_K):
            parts = sc.split(" | "); w=parts[0]; t=parts[1]; city = parts[2] if len(parts)>2 else None
            mask = (d["Weatherconditions"]==w) & (d["Road_traffic_density"]==t)
            if city and "City" in d.columns: mask &= (d["City"]==city)
            a = np.sort(d.loc[mask&(d["k_ge2"]==False),"Time_taken(min)"].values)
            b = np.sort(d.loc[mask&(d["k_ge2"]==True), "Time_taken(min)"].values)
            if len(a)==0 or len(b)==0: continue
            ya = np.linspace(0,1,len(a),endpoint=False); yb = np.linspace(0,1,len(b),endpoint=False)
            plt.figure(figsize=(6,4))
            plt.plot(a, ya, label="k=1"); plt.plot(b, yb, label="k≥2")
            plt.title(f"CDF — {sc}"); plt.xlabel("Time (min)"); plt.ylabel("CDF"); plt.legend()
            plt.tight_layout()
            safe_sc = re.sub(r"[^0-9A-Za-z\-_]+", "_", sc)
            fn = os.path.join(outdir, f"CDF_{safe_sc}.png")
            plt.savefig(fn, dpi=150); plt.close()
            cdf_files.append(fn)

    return fig1, cdf_files

def write_mini_report(outdir: str, rule: pd.DataFrame, df_clean: pd.DataFrame, fig1: str, cdf_files):
    md = os.path.join(outdir, "mini_report.md")
    n_clean = len(df_clean)
    scenes_total = rule["enough_data"].sum()
    triggers = rule["need_lower_k"].sum()

    # 选前 3 条作为文中举例
    top = rule[rule["need_lower_k"]].sort_values("penalty_p50", ascending=False).head(3)
    lines = []
    lines.append("# 并单上限 k 的精简评估（小论文）")
    lines.append("")
    lines.append("**结论一句话**：在若干“天气×拥堵（×城市）”情境下，并单会显著拉长取餐时长，建议在这些情境**临时降至 k=1**。")
    lines.append("")
    lines.append("## 数据与口径（简要）")
    lines.append(f"- 样本量：{n_clean:,} 条；时长口径为 **下单→取餐** 的分钟数。")
    lines.append("- 清洗：保留 [1, 240] 分钟；统一类别取值（去掉 `conditions ` 前缀、修正城市拼写等）；")
    lines.append(f"- 判据：**绝对差 ≥ {K_PENALTY_MINUTES:.0f} min** 或 **相对中位数差 ≥ {int(K_PENALTY_RATIO*100)}%**；且样本量门槛 **n_k1≥{MIN_N1}、n_k≥2≥{MIN_N2}**。")
    lines.append("")
    lines.append("## 关键发现（只展示必要信息）")
    lines.append(f"- 样本达标的情境：{int(scenes_total)} 个；其中 **建议降 k** 的情境：**{int(triggers)} 个**。")
    if not top.empty:
        lines.append("- 代表性场景：")
        for _, r in top.iterrows():
            scene = f"{r.get('weather','?')} × {r.get('traffic','?')}"
            if 'city' in r and pd.notna(r['city']): scene += f" × {r['city']}"
            p50k1 = r['p50_k1']; p50k2 = r['p50_kge2']; dlt = r['penalty_p50']
            n1, n2 = int(r['n_k1']), int(r['n_kge2'])
            lines.append(f"  - **{scene}**：p50 从 **{p50k1:.1f}** → **{p50k2:.1f}**（Δ={dlt:.1f} 分钟；n_k1={n1}, n_k≥2={n2}）")
    else:
        lines.append("- 当前没有满足“建议降 k”的情境。")
    lines.append("")
    lines.append("## 运营建议（动作—退出）")
    lines.append("- **触发**：进入上述情境任一时（见 `core_rule.csv`），将并单上限临时降至 **k=1**；")
    lines.append("- **退出**：连续两个 15 分钟窗口不再触发阈值，则恢复原并单上限；")
    lines.append("- **优先级**：按 `penalty_top10.png` 从上到下执行。")
    lines.append("")
    if isinstance(fig1, str):
        lines.append(f"> 图：Top10 并单惩罚见 `{os.path.basename(fig1) if fig1!='(未生成)' else fig1}`；代表性 CDF 图：{', '.join(os.path.basename(x) for x in cdf_files) if cdf_files else '(无)'}")
    lines.append("")
    lines.append("## 局限与下一步")
    lines.append("- 本结论基于“下单→取餐”时长，未覆盖配送段；建议拿到全链路数据后做一次复核；")
    lines.append("- 本分析是观测性差异，不主张因果；仅作为**策略优先级**参考；")
    lines.append("- 若某些城市样本偏少，可先按“天气×拥堵”聚合，减少稀疏度。")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return md

# ===== 主流程 =====
def main():
    basedir = find_base_dir()
    outdir = ensure_dir(os.path.join((basedir or "."), OUT_ROOT_NAME, now_str()))
    logs = [f"输出目录：{outdir}"]

    # 定位 CSV
    if len(sys.argv) >= 2 and os.path.isfile(sys.argv[1]):
        fpath = sys.argv[1]
    else:
        fpath = scan_food_csv(basedir)
    if not fpath:
        logs.append("未找到 Food Delivery CSV。请将文件放在桌面或作为参数传入。")
        with open(os.path.join(outdir,"RUN_REPORT.txt"),"w",encoding="utf-8") as f: f.write("\n".join(logs))
        print("\n".join(logs)); open_explorer(outdir); return
    logs.append(f"输入文件：{fpath}")

    try:
        raw = safe_read_csv(fpath)
        df = map_and_prepare(raw)

        # 计算规则
        rule, df_clean = compute_rule(df, use_city=True)
        if rule.empty:
            raise RuntimeError("无可用情境：各情境样本不足，或关键列为空。")

        # 导出精简规则（只保留“建议降 k”的少量行）
        core = rule[rule["need_lower_k"]].copy()
        keep_cols = ["weather","traffic"] + (["city"] if "city" in core.columns else []) + \
                    ["p50_k1","p50_kge2","penalty_p50","n_k1","n_kge2"]
        core_path = os.path.join(outdir, "core_rule.csv")
        core[keep_cols].to_csv(core_path, index=False, encoding="utf-8-sig")

        # 图与小论文
        fig1, cdf_files = export_figs(rule, df_clean, outdir)
        mini = write_mini_report(outdir, rule, df_clean, fig1, cdf_files)

        # 报告
        logs += [
            f"样本量（清洗后）：{len(df_clean):,}",
            f"精简规则：{core_path}",
            f"图表：{os.path.basename(fig1) if isinstance(fig1,str) else '(未生成)'}；CDF×{len(cdf_files)}",
            f"小论文：{mini}",
            "\n[core_rule 预览（最多前10行）]\n" + core[keep_cols].head(10).to_string(index=False)
        ]
        with open(os.path.join(outdir,"RUN_REPORT.txt"),"w",encoding="utf-8") as f: f.write("\n".join(logs))
        print("\n".join(logs))
        open_explorer(outdir)

    except Exception:
        logs.append("\n[ERROR]\n"+traceback.format_exc())
        with open(os.path.join(outdir,"RUN_REPORT.txt"),"w",encoding="utf-8") as f: f.write("\n".join(logs))
        print("\n".join(logs))
        open_explorer(outdir)

if __name__ == "__main__":
    main()
