"""Independent verification of the deliverables -- recomputes key facts from the RAW csv."""
import re
import numpy as np
import pandas as pd

raw = pd.read_csv("data/raw/final coffee data-Sheet1.csv", dtype=str, keep_default_na=False)
clean = pd.read_csv("data/processed/cleaned_coffee.csv", dtype=str, keep_default_na=False)
log = pd.read_csv("data/processed/cleaning_log.csv", dtype=str, keep_default_na=False)

ok = True
def chk(name, cond, detail=""):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else f"  <-- {detail}"))
    ok &= bool(cond)

print("=== FILE / SHAPE ===")
chk("cleaned rows == raw rows (no drops expected)", len(clean) == len(raw), f"{len(clean)} vs {len(raw)}")
chk("cleaning_log rows == raw rows", len(log) == len(raw), f"{len(log)}")
chk("raw has 28,529 data rows", len(raw) == 28529)

EXPECTED = ["ass_date","brand","destination","value_etb","value_usd","net_wt_kg",
 "price_etb_kg","price_usd_kg","log_price","log_price_clip","grade","grade_missing",
 "is_washed","is_unwashed","is_natural","is_honey","is_anaerobic","is_organic","is_peaberry",
 "is_gesha_flag","is_roasted","cert_count","n_origins",
 "origin_djimmah","origin_yirgacheffe","origin_sidamo","origin_guji","origin_limu",
 "origin_lekempti","origin_harar","origin_kaffa","origin_sheka","origin_bench_maji",
 "origin_wolaita","origin_nekemte","origin_tepi","origin_gemadro","origin_west_arsi",
 "origin_kochere","origin_gesha","origin_bale","origin_arbegona",
 "qty_log","is_small_lot","is_container","month","day_of_week","day_of_month",
 "process_conflict","is_exact_duplicate","is_near_duplicate","price_outlier_low",
 "price_outlier_high","price_extreme_high"]
chk("column order matches spec exactly", list(clean.columns) == EXPECTED,
    str([ (i,a,b) for i,(a,b) in enumerate(zip(list(clean.columns), EXPECTED)) if a!=b ][:5]))
chk("54 columns", clean.shape[1] == 54, clean.shape[1])

print("\n=== PHYSICAL CSV INTEGRITY ===")
n_lines = sum(1 for _ in open("data/processed/cleaned_coffee.csv", encoding="utf-8"))
chk("no embedded newlines (line count == rows+1)", n_lines == len(clean) + 1, n_lines)
n_log = sum(1 for _ in open("data/processed/cleaning_log.csv", encoding="utf-8"))
chk("log has no embedded newlines", n_log == len(log) + 1, n_log)

print("\n=== TYPE / VALUE INTEGRITY ===")
for c in ["ass_date", "value_usd", "net_wt_kg", "price_usd_kg"]:
    blanks = (clean[c].str.strip() == "").sum()
    chk(f"no blanks in {c}", blanks == 0, blanks)
p = pd.to_numeric(clean["price_usd_kg"])
chk("price_usd_kg > 0 everywhere", (p > 0).all())
chk("price_usd_kg has no inf", np.isfinite(p).all())

dates = pd.to_datetime(clean["ass_date"], format="%Y-%m-%d", errors="coerce")
chk("ass_date all parse as ISO", dates.notna().all())
raw_dates = pd.to_datetime(raw["Ass. Date (Day/Mon/Year)"].str.strip(), format="%d/%m/%Y")
chk("dates equal the raw day-first parse", (dates.values == raw_dates.values).all())

print("\n=== TARGET RECOMPUTED FROM RAW ===")
w = pd.to_numeric(raw["Net Wt. (Kg)"].str.replace(r"[\s,]", "", regex=True))
u = pd.to_numeric(raw["CIF/FOB Value (USD)"].str.replace(r"[\s,]", "", regex=True))
p_raw = u / w
chk("price_usd_kg == raw value_usd / raw net_wt", np.allclose(p, p_raw, rtol=1e-12), float(np.abs(p-p_raw).max()))
lp = pd.to_numeric(clean["log_price"])
chk("log_price == ln(price) (1e-9)", np.allclose(lp, np.log(p), rtol=0, atol=1e-9), float(np.abs(lp-np.log(p)).max()))
chk("log_price_clip == clip(log_price, 1st, 99th)",
    np.allclose(pd.to_numeric(clean["log_price_clip"]), np.clip(lp, np.percentile(lp,1), np.percentile(lp,99)), atol=1e-12))
chk("qty_log == log1p(net_wt)", np.allclose(pd.to_numeric(clean["qty_log"]), np.log1p(pd.to_numeric(clean["net_wt_kg"]))))
etb_s = raw["CIF/FOB Value (ETB)"].str.replace(r"[\s,]", "", regex=True)
etb = pd.to_numeric(etb_s.where(etb_s != ""), errors="coerce")
pe_s = clean["price_etb_kg"]
pe = pd.to_numeric(pe_s.where(pe_s != ""), errors="coerce")
chk("price_etb_kg == etb/wt (1 blank where ETB missing)",
    np.allclose(pe.dropna(), (etb/w).dropna()) and int(pe.isna().sum()) == int(etb.isna().sum()) == 1,
    f"blank={clean['price_etb_kg'].str.strip().eq('').sum()}")

print("\n=== BINARY COLUMNS ===")
bin_cols = [c for c in clean.columns if c.startswith("origin_") or c.startswith("is_")] + \
           ["grade_missing","process_conflict","price_outlier_low","price_outlier_high","price_extreme_high"]
bad = {c: sorted(set(clean[c].unique())) for c in bin_cols if not set(clean[c].unique()).issubset({"0","1"})}
chk(f"all {len(bin_cols)} origin_*/is_*/flag columns are literal 0/1", not bad, str(bad)[:200])

g = clean["grade"].replace("", np.nan)
gv = set(g.dropna().unique())
chk("grade values subset of {1..6, blank}", gv.issubset({str(i) for i in range(1,7)}), gv)
chk("grade_missing consistent with blank grade",
    ((g.isna()) == (clean["grade_missing"] == "1")).all())
chk("n_origins == row sum of origin_*",
    (pd.to_numeric(clean["n_origins"]) == clean[[c for c in clean.columns if c.startswith("origin_")]].apply(pd.to_numeric).sum(axis=1)).all())
chk("is_gesha_flag == origin_gesha", (clean["is_gesha_flag"] == clean["origin_gesha"]).all())
chk("process_conflict == is_washed & is_unwashed",
    (pd.to_numeric(clean["process_conflict"]) == (clean["is_washed"].astype(int) & clean["is_unwashed"].astype(int))).all())
chk("is_washed and is_unwashed never both 1 and 0 mismatch",
    int(clean["process_conflict"].astype(int).sum()) == int(((clean["is_washed"]=="1") & (clean["is_unwashed"]=="1")).sum()))

print("\n=== DATE-DERIVED ===")
chk("month correct", (pd.to_numeric(clean["month"]) == dates.dt.month).all())
chk("day_of_week correct (0=Mon)", (pd.to_numeric(clean["day_of_week"]) == dates.dt.dayofweek).all())
chk("day_of_month correct", (pd.to_numeric(clean["day_of_month"]) == dates.dt.day).all())

print("\n=== SPOT CHECKS vs RAW TEXT ===")
r0 = clean.iloc[0]
chk("row0 brand preserved (DJIMMAH washed G-4)", "DJIMMAH" in r0["brand"] and "G-4" in r0["brand"], r0["brand"][:60])
chk("row0 grade == 4", r0["grade"] == "4", r0["grade"])
chk("row0 origin_djimmah == 1", r0["origin_djimmah"] == "1")
chk("row0 is_washed == 1 and is_unwashed == 0", (r0["is_washed"], r0["is_unwashed"]) == ("1","0"))
chk("row0 cert_count == 2 (0014, 0015)", r0["cert_count"] == "2", r0["cert_count"])
chk("row0 price == 189384.51/38400", abs(float(r0["price_usd_kg"]) - 189384.509980762/38400) < 1e-9)
chk("row0 date 2022-07-08", r0["ass_date"] == "2022-07-08")

r8 = clean.iloc[8]  # YIRGACHEFFE(WASHED&NATURAL), GUJI & SIDAMO ... GRADE-1
chk("multi-origin row: yirgacheffe+guji+sidamo == 1",
    (r8["origin_yirgacheffe"], r8["origin_guji"], r8["origin_sidamo"]) == ("1","1","1"), r8[["origin_yirgacheffe","origin_guji","origin_sidamo"]].tolist())
chk("multi-lot row grade == 1 (GRADE-1 first)", r8["grade"] == "1", r8["grade"])
chk("multi-lot row is_washed & is_natural", (r8["is_washed"], r8["is_natural"]) == ("1","1"))

unw = clean[clean["brand"].str.upper().str.contains("UNWASHED")]
chk("every UNWASHED row has is_unwashed == 1", (unw["is_unwashed"] == "1").all())
chk("UNWASHED rows without a separate WASHED mention are not washed",
    (unw[~unw["brand"].str.upper().str.replace(r"UN[\s-]*WASHED"," ",regex=True).str.contains("WASHED")]["is_washed"] == "0").all())

notrost = clean[clean["brand"].str.upper().str.contains(r"\bNOT\s+ROASTED")]
chk("'NOT ROASTED' rows are not is_roasted", len(notrost) > 0 and (notrost["is_roasted"] == "0").all(), len(notrost))
chk("real roasted rows exist", clean["is_roasted"].astype(int).sum() == 371, clean["is_roasted"].astype(int).sum())

husk = clean[clean["brand"].str.upper().str.contains("HUSK")]
chk("husk rows kept (15)", len(husk) == 15, len(husk))
qf1, qf3 = p.quantile([.25, .75])
low_fence = qf1 - 1.5 * (qf3 - qf1)
chk("price_outlier_low == 0 consistent with fence below min price",
    (low_fence < p.min()) == (clean["price_outlier_low"].astype(int).sum() == 0),
    f"fence={low_fence:.4f} min={p.min():.4f} flags={clean['price_outlier_low'].astype(int).sum()}")
chk("price_outlier_high/ extreme consistent with fences",
    (clean["price_outlier_high"].astype(int) == (p > qf3 + 1.5 * (qf3 - qf1)).astype(int)).all()
    and (clean["price_extreme_high"].astype(int) == (p > qf3 + 3 * (qf3 - qf1)).astype(int)).all())
chk("report documents the empty low-outlier tail",
    "price_outlier_low is 0 by construction" in open("outputs/reports/cleaning_report.txt", encoding="utf-8").read())
print("\n=== DESTINATION ===")
chk("no blank destination", (clean["destination"].str.strip() == "").sum() == 0)
chk("no 'Korea, Republic of' left", "Korea, Republic of" not in set(clean["destination"]))
chk("no 'Taiwan, Province of China' left", "Taiwan, Province of China" not in set(clean["destination"]))
chk("USA/UK/UAE/South Korea/Taiwan present",
    {"USA","UK","UAE","South Korea","Taiwan"}.issubset(set(clean["destination"])))
chk("destination total == rows", clean["destination"].value_counts().sum() == len(clean))
chk("no double spaces", not clean["destination"].str.contains("  ").any())

print("\n=== LOG CONSISTENCY ===")
chk("log index covers 0..n-1 exactly once",
    sorted(pd.to_numeric(log["original_row_index"])) == list(range(len(raw))))
chk("status vocabulary", set(log["status"].unique()).issubset({"KEPT","FLAGGED","DROPPED"}), set(log["status"].unique()))
chk("KEPT + FLAGGED == cleaned rows", (log["status"].isin(["KEPT","FLAGGED"])).sum() == len(clean))
chk("KEPT rows have reason 'no flags'",
    (log.loc[log["status"]=="KEPT","reason"] == "no flags").all())
chk("FLAGGED rows all have a reason",
    (log.loc[log["status"]=="FLAGGED","reason"].str.strip() != "").all())
chk("no FLAGGED row missing all known flags in the clean file",
    (log.loc[log["status"]=="FLAGGED","reason"].str.contains("roasted|conflict|duplicate|outlier|grade_missing|no_origin")).all())

roasted_flag_in_log = int(log["reason"].str.contains("roasted_retail").sum())
chk("log roasted count == clean is_roasted count", roasted_flag_in_log == int(clean["is_roasted"].astype(int).sum()),
    f"{roasted_flag_in_log} vs {clean['is_roasted'].astype(int).sum()}")
dup_in_log = int(log["reason"].str.contains("exact_duplicate|near_duplicate").sum())
chk("log duplicate rows == union of dup flags", 
    dup_in_log == int(((clean["is_exact_duplicate"]=="1") | (clean["is_near_duplicate"]=="1")).sum()), dup_in_log)

print("\n=== REPORT ===")
rep = open("outputs/reports/cleaning_report.txt", encoding="utf-8").read()
for section in ["1. ROW COUNTS","2. STEP 4 FILTERING","3. GRADE DISTRIBUTION","4. ORIGIN COVERAGE",
                "5. PROCESS / QUALITY FLAGS","6. DESTINATION","7. DUPLICATES","8. PRICE OUTLIERS",
                "9. LOG PRICE CLIPPING","10. QUANTITY FEATURES","11. ROW-LEVEL LOG SUMMARY",
                "12. ASSUMPTIONS","13. UNRESOLVED ISSUES"]:
    chk(f"report section: {section}", section in rep)
chk("report states 28,529 final rows", "28,529" in rep)
for raw, canon, n in [("United States", "USA", 3520), ("Korea, Republic of", "South Korea", 2253),
                      ("Taiwan, Province of China", "Taiwan", 858), ("United Kingdom", "UK", 538),
                      ("United Arab Emirates", "UAE", 1092)]:
    chk(f"report mapping table lists {raw} -> {canon} ({n:,})",
        raw in rep and f"-> {canon}" in rep and f"({n:,} rows)" in rep)
chk("report destination distinct counts agree with actual uniques",
    f"distinct destinations before: {clean['destination'].nunique()}" in rep,
    f"actual={clean['destination'].nunique()}")
chk("report row-log summary lists KEPT/FLAGGED/DROPPED/TOTAL",
    all(k in rep for k in ["KEPT", "FLAGGED", "DROPPED", "TOTAL"]))
chk("report has top-10 and bottom-10", "Top 10 highest" in rep and "Bottom 10 lowest" in rep)
chk("report has no obviously broken number (nan/inf)",
    not re.search(r"\bnan\b|\binf\b", rep.replace("NaN","")), re.findall(r"\b(?:nan|inf)\b", rep)[:5])

print("\n" + ("ALL INDEPENDENT CHECKS PASSED" if ok else "SOME CHECKS FAILED"))

raise SystemExit(0 if ok else 1)
