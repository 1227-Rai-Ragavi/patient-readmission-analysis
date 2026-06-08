"""
Patient Readmission Analysis — MIMIC-III Demo
==============================================
Analyzes 30-day hospital readmission patterns using real MIMIC-III Demo data.

Data source: PhysioNet MIMIC-III Clinical Database Demo v1.4
             https://physionet.org/content/mimiciii-demo/1.4/

Required files (same directory as this script):
    ADMISSIONS.csv, PATIENTS.csv, DIAGNOSES_ICD.csv

Run:
    python readmission_analysis.py
    python readmission_analysis.py /path/to/data/folder

Author : Marsh
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Blues_d")
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ICD-9 prefix → readable label
ICD9_MAP = {
    "410": "Acute MI",   "411": "Acute MI",
    "428": "Heart Failure",
    "486": "Pneumonia",  "481": "Pneumonia",  "482": "Pneumonia",
    "491": "COPD",       "492": "COPD",       "496": "COPD",
    "430": "Stroke",     "431": "Stroke",     "432": "Stroke",   "434": "Stroke",
    "038": "Sepsis",     "995": "Sepsis",
    "585": "Renal Failure", "584": "Renal Failure",
    "250": "Diabetes",
    "401": "Hypertension", "402": "Hypertension",
}


# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def _map_icd9(code):
    for prefix, label in ICD9_MAP.items():
        if str(code).startswith(prefix):
            return label
    return "Other"


def load_data(data_dir=None):
    """
    Load ADMISSIONS, PATIENTS, DIAGNOSES_ICD from data_dir and engineer features.

    Engineered columns
    ------------------
    los_days        : length of stay in days
    age_at_admit    : patient age on admission (year-based; capped at 90 for
                      MIMIC de-identified patients)
    age_group       : '<40' | '40-64' | '65+'
    los_group       : 'Short (1-3d)' | 'Medium (4-7d)' | 'Long (8+d)'
    diagnosis_group : ICD-9-mapped label or 'Other'
    readmitted_30d  : 1 if patient had another admission within 30 days of
                      discharge, else 0
    days_to_readmit : calendar days between discharge and next admission
    """
    if data_dir is None:
        data_dir = OUTPUT_DIR

    print("Loading MIMIC-III Demo files ...")
    adm = pd.read_csv(os.path.join(data_dir, "ADMISSIONS.csv"),
                      parse_dates=["admittime", "dischtime"])
    pat = pd.read_csv(os.path.join(data_dir, "PATIENTS.csv"),
                      parse_dates=["dob"])
    dx  = pd.read_csv(os.path.join(data_dir, "DIAGNOSES_ICD.csv"))

    # Normalize column names
    for frame in (adm, pat, dx):
        frame.columns = frame.columns.str.strip().str.lower()

    print(f"  Admissions : {len(adm):,}")
    print(f"  Patients   : {len(pat):,}")
    print(f"  Diagnoses  : {len(dx):,}")

    # Primary diagnosis per admission (seq_num == 1)
    primary_dx = (dx[dx["seq_num"] == 1][["hadm_id", "icd9_code"]]
                  .drop_duplicates("hadm_id")
                  .copy())
    primary_dx["icd9_code"] = primary_dx["icd9_code"].astype(str).str.strip()
    primary_dx["diagnosis_group"] = primary_dx["icd9_code"].apply(_map_icd9)

    # Join tables
    df = (adm
          .merge(pat[["subject_id", "dob", "gender"]], on="subject_id", how="left")
          .merge(primary_dx, on="hadm_id", how="left"))

    # Length of stay
    df["los_days"] = (df["dischtime"] - df["admittime"]).dt.total_seconds() / 86400
    df = df[df["los_days"] > 0].copy()   # remove same-day or malformed rows

    # Age — year arithmetic avoids int64 overflow from MIMIC's shifted DOBs
    df["age_at_admit"] = (df["admittime"].dt.year - df["dob"].dt.year).clip(0, 90)

    # Categorical bins
    df["age_group"] = pd.cut(df["age_at_admit"],
                             bins=[0, 40, 65, 200],
                             labels=["<40", "40-64", "65+"],
                             right=False)
    df["los_group"] = pd.cut(df["los_days"],
                             bins=[0, 4, 8, 9999],
                             labels=["Short (1-3d)", "Medium (4-7d)", "Long (8+d)"],
                             right=False)
    df["diagnosis_group"] = df["diagnosis_group"].fillna("Other")

    # 30-day readmission flag
    df = df.sort_values(["subject_id", "admittime"]).reset_index(drop=True)
    df["next_admittime"] = df.groupby("subject_id")["admittime"].shift(-1)
    df["days_to_readmit"] = (
        (df["next_admittime"] - df["dischtime"]).dt.total_seconds() / 86400
    )
    df["readmitted_30d"] = (
        (df["days_to_readmit"] >= 0) & (df["days_to_readmit"] <= 30)
    ).astype(int)

    print(f"\nFinal dataset  : {len(df):,} admissions | {df['subject_id'].nunique()} unique patients")
    print(f"Date range     : {df['admittime'].min().date()} to {df['admittime'].max().date()}")
    print(f"Avg LOS        : {df['los_days'].mean():.1f} days")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def analyze_readmissions(df):
    """
    Compute and print readmission rates by diagnosis, age group, LOS,
    gender, admission type, and insurance. Returns a dict of result DataFrames.
    """
    overall = df["readmitted_30d"].mean()
    n_readmit = df["readmitted_30d"].sum()
    avg_days  = df.loc[df["readmitted_30d"] == 1, "days_to_readmit"].mean()

    print("\n" + "=" * 55)
    print("  KEY RESULTS")
    print("=" * 55)
    print(f"  Overall 30-day readmission rate : {overall:.1%}  ({n_readmit}/{len(df)})")
    print(f"  Avg days to readmission         : {avg_days:.1f}")
    print(f"  Gender split (M/F)              : {df['gender'].value_counts().to_dict()}")

    def _summary(groupby_col, observed=True):
        return (df.groupby(groupby_col, observed=observed)["readmitted_30d"]
                  .agg(admissions="count", readmitted="sum", rate="mean")
                  .assign(rate_pct=lambda x: (x["rate"] * 100).round(1))
                  .sort_values("rate", ascending=False)
                  .reset_index())

    by_dx       = _summary("diagnosis_group")
    by_age      = _summary("age_group")
    by_los      = _summary("los_group")
    by_gender   = _summary("gender",          observed=False)
    by_adm_type = _summary("admission_type",  observed=False)
    by_insurance= _summary("insurance",       observed=False)

    # Also compute avg LOS per age group
    los_by_age = df.groupby("age_group", observed=True)["los_days"].mean().reset_index()
    los_by_age.columns = ["age_group", "avg_los"]

    sections = [
        ("By Diagnosis",      by_dx,       ["diagnosis_group", "admissions", "readmitted", "rate_pct"]),
        ("By Age Group",      by_age,      ["age_group",        "admissions", "readmitted", "rate_pct"]),
        ("By LOS Group",      by_los,      ["los_group",        "admissions", "readmitted", "rate_pct"]),
        ("By Gender",         by_gender,   ["gender",           "admissions", "readmitted", "rate_pct"]),
        ("By Admission Type", by_adm_type, ["admission_type",   "admissions", "readmitted", "rate_pct"]),
        ("By Insurance",      by_insurance,["insurance",        "admissions", "readmitted", "rate_pct"]),
    ]
    for title, frame, cols in sections:
        print(f"\n-- {title} --")
        print(frame[cols].to_string(index=False))

    return {
        "overall": overall,
        "n_readmit": n_readmit,
        "avg_days_to_readmit": avg_days,
        "by_dx": by_dx,
        "by_age": by_age,
        "by_los": by_los,
        "by_gender": by_gender,
        "by_adm_type": by_adm_type,
        "by_insurance": by_insurance,
        "los_by_age": los_by_age,
        "df": df,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig, fname):
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved -> {path}")
    plt.close(fig)


def plot_readmission_by_diagnosis(results):
    """Horizontal bar: 30-day readmission rate by diagnosis (excludes 'Other')."""
    by_dx = (results["by_dx"][results["by_dx"]["diagnosis_group"] != "Other"]
             .sort_values("rate"))
    n = len(by_dx)
    if n == 0:
        print("No named diagnoses to chart — skipping diagnosis chart.")
        return

    palette = sns.color_palette("Blues_d", max(n, 2))
    fig, ax = plt.subplots(figsize=(10, max(4, n * 0.65)))
    bars = ax.barh(by_dx["diagnosis_group"], by_dx["rate_pct"],
                   color=palette, edgecolor="white")
    for bar, val in zip(bars, by_dx["rate_pct"]):
        ax.text(bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", ha="left", fontsize=9)

    ax.set_xlabel("30-Day Readmission Rate (%)", fontsize=11)
    ax.set_title("30-Day Readmission Rate by Diagnosis\n(MIMIC-III Demo, n=129)",
                 fontsize=13, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.set_xlim(0, by_dx["rate_pct"].max() + 10)
    fig.tight_layout()
    _save(fig, "chart_readmission_by_diagnosis.png")


def plot_readmission_by_age(results):
    """Line chart: readmission rate + avg LOS across age groups."""
    by_age  = results["by_age"].dropna(subset=["age_group"])
    los_age = results["los_by_age"].dropna(subset=["age_group"])

    fig, ax1 = plt.subplots(figsize=(8, 5))
    color_rate = sns.color_palette("Blues_d", 5)[3]
    color_los  = sns.color_palette("Oranges_d", 5)[3]

    ax1.plot(by_age["age_group"].astype(str), by_age["rate"] * 100,
             marker="o", linewidth=2.5, markersize=9, color=color_rate, label="Readmission rate")
    for _, row in by_age.iterrows():
        ax1.text(str(row["age_group"]), row["rate"] * 100 + 0.6,
                 f"{row['rate']:.1%}", ha="center", fontsize=9, color=color_rate)

    ax2 = ax1.twinx()
    ax2.bar(los_age["age_group"].astype(str), los_age["avg_los"],
            alpha=0.25, color=color_los, label="Avg LOS (days)")
    ax2.set_ylabel("Avg Length of Stay (days)", fontsize=10, color=color_los)
    ax2.tick_params(axis="y", labelcolor=color_los)

    ax1.set_xlabel("Age Group", fontsize=11)
    ax1.set_ylabel("30-Day Readmission Rate (%)", fontsize=11, color=color_rate)
    ax1.tick_params(axis="y", labelcolor=color_rate)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax1.set_ylim(0, by_age["rate"].max() * 100 + 8)
    ax1.set_title("Readmission Rate & Avg LOS by Age Group\n(MIMIC-III Demo)",
                  fontsize=13, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    fig.tight_layout()
    _save(fig, "chart_readmission_by_age.png")


def plot_los_vs_readmission(results):
    """Bar chart: readmission rate by LOS category."""
    by_los = results["by_los"].dropna(subset=["los_group"])
    palette = sns.color_palette("Blues_d", len(by_los))

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(by_los["los_group"].astype(str), by_los["rate_pct"],
                  color=palette, edgecolor="white")
    for bar, val in zip(bars, by_los["rate_pct"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                f"{val:.1f}%", ha="center", fontsize=10)

    ax.set_xlabel("Length of Stay", fontsize=11)
    ax.set_ylabel("30-Day Readmission Rate (%)", fontsize=11)
    ax.set_title("Readmission Rate by Length of Stay\n(MIMIC-III Demo)",
                 fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax.set_ylim(0, by_los["rate_pct"].max() + 6)
    fig.tight_layout()
    _save(fig, "chart_los_vs_readmission.png")


def plot_gender_insurance(results):
    """Side-by-side bars: readmission rate by gender and insurance type."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Gender
    by_g = results["by_gender"].dropna(subset=["gender"])
    ax1.bar(by_g["gender"], by_g["rate_pct"],
            color=sns.color_palette("Blues_d", len(by_g)), edgecolor="white")
    for i, (_, row) in enumerate(by_g.iterrows()):
        ax1.text(i, row["rate_pct"] + 0.3, f"{row['rate_pct']:.1f}%",
                 ha="center", fontsize=10)
    ax1.set_title("Readmission Rate by Gender", fontsize=12, fontweight="bold")
    ax1.set_ylabel("30-Day Readmission Rate (%)", fontsize=10)
    ax1.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax1.set_ylim(0, by_g["rate_pct"].max() + 5)

    # Insurance
    by_ins = results["by_insurance"].dropna(subset=["insurance"])
    palette = sns.color_palette("Blues_d", len(by_ins))
    bars = ax2.barh(by_ins["insurance"], by_ins["rate_pct"],
                    color=palette, edgecolor="white")
    for bar, val in zip(bars, by_ins["rate_pct"]):
        ax2.text(bar.get_width() + 0.2,
                 bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", ha="left", fontsize=9)
    ax2.set_title("Readmission Rate by Insurance Type", fontsize=12, fontweight="bold")
    ax2.set_xlabel("30-Day Readmission Rate (%)", fontsize=10)
    ax2.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
    ax2.set_xlim(0, by_ins["rate_pct"].max() + 6)

    fig.suptitle("Demographic Breakdown — MIMIC-III Demo", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "chart_demographics.png")


def plot_trends(results):
    """Run all four chart functions."""
    plot_readmission_by_diagnosis(results)
    plot_readmission_by_age(results)
    plot_los_vs_readmission(results)
    plot_gender_insurance(results)


# ─────────────────────────────────────────────────────────────────────────────
# 4. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main(data_dir=None):
    print("=" * 55)
    print("  Patient 30-Day Readmission Analysis — MIMIC-III Demo")
    print("=" * 55)
    df      = load_data(data_dir)
    results = analyze_readmissions(df)
    plot_trends(results)
    print("\nDone. All charts saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    data_dir = sys.argv[1] if len(sys.argv) > 1 else None
    main(data_dir)
