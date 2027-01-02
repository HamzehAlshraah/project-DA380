"""Team 3 what-if app.  Run from the project root:  streamlit run app/app.py"""
import json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m3_model import HOURS, WAGE, Inputs, Scenario, simulate, day_kpis

SUMMARY = json.loads((ROOT / "results" / "m3_summary.json").read_text())
BEST = SUMMARY["best_plan"]
BASE = Scenario(overhead=SUMMARY["calibration"]["overhead_min"])
LABELS = [f"{7 + h:02d}:00" for h in range(HOURS)]
PLANS = {"Recommended plan": (BEST["registration"], BEST["triage"], BEST["provider"]),
         "Current staffing (assumed)": (BASE.registration, BASE.triage, BASE.provider)}


@st.cache_resource
def load_inputs():
    return Inputs()


@st.cache_data(show_spinner="Simulating...")
def evaluate(reg, tri, prov, demand, days):
    inp = load_inputs()
    sc = replace(BASE, registration=reg, triage=tri, provider=prov, demand=demand)
    kpis = pd.DataFrame([day_kpis(inp, sc, d) for d in range(50000, 50000 + days)])
    pat = pd.DataFrame([r for d in range(50000, 50000 + days) for r in simulate(inp, sc, d)[0]])
    pat["hour"] = (pat.arrival // 60).astype(int)
    wait = pat.wait_registration + pat.wait_triage + pat.wait_provider
    left = pat.balked | pat.reneged
    by_hour = pd.DataFrame({"hour": pat.hour, "ok": 100 * (~left & (wait < 5)), "wait": wait.where(~left)})
    return kpis, by_hour.groupby("hour")[["ok", "wait"]].mean()


st.set_page_config(page_title="Team 3 - staffing what-if", layout="wide")
st.title("Outpatient staffing what-if")
st.caption("Simulation with calibrated and assumed inputs. Use it to compare plans, not to predict a particular day.")

choice = st.sidebar.selectbox("Start from", list(PLANS))
demand = st.sidebar.slider("Demand (% of observed)", 80, 160, 100, 5) / 100
days = st.sidebar.select_slider("Simulated days", [50, 100, 200, 400], 100)
st.sidebar.caption("Assumed wages (USD/hour): " + ", ".join(f"{k} {v:g}" for k, v in WAGE.items()))

st.subheader("Staff on duty per hour")
start = pd.DataFrame(list(PLANS[choice]), index=["Registration", "Triage", "Providers"], columns=LABELS)
plan = st.data_editor(start, key=f"plan_{choice}",
                      column_config={c: st.column_config.NumberColumn(min_value=1, max_value=20, step=1, required=True) for c in LABELS})
reg, tri, prov = (tuple(int(v) for v in plan.loc[r]) for r in plan.index)
kpis, by_hour = evaluate(reg, tri, prov, demand, days)


def mean_ci(col):
    x = kpis[col].dropna()
    return x.mean(), 1.96 * x.std() / np.sqrt(len(x))


pct, half = mean_ci("pct_within_5")
a, b, c, d = st.columns(4)
a.metric("Waiting under 5 min", f"{pct:.1f}%", help="Share of all arrivals; leavers count as not meeting it")
a.caption(f"95% CI ± {half:.1f}")
b.metric("Mean total wait", f"{mean_ci('mean_total_wait')[0]:.1f} min")
c.metric("Cost per day", f"${mean_ci('total_cost')[0]:.0f}")
d.metric("Leave without service", f"{mean_ci('pct_balked')[0] + mean_ci('pct_reneged')[0]:.1f}%")
if pct - half >= 80:
    st.success("Meets the 80% target on the average day.")
elif pct + half >= 80:
    st.warning("Borderline: the confidence interval includes 80%.")
else:
    st.error("Does not meet the 80% target.")
st.write(f"Share of simulated days below 80%: **{100 * (kpis.pct_within_5 < 80).mean():.0f}%**")

by_hour.index = [LABELS[h] if h < HOURS else "18:00+" for h in by_hour.index]
left, right = st.columns(2)
left.subheader("Under 5 min, by arrival hour (%)")
left.bar_chart(by_hour["ok"])
right.subheader("Mean wait, by arrival hour (min)")
right.bar_chart(by_hour["wait"])
