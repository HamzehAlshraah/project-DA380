"""DA380 Team 3 - M3 multi-stage hospital model (SimPy).

Flow: arrival -> registration -> triage -> provider -> tests (70.2%) -> discharge.
Every random input of a day is drawn beforehand from its own stream, so two
staffing plans see exactly the same patients (common random numbers) and a day
can be mirrored (antithetic variates). Values marked ASSUMPTION are not in the data.
"""
from pathlib import Path
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
import simpy

ROOT = Path(__file__).resolve().parents[1]
SEED = 380
HOURS = 11                      # 07:00-18:00
HORIZON = HOURS * 60
STAGES = ("registration", "triage", "provider")
WAGE = {"registration": 4.0, "triage": 4.0, "provider": 6.0}   # ASSUMPTION, USD/hour
QUICK_REASONS = ("Vaccination", "Prescription renewal")


class Inputs:
    """Input models estimated from the dataset."""

    def __init__(self, path=ROOT / "data" / "Hospital_Wait_Time_Cleaned.csv"):
        d = pd.read_csv(path)
        fmt = "%d-%m-%Y %H:%M"
        t = {c: pd.to_datetime(d[c], format=fmt) for c in
             ["ActualArrivalTime", "ProviderStartTime", "ProviderEndTime",
              "TestsCompleteTime", "DischargeTime"]}
        d["date"] = t["ActualArrivalTime"].dt.date
        d["minute"] = t["ActualArrivalTime"].dt.hour * 60 + t["ActualArrivalTime"].dt.minute - 7 * 60
        d["consult"] = (t["ProviderEndTime"] - t["ProviderStartTime"]).dt.total_seconds() / 60
        d["tests"] = (t["TestsCompleteTime"] - t["ProviderEndTime"]).dt.total_seconds() / 60
        d["discharge"] = (t["DischargeTime"] - t["TestsCompleteTime"]).dt.total_seconds() / 60
        d["urgent"] = d["TriageCategory"].isin(["Urgent", "Emergency", "Immediate"])
        d["quick"] = d["ReasonForVisit"].isin(QUICK_REASONS) & ~d["urgent"]
        self.data = d
        n_days = d["date"].nunique()
        counts = np.bincount((d["minute"] // 15).astype(int), minlength=HOURS * 4)[:HOURS * 4]
        self.rate = counts / n_days / 15.0                        # arrivals per minute
        self.p_urgent = float(d["urgent"].mean())
        self.p_quick = float(d.loc[~d["urgent"], "quick"].mean())
        self.p_tests = float(d["TestsOrdered"].notna().mean())
        self.consult = {k: np.sort(d.loc[d["urgent"] == k, "consult"].to_numpy()) for k in (False, True)}
        self.tests = np.sort(d.loc[d["TestsOrdered"].notna(), "tests"].clip(lower=0).to_numpy())
        self.discharge = np.sort(d["discharge"].clip(lower=0).to_numpy())


@dataclass(frozen=True)
class Scenario:
    registration: tuple = (2,) * HOURS     # rostered staff per hour
    triage: tuple = (9,) * HOURS
    provider: tuple = (5,) * HOURS
    overhead: float = 40.0                 # provider minutes per patient after the visit (CALIBRATED)
    demand: float = 1.0
    express: bool = False                  # one provider reserved for quick visits
    breaks: bool = True                    # 30-min break cover missing, 11:00-15:00
    balking: bool = True
    reneging: bool = True
    patience_mean: float = 720.0           # ASSUMPTION: routine patients, exponential
    balk_queue: int = 10                   # ASSUMPTION: routine balk probability ramps from this queue length
    failures: bool = True
    mtbf: float = 1320.0                   # ASSUMPTION: registration system fails once per 2 days
    repair_mean: float = 20.0              # ASSUMPTION
    urgent_share: float = None             # None = observed share

    def staff_cost(self):
        return sum(WAGE[s] * sum(getattr(self, s)) for s in STAGES)


def draw_day(inp, day, demand=1.0, antithetic=False, urgent_share=None, seed=SEED):
    """All random inputs of one day. Arrivals: non-stationary Poisson by thinning."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, day]).spawn(13)]
    flip = (lambda u: 1.0 - u) if antithetic else (lambda u: u)
    lam = inp.rate * demand
    lmax = lam.max()
    # enough candidate points for the whole day
    if lmax <= 0:
        lam, lmax = np.ones_like(lam), 1.0
        lam = lam * 0.0
    n = int(lmax * HORIZON + 10 * np.sqrt(lmax * HORIZON) + 20)
    U = [np.clip(flip(g.random(n)), 1e-12, 1 - 1e-12) for g in streams]
    times = np.cumsum(-np.log(U[0]) / lmax)
    keep = (times < HORIZON)
    keep[keep] = U[1][keep] <= lam[(times[keep] // 15).astype(int)] / lmax
    idx = np.flatnonzero(keep)
    q = lambda arr, u: arr[np.minimum((u * len(arr)).astype(int), len(arr) - 1)]
    urgent = U[2][idx] < (inp.p_urgent if urgent_share is None else urgent_share)
    consult = np.where(urgent, q(inp.consult[True], U[3][idx]), q(inp.consult[False], U[3][idx]))
    u = U[6][idx]                                   # triangular(1, 2, 3): registration ASSUMPTION
    reg = np.where(u < 0.5, 1 + np.sqrt(2 * u), 3 - np.sqrt(2 * (1 - u)))
    fail_u = np.clip(flip(streams[11].random((20, 2))), 1e-12, 1 - 1e-12)
    return dict(
        arrival=times[idx], urgent=urgent, quick=~urgent & (U[4][idx] < inp.p_quick),
        registration=reg,
        triage=1.988870683 + 4.003621667 * U[5][idx],   # scaled uniform fitted in M2
        consult=consult,
        tests=np.where(U[7][idx] < inp.p_tests, q(inp.tests, U[8][idx]), 0.0),
        discharge=q(inp.discharge, U[9][idx]),
        patience=-np.log(U[10][idx]), balk_u=U[12][idx],
        failures=-np.log(fail_u),
    )


class Pool:
    """Staff pool with time-varying capacity and a priority queue.
    A member who is busy finishes the current patient before leaving."""

    def __init__(self, env, capacity):
        self.env, self.capacity, self.busy = env, capacity, 0
        self.queue, self.down, self.busy_time, self.seq = [], False, 0.0, 0

    def request(self, priority=1):
        ev = self.env.event()
        self.seq += 1
        self.queue.append((priority, self.seq, ev))
        self.queue.sort(key=lambda x: x[:2])
        self.dispatch()
        return ev

    def cancel(self, ev):
        self.queue = [x for x in self.queue if x[2] is not ev]

    def release(self):
        self.busy -= 1
        self.dispatch()

    def set_capacity(self, c):
        self.capacity = c
        self.dispatch()

    def dispatch(self):
        while self.queue and not self.down and self.busy < self.capacity:
            _, _, ev = self.queue.pop(0)
            self.busy += 1
            ev.succeed()


def capacity_at(sc, stage, minute):
    hour = min(int(minute // 60), HOURS - 1)
    c = getattr(sc, stage)[hour]
    on_break = sc.breaks and 4 <= hour <= 7 and minute < HORIZON and minute % 60 < 30 and c >= 2
    return c - int(on_break)


def simulate(inp, sc, day, antithetic=False, seed=SEED, trace=False, draws=None):
    """Simulate one day (terminating: opens empty, ends when the last patient leaves)."""
    x = draws if draws is not None else draw_day(inp, day, sc.demand, antithetic, sc.urgent_share, seed)
    env = simpy.Environment()
    pools = {s: Pool(env, capacity_at(sc, s, 0)) for s in STAGES}
    if sc.express:
        pools["express"] = Pool(env, 0)
    rows, events = [], []
    last_busy = {s: 0.0 for s in STAGES}

    def set_caps(t):
        for s in STAGES:
            c = capacity_at(sc, s, t)
            if s == "provider" and sc.express:
                e = 1 if c >= 2 else 0
                pools["express"].set_capacity(e)
                c -= e
            pools[s].set_capacity(c)

    def clock():
        set_caps(0)
        for half in range(1, HOURS * 2):
            yield env.timeout(30)
            set_caps(env.now)

    def breakdown():
        for ttf, ttr in x["failures"]:
            yield env.timeout(ttf * sc.mtbf)
            if env.now >= HORIZON:
                return
            pools["registration"].down = True
            yield env.timeout(ttr * sc.repair_mean)
            pools["registration"].down = False
            pools["registration"].dispatch()

    def finish_service(pool, stage, start, duration, after):
        """Release the staff member after the patient work plus any after-visit work."""
        if after:
            yield env.timeout(after)
        pool.busy_time += duration + after
        last_busy[stage] = max(last_busy[stage], env.now)
        pool.release()

    def patient(i):
        yield env.timeout(x["arrival"][i])
        urgent, quick = bool(x["urgent"][i]), bool(x["quick"][i])
        p = dict(id=i + 1, arrival=env.now, urgent=urgent, balked=False, reneged=False,
                 wait_registration=0.0, wait_triage=0.0, wait_provider=0.0, time_in_system=np.nan)
        rows.append(p)
        if sc.balking and not urgent:
            n_q = len(pools["registration"].queue) + len(pools["provider"].queue)
            if x["balk_u"][i] < min(1.0, max(0.0, (n_q - sc.balk_queue) / 10)):
                p["balked"] = True
                return
        patience = x["patience"][i] * sc.patience_mean if (sc.reneging and not urgent) else np.inf
        waited = 0.0
        for stage in STAGES:
            pool = pools["express"] if (stage == "provider" and sc.express and quick
                                        and pools["express"].capacity > 0) else pools[stage]
            t0 = env.now
            ev = pool.request(priority=0 if urgent else 1)
            if np.isfinite(patience):
                yield ev | env.timeout(max(0.0, patience - waited))
                if not ev.triggered:
                    pool.cancel(ev)
                    p["wait_" + stage] = env.now - t0
                    p["reneged"] = True
                    return
            else:
                yield ev
            w = env.now - t0
            waited += w
            p["wait_" + stage] = w
            dur = x["consult" if stage == "provider" else stage][i]
            start = env.now
            yield env.timeout(dur)
            env.process(finish_service(pool, stage, start, dur, sc.overhead if stage == "provider" else 0.0))
            if trace and i < 10:
                events.append(dict(patient=i + 1, stage=stage, queue_enter=t0, service_start=start,
                                   service_end=env.now, wait=w, service=dur, urgent=urgent))
        yield env.timeout(x["tests"][i] + x["discharge"][i])
        p["time_in_system"] = env.now - p["arrival"]

    env.process(clock())
    if sc.failures:
        env.process(breakdown())
    for i in range(len(x["arrival"])):
        env.process(patient(i))
    env.run()
    return rows, pools, last_busy, events


def day_kpis(inp, sc, day, antithetic=False, seed=SEED):
    x = draw_day(inp, day, sc.demand, antithetic, sc.urgent_share, seed)
    rows, pools, last_busy, _ = simulate(inp, sc, day, antithetic, seed, draws=x)
    n = len(rows)
    nan = float("nan")
    wr = np.array([r["wait_registration"] for r in rows])
    wt = np.array([r["wait_triage"] for r in rows])
    wp = np.array([r["wait_provider"] for r in rows])
    total = wr + wt + wp
    left = np.array([r["balked"] or r["reneged"] for r in rows], dtype=bool)
    urg = np.array([r["urgent"] for r in rows], dtype=bool)
    served = ~left
    m = lambda a, k: float(a[k].mean()) if k.any() else nan
    overtime = sum(max(0.0, last_busy[s] - HORIZON) / 60 * getattr(sc, s)[-1] * WAGE[s] for s in STAGES)
    out = dict(
        day=day, arrivals=n, served=int(served.sum()),
        mean_total_wait=m(total, served), mean_wait_registration=m(wr, served),
        mean_wait_triage=m(wt, served), mean_wait_provider=m(wp, served),
        mean_wait_urgent=m(total, served & urg), mean_wait_routine=m(total, served & ~urg),
        # a patient who leaves counts as NOT meeting the target
        pct_within_5=100 * float(((total < 5) & served).sum()) / n if n else nan,
        pct_balked=100 * float(np.mean([r["balked"] for r in rows])) if n else nan,
        pct_reneged=100 * float(np.mean([r["reneged"] for r in rows])) if n else nan,
        time_in_system=float(np.nanmean([r["time_in_system"] for r in rows])) if served.any() else nan,
        offered_consult=float(x["consult"].sum()),
        staff_cost=sc.staff_cost(), overtime_cost=overtime, total_cost=sc.staff_cost() + overtime,
    )
    for s in STAGES:
        busy = pools[s].busy_time + (pools["express"].busy_time if s == "provider" and sc.express else 0)
        out["util_" + s] = 100 * busy / (sum(getattr(sc, s)) * 60)
    return out


def run(inp, sc, days, antithetic=False, seed=SEED):
    return pd.DataFrame([day_kpis(inp, sc, d, antithetic, seed) for d in days])
