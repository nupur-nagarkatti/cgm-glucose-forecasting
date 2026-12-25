"""Generate continuous glucose monitoring (CGM) data for virtual type 1 diabetes patients.

Uses the open-source simglucose implementation of the UVA/Padova T1D simulator
(the simulator accepted by the FDA as a substitute for preclinical animal trials).
Each virtual patient gets random daily meals, a basal-bolus insulin controller,
and a noisy Dexcom-like CGM sensor sampling every 3 minutes.

Run:  python src/simulate.py        (about 5 minutes; output: data/cgm.csv)
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

from simglucose.actuator.pump import InsulinPump
from simglucose.controller.basal_bolus_ctrller import BBController
from simglucose.patient.t1dpatient import T1DPatient
from simglucose.sensor.cgm import CGMSensor
from simglucose.simulation.env import T1DSimEnv
from simglucose.simulation.scenario_gen import RandomScenario
from simglucose.simulation.sim_engine import SimObj, sim

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "cgm.csv"
PATIENTS = [f"adult#{i:03d}" for i in range(1, 11)]
DAYS = 7


def simulate_patient(name: str, seed: int) -> pd.DataFrame:
    start = datetime(2027, 1, 1)
    env = T1DSimEnv(
        T1DPatient.withName(name),
        CGMSensor.withName("Dexcom", seed=seed),
        InsulinPump.withName("Insulet"),
        RandomScenario(start_time=start, seed=seed),
    )
    tmp = ROOT / "data" / "_sim_tmp"
    df = sim(SimObj(env, BBController(), timedelta(days=DAYS), animate=False, path=str(tmp)))
    df = df.reset_index()[["Time", "BG", "CGM", "CHO", "insulin"]]
    df.insert(0, "patient", name)
    return df


def main():
    OUT.parent.mkdir(exist_ok=True)
    frames = [simulate_patient(p, seed=i + 1) for i, p in enumerate(PATIENTS)]
    pd.concat(frames).to_csv(OUT, index=False)
    print(f"Saved {sum(len(f) for f in frames)} readings for {len(PATIENTS)} patients to {OUT}")


if __name__ == "__main__":
    main()
