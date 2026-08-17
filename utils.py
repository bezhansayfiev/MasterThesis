from pathlib import Path

import pandas as pd
import numpy as np
import time

from matplotlib.lines import Line2D
import seaborn as sns
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GroupKFold
from sklearn.preprocessing import StandardScaler


features = ['prot', 'sex', 'age', 'prot.base', 'prot.prev']

path = Path(__file__).resolve().parent.parent / "Datasets" / "CSL"
df = pd.read_csv(path / "csl.csv")

# Train and test splits 
unique_ids = df['id'].unique()
train_ids, test_ids = train_test_split(unique_ids, test_size=0.3, random_state=42)

train_df = df[df['id'].isin(train_ids)].copy()
test_df = df[df['id'].isin(test_ids)].copy()

HORIZON = 2

# Split test cohort into 2 subcohorts for comparisson of updating techniques
lm_train_ids, _ = train_test_split(unique_ids, test_size=0.4, random_state=42)
big_batch_ids, _ = train_test_split(_, test_size=0.5, random_state=42)
lm_test_ids, small_batch_ids = train_test_split(_, test_size=0.25, random_state=42)
big_batch_df = df[df['id'].isin(big_batch_ids)].copy()
small_batch_df = df[df['id'].isin(small_batch_ids)].copy()
lm_test_df = df[df['id'].isin(lm_test_ids)].copy()
lm_train_df = df[df['id'].isin(lm_train_ids)].copy()



def measure_execution(func, *args, **kwargs):
    start = time.perf_counter()
    result = func(*args, **kwargs)
    end = time.perf_counter()

    return result, end - start

def print_numpy_list(input: list):
    for idx, value in enumerate(input):
        print(f"{idx}: {float(value):.2f}")

def calculate_regression_slope(patient_group):
    if len(patient_group) < 2:
        return 0.0  
    
    t = patient_group['lt'].values
    p = patient_group['prot'].values
    
    if np.all(t == t[0]):
        return 0.0
        
    slope = np.polyfit(t, p, 1)[0]
    return slope


def create_superdf_for_landmarking(df: pd.DataFrame) -> pd.DataFrame:

    start_lm = 0
    step_lm = 1
    horizon = HORIZON
    combined_lm_list = []
    max_allowed_time = df['rt'].max() - horizon
    patient_id_for_testing = 2

    landmark_grid = np.arange(start_lm, max_allowed_time + 0.01, step_lm)
    combined_lm_list = []
    min_patients_required=20

    for x_lm in landmark_grid:
        lm_sub = df[(df['lt'] <= x_lm) & (df['rt'] > x_lm)].copy()
        
        if len(lm_sub) < min_patients_required:
            break
        
        if lm_sub['treat'].nunique() < 2:
            break

        # Adding longitudinal trajectories
        time_diff = lm_sub['rt'] - lm_sub['lt']
        time_diff_safe = np.where(time_diff == 0, 1.0, time_diff)
        lm_sub['prot_slope_instant'] = (lm_sub['prot'] - lm_sub['prot.prev']) / time_diff_safe

        active_ids = lm_sub['id'].unique()
        history_up_to_lm = df[(df['id'].isin(active_ids)) & (df['lt'] <= x_lm)]

        trajectories = history_up_to_lm.groupby('id')['prot'].agg(
            prot_mean='mean',
            prot_max='max',
            prot_min='min',
            prot_std='std'
        ).reset_index()

        trajectories['prot_std'] = trajectories['prot_std'].fillna(0.0)
        
        slope_trends = history_up_to_lm.groupby('id').apply(
            calculate_regression_slope, 
            include_groups=False
        ).reset_index(name='prot_slope_trend')

        lm_sub = pd.merge(lm_sub, trajectories, on='id', how='left')
        lm_sub = pd.merge(lm_sub, slope_trends, on='id', how='left')

        # Adding landmark related values
        lm_sub['landmark_time'] = x_lm
        lm_sub['time_to_event'] = lm_sub['eventT'] - x_lm
        lm_sub['observed_time'] = np.minimum(lm_sub['time_to_event'], horizon)
        lm_sub['observed_status'] = np.where(lm_sub['time_to_event'] <= horizon, lm_sub['dc'], 0)
        
        combined_lm_list.append(lm_sub)

    return pd.concat(combined_lm_list, ignore_index=True)


def prepare_survival_target(status, time):
    return np.array(
        list(zip(status.astype(bool), time)), 
        dtype=[('Status', '?'), ('Time', '<f8')]
    )




def summarize_dataset(df: pd.DataFrame):
    stats = {}

    # ----------------------------
    # Cohort
    # ----------------------------
    n_patients = df["id"].nunique()
    n_obs = len(df)

    visits = df.groupby("id").size()

    stats["Patients"] = n_patients
    stats["Observations"] = n_obs
    stats["Mean visits/patient"] = visits.mean()
    stats["Median visits/patient"] = visits.median()
    stats["Min visits/patient"] = visits.min()
    stats["Max visits/patient"] = visits.max()

    # ----------------------------
    # Survival outcome
    # ----------------------------
    patient_df = (
        df.sort_values("time")
          .groupby("id")
          .last()
          .reset_index()
    )

    deaths = patient_df["dc"].sum()
    censored = len(patient_df) - deaths

    stats["Deaths"] = deaths
    stats["Censored"] = censored
    stats["Event rate (%)"] = 100 * deaths / len(patient_df)

    stats["Median event time"] = patient_df["eventT"].median()
    stats["Mean event time"] = patient_df["eventT"].mean()
    stats["Max follow-up"] = patient_df["eventT"].max()

    # ----------------------------
    # Continuous variables
    # ----------------------------
    continuous = [
        "age",
        "prot",
        "prot.base",
        "prot.prev"
    ]

    cont_stats = []

    for col in continuous:
        cont_stats.append({
            "Variable": col,
            "Mean": df[col].mean(),
            "Std": df[col].std(),
            "Median": df[col].median(),
            "IQR": df[col].quantile(0.75) - df[col].quantile(0.25),
            "Min": df[col].min(),
            "Max": df[col].max()
        })

    cont_stats = pd.DataFrame(cont_stats)

    # ----------------------------
    # Treatment
    # ----------------------------
    treatment = (
        patient_df["treat"]
        .value_counts()
        .rename(index={
            0: "Prednisone",
            1: "Placebo"
        })
    )

    treatment_percent = (
        treatment / treatment.sum() * 100
    ).round(2)

    treatment_table = pd.DataFrame({
        "Count": treatment,
        "Percent": treatment_percent
    })

    # ----------------------------
    # Sex
    # ----------------------------
    sex = (
        patient_df["sex"]
        .value_counts()
        .rename(index={
            0: "Female",
            1: "Male"
        })
    )

    sex_percent = (
        sex / sex.sum() * 100
    ).round(2)

    sex_table = pd.DataFrame({
        "Count": sex,
        "Percent": sex_percent
    })

    # ----------------------------
    # Missing values
    # ----------------------------
    missing = pd.DataFrame({
        "Missing": df.isna().sum(),
        "Percent": (100 * df.isna().mean()).round(2)
    })

    return {
        "Overall statistics": stats,
        "Continuous variables": cont_stats,
        "Treatment distribution": treatment_table,
        "Sex distribution": sex_table,
        # "Missing values": missing
    }


def plot_kmf(df: pd.DataFrame,
             time_column_name: str,
             event_column_name: str
             ):
    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=df[time_column_name],
        event_observed=df[event_column_name]
    )

    median_survival = kmf.median_survival_time_
    print(f"Median survival time: {median_survival}")
    
    fig, ax = plt.subplots(figsize=(8,6))
    kmf.plot_survival_function(ax=ax)
    add_at_risk_counts(kmf, ax=ax)
    plt.xlabel("Time")
    plt.ylabel("Survival probability")
    plt.title("Kaplan-Meier Survival Curve")
    plt.tight_layout()
    plt.show()

    return kmf

def plot_multiple_kmfs(df: pd.DataFrame,
             time_column_name: str,
             event_column_name: str
             ):
    kmf_df_0 = df[df["treat"]==0]
    kmf_df_1 = df[df["treat"]==1]

    kmf_0 = KaplanMeierFitter()
    kmf_0.fit(
        durations=kmf_df_0[time_column_name],
        event_observed=kmf_df_0[event_column_name],
        label="Treatment Group",
    )

    kmf_1 = KaplanMeierFitter()
    kmf_1.fit(
        durations=kmf_df_1[time_column_name],
        event_observed=kmf_df_1[event_column_name],
        label="Control Group",
    )

    fig, ax = plt.subplots(figsize=(10, 9), dpi=100)
    kmf_0.plot_survival_function(ax=ax, color="teal", linewidth=3, ci_show=False)
    kmf_1.plot_survival_function(ax=ax, color="crimson", linewidth=3, ci_show=False)
    plt.xlim(0, 10)
    
    add_at_risk_counts(kmf_0, kmf_1, ax=ax)

    custom_handles = [
        Line2D([0], [0], color='teal', linestyle='-', linewidth=2),     
        Line2D([0], [0], color='crimson', linestyle='-', linewidth=2)  
    ]
    ax.legend(
        handles=custom_handles,
        labels=["Treatment Group", "Control Group"], 
        loc="upper right",          
        fontsize=10,              
        frameon=True,               
        facecolor="white",          
        edgecolor="gray",          
    )

    ax.grid(
        visible=True, 
        which='major', 
        axis='both',      
        linestyle='--',  
        color='lightgray', 
        alpha=0.6        
    )

    ax.set_xlabel("Time", fontsize=11, fontweight="semibold", labelpad=10)
    ax.set_ylabel(
        "Survival probability", fontsize=11, fontweight="semibold", labelpad=10
    )
    ax.set_title(
        "Kaplan-Meier Survival Curve", fontsize=14, fontweight="bold", pad=15
    )

    # plt.xlabel("Time")
    # plt.ylabel("Survival probability")
    # plt.title("Kaplan-Meier Survival Curve")
    plt.tight_layout()
    plt.show()

    return

if __name__ == "__main__":
    # df = pd.concat([lm_train_df, big_batch_df], axis=0).reset_index(drop=True)
    # df = df.drop_duplicates()
    # stats = summarize_dataset(df)
    # for item in stats.values():
    #     print(item, "\n")

    stats = summarize_dataset(lm_test_df)
    for item in stats.values():
        print(item, "\n")