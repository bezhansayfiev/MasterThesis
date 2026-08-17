# CSL Liver Cirrhosis Dataset Description

This dataset originates from a randomized clinical trial comparing prednisone vs. placebo in 446 patients with liver cirrhosis (Schlichting et al., 1983).

| Variable | Type | Description |
| :--- | :--- | :--- |
| `id` | Integer | Unique subject identifier |
| `lt` | Float | Left truncation time (start of measurement interval in years) |
| `rt` | Float | Right truncation time (stop of measurement interval in years) |
| `time` | Float | Measurement time from study enrollment (years) |
| `prot` | Float | Time-varying prothrombin index level at current observation |
| `prot.prev` | Float | Lagged prothrombin index captured at prior observation |
| `prot.base` | Float | Baseline prothrombin index measured at study entry |
| `age` | Float | Patient age at inclusion, centered around 60 years |
| `sex` | Binary | Gender indicator (`0` = Female, `1` = Male) |
| `treat` | Binary | Treatment group (`0` = Active Prednisone, `1` = Placebo) |
| `dc` | Binary | Event indicator (`0` = Right-censored, `1` = Death) |
| `eventT` | Float | Total follow-up time from entry to death or administrative censoring |