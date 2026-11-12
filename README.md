# ANT Fleet Risk Analytics (Q5)

Predictive and behavioural analysis of truck-fleet telematics data. Geolocation
events were joined to truck and driver tables in Hive, and per-driver risk
factors were computed in Pig. These Python scripts take those exports and:

1. Explore which factors relate to abnormal driving events.
2. Test whether speed, location, truck age, and driver attributes can predict
   abnormal events for drivers the model has never seen.
3. Cluster drivers into behavioural profiles (Safe / Moderate / Aggressive).

## Data

The raw `.tsv` exports are **not tracked in git** (see `.gitignore`). Place
them in the project root before running:

| File | Source | Contents |
|------|--------|----------|
| `events_features.tsv` | Hive join | One row per telematics reading: `driverid`, `truckid`, `event`, `velocity`, `idling_ind`, `city`, `state`, `latitude`, `longitude`, `model`, `manufacture_year`, `certified_date`, `wage_plan` |
| `riskfactor.tsv` | Pig | One row per driver: `driverid`, `events`, `totmiles`, `riskfactor` |

## Setup

```bash
pip install pandas matplotlib seaborn scikit-learn
```

## Pipeline

Run the scripts in order from the project root:

```bash
python q5_01_explore.py
python q5_02_classifier.py
python q5_03_clusters.py
```

### Step 1: Explore (`q5_01_explore.py`)
- Builds the target `abnormal` (any event other than `normal`, about 1.1% of readings).
- Adds features `truck_age` and `driver_tenure_yrs` (measured from 2013-06-30, where the data ends).
- Prints abnormal rates by state, truck model, age, wage plan, and idling.
- **Outputs:** `q5_velocity_by_class.png`, `q5_model_data.csv`

### Step 2: Classify (`q5_02_classifier.py`)
- Compares Logistic Regression and Random Forest, both class-weighted for the imbalance.
- Uses **GroupKFold by driver** so no driver appears in both train and test.
- Excludes `event_ind` (it is the label) and truck make (acts as a driver proxy).
- Reports ROC-AUC and PR-AUC instead of accuracy, because predicting "normal" for every reading already scores about 98.9%.
- Checks the model's driver ranking against the Pig risk factor (Spearman correlation, top-7 hits).
- **Outputs:** `q5_roc_pr.png`, `q5_lr_coefficients.png`, `q5_driver_scores.csv`

### Step 3: Cluster (`q5_03_clusters.py`)
- Step 2 found that driver attributes barely rank drivers by risk (Spearman ≈ 0.05), so this step groups drivers by how they drive instead.
- Per-driver features: abnormal events per million miles by type, mean velocity, % of readings over 60 mph, idle share.
- Standardises the features, runs K-Means, and reports silhouette scores for k = 2..6. Uses k = 3, with clusters named by mean risk factor.
- **Outputs:** `q5_driver_clusters.png`, `q5_driver_clusters.csv` (can be imported into Power BI), `q5_03_output.txt`

## Key results (clustering)

| Profile | Drivers | Mean risk factor | Mean events |
|---------|---------|------------------|-------------|
| Safe | 12 | 3.24 | 1.75 |
| Moderate | 8 | 3.68 | 2.00 |
| Aggressive | 5 (A39, A50, A73, A88, A97) | 20.08 | 10.80 |

The Aggressive group stands out on unsafe following distance, unsafe tail
distance, and overspeed rates. Average speed is about the same across all
three groups, so frequent risky events separate these drivers, not driving
faster on average.

## Project structure

```
q5_01_explore.py         Step 1: load, feature engineering, EDA
q5_02_classifier.py      Step 2: abnormal-event classifiers
q5_03_clusters.py        Step 3: driver behaviour clustering
q5_*.png                 Charts for the presentation
q5_*.csv                 Intermediate data and results
q5_03_output.txt         Console output from Step 3
```
