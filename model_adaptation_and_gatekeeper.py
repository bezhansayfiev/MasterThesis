from models.t_learner import LandmarkingModel
from gatekeeper import DataUpdateGatekeeper
from utils import train_df, test_df, features, lm_test_df, lm_train_df, big_batch_df, small_batch_df, measure_execution
import numpy as np
import pandas as pd

if __name__ == "__main__":

    # Compare landmarking with retraining
    for model_type in ["cox", "rsf"]:
        fixed_lm = LandmarkingModel(model_type=model_type)
        _, train_time = measure_execution(
            fixed_lm.train,
            df=lm_train_df
        )
        c_indexes, prediction_time = measure_execution(
            fixed_lm.get_c_indexes,
            test_df=lm_test_df
        )
        print(f"Initial training time: {train_time:.4f}s")
        print(f"Prediction time: {prediction_time:.4f}s")
        # fixed_lm.print_summary(test_df=test_df)

        results = []

        for name, batch in [
            ("5%", small_batch_df),
            ("20%", big_batch_df)
        ]:

            model = LandmarkingModel(model_type=model_type)

            # Train initial model
            _, initial_train_time = measure_execution(
                model.train,
                df=lm_train_df
            )

            # Retrain with new data
            _, retrain_time = measure_execution(
                model.train,
                df=batch
            )

            # Evaluate
            c_indexes, eval_time = measure_execution(
                model.get_c_indexes,
                test_df=lm_test_df
            )
            ibs = model.calculate_ibs(test_df=lm_test_df)

            results.append({
                "scenario": name,
                "new_subjects": batch["id"].nunique(),
                "initial_training_time": initial_train_time,
                "retraining_time": retrain_time,
                "evaluation_time": eval_time,
                "mean_c_index": np.mean(c_indexes),
                "ibs" : ibs
            })


        # results_df = pd.DataFrame(results)
        # print(results_df)

        for name, batch in [
            ("5%", small_batch_df),
            ("20%", big_batch_df)
        ]:

            model = LandmarkingModel(model_type=model_type)

            # Train initial model
            _, initial_train_time = measure_execution(
                model.train,
                df=lm_train_df
            )

            # Retrain with new data
            _, retrain_time = measure_execution(
                model.recalibrate,
                calibration_df=batch
            )

            # Evaluate
            c_indexes, eval_time = measure_execution(
                model.get_c_indexes,
                test_df=lm_test_df
            )
            ibs = model.calculate_ibs(test_df=lm_test_df)
            results.append({
                "scenario": name,
                "new_subjects": batch["id"].nunique(),
                "initial_training_time": initial_train_time,
                "retraining_time": retrain_time,
                "evaluation_time": eval_time,
                "mean_c_index": np.mean(c_indexes),
                "ibs" : ibs
            })

        results_df = pd.DataFrame(results)
        print(results_df)

    
    # Testing Gatekeeper on different scenarios

    # Introducing concept drift
    concept_drift_df = test_df.copy()
    median_prot = concept_drift_df['prot'].median()
    heavy_patient_mask = concept_drift_df['prot'] < median_prot
    concept_drift_df.loc[~heavy_patient_mask, 'eventT'] = concept_drift_df.loc[~heavy_patient_mask, 'lt'] + (concept_drift_df.loc[~heavy_patient_mask, 'eventT'] - concept_drift_df.loc[~heavy_patient_mask, 'lt']) * 0.15
    concept_drift_df.loc[~heavy_patient_mask, 'dc'] = 1
    concept_drift_df.loc[heavy_patient_mask, 'eventT'] = concept_drift_df.loc[heavy_patient_mask, 'eventT'] * 2.5
    concept_drift_df.loc[heavy_patient_mask, 'dc'] = 0
    concept_drift_df['rt'] = np.minimum(concept_drift_df['rt'], concept_drift_df['eventT'])

    # Introducing covariate drift on numerical data
    covariate_drift_df = test_df.copy()
    covariate_drift_df["prot.base"] = covariate_drift_df["prot.base"] * 1.10

    # Introducing covarite drift on categorical data
    proportion_female = 0.7
    rng = np.random.default_rng(42)
    cat_covariate_drift_df = test_df.copy()
    patient_ids = cat_covariate_drift_df["id"].unique()
    n_patients = len(patient_ids)
    n_female = round(proportion_female * n_patients)
    female_ids = rng.choice(patient_ids, size=n_female,replace=False)
    cat_covariate_drift_df["sex"] = 1
    cat_covariate_drift_df.loc[cat_covariate_drift_df["id"].isin(female_ids), "sex"] = 0

    # Introducing outliers
    outliers_df = test_df.copy()
    outliers_df["prot"] = outliers_df["prot"]*2

    gatekeeper = DataUpdateGatekeeper(train_df)
    landmarking_model = LandmarkingModel()
    landmarking_model.train(df=train_df)
    print(gatekeeper.check_concept_drift(new_df=test_df, trained_model=landmarking_model))
    decision= gatekeeper.validate_new_batch(test_df, trained_model=landmarking_model)
    print(f"\n[Test df decision]: {decision}")

    print("\n\nConcept drift detection:")
    landmarking_model = LandmarkingModel()
    landmarking_model.train(df=train_df)
    print(gatekeeper.check_concept_drift(new_df=concept_drift_df, trained_model=landmarking_model))
    decision= gatekeeper.validate_new_batch(concept_drift_df, trained_model=landmarking_model)
    print(f"\n[Concept drift decision]: {decision}")


    print("\n\nCovariate drift detection:")
    landmarking_model = LandmarkingModel()
    landmarking_model.train(df=train_df)
    print(gatekeeper.check_concept_drift(new_df=covariate_drift_df, trained_model=landmarking_model))
    decision= gatekeeper.validate_new_batch(covariate_drift_df, trained_model=landmarking_model)
    print(f"\n[Covariate drift decision]: {decision}")

    print("\n\nCovariate drift detection on categorical changes:")
    landmarking_model = LandmarkingModel()
    landmarking_model.train(df=train_df)
    print(gatekeeper.check_concept_drift(new_df=cat_covariate_drift_df, trained_model=landmarking_model))
    decision= gatekeeper.validate_new_batch(cat_covariate_drift_df, trained_model=landmarking_model)
    print(f"\n[Covariate drift on categorical changes decision]: {decision}")

    print("\n\nOutliers detection:")
    landmarking_model = LandmarkingModel()
    landmarking_model.train(df=train_df)
    print(gatekeeper.check_concept_drift(new_df=outliers_df, trained_model=landmarking_model))
    decision= gatekeeper.validate_new_batch(outliers_df, trained_model=landmarking_model)
    print(f"\n[Outliers decision]: {decision}")
