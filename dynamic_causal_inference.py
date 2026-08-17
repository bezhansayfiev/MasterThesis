from models.models import MSM
from models.t_learner import LandmarkingModel
from utils import train_df, test_df, features

if __name__ == "__main__":
    # Prediction horizon can be changed in utils.py (HORIZON)
    msm = MSM()
    msm.train_model(train_df)
    msm.get_average_treatment_effect(test_df)
    msm.bootstrap_ate(train_df)

    for model_type in ["cox", "rsf"]:
        lm = LandmarkingModel(model_type=model_type)
        lm.train(df=train_df)
        corr = lm.get_ite_biomarker_correlations(test_df, landmarks=[0, 3, 5], biomarker_col="prot")
        print(corr)
        lm.plot_ite_vs_biomarker(test_df, landmark_time=0, biomarker_col="prot")
        lm.plot_ite_vs_biomarker(test_df, landmark_time=3, biomarker_col="prot")
        lm.plot_ite_vs_biomarker(test_df, landmark_time=5, biomarker_col="prot")
        summary = lm.plot_ite_trajectory(test_df, show_spread="iqr") # ATE

