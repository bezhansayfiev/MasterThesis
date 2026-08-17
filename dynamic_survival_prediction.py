from models.models import CoxModel, CoxTimeVaryingModel, RSFModel
from models.t_learner import LandmarkingModel
from utils import train_df, test_df, features, print_numpy_list

if __name__ == "__main__":
    # Prediction horizon can be changed only in utils.py

    print("T-learner with RSF:")
    lm = LandmarkingModel(model_type="rsf")
    lm.train(df=train_df)
    c_indexes = lm.get_c_indexes(test_df=test_df)
    print_numpy_list(c_indexes)

    print("T-learner with Cox PH:")
    lm = LandmarkingModel(model_type="cox")
    lm.train(df=train_df)
    c_indexes = lm.get_c_indexes(test_df=test_df)
    print_numpy_list(c_indexes)

    print("Cox PH::")
    cox = CoxModel()
    cox.train_model(convert_df_to_baseline=True, train_df=train_df)
    cox.test_model(test_df=test_df)
    cox.get_treatment_effect()
    cox.calculate_brier_score(train_df, test_df)
    cox.calculate_dynamic_auc(train_df, test_df)
    print(cox.calculate_c_index(train_df, test_df))

    print("Time varying Cox:")
    coxtime = CoxTimeVaryingModel()
    coxtime.train_model(train_df=train_df)
    coxtime.test_model(train_df, test_df)
    coxtime.calculate_dynamic_auc(train_df, test_df)
    coxtime.calculate_integrated_brier_score(train_df, test_df)

    print("RSF:")
    rsf = RSFModel(features=features+["treat"])
    rsf.train_model(train_df=train_df)
    rsf.test_model(train_df, test_df)
    rsf.get_average_treatment_effect(test_df=test_df)
    rsf.calculate_brier_score(train_df, test_df)
    rsf.calculate_dynamic_auc(train_df, test_df)






    # msm = MSM()
    # msm.train_model(train_df)
    # msm.get_average_treatment_effect(test_df)
    # msm.bootstrap_ate(train_df)

