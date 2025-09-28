import pandas as pd
from data.feature_loader import FeatureLoader
from experiment.experiment_cache import MetricCacheManager, ProbabilitiesCacheManager, PredictionsCacheManager
from experiment.ablation_experiment import AblationExperiment
import os

def features(text_type):
    csv_name_list = ['binary_death', 'three_bad', 'three_death', 'four_good', 'five']
    feature_dir = 'features'
    feature_loader = FeatureLoader(feature_dir)
    cache_dir = f'res/{text_type}/features_ensemble_cache'
    os.makedirs(cache_dir, exist_ok=True)
    metric_cache_manager = MetricCacheManager(cache_dir=cache_dir)
    prob_cache_manager = ProbabilitiesCacheManager(cache_dir=cache_dir)
    pred_cache_manager = PredictionsCacheManager(cache_dir=cache_dir)
    models_to_test = ["XGBoost", "RandomForest", "KNN", "LogisticRegression", "DecisionTree", "CNN"]

    for csv_name in csv_name_list:
        clinical_df = pd.read_csv(f'process_data/clinical_{csv_name}.csv', index_col='病人ID')
        rule_df = pd.read_csv(f'process_data/emr_rule_{csv_name}.csv', index_col='病人ID')
        y = clinical_df['标签']
        clinical_data = clinical_df.drop(columns=['标签'])
        rule_data = rule_df.drop(columns=['标签'])
        patient_ids = clinical_df.index.tolist()

        results_all = []

        for model_name in models_to_test:
            print(f"Testing model {model_name} on {csv_name}...")
            ablation_experiment = AblationExperiment(feature_loader, metric_cache_manager, pred_cache_manager, prob_cache_manager)
            results = ablation_experiment.run_ablation(csv_name, model_name, patient_ids, clinical_data, rule_data, y, text_type)
            for case_k, case_metric in results.items():
                row = {
                    "Model": model_name,
                    "Feature Combination": case_k
                }
                row.update(case_metric)
                results_all.append(row)
        results_df = pd.DataFrame(results_all)
        results_df.to_csv(f"results/{text_type}/{csv_name}_features_ensemble.csv", index=False)


if __name__ == "__main__":
    features("medical")
    features("base")
    features("fastText")
