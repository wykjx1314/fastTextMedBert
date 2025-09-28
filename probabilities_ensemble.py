import pandas as pd
from data.feature_loader import FeatureLoader
from experiment.experiment_cache import MetricCacheManager, ProbabilitiesCacheManager
from experiment.train_eval import precompute
import os
from config.constant import Config
import numpy as np
from experiment.train_eval import compute_metrics

def probabilities(text_type):
    csv_name_list = ['binary_death', 'three_bad', 'three_death', 'four_good', 'five']
    feature_dir = 'features'
    feature_loader = FeatureLoader(feature_dir)
    cache_dir = f'res/{text_type}/probabilities_ensemble_cache'
    os.makedirs(cache_dir, exist_ok=True)
    metric_cache_manager = MetricCacheManager(cache_dir=cache_dir)
    prob_cache_manager = ProbabilitiesCacheManager(cache_dir=cache_dir)
    models_to_test = ["XGBoost", "RandomForest", "KNN", "LogisticRegression", "DecisionTree", "MLP"]
    for csv_name in csv_name_list:
        clinical_df = pd.read_csv(f'process_data/clinical_{csv_name}.csv', index_col='病人ID')
        rule_df = pd.read_csv(f'process_data/emr_rule_{csv_name}.csv', index_col='病人ID')
        y = clinical_df['标签']
        clinical_data = clinical_df.drop(columns=['标签'])
        rule_data = rule_df.drop(columns=['标签'])
        patient_ids = clinical_df.index.tolist()
        results_all = []

        for model_name in models_to_test:
            probabilities = precompute(feature_loader, patient_ids, clinical_data, rule_data, y,
                                 csv_name, model_name, "pro", text_type)
            results = {}
            for i, combo in enumerate(Config.FEATURE_COMBINATIONS, 1):
                case_key = f"Case {i}"
                cached_metrics = None
                if metric_cache_manager is not None:
                    cached_metrics = metric_cache_manager.load_metrics(csv_name, model_name, combo)
                if cached_metrics is not None:
                    results[case_key] = cached_metrics
                    continue
                avg_probabilities = np.mean(
                    [probabilities[feature_name] for feature_name in combo], axis=0
                )
                final_predictions = np.argmax(avg_probabilities, axis=1)
                metrics = compute_metrics(y, final_predictions, avg_probabilities)
                results[case_key] = metrics
                if metric_cache_manager is not None:
                    metric_cache_manager.save_metrics(csv_name, model_name, combo, metrics)
                if prob_cache_manager is not None:
                    prob_cache_manager.save_probabilities(csv_name, model_name, combo, avg_probabilities)
            for case_k, case_metric in results.items():
                row = {
                    "Model": model_name,
                    "Feature Combination": case_k
                }
                row.update(case_metric)
                results_all.append(row)

        results_df = pd.DataFrame(results_all)
        results_df.to_csv(f"results/{text_type}/{csv_name}_probabilities_ensemble.csv", index=False)

if __name__ == "__main__":
    probabilities("medical")
    probabilities("base")
    probabilities("fastText")
