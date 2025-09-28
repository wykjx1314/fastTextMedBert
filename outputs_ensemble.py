import pandas as pd
from data.feature_loader import FeatureLoader
from experiment.experiment_cache import MetricCacheManager
from experiment.train_eval import precompute
import os
from config.constant import Config
import numpy as np
from experiment.train_eval import compute_metrics


def get_pseudo_probabilities(combined_predictions, num_classes):
    """
    参数:
    combined_predictions: 形状为(n_models, n_samples, 1)的预测结果数组
    num_classes: 类别数量
    返回:
    pseudo_probs: 形状为(n_samples, num_classes)的伪概率矩阵
    """
    predictions = combined_predictions.squeeze(axis=-1)
    num_samples = predictions.shape[1]
    pseudo_probs = np.zeros((num_samples, num_classes))

    for i in range(num_samples):
        sample_predictions = predictions[:, i]
        votes = np.bincount(sample_predictions.astype(int), minlength=num_classes)
        pseudo_probs[i] = votes / len(sample_predictions)

    return pseudo_probs


def output_result(text_type):
    csv_name_list = ['binary_death', 'three_bad', 'three_death', 'four_good', 'five']
    feature_dir = 'features'
    feature_loader = FeatureLoader(feature_dir)
    cache_dir = f'res/{text_type}/outputs_ensemble_cache'
    os.makedirs(cache_dir, exist_ok=True)
    cache_manager = MetricCacheManager(cache_dir=cache_dir)
    models_to_test = ["XGBoost", "RandomForest", "KNN", "LogisticRegression", "DecisionTree", "MLP", "CNN"]

    for csv_name in csv_name_list:
        clinical_df = pd.read_csv(f'process_data/clinical_{csv_name}.csv', index_col='病人ID')
        rule_df = pd.read_csv(f'process_data/emr_rule_{csv_name}.csv', index_col='病人ID')
        y = clinical_df['标签']
        clinical_data = clinical_df.drop(columns=['标签'])
        rule_data = rule_df.drop(columns=['标签'])
        patient_ids = clinical_df.index.tolist()
        results_all = []

        for model_name in models_to_test:
            predictions = precompute(feature_loader, patient_ids, clinical_data, rule_data, y,
                                 csv_name, model_name, "prediction", text_type)
            for key in predictions:
                predictions[key] = predictions[key].astype(int)
            results = {}
            for i, combo in enumerate(Config.FEATURE_COMBINATIONS, 1):
                case_key = f"Case {i}"
                cached_metrics = None
                if cache_manager is not None:
                    cached_metrics = cache_manager.load_metrics(csv_name, model_name, combo)
                if cached_metrics is not None:
                    results[case_key] = cached_metrics
                    continue
                combined_predictions = np.array(
                    [predictions[feature_name] for feature_name in combo]
                )
                final_predictions = np.apply_along_axis(lambda x: np.bincount(x).argmax(),
                                                        axis=0, arr=combined_predictions)
                final_predictions = final_predictions.squeeze()
                # 基于投票概率计算伪概率
                pseudo_probs = get_pseudo_probabilities(combined_predictions, Config.DATASET_NUM_CLASSES[csv_name])
                metrics = compute_metrics(y, final_predictions, pseudo_probs)

                results[case_key] = metrics
                if cache_manager is not None:
                    cache_manager.save_metrics(csv_name, model_name, combo, metrics)
            for case_k, case_metric in results.items():
                row = {
                    "Model": model_name,
                    "Feature Combination": case_k
                }
                row.update(case_metric)
                results_all.append(row)

        results_df = pd.DataFrame(results_all)
        results_df.to_csv(f"results/{text_type}/{csv_name}_outputs_ensemble.csv", index=False)

if __name__ == "__main__":
    output_result("medical")
    output_result("base")
    output_result("fastText")