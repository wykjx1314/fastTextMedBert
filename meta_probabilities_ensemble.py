import pandas as pd
from data.feature_loader import FeatureLoader
from experiment.experiment_cache import MetricCacheManager, ProbabilitiesCacheManager, PredictionsCacheManager
from experiment.cross_validation import cross_validate
import os
from config.constant import Config
import numpy as np
from experiment.train_eval import compute_metrics, assemble_features
from model.models import judge_model


def meta(cache_type, text_type):
    csv_name_list = ['binary_death', 'three_bad', 'three_death', 'four_good', 'five']
    feature_dir = 'features'
    feature_loader = FeatureLoader(feature_dir)
    cache_dir = f'res/{text_type}/meta_{cache_type}_cache'
    base_pro_cache_dir = f'res/{text_type}/{cache_type}_ensemble_cache'
    os.makedirs(cache_dir, exist_ok=True)
    metric_cache_manager = MetricCacheManager(cache_dir=cache_dir)
    base_pro_cache_manager = ProbabilitiesCacheManager(cache_dir=base_pro_cache_dir)
    probabilities_cache_manager = ProbabilitiesCacheManager(cache_dir=cache_dir)
    predictions_cache_manager = PredictionsCacheManager(cache_dir=cache_dir)
    models_to_test = ["XGBoost", "RandomForest", "KNN", "LogisticRegression", "DecisionTree", "CNN"]
    meta_models = ["XGBoost", "LogisticRegression", "MLP"]

    for csv_name in csv_name_list:
        print(f"Processing dataset: {csv_name}")
        clinical_df = pd.read_csv(f'process_data/clinical_{csv_name}.csv', index_col='病人ID')
        rule_df = pd.read_csv(f'process_data/emr_rule_{csv_name}.csv', index_col='病人ID')
        y = clinical_df['标签']
        clinical_data = clinical_df.drop(columns=['标签'])
        rule_data = rule_df.drop(columns=['标签'])
        patient_ids = clinical_df.index.tolist()
        results_all = []

        # 对每个元模型进行训练和评估
        for meta_model_name in meta_models:
            print(f"Training meta-model: {meta_model_name}")
            results = {}
            # 对每个特征组合进行处理
            for i, combo in enumerate(Config.FEATURE_COMBINATIONS, 1):
                print(f"Processing feature combination {i}: {combo}")
                case_key = f"Case {i}"
                cached_metrics = metric_cache_manager.load_metrics(csv_name, meta_model_name, combo)
                if cached_metrics is not None:
                    results[case_key] = cached_metrics
                    continue

                base_features = assemble_features(feature_loader, patient_ids, clinical_data, rule_data, combo, text_type)

                all_model_probs = []
                for model_name in models_to_test:
                    model_probs = base_pro_cache_manager.load_probabilities(csv_name,model_name,combo)
                    all_model_probs.append(model_probs)

                all_probs_array = np.concatenate(all_model_probs, axis=1) # 形状变为(样本数, 模型数*类别数)
                meta_features = np.concatenate([base_features, all_probs_array], axis=1)

                # 使用元模型进行训练和预测
                if meta_model_name == 'CNN' or meta_model_name == "MLP":
                    model, is_pytorch_model = judge_model(meta_model_name, meta_features.shape[1], len(np.unique(y)))
                else:
                    model, is_pytorch_model = judge_model(meta_model_name)

                metrics, meta_predictions, meta_probabilities = cross_validate(meta_features, y.values,  model, n_splits=5,
                                                                      is_pytorch_model=is_pytorch_model)
                results[case_key] = metrics
                if metric_cache_manager is not None:
                    metric_cache_manager.save_metrics(csv_name, meta_model_name, combo, metrics)

                if probabilities_cache_manager is not None:
                    probabilities_cache_manager.save_probabilities(csv_name, meta_model_name, combo, meta_probabilities)

                if predictions_cache_manager is not None:
                    predictions_cache_manager.save_predictions(csv_name, meta_model_name, combo, meta_predictions)

            for case_k, case_metric in results.items():
                row = {
                    "Model": meta_model_name,
                    "Feature Combination": case_k
                }
                row.update(case_metric)
                results_all.append(row)

        results_df = pd.DataFrame(results_all)
        results_df.to_csv(f"results/{text_type}/{csv_name}_meta_{cache_type}.csv", index=False)


if __name__ == "__main__":
    meta('probabilities', "medical")
    meta('features', "medical")
    meta('probabilities', "base")
    meta('features', "base")
    meta('probabilities', "fastText")
    meta('features', "fastText")
