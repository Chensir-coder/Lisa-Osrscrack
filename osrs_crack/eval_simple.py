from Metric import SegMetricEvaluator


inference_json = r"/home/chenli/ssd2/csa/LISA/benchmark_output/osrs-crack-lisa7b-doubao600-exp1/epoch_0_inference_infos.json"
metric_out = r"metric.csv"
evaluator = SegMetricEvaluator()
results = evaluator.precompute_all_metrics_and_save(
    json_path=inference_json,
    out_path=metric_out,
    tolerance_px=2,
    compute_auc=True,
    extra_meta={
        "model": "lisa",
        "split": f"epoch_{0}",
    },
)