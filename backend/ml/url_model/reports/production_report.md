# Production Readiness Report

- Model artifact: `ml/url_model/model.pkl` (0.38 MB)
- Inference schema: runtime features are projected into each model schema.
- Stress and prediction unit tests: `backend/tests/test_url_prediction_stress.py`.
- Run `python ml/url_model/verify_pipeline.py` to regenerate all reports.
- Benchmark latency on the deployment host because CPU, model loading, and network checks affect API latency.
- SHAP global/local plots are generated when the installed SHAP backend supports the selected model.
