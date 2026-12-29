# PhishGuard AI

**AI-powered phishing detection to help users identify suspicious links before interacting with them.**

🔗 **Live Demo:** https://phish-guard-ai-orpin.vercel.app/  
💻 **Source Code:** https://github.com/Takurreddy/PhishGuard-AI

## Overview

PhishGuard AI is a phishing-awareness project focused on helping users assess potentially malicious URLs and recognize common signs of phishing. It provides an interface for checking suspicious links and presenting a result that can support safer browsing decisions.

Phishing websites often imitate trusted services to trick people into sharing passwords, payment information, or other sensitive data. PhishGuard AI explores how automated analysis can help users evaluate a link before opening it.

> **Note:** Detection results are indicative, not a guarantee of safety. Do not enter sensitive information on a website solely because a tool labels it safe.

## Key capabilities

- **URL analysis:** Submit a URL for a phishing-risk assessment.
- **Detection results:** Review the result returned by the application's detection workflow.
- **Security awareness:** Encourage users to inspect suspicious links before visiting them.
- **Web interface:** Access the application through the deployed demo.
- **AI/ML-based approach:** Demonstrates the use of automated analysis for a cybersecurity problem.

*The exact checks and model outputs depend on the implementation currently deployed in the repository.*

## How to use

1. Open the [PhishGuard AI demo](https://phish-guard-ai-orpin.vercel.app/).
2. Enter or submit the URL using the application's input interface.
3. Review the detection result and any details shown.
4. If a link is suspicious, avoid opening it or entering personal information. Navigate to the service's official website directly instead.

## Why phishing detection matters

Phishing attempts can use lookalike domains, misleading URLs, urgent messages, and fake login pages to imitate legitimate organizations. Automated detection can help surface warning signs, but users should also verify the domain, sender, and context independently.

## Technology

PhishGuard AI is a web-based application with an AI/ML-oriented phishing-detection workflow. For the authoritative implementation details, see the source code:

- [Repository and source files](https://github.com/Takurreddy/PhishGuard-AI)
- [Deployed application](https://phish-guard-ai-orpin.vercel.app/)

## URL model (v2, Dec 2026)

One XGBoost model trained directly on the 81 lexical features the backend
extracts at inference time (`backend/app/ml/feature_extractor.py`), using
342,666 deduplicated raw URLs from `backend/ml/datasets/processed/`
(dataset3 + dataset4 + dataset5; dataset4's label is 1 = legitimate, so it
is flipped during training). Stratified 70/10/20 train/val/test split,
400 trees, max depth 6, early stopping on validation.

Held-out test results (68,534 URLs): **accuracy 97.64%, precision 97.35%,
recall 97.41%, F1 97.38%, ROC-AUC 99.68%**. The previous 6-model ensemble,
scored through the real runtime predictor on a 30,000-URL sample of the
same test set, reached 50.0% accuracy (it predicted nearly everything as
phishing, partly because of the inverted dataset4 label and lossy feature
projection). Full metrics: `backend/ml/url_model/metrics.json`.

Retrain with:

```bash
cd backend && python -m ml.url_model.train_runtime
```

## Running locally

To run the project locally, clone the repository and follow the setup instructions and dependency files included in the source code. The required commands and environment variables depend on the current frontend/backend structure.

```bash
git clone https://github.com/Takurreddy/PhishGuard-AI.git
cd PhishGuard-AI
```

Before starting the application, install the dependencies for the relevant project directory and configure any required environment variables. Never commit API keys, tokens, or private credentials to GitHub.

## Responsible use

- Treat predictions as decision support, not definitive proof.
- Do not use the tool to access, test, or interact with systems without authorization.
- Avoid submitting private URLs or sensitive data unless you understand how the application processes and stores inputs.

## Future enhancements

- Explain the URL features that contribute to a prediction.
- Evaluate detection quality using precision, recall, F1-score, and a held-out test set.
- Improve handling of unfamiliar domains and evolving phishing techniques.
- Add automated tests and document model limitations.

## Contributing

Suggestions, bug reports, and improvements are welcome. Open an issue or submit a pull request with a clear description of the proposed change.

---

*Pause. Inspect the link. Browse more safely.*
