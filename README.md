# 👨‍💻 GitHub Developer Risk Prediction using Behavioral Analytics
### 20,934 real GitHub developers · profile, repository and contribution data · leak-free, explainable, deployable

Two models built on data I collected myself through GitHub's REST and GraphQL APIs:

| Model | Question it answers | Result (held-out test set) |
|---|---|---|
| **Visibility risk** | Will this developer *and their work* go unnoticed? | **68.8% accuracy** on 3 classes (baseline 41.0%), ROC-AUC **0.853** |
| **Activity decline risk** | Will a developer who was active last year slow down this year? | Catches **63%** of at-risk developers at **1.5×** the base-rate precision, ROC-AUC **0.681** |

```text
$ python src/predict.py --username <github-user>

GitHub visibility risk for @<user>: HIGH
  probabilities  High 84% | Medium 13% | Low 3%
Pushing risk UP:
  - Total public projects: 3
  - Original (non-fork) repos: 3
Pulling risk DOWN:
  - Bio length: 143
  - Original repos with topics (%): 33.3
What to change:
  1. Publish more of your own work publicly: repos for projects, gists for snippets.
  2. Publish more original work; forks alone don't build visibility.
```

> 🤖 **Use these models in Claude:** [**GitHub Profile Audit**](https://github.com/tashok7003/github-profile-audit), a Claude plugin and skill that audits any GitHub profile with the models trained here and returns a ranked fix plan.
> `/plugin install github-profile-audit --marketplace tashok7003/github-profile-audit`

---

## 📌 Problem Statement

Recruiters and hiring tools use GitHub as a first filter. Many capable developers, especially freshers, have profiles that get little traction and don't know which of their habits cause it. Separately, engineering and open-source teams want early warning when an active contributor is slowing down.

### Task 1: Visibility risk (3 ordered classes)

Visibility has two sides: **followers** measure interest in the *person*, and **stars** measure interest in their *work*.

| Class | Rule | Share |
|---|---|---|
| 🔴 High risk | < 20 followers **and** < 10 stars | 27.8% |
| 🟡 Medium risk | everything else | 31.2% |
| 🟢 Low risk | 100+ followers **or** 100+ stars | 41.0% |

**Inputs (54):** profile, repository quality, and contribution activity. **Never** followers, stars or forks received, because those define the target.

### Task 2: Activity decline risk (binary)

For the 15,450 developers with 10+ contributions in the previous year:
- **At risk** (17.9%): this year's contributions are below 50% of last year's.
- **Active**: everything else.

**Inputs (17):** *only* the previous year's activity plus stable profile facts. Nothing from the outcome year can leak into the prediction.

**Leakage guards:** each task has an explicit list of forbidden columns. Training asserts against it, and unit tests check it.

---

## 🧬 Project evolution (and an honest lesson)

| Version | What changed | Accuracy |
|---|---|---|
| v1 | Label (`stability_score`) was computed *from the model's own inputs* | 99% ❌ (target leakage: a depth-2 tree on the formula alone scores 99.98%) |
| v2 | Real target (follower bands), follower-derived inputs removed, proper CV | 63.6% ✅ |
| **v3** | New scraper: stars, repo quality, 2 years of commits, PRs, issues and reviews. Monotonic model. New decline task | **68.8%** ✅ |

v1 and v2 are kept on the `v1` and `v2` branches.

---

## 📊 Dataset

- **20,934 developers**, collected 29–30 Nov 2026 with [`src/collect.py`](src/collect.py) (resumable, rate-limit aware)
- **Sampling:** contributors of TensorFlow, PyTorch, VS Code, React, Go, Rust, Kubernetes and Spark, expanded breadth-first through their repositories' contributors
- **One GraphQL call per developer:**
  - profile
  - up to 100 original repos: stars, forks, descriptions, topics, licenses, demo links, languages, last push, pinned repos, profile README
  - contribution activity (commits, PRs, issues, reviews, repos contributed to, active days, longest streak) for **the last 90 days, the last year, and the year before**
- **Privacy:** the published [`dataset/developers_v3.csv`](dataset/developers_v3.csv) contains no usernames or free text, only numeric and boolean signals

---

## 📈 Results

### Task 1: Visibility risk (test set: 4,187 developers)

| Model | CV acc | Train acc | **Test acc** | Macro-F1 | ROC-AUC | |
|---|---|---|---|---|---|---|
| Baseline (majority class) | 0.410 | 0.410 | 0.410 | 0.194 | 0.500 | |
| Logistic Regression | 0.672 | 0.676 | 0.676 | 0.668 | 0.849 | |
| Random Forest | 0.670 | 0.923 | 0.684 | 0.679 | 0.849 | benchmark, overfits |
| XGBoost | 0.685 | 0.833 | 0.696 | 0.691 | 0.859 | benchmark |
| **XGBoost (monotonic, ordinal) ✅** | **0.678** | **0.735** | **0.688** | **0.684** | **0.853** | **deployed** |

**Why not the plain XGBoost (0.8 points higher)?** Its explanations were contradictory. On a real profile it said "5 new repos *raises* your risk" while also advising "publish more work". The deployed model:
- is **ordinal**: two binary models for P(≥ Medium) and P(≥ Low), so it respects High < Medium < Low;
- has **monotonic constraints**: more commits, PRs, repos, licenses and so on can only *lower* risk.

The trade-off is 0.8 points of accuracy for explanations that are guaranteed to be logical, plus less overfitting (74% train vs 83%).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| High risk | 0.74 | 0.75 | 0.74 |
| Medium risk | 0.53 | 0.55 | 0.54 |
| Low risk | 0.78 | 0.75 | 0.77 |

<p align="center"><img src="reports/shap_summary_high_risk.png" width="600"></p>

### Task 2: Activity decline risk (test set: 3,090 developers, 17.9% at risk)

| Model | CV PR-AUC | Test PR-AUC | ROC-AUC | At-risk precision | At-risk recall | F1 |
|---|---|---|---|---|---|---|
| Baseline (flag everyone) | 0.179 | 0.179 | 0.500 | 0.179 | 1.000 | 0.304 |
| Logistic Regression (balanced) | 0.292 | 0.282 | 0.668 | 0.257 | 0.588 | 0.358 |
| Random Forest (balanced) | 0.298 | 0.287 | 0.677 | 0.272 | 0.592 | 0.372 |
| XGBoost | 0.296 | 0.289 | 0.681 | 0.271 | 0.635 | 0.380 |
| **XGBoost (weighted) ✅** | **0.299** | **0.288** | **0.681** | **0.269** | **0.630** | **0.377** |

- The decision threshold (0.492) was tuned on out-of-fold *training* predictions; the test set was used once.
- **Reading it honestly:** the model catches nearly 2 in 3 developers (63%) who are about to slow down, and 27% of its flags are correct, against an 18% base rate. That's a useful early-warning screen, not a precise predictor.
- **What didn't work:** the first version used 3 classes (Inactive / Declining / Active). With only 2% Inactive, every model learned to predict "Active" for everyone: 82% accuracy, but it caught only 1–2% of decliners. Accuracy hid the failure, so the task was redesigned around recall and PR-AUC.

<p align="center"><img src="reports/decline/shap_summary_high_risk.png" width="600"></p>

---

## 🔍 Key Insights

**Visibility** (medians, High-risk vs Low-risk developers):

| Signal | High risk | Low risk |
|---|---|---|
| Original repos | 2 | 31 |
| Active days in the last year | 12 | 156 |
| Pull requests in the last year | 1 | 24 |
| Original repos with a license | 0% | 43% |
| Pinned repos | 0 | 4 |
| Developers followed | 0 | 15 |
| Has a website/blog link | 14% | 61% |
| Has a bio | 22% | 56% |

1. **Volume of original work matters most:** total projects, original repos and gists.
2. **Repo hygiene is a cheap, strong signal:** licenses, topics and descriptions all lower risk.
3. **Community activity:** PR reviews and following others go with visibility, because networking is reciprocal.
4. **Private work is invisible:** a high share of private contributions *raises* visibility risk.

**Decline:**
- Developers active on **fewer than 40 days** last year are **3.7× more likely to decline** than those active on 200+ days (27.9% vs 7.5%).
- **Long streaks with few active days** point to burst-style contributors, who are more likely to drop off.

*All findings are associations, not causal effects.*

---

## 📁 Project Structure

```text
├── GitHub_Developer_Visibility_Risk_Pipeline.ipynb   # v2 walkthrough (incl. v1 leakage analysis)
├── src/
│   ├── collect.py     # resumable 2-phase data collection (usernames -> GraphQL per developer)
│   ├── github_api.py  # REST + GraphQL client, query, parser
│   ├── features.py    # targets, feature sets, per-task leakage guards
│   ├── models.py      # monotonic ordinal XGBoost, thresholded at-risk model
│   ├── train.py       # CV model comparison, selection rules, SHAP, saves model + reports
│   ├── explain.py     # per-feature contributions (linear, ordinal, tree)
│   └── predict.py     # score any GitHub username (both tasks)
├── models/
│   ├── visibility_risk_model.joblib      # v3, needs GITHUB_TOKEN
│   ├── activity_decline_model.joblib     # v3, needs GITHUB_TOKEN
│   ├── visibility_risk_model_no_token.joblib  # profile + repositories (no-token mode, 66.4%)
│   └── visibility_risk_model_v2.joblib   # v2 profile-only model (followers-only target)
├── reports/           # visibility metrics + plots; reports/decline/, reports/no_token/, reports/v2/
├── dataset/
│   ├── developers_v3.csv                 # v3 dataset (anonymised)
│   └── developers_features_engineered.csv  # v2 dataset
├── tests/             # leakage guards, targets, GraphQL parsing, prediction
└── legacy/            # v1 notebook (leaky, kept for reference)
```

## 🚀 How to Run

```bash
pip install -r requirements.txt

# Train (≈2 min each)
python src/train.py --data dataset/developers_v3.csv --task visibility
python src/train.py --data dataset/developers_v3.csv --task decline

# Predict (v3 models read activity via GraphQL -> needs a token, no scopes)
export GITHUB_TOKEN=ghp_xxx                # Windows PowerShell: $env:GITHUB_TOKEN="ghp_xxx"
python src/predict.py --username octocat
python src/predict.py --username octocat --task decline

python -m pytest -q
```
Without a token, `predict.py --username` falls back to the profile-only v2 model.

## 🌙 Collecting fresh data

```bash
export GITHUB_TOKEN=ghp_xxx                # github.com/settings/tokens, classic, no scopes
python src/collect.py --target 21000       # ~2,000-2,500 developers/hour, resumable
python src/collect.py --publish            # -> dataset/developers_v3.csv (anonymised)
```
If it stops (sleep, Ctrl+C, network), run the same command again and it continues where it left off. `usernames.txt` and `developers_v3_raw.csv` contain usernames and are git-ignored.

## 🛠️ Tech Stack
Python · Pandas · NumPy · Scikit-learn · XGBoost (monotonic constraints) · SHAP · Matplotlib · Joblib · GitHub REST & GraphQL APIs · Pytest

## 🤖 Deployment: Claude plugin

The trained models power [**GitHub Profile Audit**](https://github.com/tashok7003/github-profile-audit), installable in Claude Code (`/plugin install github-profile-audit --marketplace tashok7003/github-profile-audit`) and the Claude app (skill ZIP).
- The models are exported from this repo to JSON and scored in pure Python, so there's nothing to install. Its tests show identical predictions to the models here.
- Each exported model records the commit of this repo it came from.
- **No-token mode:** `python src/train.py --data dataset/developers_v3.csv --feature-set no-token` trains a model on the 26 signals GitHub's REST API returns without a token (profile + repositories). Test accuracy **66.4%** (baseline 41.0%, ROC-AUC 0.840), 2.4 points below the full model. The plugin uses it when no token is available.
- **Live benchmark:** on 150 fresh, random GitHub users that weren't in the training data, visibility accuracy is **59.3%** (baseline 49.3%, severe errors 6.7%), 9.5 points below the test set. The training sample (contributors to large open-source projects) is more active than typical users. Retraining with random users is the next step.

## 🧭 Limitations & Next Steps
- **Sampling bias:** developers sampled via large OSS projects are more active than the average GitHub user (82% stayed active).
- **Public signals only:** private work appears only when a developer shows private contributions.
- **Decline signal is moderate (ROC-AUC 0.68).** Yearly totals hide trends *within* the year. *Next:* store monthly contribution counts (already returned by the API) to capture slow-downs as they start.
- **Medium visibility is the hardest class (F1 0.54):** 20–99 followers is a blurry middle ground.

---

## 👤 Author
**Ashok T**: Data Science & Machine Learning · [GitHub](https://github.com/tashok7003) · [LinkedIn](https://linkedin.com/in/ashok--profile)
