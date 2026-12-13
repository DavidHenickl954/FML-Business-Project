# AI Usage Disclosure

This document lists where generative AI was used in the FML Business Project (federated learning proof of concept for BankA, BankB and BankC).

## Tool

| | |
|---|---|
| Tool | Claude (Anthropic), model Claude Opus 5.5 |
| Access | claude.ai, used by Edi Radi |
| Period | 04.12.2026 – 13.12.2026 |

## How we worked with AI

- The AI had **read-only access** to the repository. It did not edit files, commit, push or open pull requests.
- All AI output was delivered as **proposals with explanations** (separate files, diffs, documents).
- A team member reviewed every proposal, decided what to adopt, and made the changes in the repository **manually in VS Code**. Every commit in the repository was made by a team member.
- All numbers in our results, Model Card and presentation come from running our own notebooks; we checked them against the CSV files in `results/`.

## Usage log

| Date | Area / artifact | What the AI was used for | Review by team |
|---|---|---|---|
| 04.12.2026 | Task and data understanding | Explaining the task, FL and ML terms; first exploratory analysis of BankA/B/C (sizes, duplicates, label share per bank, quick local vs. central baseline) | Edi: read and checked against the task description and data |
| 04.12.2026 | Study guide | Writing a learning guide on the course topics (FL, CRISP-DM, metrics, fairness, privacy) | Edi: used for own learning, not part of the submission |
| 10.12.2026 | Project roadmap | Drafting a roadmap and sprint plan towards the presentation on 17.12. | Edi: adapted with the team |
| 10.12.2026 | Code review | Reviewing branch `DH_work` and listing gaps and proposals V1–V9 (e.g. empty `requirements.txt`, `institute` used as a feature, per-bank evaluation including training rows, FL clients not the real banks, missing README) | Edi / team: decided which proposals to adopt |
| 10.12.2026 | `src/fl.py`, notebook 08 | Proposing FL with the real banks A/B/C as clients (small `final_parameters` addition in `fl.py`, new notebook `08_fl_real_banks`) and a fix for `min_fit_clients` | Edi: reviewed, ran and committed (branch `Redesign01`, commit "New Brunch") |
| 10.12.2026 | Notebooks 01–08 | Revising notebooks with explanations per cell, cross-bank duplicate removal, test-only per-bank evaluation, additional metrics (F1, AUC), majority baseline, Gradient Boosting comparison, smaller Random Forest; test run of all notebooks | Edi: reviewed, ran and committed |
| 10.12.2026 | `requirements.txt`, `.gitignore`, README | Proposals for package list, ignore rules and a README draft | Edi / team: adapted and committed own versions |
| 13.12.2026 | Repository check | Comparing the current repository state (branches `main`, `DH_work`, `Redesign01`) with the proposals | Edi: used for planning |
| 13.12.2026 | `Model Card.md` | Filling result placeholders from `results/*.csv` and notebook outputs, correcting client descriptions and fairness wording | Edi: compared each change in VS Code, committed |
| 13.12.2026 | Submission notebooks | Removing learning comments; translating comments, display texts and table column names to short English (code logic unchanged); test run | Edi: [adopted / pending] |
| 13.12.2026 | Pitch deck and handout | Drafting slide structure, slide texts, charts from our results, speaker notes and a handout | Team: [reviewed / adapted / pending] |
| 13.12.2026 | Presentation preparation | Audio briefing and Q&A practice questions; assumptions for durations and costs in the role-play (e.g. pilot phase, cost estimates) | Team: [cost and duration figures confirmed / adapted] |
| [date] | [area] | [usage by other team members, e.g. David] | [name] |

## Not done by AI

- Final decisions on what to adopt, and the final wording of the proposal.
- Running the code for the submitted results and committing it to the repository.
- Giving the presentation and answering questions.

## Short disclosure (for last slide and handout)

> AI assistance (Claude, Anthropic) was used for code review, documentation and drafting slides. All results were produced by our own code and checked by the team.
