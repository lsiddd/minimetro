# Learned transfer acceptance in London Normal

The public frozen actor with the soft acceptance prior scored 1338.88 passengers on the 16 development maps (850001–850016). Its parent scored 1337.81 on the identical maps. The paired difference was +1.06, with 7 wins and 9 losses. A 20,000-resample bootstrap over whole cities gave a 95% interval of [-44.2, 51.8]. Keep the parent. No certification or confirmation seeds were used.

| Across the 16 cities | Parent | With learned prior |
| --- | ---: | ---: |
| Accepted composed line edit and transfer | 1380 / 2699 (51.1%) | 1639 / 2688 (61.0%) |
| All proposed actions refused | 1478 | 1208 |
| Mean terminal passenger score | 1337.81 | 1338.88 |

A logistic model predicted acceptance of a composed line edit and transfer from public station, route and train observations, prior public action success, and the frozen transformer's 64-dimensional token for that train. Fitting, probability calibration and diagnostic testing used 12, 4 and 8 independent training cities. No refusal messages, current action outcome, private simulator fields, seed, human examples or evaluation maps entered the model inputs. The 1379 held-out transfer decisions gave AUROC 0.888 and Brier score 0.134. A constant training-frequency estimate had Brier score 0.250.

For each proposed composite transfer, the frozen policy adds 0.30 times the log predicted acceptance probability to the logit for each candidate train. The fixed weight was specified before development play. The operation changes only the train operand and retains every ordinarily legal candidate. It has no effect on straightforward transfers along existing two-stop tracks. Timing was 65 ticks, sampling temperature 0.3, and the per-city policy RNG seed was 362983 for both actors.

The public session reproduced all non-text archived features and 64 token coordinates exactly on the first 18 sampled composed moves of a fitting city. With the prior weight set to zero, all 91 plans through that point matched the parent. All 32 paired development transcripts were replayed through the independent native auditor to terminal. The 16 repeated parent scores matched the earlier development record exactly.

Local artifacts for reproduction live in `artifacts/agents/londres-fiel/soft-move-prior`. See `fit.py`, `preregistered.json`, `feature-parity.json`, `paired.json`, and the public action transcripts under `baseline-dev`, `candidate-dev-a` and `candidate-dev-b`. The fitting rows come from the earlier `public-move-acceptance` collection. These results do not establish that stronger acceptance supervision, a different timing, or applying the same signal to route selection would improve scores.
