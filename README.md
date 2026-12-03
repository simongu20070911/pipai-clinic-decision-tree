# Clinic no-shows: decision tree

PiPAI individual model assignment (decision tree). Simon Gu.

```sh
python -m pip install -r requirements.txt
python analyze.py
```

`analyze.py` reads `data/clinic_appointments.csv` (400 past appointments, as supplied with the assignment) and prints
every number used in the slides. It writes `results/tree.png` (the fitted tree with real training counts in each box),
`results/test_scores.csv` and `results/test_predictions.csv`. `results_console.txt` is the console output of the committed run.

Method, in order:
1. 70/30 random split with seed 42, stratified on the outcome: 280 training appointments (22.9% no-shows), 120 test (22.5%).
2. One classification tree on the training appointments: depth 3, at least 5 appointments per leaf, features
   prior no-shows, SMS reminder, lead time, distance, new patient, age. Appointment hour is left out (no pattern in the
   training rows). No-shows count double when the tree is fitted, because a missed no-show costs the clinic $120 and a
   wasted overbook $60; `compare_settings()` shows the cross-validated accuracy and dollar value of these choices on the
   training rows only.
3. Score baseline (hold every slot) and v1 on the 120 test appointments: confusion matrix, accuracy, precision and recall
   on no-shows; v1 training vs test accuracy.
4. Decision rule `decide()`: overbook if v1 predicts a no-show, else hold. Applied to appointments D and E.
5. Value from the assignment's cost table, total and per appointment on the test appointments, and per year at an
   ASSUMED 20,000 appointments (80 a day x 250 days).
