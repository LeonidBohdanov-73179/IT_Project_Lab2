# Individual Project Proposal

**Student:** Leonid Bohdanov
**Student ID:** 73179

## 1. Problem
I want to build a small model that estimates the fair price of an apartment in Poland from its parameters (city, area, number of rooms, floor, year of construction, distances to points of interest and so on). If the asking price in a listing is much lower than the price predicted by the model, the listing is marked as a good deal. The user sets their own parameters, and the system shows only suitable apartments sorted by how good the deal is. The parameter filter is plain code, and the machine learning part is the price estimation.

## 2. Dataset
I use the public Kaggle dataset "Apartment Prices in Poland" (author: krzysztofjamroz): apartment sale listings from the 15 largest cities in Poland, including Warsaw. The listings come from local property websites and are extended with distances to points of interest from OpenStreetMap. Size: to be filled after download. Target: asking price in PLN.

The license and exact terms are taken from the dataset page and will be written in `data_card.md`. The raw file is stored in `data/` (not committed to git) and is never modified. The pipeline runs with one command and saves the SHA256 hash of the processed dataset together with the config.

Known biases (will be described in `data_card.md`): these are asking prices, not final sale prices; the data is only from big cities; some listings can be duplicates or have wrong values; prices depend on the time of collection.

Split: 70% train, 15% validation, 15% test, random seed 42. Duplicates are removed before the split, and everything is fitted on train only to avoid leakage.

## 3. Success metric
- MAE and RMSE in PLN on the test set
- MAPE, target below 15%
- R2 on the test set, target at least 0.75
- Precision of the "good deal" label: a listing counts as a good deal if the asking price is at least 20% lower than predicted

All results are measured, not guessed. Timings are the median of at least 5 runs.

## 4. Deployment constraints
- Latency: at most 50 ms for one prediction (median of 100 runs after warm-up)
- Model size: at most 5 MB (saved file)
- Peak memory is also measured

## 5. Planned optimization
Knowledge distillation. First I train a large and accurate teacher model (for example a Random Forest or Gradient Boosting). Then I train a small neural network (student) to repeat the teacher's predictions. I compare in one table: teacher, student without distillation, student with distillation. For each: MAE, R2, file size, latency, memory. If time allows, I also try quantization of the student.

## 6. Plan
- **Lab 8:** dataset downloaded and cleaned, data card started, baseline model, first measurements of error, size and latency.
- **Lab 12:** distillation finished, final comparison table, `data_card.md`, `model_card.md` and README.
