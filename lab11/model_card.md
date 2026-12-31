# Model card: Fashion-MNIST CNN

## Model
CNN with 3 conv layers (32, 64, 128) and a hidden layer of 800, 1,023,082 parameters. Two versions: the Lab 7 baseline and the same network with FGSM adversarial training (epsilon 0.03, 50% clean + 50% adversarial, 8 epochs).

## Intended use
Course demonstration: classify 28x28 grayscale images of clothing into 10 classes. **Not for** real product catalogues, photos with background or colour, or any decision about people.

## Data
Fashion-MNIST (Zalando): 55,000 train / 5,000 validation / 10,000 test, normalized with mean 0.2860 and std 0.3530. Centred product images on black background.

## Metrics
| | baseline | adversarial training |
|---|---:|---:|
| clean accuracy | 91.83% | 90.30% |
| FGSM eps 0.05 | 43.45% | 76.87% |
| noise sigma 0.2 | 67.58% | 67.76% |
| blur radius 2 | 65.99% | 62.24% |

## Limitations
- Accuracy drops strongly with blur and strong noise.
- The baseline is very easy to attack. Adversarial training was tested only against FGSM, a one-step attack; stronger attacks (for example PGD) were not tested.
- One training run and one seed per model.
- Confidence is often close to 1.0 and was not calibrated.

## Ethical considerations
The images show products, not people, so privacy risk is low. The data comes from one shop, so other styles of clothing may be classified worse; this was not measured. Do not rely on the model where an attacker controls the input.

## Note on the Adult fairness experiment
The income model in `report.md` is a separate logistic regression, only for studying fairness. It must not be used to decide anything about a person.
