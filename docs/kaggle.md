# Train and test on Kaggle

[Back to the README](../README.md)

## One-time setup

1. **Hugging Face:** while logged in, accept the terms of [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) and [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath).
2. **Hugging Face token:** Settings > Access Tokens > create a token of type **Write**. Do not share it with anyone or paste it into code.
3. **Kaggle:** verify your phone number (Settings), otherwise GPUs and internet stay locked.
4. **Kaggle secret:** in any notebook, Add-ons > Secrets > add a secret with the label `HF_TOKEN` and the token as its value.

## The notebooks

For each one: Kaggle > Create > New Notebook > File > Import Notebook, and choose the file from the `kaggle` folder. Check the settings, attach the inputs, then **Save Version > Save & Run All**.

| Order | Notebook | Accelerator | Secret | Add Input (outputs of) | Download afterwards |
|---|---|---|---|---|---|
| 1 | `1_prepare_data.ipynb` | None | yes | nothing | `results_1_data.zip` |
| 2 | `2_baseline.ipynb` | GPU T4 x2 | no | 1 | `results_2_baseline.zip` |
| 3 | `3_pilot.ipynb` | GPU T4 x2 | yes | 1 | `results_3_pilot.zip` |
| stop | Look at the results and agree on the plan | | | | |
| 4 | `4_small_training.ipynb` | GPU T4 x2 | yes | 1 | `results_4_small-round1.zip`, `demo_models.zip` |
| 4 | `4_turbo_training.ipynb` | GPU T4 x2 | yes | 1 | `results_4_turbo-round1.zip`, `demo_models.zip` |
| repeat | More training rounds, compared on the validation set only | | | | |
| 5 | `5_final_test.ipynb`, once per finished model | GPU T4 x2 | yes | 1 | `results_5_final_<NAME>.zip` (`NAME` is set in the notebook) |
| any time | `6_demo.ipynb` | GPU T4 x2 or None | yes | 1 (optional) | nothing |

Internet must be **On** for all of them. Secrets have to be ticked (attached) separately in each notebook that needs one.
