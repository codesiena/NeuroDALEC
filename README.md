<h1 align="center">NeuroDALEC</h1>

<p align="center">
  <strong>A Differentiable and Interpretable Mass-Conserving Framework<br>
  for Terrestrial Ecosystem Carbon Cycle Dynamics</strong>
</p>

<p align="center">
  Meng Wan, Tiantian Liu, Zhixin Xia, Ningming Nie, Jue Wang,<br>
  Rongqiang Cao, Honglin He, Xiaoli Ren, Peng Shi, and Yangang Wang
</p>

<p align="center">
  <a href="https://ijcai.org/proceedings/2026/829"><kbd>IJCAI 2026 · AI and Social Good</kbd></a>
  &nbsp;
  <a href="https://ijcai.org/proceedings/2026/0829.pdf"><kbd>Paper PDF</kbd></a>
</p>

<p align="center">
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">Citation</a>
</p>

**NeuroDALEC** combines a time-series backbone with a differentiable DALEC–ACM process model to forecast daily net ecosystem productivity (NEP) and estimate carbon fluxes and stocks.

<p align="center">
  <img src="fig/547380096953276878.png" width="100%" alt="NeuroDALEC architecture showing neural forecasts, differentiable DALEC–ACM dynamics, and residual correction for NEP">
</p>
<p align="center"><sub>Neural forecasts drive the DALEC–ACM flux calculations and five carbon-pool updates.</sub></p>

## Method

- **Neural forecast.** A time-series backbone uses historical air temperature, photosynthetically active radiation, relative humidity, and soil water content. It forecasts future temperature, radiation, and soil water content, along with deviations from reference stocks for foliage, wood, roots, litter, and soil organic matter.
- **Differentiable carbon dynamics.** DALEC–ACM computes GPP, NPP, and physical NEP. Carbon transfers cancel across the five pool updates, and a consistency loss compares the physical one-step updates with the backbone’s next-step pool estimates.
- **Joint training.** Ecological parameters are bounded and optimized in groups by process. A small residual head adjusts the physical NEP estimate to produce the final forecast. [Paper, §3](https://ijcai.org/proceedings/2026/0829.pdf#page=2)

## Results

**Dinghushan (DHF) ecological station** · 56-day lookback · 28-day NEP forecast. [Paper, Table 2](https://ijcai.org/proceedings/2026/0829.pdf#page=7)

| Model | RMSE ↓ | MAE ↓ |
| :--- | ---: | ---: |
| TimeXer | 3.8163 | 3.1661 |
| NeuroDALEC + TimeXer | **2.7367** | 1.9265 |
| iTransformer | 4.1316 | 3.4827 |
| NeuroDALEC + iTransformer | 2.7546 | **1.9154** |
| DALEC (calibrated) | 3.1514 | 1.9165 |

<details>

<summary><strong>Inspect an example carbon budget</strong></summary>

<p align="center">
  <img src="fig/tree.png" width="720" alt="Daily ecosystem carbon budget showing productivity, respiration, carbon allocation, stocks, and turnover times">
</p>
<p align="center"><sub>Example of the daily fluxes, carbon stocks, and turnover times discussed in the paper.</sub></p>

</details>

## Quick start

### 1. Install dependencies

Use **Python 3.10** and **PyTorch 2.0.0**. CUDA is optional. Run the commands from the repository root in Bash. In Git Bash with Windows Python, use `python -m venv .venv` with Python 3.10 and activate it with `source .venv/Scripts/activate`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
sed 's/^einops==0\.4\.0/einops==0.8.1/' requirements.txt > .venv/requirements.txt
python -m pip install -r .venv/requirements.txt
```

The virtual environment’s requirements copy updates `einops` for the `einsum` import in `MambaSimple`. [einops release notes](https://pypi.org/project/einops/0.8.1/)

### 2. Prepare station data

Supply a single-site daily CSV at `dataset/dhf.csv`. The station data is obtained separately. Set `--root_path` and `--data_path` if you use another directory or filename. `--data DHF` expects the following case-sensitive field names. [DHF loader](data_provider/data_loader.py)

```csv
Year,Month,Day,Ta,PAR,RH,SWC,nep
```

The loader sorts valid dates, uses `Ta`, `PAR`, `RH`, and `SWC` as model inputs, and supervises on `nep`. Scaling is fitted on training rows. The physics layer uses fixed reference carbon stocks, and the experiment uses a 12-hour day length. [Physics layer](DALEC/dalectonghuav2.py) · [DALEC experiment](exp/exp_long_term_forecasting_dalec.py)

### 3. Train and evaluate

**NeuroDALEC with iTransformer.** This command trains the model and evaluates on the test split with a 56-day lookback and a 28-day forecast horizon.

```bash
python -u run.py \
  --task_name Dalec --is_training 1 --model_id dhf --model iTransformer \
  --data DHF --root_path ./dataset --data_path dhf.csv --features D --freq d \
  --seq_len 56 --label_len 6 --pred_len 28 --e_layers 1 --factor 3 \
  --enc_in 4 --dec_in 1 --c_out 1 --batch_size 4 --num_workers 0 \
  --forcast_v 4 --patch_len 7 --learning_rate 0.0001 \
  --p_learning_rate 0.0001 --r_learning_rate 0.0001 --lambda_phy 1000 \
  --train_epochs 10 --des iTrans
```

<details>

<summary><strong>Run the TimeXer baseline</strong></summary>

Use the same lookback and forecast horizon for the data-driven baseline.

```bash
python -u run.py \
  --task_name long_term_forecast --is_training 1 --model_id dhf --model TimeXer \
  --data DHF --root_path ./dataset --data_path dhf.csv --features MS --freq d \
  --seq_len 56 --label_len 6 --pred_len 28 --e_layers 1 --factor 3 \
  --enc_in 4 --dec_in 1 --c_out 1 --batch_size 4 --num_workers 0 \
  --patch_len 7 --train_epochs 10 --des TimeXer
```

</details>

The checked-in shell scripts read `dhf.csv` from `/data` and `/dalec/data`. The baseline script is configured for a 12-day lookback and a 6-day forecast. [NeuroDALEC script](scripts/forecast_exogenous/dalecpinn/NeuroDALEC.sh) · [Baseline script](scripts/forecast_exogenous/dalecpinn/baseline.sh)

To run a standalone CPU check of the physical layer on synthetic inputs, use `python DALEC/dalectonghuav2.py`.

### Outputs

| File | What it contains |
| :--- | :--- |
| `checkpoints/<run>/checkpoint.pth` | Backbone weights selected by validation loss |
| `checkpoint_physics.pth`, `checkpoint_residual_head.pth` | DALEC parameters and NEP residual head in the NeuroDALEC checkpoint directory |
| `/out/<run>/nep_pred_true_time.csv` | Predicted and observed NEP with encoded time features |
| `ours_result_long_term_forecast.txt`, `baseline_result_long_term_forecast.txt` | Test logs including MAE, RMSE, MSE, and R² |

## Repository layout

| Path | Purpose |
| :--- | :--- |
| [`run.py`](run.py) | Training and evaluation entry point |
| [`DALEC/dalectonghuav2.py`](DALEC/dalectonghuav2.py) | Differentiable DALEC–ACM fluxes, pool updates, and bounded parameters |
| [`data_provider/`](data_provider/) | DHF data loading, scaling, and time-series windows |
| [`exp/`](exp/) | NeuroDALEC and baseline training and evaluation |
| [`models/`](models/), [`layers/`](layers/) | Forecasting backbones and reusable network layers |
| [`scripts/forecast_exogenous/dalecpinn/`](scripts/forecast_exogenous/dalecpinn/) | Experiment launch scripts |

## Citation

```bibtex
@inproceedings{ijcai2026p829,
  title     = {{NeuroDALEC}: A Differentiable and Interpretable Mass-Conserving Framework for Terrestrial Ecosystem Carbon Cycle Dynamics},
  author    = {Wan, Meng and Liu, Tiantian and Xia, Zhixin and Nie, Ningming and Wang, Jue and Cao, Rongqiang and He, Honglin and Ren, Xiaoli and Shi, Peng and Wang, Yangang},
  booktitle = {Proceedings of the Thirty-Fifth International Joint Conference on Artificial Intelligence, {IJCAI-26}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  editor    = {Diego Calvanese},
  pages     = {7455--7463},
  year      = {2026},
  month     = aug,
  note      = {AI and Social Good},
  doi       = {10.24963/ijcai.2026/829},
  url       = {https://doi.org/10.24963/ijcai.2026/829}
}
```
