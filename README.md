# ECG XAI — Classificação e Explicabilidade de Sinais de ECG 12 Derivações

Desenvolvido como Trabalho de Conclusão de Curso em Engenharia da Computação na Universidade Federal do Ceará, este projeto contém um pipeline modular para **classificação binária de sinais de ECG de 12 derivações** com suporte a:
- **4 arquiteturas 1D**: `CNN1D`, `ResNet1D`, `CNNBiLSTM` e `InceptionTime`
- **Explicabilidade (XAI)**: `Grad-CAM` / `Grad-CAM++`, `LIME` e `SHAP`
- **Avaliação**: relatório de classificação, matriz de confusão e métricas de XAI (`fidelity_drop` e `sparsity_gini`)
- **Rastreamento de experimentos**: integração com **MLflow**
- **Ambiente reprodutível**: **Docker** e **Docker Compose**

---

## Estrutura do Projeto

```text
.
├── configs/
│   ├── dataset.yaml          # Caminhos, pré-processamento, splits e dataloader
│   └── models.yaml           # Especificações e hiperparâmetros dos modelos
├── data/
│   ├── train/
│   │   ├── signals.h5        # Sinais de treino (grupo "signals")
│   │   └── metadata.parquet  # Metadados e rótulos de treino
│   └── test/
│       ├── signals.h5        # Sinais de teste (grupo "signals")
│       └── metadata.parquet  # Metadados e rótulos de teste
├── checkpoints/              # Pesos (.pt), relatórios e matrizes de confusão
├── scripts/
│   └── run_experiments.py    # Orquestrador CLI com suporte a holdout, kfold e MLflow
├── src/
│   └── ecg_xai/
│       ├── dataset/          # ECGDataset e construção de splits/dataloaders
│       ├── models/           # cnn_1d, resnet_1d, cnn_bi_lstm, inception_time
│       ├── training/         # Loop de treino e validação (TrainModel)
│       ├── evaluation/       # Métricas dos modelos e métricas de XAI
│       ├── explainability/   # Grad-CAM, LIME e SHAP
│       └── utils/            # Carregamento de config, seed e DatasetConfig
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── README.md
```

---

## Especificações do Dataset

Configurado em `configs/dataset.yaml`:

- **Fontes separadas**: `data/train/` (dividido internamente em treino e validação) e `data/test/` (avaliação final)
- **Grupo HDF5**: `signals`
- **Colunas do Parquet**: `exam_id` (identificador) e `report_doctor_class` (rótulo binário `0` ou `1`)
- **Comprimento do tensor (`target_length`)**: `4096` amostras por derivação
- **Taxa de amostragem (`sampling_hz`)**: `400` Hz (equivalente a `10,24 s` para `4096` amostras)
- **Normalização**: por derivação e por exame (`normalize_per_lead: true`)
- **Derivações canônicas**: `I`, `II`, `III`, `aVL`, `aVF`, `aVR`, `V1`, `V2`, `V3`, `V4`, `V5`, `V6`
- **Splits**:
  - `holdout`: `val_size: 0.15` (estratificado a partir de `data/train/`)
  - `kfold`: `n_splits: 5` (estratificado a partir de `data/train/`)
- **DataLoader**: `batch_size: 32`, `num_workers: 4`, `pin_memory: false`

---

## Como Executar

### Opção 1 — Via Docker Compose (com MLflow)

1. **Subir os containers (servidor MLflow + ambiente do projeto):**
   ```bash
   docker compose up -d --build
   ```
   A interface do MLflow estará disponível em `http://localhost:5000`.

2. **Executar um modelo específico em modo `holdout`:**
   ```bash
   docker compose exec app python scripts/run_experiments.py \
     --model resnet_1d \
     --mode holdout \
     --epochs 30 \
     --lr 1e-3 \
     --weight-decay 1e-4 \
     --device cpu
   ```

3. **Executar todos os modelos em sequência (`--model all`):**
   ```bash
   docker compose exec app python scripts/run_experiments.py \
     --model all \
     --mode holdout \
     --epochs 30 \
     --device cpu
   ```

4. **Executar validação cruzada (`kfold`):**
   ```bash
   docker compose exec app python scripts/run_experiments.py \
     --model inception_time \
     --mode kfold \
     --epochs 30 \
     --device cpu
   ```

5. **Encerrar os serviços (mantendo `mlruns/`, `mlflow.db` e `checkpoints/`):**
   ```bash
   docker compose down
   ```

### Opção 2 — Execução Local (com `uv`)

1. **Instalar dependências** e garantir que `PYTHONPATH=src` esteja definido:
   ```bash
   export PYTHONPATH=src
   ```

2. **Rodar experimento apontando para um servidor MLflow local (opcional):**
   ```bash
   uv run python scripts/run_experiments.py \
     --model resnet_1d \
     --mode holdout \
     --epochs 30 \
     --tracking-uri http://localhost:5000 \
     --device cpu
   ```

---

## Saídas Geradas

Por padrão, os artefatos são salvos em `checkpoints/<modelo>/` e enviados ao MLflow:

- **Holdout:**
  - `best_model.pt`
  - `classification_report.txt`
  - `confusion_matrix.png`
- **K-Fold:**
  - `fold_{k}_best_model.pt`
  - `fold_{k}_classification_report.txt`
  - `fold_{k}_confusion_matrix.png`

---

## Explicabilidade (XAI)

Os módulos em `src/ecg_xai/explainability/` podem ser usados após o carregamento dos pesos `.pt`:
- **Grad-CAM / Grad-CAM++** (`grad_cam.py`): gera mapas de ativação 1D sobre as 12 derivações.
- **LIME** (`lime.py`): estima a importância de segmentos temporais via perturbação.
- **SHAP** (`shap.py`): calcula valores SHAP sobre atributos RMS extraídos por janela temporal.
- **Métricas XAI** (`evaluation/xai_metrics.py`): `fidelity_drop` e `sparsity_gini`.

---

## Interface Web (Streamlit)

Quando o `app.py` estiver pronto, descomente o comando do Streamlit no `docker-compose.yml`:
```yaml
command: streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true
```
Em seguida, reinicie o serviço:
```bash
docker compose up -d app
```
A interface ficará acessível em `http://localhost:8501`.

---