# ECG-XAI

Classificação binária de ECG de 12 derivações com PyTorch, explicabilidade (Grad-CAM, LIME e SHAP) e validação clínica das explicações. A interface é feita em Streamlit e há um servidor MLflow para rastreamento de experimentos.

## Estrutura do projeto

```
.
├── app/ui/
│   ├── app.py                 # interface Streamlit (validação clínica)
│   ├── ui_cohort.py           # análise global (beeswarm)
│   ├── ui_loaders.py          # carregamento de configurações, dados e modelos
│   ├── ui_runner.py           # explicações e relevância por derivação
│   └── ui_validation.py       # validação por exame
├── configs/
│   ├── dataset.yaml           # dados, divisão e DataLoader
│   └── models.yaml            # modelos e hiperparâmetros
├── scripts/
│   └── run_experiment.py      # treinamento e avaliação
├── src/ecg_xai/
│   ├── dataset/               # leitura, pré-processamento e divisão dos dados
│   ├── models/                # CNN1D, CNNBiLSTM, ResNet1D, InceptionTime
│   ├── training/              # laço de treinamento
│   ├── evaluation/            # métricas dos modelos e das explicações
│   ├── explainability/        # Grad-CAM, LIME e SHAP
│   └── utils/                 # configuração e banco de validações (SQLite)
├── data/                      # dados de entrada (HDF5 e Parquet)
├── checkpoints/               # pesos dos modelos
├── validations/               # banco de validações e exportações
├── mlruns/                    # banco e artefatos do MLflow
├── Dockerfile
├── docker-compose.yaml
├── pyproject.toml
└── uv.lock                    # opcional
```

## Preparação

**Dados.** Para treino e teste, são necessários:

- um arquivo Parquet com as colunas `exam_id` e `report_doctor_class` (0 ou 1);
- um arquivo HDF5 com um sinal por exame em `signals/<exam_id>`, no formato `(12, amostras)`.

**Caminhos esperados** (definidos em `configs/dataset.yaml`):

```
data/
├── train/
│   ├── signals.h5
│   └── metadata.parquet
└── test/
    ├── signals.h5
    └── metadata.parquet
```

## Execução com Docker

Requer Docker com o plugin Compose. Execute os comandos na raiz do projeto.

```bash
docker compose up -d --build
```

| Serviço | Endereço |
|---|---|
| Interface Streamlit | http://localhost:8501 |
| MLflow | http://localhost:5000 |

Treinamento e avaliação:

```bash
docker compose run --rm app python scripts/run_experiment.py --model cnn_1d
docker compose run --rm app python scripts/run_experiment.py --model resnet_1d --mode kfold --epochs 20
```

Comandos úteis:

```bash
docker compose logs -f app     # acompanhar os logs
docker compose down            # encerrar os serviços
```

## Execução local (sem Docker)

Requer Python 3.14 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/run_experiment.py --model cnn_1d
uv run streamlit run app/ui/app.py
```

Sem `--tracking-uri` ou `MLFLOW_TRACKING_URI`, o MLflow grava em um banco local. Para visualizar os resultados:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Uso da interface

1. Treine um modelo. A interface procura os pesos em `checkpoints/<modelo>/best_model.pt`.
2. Na barra lateral, informe sua identificação e escolha o conjunto, o modelo e o método XAI.
3. Valide os exames e use **Exportar Parquet** para gravar os resultados em `validations/exports/`.

Os treinos com `--mode kfold` geram `fold_<n>_best_model.pt`. Para usar um deles, altere o campo **Checkpoint (.pt)**.

### Como as derivações são apontadas

A interface marca até três derivações com nota a partir de 0,4 (a maior nota vale 1).

| Método | Nota por derivação |
|---|---|
| `grad_cam` | \|gradiente × entrada\| ponderado pelo mapa Grad-CAM++ |
| `lime` | não há: o método avalia intervalos de tempo em todas as derivações juntas |
| `shap` | média dos valores SHAP absolutos das janelas de cada derivação |

No SHAP, a seleção padrão da biblioteca mantém poucas características por classe, portanto várias derivações podem aparecer com nota zero. Em CPU, o cálculo por exame e a análise da coorte podem demorar.

## Opções do experimento

| Opção | Padrão | Descrição |
|---|---|---|
| `--model` | obrigatório | `cnn_1d`, `resnet_1d`, `cnn_bi_lstm` ou `inception_time` |
| `--mode` | `holdout` | `holdout` ou `kfold` |
| `--epochs` | 40 | Número de épocas |
| `--lr` | 0.001 | Taxa de aprendizado |
| `--weight-decay` | 0.0001 | Decaimento de pesos |
| `--threshold` | 0.5 | Limiar de decisão na avaliação de teste |
| `--device` | automático | `cpu` ou `cuda` |
| `--output-dir` | `checkpoints/<modelo>` | Pasta de saída |
| `--dataset-config` | `configs/dataset.yaml` | Configuração do dataset |
| `--models-config` | `configs/models.yaml` | Configuração dos modelos |
| `--tracking-uri` | variável de ambiente | Endereço do MLflow |
| `--experiment-name` | `ecg_xai_quality` | Nome do experimento |

A pasta de saída recebe os pesos, o relatório de classificação e a matriz de confusão. Executar o mesmo modelo novamente sobrescreve esses arquivos; o MLflow mantém uma cópia de cada execução.