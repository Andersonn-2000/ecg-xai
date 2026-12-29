import torch
import argparse
import importlib
import mlflow

from pathlib import Path
from torch.utils.data import DataLoader

from ecg_xai.dataset.ecg_dataset import ECGDataset
from ecg_xai.dataset.splits import build_dataloaders, iter_kfold_dataset
from ecg_xai.evaluation.models_metrics import EvaluateModel
from ecg_xai.training.train import TrainModel
from ecg_xai.utils.config import set_seed, load_config
from ecg_xai.utils.dataset_config import DatasetConfig

def build_model(model_spec: dict) -> torch.nn.Module:
    module = importlib.import_module(model_spec["module"])
    module_cls = getattr(module, model_spec["class_name"])
    return module_cls(**model_spec["params"])

def parse_args() -> argparse.Namespace:
    
    parser = argparse.ArgumentParser(
        description="Treinamento e avaliação dos modelos para classificação dos traçados de ECG")
    parser.add_argument("--dataset-config", type=Path, default=Path("configs/dataset.yaml"),
                        help="Caminho para o yaml de configuração do dataset")
    parser.add_argument("--models-config", type=Path, default=Path("configs/models.yaml"),
                        help="Caminho para o yaml de configuração dos modelos")

    parser.add_argument("--model", type=str, help="Chave para o modelo em config/models.yaml")
    parser.add_argument("--mode", type=str, choices=("holdout", "kfold"), default="holdout", help="Estratégia de validação")
    parser.add_argument("--epochs", type=int, default=40, help="Numero de epocas de treino")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--threshold", type=float, default=0.5, help="limiar de decisão")
    parser.add_argument("--device", type=str, default="cpu" if torch.cuda.is_available() else "gpu", help="dispositivo de excecução")
    parser.add_argument("--output-dir", type=Path, default=None, help="diretorio de saida")
    parser.add_argument("--tracking-uri", type=Path, default=None, help="URI do MLFlow")
    parser.add_argument("--experiment-name", type=str, default="ecg_xai_quality", help="Nome do experimento no MLFlow")

    return parser.parse_args()

def evaluate_on_test(model_spec: dict, checkpoint_path: Path,
                     test_loader: DataLoader, device: str,
                     class_names: tuple[int, ...], threshold: float,
                     output_dir: Path, prefix: str = "") -> None:
    
    model = build_model(model_spec=model_spec)
    evaluator = EvaluateModel(model=model, test_loader=test_loader,
                              device=device, classes=[str(c) for c in class_names],
                              threshold=threshold)

    evaluator.load_weights(checkpoint_path=checkpoint_path)

    report = evaluator.save_report(output_dir / f"{prefix}_classification_report.txt")
    evaluator.conf_matrix(output_dir / f"{prefix}_confusion_matrix.png")

    print("Avaliando o desempenho do modelo no conjunto de teste")
    print(report)
    print(f"Report salvo em {output_dir} / {prefix}_classification_report.txt")
    print(f"Matriz de confusão salava em {output_dir} / {prefix}_confusion_matrix.png")

def run_holdout(ds_config_raw: dict,
                dataset_config: DatasetConfig,
                model_spec: dict,
                args: argparse.Namespace,
                output_dir: Path) -> None:
    
    splits_cfg = ds_config_raw.get("splits", {})
    dataloaders_cfg = ds_config_raw.get("dataloaders", {})

    loaders = build_dataloaders(config=dataset_config,
                                val_size=float(splits_cfg.get("val_size", 0.15)),
                                batch_size=int(dataloaders_cfg.get("batch_size", 32)),
                                num_workers=int(dataloaders_cfg.get("num_workers", 4)),
                                pin_memory=bool(dataloaders_cfg.get("pin_memory", False)),
                                seed=int(splits_cfg.get("seed", 42)))

    try:
        checkpoint_path = output_dir / "best_model.pt"
        model = build_model(model_spec)
        trainer = TrainModel(model=model, train_loader=loaders.train,
                             val_loader=loaders.val, device=args.device,
                             lr=args.lr, weight_decay=args.weight_decay,
                             checkpoint_path=checkpoint_path)

        trainer.fit(epochs=args.epochs)

        evaluate_on_test(model_spec=model_spec, checkpoint_path=checkpoint_path,
                         test_loader=loaders.test, device=args.device,
                         class_names=dataset_config.class_names, threshold=args.threshold,
                         output_dir=output_dir)

    finally:
        loaders.train_dataset.close()
        loaders.val_dataset.close()
        loaders.test_dataset.close()

def run_kfold(ds_cfg_raw: dict, dataset_cfg: DatasetConfig,
            model_spec: dict, args: argparse.Namespace, output_dir: Path) -> None:
    
    kfold_cfg = ds_cfg_raw.get("splits", {}).get("kfold", {})
    dl_cfg = ds_cfg_raw.get("dataloader", {})

    n_splits = int(kfold_cfg.get("n_splits", 5))
    seed = int(kfold_cfg.get("seed", 42))
    batch_size = int(dl_cfg.get("batch_size", 32))
    num_workers = int(dl_cfg.get("num_workers", 4))
    pin_memory = bool(dl_cfg.get("pin_memory", False))

    test_ds = ECGDataset(h5_path=dataset_cfg.test_h5_path, parquet_path=dataset_cfg.test_parquet_path,
        target_length=dataset_cfg.target_length, signal_group=dataset_cfg.signal_group,
        id_col=dataset_cfg.id_col, label_col=dataset_cfg.label_col,
        canonical_leads=dataset_cfg.canonical_leads, normalize_per_lead=dataset_cfg.normalize_per_lead
    )

    test_loader = DataLoader(dataset=test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory,
                             persistent_workers=num_workers > 0
    )

    try:
        for fold, train_ds, val_ds in iter_kfold_dataset(config=dataset_cfg, n_splits=n_splits, seed=seed):
            print(f"Fold {fold + 1}/{n_splits}")
            train_loader = DataLoader(dataset=train_ds, batch_size=batch_size,
                shuffle=True, num_workers=num_workers, pin_memory=pin_memory,
                persistent_workers=num_workers > 0
            )
            val_loader = DataLoader(dataset=val_ds, batch_size=batch_size,
                shuffle=False, num_workers=num_workers, pin_memory=pin_memory,
                persistent_workers=num_workers > 0
            )

            try:
                checkpoint_path = output_dir / f"fold_{fold}_best_model.pt"
                model = build_model(model_spec)
                trainer = TrainModel(model=model, train_loader=train_loader,
                    val_loader=val_loader, device=args.device,
                    lr=args.lr, weight_decay=args.weight_decay,
                    checkpoint_path=checkpoint_path
                )
                trainer.fit(epochs=args.epochs)

                evaluate_on_test(model_spec=model_spec, checkpoint_path=checkpoint_path,
                    test_loader=test_loader, device=args.device,
                    class_names=dataset_cfg.class_names, threshold=args.threshold,
                    output_dir=output_dir, prefix=f"fold_{fold}_",
                )

            finally:
                train_ds.close()
                val_ds.close()
    finally:
        test_ds.close()


def main() -> None:
    args = parse_args()

    ds_config_raw = load_config(args.dataset_config)
    models_config_raw = load_config(args.models_config)["models"]

    if args.model not in models_config_raw:
        raise ValueError(f"Modelo nao encontrado")

    dataset_config = DatasetConfig.from_dict(ds_config_raw)
    model_spec = models_config_raw[args.model]

    seed = int(ds_config_raw.get("splits", {}).get("seed", 42))
    set_seed(seed)

    output_dir = args.output_dir or (dataset_config.checkpoints_dir / args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Modelo: {args.model} | Modo: {args.mode} | Device: {args.device}")
    print(f"Saída: {output_dir}")

    if args.mode == "holdout":
        run_holdout(ds_config_raw, dataset_config, model_spec, args, output_dir)
    else:
        run_kfold(ds_config_raw, dataset_config, model_spec, args, output_dir)

if __name__ == "__main__":
    main()


