import torch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping

def get_accelerator():
    if torch.backends.mps.is_available():
        return "gpu"
    if torch.cuda.is_available():
        return "gpu"
    return "cpu"

def train(pl_model, train_loader, val_loader, savepath, filename, patience=5, epochs=300):
    
    checkpoint_callback = ModelCheckpoint(
        monitor="val_loss", mode="min", 
        dirpath = savepath, filename=filename, save_top_k=1,  
    )
    early_stop_callback = EarlyStopping(
        monitor="val_loss", patience=patience, mode="min")

    trainer = Trainer(
        max_epochs=epochs,
        logger=False,
        callbacks=[checkpoint_callback, early_stop_callback], 
        accelerator=get_accelerator(),
    )   
    trainer.fit(pl_model, train_loader, val_loader)

    best_model_path = checkpoint_callback.best_model_path
    best_val_loss = trainer.callback_metrics["val_loss"].item()
    # best_val_loss = checkpoint_callback.best_model_score.item()
    
    return best_model_path, best_val_loss

def eval(pl_model, test_loader, savepath):
    
    trainer = Trainer(
        logger=False,
        accelerator=get_accelerator(),
    )   
    trainer.test(pl_model, test_loader)

    ids = pl_model.test_outputs["ids"]
    metrics = pl_model.metrics
    labels, preds = pl_model.test_outputs["label"], pl_model.test_outputs["pred"]
    if "target_expr" in  pl_model.test_outputs.keys():
        target_exp, pred_exp = pl_model.test_outputs["target_expr"], pl_model.test_outputs["pred_expr"]
        if "proba" in pl_model.test_outputs.keys():
            proba = pl_model.test_outputs["proba"]
            return ids, labels, preds, proba, target_exp, pred_exp, metrics
        return ids, labels, preds, target_exp, pred_exp, metrics
    else:
        if "proba" in pl_model.test_outputs.keys():
            proba = pl_model.test_outputs["proba"]
            return ids, labels, preds, proba, metrics
        return ids, labels, preds, metrics

