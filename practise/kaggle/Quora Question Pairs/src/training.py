import torch

def train_one_epoch(model, train_loader, optimizer, device):
    model.train()

    loses = 0.0
    n = 0

    for batch in train_loader:
        batch = batch.to(device)

        optimizer.zero_grad()

        outs = model(**batch)
        loss = outs.loss
        loses += loss.item() * batch["labels"].size(0)
        n += batch["labels"].size(0)
        
        loss.backward()
        optimizer.step()

    return loses / n


def evaluate(model, val_loader, device):
    model.eval()
    y_true = []
    y_proba = []


    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            labels = batch["labels"]
            y_true.extend(labels.cpu().tolist())

            outs = model(**batch)
            probas = outs.logits.softmax(dim=-1)[:, 1]
            y_proba.extend(probas.cpu().tolist())

    return y_true, y_proba
