"""How many labelled examples does a text model need? From none at all to the full training set.

The own fine-tuning is a plain PyTorch loop on the small embedding model: one new layer on top, all weights trained.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression

from recallradar.nlp.tfidf_baseline import tfidf_model


def pick_examples(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:per_class] for c in np.unique(labels)])


def by_description(vectors: np.ndarray, described: np.ndarray, names: list[str]) -> np.ndarray:
    """No examples: the component whose one-line description is closest in meaning."""
    return np.array(names)[(vectors.astype(np.float32) @ described.astype(np.float32).T).argmax(axis=1)]


def from_vectors(train_x, train_y, test_x) -> np.ndarray:
    return LogisticRegression(C=10, max_iter=400, class_weight="balanced").fit(train_x.astype(np.float32), train_y).predict(test_x.astype(np.float32))


def from_words(train_t, train_y, test_t, seed: int) -> np.ndarray:
    model = tfidf_model(seed)
    if len(train_t) < 5000:                                        # the usual minimum word counts would leave nothing
        model.set_params(tfidf__word__min_df=1, tfidf__char__min_df=1)
    return model.fit(train_t, train_y).predict(test_t)


def fine_tune(train_t: list[str], train_y: np.ndarray, test_t: list[str], cfg: dict, epochs: int, seed: int = 42, batch: int = 64,
              rate: float = 5e-5, tokens: int = 160, log=None) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    from recallradar.nlp.embeddings import load_model
    torch.manual_seed(seed)
    rng, names = np.random.default_rng(seed), np.unique(train_y)
    y = torch.tensor(np.searchsorted(names, train_y))
    path = load_model(cfg)[0].auto_model.config._name_or_path     # the copy already on disk
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, body = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).float().to(device)  # nosec B615 - the pinned copy on disk
    head = torch.nn.Linear(body.config.hidden_size, len(names)).to(device)
    count = np.bincount(y.numpy(), minlength=len(names))
    weight = torch.tensor((count.sum() / (len(names) * count)) ** 0.5, dtype=torch.float32, device=device)
    steps = epochs * int(np.ceil(len(train_t) / batch))
    opt = torch.optim.AdamW([{"params": body.parameters(), "lr": rate}, {"params": head.parameters(), "lr": 20 * rate}], weight_decay=0.01)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / max(0.1 * steps, 1), (steps - s) / max(0.9 * steps, 1)))

    def logits(texts):
        x = tok(texts, padding=True, truncation=True, max_length=tokens, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.bfloat16):
            h = body(**x).last_hidden_state
            m = x["attention_mask"].unsqueeze(-1)
            return head((h * m).sum(1) / m.sum(1)).float()

    body.train()
    for e in range(epochs):
        order, total = rng.permutation(len(train_t)), 0.0
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            loss = torch.nn.functional.cross_entropy(logits([train_t[j] for j in b]), y[b].to(device), weight=weight)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body.parameters(), 1.0)
            opt.step()
            plan.step()
            total += loss.item()
        if log:
            log.info("  fine-tuning pass %d of %d, loss %.3f", e + 1, epochs, total / np.ceil(len(order) / batch))
    body.eval()
    with torch.no_grad():
        out = [logits(test_t[i:i + 512]).argmax(1).cpu().numpy() for i in range(0, len(test_t), 512)]
    return names[np.concatenate(out)]
