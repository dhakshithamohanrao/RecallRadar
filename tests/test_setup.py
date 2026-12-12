from recallradar.utils.config import load_config
from recallradar.utils.paths import get_project_root, resolve


def test_project_root_holds_the_config():
    assert (get_project_root() / "config" / "config.yaml").exists()


def test_config_has_every_section():
    cfg = load_config()
    assert cfg["seed"] == 42
    assert {"paths", "scope", "split", "nlp", "clustering", "detection", "evaluation",
            "mlflow"} <= set(cfg)


def test_configured_folders_exist():
    paths = load_config()["paths"]
    for key in ("raw", "interim", "processed", "labelled", "artifacts", "models"):
        assert resolve(paths[key]).is_dir(), key
