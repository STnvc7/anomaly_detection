import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    classifier = instantiate(cfg.classifier)
    dataloader = instantiate(cfg.dataloader)

    train_entries = dataloader.train_entries()
    classifier.fit(train_entries)
    
    test_entries = dataloader.test_entries()
    classifier.predict(test_entries)


if __name__ == "__main__":
    main()
