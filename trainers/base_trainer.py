class BaseTrainer:
    def __init__(
        self,
        config,
        model,
        processor=None,
        train_loader=None,
        val_loader=None,
        test_loader=None,
        run=None,
    ):
        self.config = config
        self.model = model
        self.processor = processor

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.run = run

    def train(self):
        raise NotImplementedError

    def val(self):
        raise NotImplementedError

    def test(self):
        raise NotImplementedError

    def fit(self):
        self.train()

        if self.val_loader is not None:
            self.val()

        if self.test_loader is not None:
            self.test()