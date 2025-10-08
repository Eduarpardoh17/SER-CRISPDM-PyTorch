
import torch
from src.train import train_epoch, eval_epoch

class Dummy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(64*64, 7)
    def forward(self, x):
        return self.fc(x.view(x.size(0), -1))

class DummyLoader:
    def __iter__(self):
        for _ in range(2):
            yield torch.randn(2,1,64,64), torch.randint(0,7,(2,))
    def __len__(self):
        return 2

def test_train_eval_epoch():
    m = Dummy()
    crit = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    tr_loss, tr_acc = train_epoch(m, DummyLoader(), crit, opt, torch.device('cpu'))
    va_loss, va_acc = eval_epoch(m, DummyLoader(), crit, torch.device('cpu'))
    assert isinstance(tr_loss, float) and 0 <= tr_acc <= 1
    assert isinstance(va_loss, float) and 0 <= va_acc <= 1
