import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. Load data
text = open("data.txt", "r", encoding="utf-8").read()

# 2. Character-level tokenizer
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor([stoi[c] for c in text], dtype=torch.long)

# 3. Batch generator
block_size = 64
batch_size = 32


def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x, y


# 4. Tiny language model
class CharLM(nn.Module):
    def __init__(self, vocab_size, embed_size=64):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_size)
        self.fc = nn.Linear(embed_size, vocab_size)

    def forward(self, x, targets=None):
        x = self.embed(x)
        logits = self.fc(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss


model = CharLM(vocab_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

# 5. Training loop
for step in range(3000):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 300 == 0:
        print(f"step {step}, loss {loss.item():.4f}")


# 6. Text generation
@torch.no_grad()
def generate(start_char, max_new_tokens=300):
    idx = torch.tensor([[stoi[start_char]]])
    for _ in range(max_new_tokens):
        logits, _ = model(idx)
        probs = torch.softmax(logits[:, -1, :], dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return "".join(itos[i.item()] for i in idx[0])


print("\n--- Generated Text ---\n")
print(generate(text[0]))
