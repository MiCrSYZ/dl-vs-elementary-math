import math, sys, random
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(42)
random.seed(42)

#Vocab
chars = ['0','1','2','3','4','5','6','7','8','9','.','x','=',' ','-']
special_tokens = ['<PAD>', '<SOS>', '<EOS>']
vocab = special_tokens + chars
char_to_idx = {c:i for i,c in enumerate(vocab)}
idx_to_char = {i:c for i,c in enumerate(vocab)}
pad_idx = char_to_idx['<PAD>']
sos_idx = char_to_idx['<SOS>']
eos_idx = char_to_idx['<EOS>']
vocab_size = len(vocab)

#Data
def float_to_str(x, max_len=5, max_decimals=4):
    s = str(round(x, max_decimals))
    if '.' in s:
        s = s.rstrip('0').rstrip('.')
    return s.zfill(max_len)

def generate_data(num_samples=10000, a_range=(0.1, 10.0), b_range=(-10.0, 10.0)):
    data = []
    for _ in range(num_samples):
        a = random.uniform(*a_range)
        if abs(a) < 1e-5: a = 1.0
        b = random.uniform(*b_range)
        x = b / a
        eq_str = f"{float_to_str(a)}x={float_to_str(b)}"
        sol_str = f"x={float_to_str(x)}"
        src_seq = [char_to_idx[c] for c in eq_str]
        tgt_seq = [sos_idx] + [char_to_idx[c] for c in sol_str] + [eos_idx]
        data.append((torch.tensor(src_seq), torch.tensor(tgt_seq)))
    return data

#Model
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, nhead=4, max_len=50):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=2, num_decoder_layers=2,
            dim_feedforward=64, dropout=0.1, batch_first=True
        )
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, src, tgt):
        src_pos = torch.arange(0, src.size(1), device=src.device).unsqueeze(0)
        tgt_pos = torch.arange(0, tgt.size(1), device=tgt.device).unsqueeze(0)
        src_emb = self.embed(src) + self.pos_embed(src_pos)
        tgt_emb = self.embed(tgt) + self.pos_embed(tgt_pos)

        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(src.device)
        src_pad_mask = (src == pad_idx)
        tgt_pad_mask = (tgt == pad_idx)

        out = self.transformer(
            src_emb, tgt_emb,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_pad_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask
        )
        return self.log_softmax(self.fc_out(out))

#Training
def collate_fn(batch):
    src_list, tgt_list = zip(*batch)
    max_src = max(len(s) for s in src_list)
    max_tgt = max(len(t) for t in tgt_list)

    padded_src = torch.full((len(batch), max_src), pad_idx, dtype=torch.long)
    padded_tgt = torch.full((len(batch), max_tgt), pad_idx, dtype=torch.long)

    for i, (s,t) in enumerate(zip(src_list,tgt_list)):
        padded_src[i,:len(s)] = s
        padded_tgt[i,:len(t)] = t

    decoder_in = padded_tgt[:,:-1]
    target = padded_tgt[:,1:]
    return padded_src.to(device), decoder_in.to(device), target.to(device)

def train_transformer(epochs=800, num_samples=10000, batch_size=64, lr=1e-3, print_every=50):
    data = generate_data(num_samples)
    model = TinyTransformer(vocab_size).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.NLLLoss(ignore_index=pad_idx)

    for ep in range(1, epochs+1):
        random.shuffle(data)
        total_loss = 0
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            src, dec_in, target = collate_fn(batch)
            log_probs = model(src, dec_in)
            loss = criterion(log_probs.permute(0,2,1), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if print_every and ep % print_every == 0:
            print(f"Epoch {ep}/{epochs}, Loss={total_loss/len(data)*batch_size:.4f}")
    return model

#Inference
def decode_sequence(model, src, max_len=15):
    model.eval()
    src = src.unsqueeze(0).to(device)  # add batch
    src_pos = torch.arange(0, src.size(1), device=src.device).unsqueeze(0)
    src_emb = model.embed(src)+model.pos_embed(src_pos)
    src_mask = (src==pad_idx)

    memory = model.transformer.encoder(src_emb, src_key_padding_mask=src_mask)

    dec_input = torch.tensor([[sos_idx]], device=device)
    output_chars = []
    for _ in range(max_len):
        pos = torch.arange(0, dec_input.size(1), device=device).unsqueeze(0)
        tgt_emb = model.embed(dec_input)+model.pos_embed(pos)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(dec_input.size(1)).to(device)
        dec_out = model.transformer.decoder(
            tgt_emb, memory, tgt_mask=tgt_mask, memory_key_padding_mask=src_mask
        )
        logit = model.fc_out(dec_out[:,-1,:])  # (batch, vocab)
        next_idx = logit.argmax(-1).item()
        if next_idx == eos_idx: break
        output_chars.append(idx_to_char[next_idx])
        dec_input = torch.cat([dec_input, torch.tensor([[next_idx]], device=device)], dim=1)
    return ''.join(output_chars)

def train_transformer_demo(
    epochs=800,
    num_samples=10000,
    batch_size=64,
    lr=1e-3,
    print_every=50,
    test_eq="02.00x=01.00",
):
    model = train_transformer(
        epochs=epochs,
        num_samples=num_samples,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
    )
    src = torch.tensor([char_to_idx[c] for c in test_eq], dtype=torch.long)
    pred = decode_sequence(model, src)
    print(f"Equation: {test_eq}")
    print(f"Predicted: {pred}")
    return pred


#Demo
if __name__ == "__main__":
    train_transformer_demo(epochs=800)
