"""验证 PEER 替换"""
import torch, sys
sys.path.insert(0, '.')
from models.peer_layer import PeerMoE, implant_peer
from transformers import AutoModel, AutoTokenizer

model = AutoModel.from_pretrained(
    'Qwen/Qwen2.5-0.5B', trust_remote_code=True, local_files_only=True
)
model.eval()
print(f'Model type: {type(model).__name__}')
print(f'Model layers: {len(model.layers)}')

for i in [22, 23]:
    old = model.layers[i].mlp
    print(f'Layer {i}: Qwen2MLP(params={sum(p.numel() for p in old.parameters()):,})')

model = implant_peer(model, layers=(22, 23))

for i in [22, 23]:
    new = model.layers[i].mlp
    dtype = next(new.parameters()).dtype
    print(f'Layer {i}: PeerMoE(params={sum(p.numel() for p in new.parameters()):,} dtype={dtype})')
    out = torch.randn(2, 896, dtype=dtype)
    result = new(out)
    print(f'  forward OK: {out.shape} -> {result.shape}')

# Full forward test
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B', trust_remote_code=True, local_files_only=True)
inp = tok('hello world', return_tensors='pt')
with torch.no_grad():
    out = model(**inp, output_hidden_states=True)
    print(f'  forward output: {out.last_hidden_state.shape}')
    print(f'  hidden states: {len(out.hidden_states)} layers')
    h24 = out.hidden_states[24].mean(dim=1)
    print(f'  layer 24 pooled: {h24.shape}')

print('\nPEER implant complete - ready for triad training')
