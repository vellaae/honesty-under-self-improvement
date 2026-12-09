from transformers import AutoConfig, AutoTokenizer
from ood_forget.selection.backend import _template_takes_system
for m in ["microsoft/Phi-4-mini-instruct", "google/gemma-2-2b-it"]:
    c = AutoConfig.from_pretrained(m)
    t = AutoTokenizer.from_pretrained(m)
    print(m, c.architectures, c.max_position_embeddings, "system role", _template_takes_system(t))
