"""Roda o MOSS-Music numa música. Usa o Python da IA, não o do Raio-X; quem chama é o ia.py.

Uso: ia_modelo.py <pasta da IA> <som wav> <cortes da letra, em JSON>. Escreve um JSON por linha.
"""

import json
import os
import re
import sys

os.environ |= {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
PASTA, SOM, CORTES = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
sys.path.insert(0, os.path.join(PASTA, "MOSS-Music"))

import soundfile  # noqa: E402
import torch  # noqa: E402
from transformers import BitsAndBytesConfig, Qwen2Tokenizer, StoppingCriteria, StoppingCriteriaList  # noqa: E402
from transformers.integrations import sdpa_attention  # noqa: E402

from src.modeling_moss_music import MossMusicModel  # noqa: E402
from src.processing_moss_music import MossMusicProcessor  # noqa: E402

PESOS = os.path.join(PASTA, "pesos")
PARTES = (
    "Divida esta música em partes: intro, verso, pré-refrão, refrão, ponte, solo e final. "
    "Escreva uma parte por linha, do começo ao fim da música, no formato [mm:ss - mm:ss] nome da parte: o que acontece nela."
)
LETRA = (
    "Transcreva a letra completa desta música, que é cantada em português do Brasil. "
    "Escreva uma linha por verso cantado, na ordem, cada uma começando com o tempo de início no formato [mm:ss]. "
    "Não traduza e não invente: escreva só o que é cantado."
)


def dizer(**recado):
    print(json.dumps(recado), flush=True)


def em_laco(texto):
    """A mesma linha (sem o tempo) 20 vezes seguidas, ou o mesmo pedaço curto sem parar."""
    linhas = [s for s in (re.sub(r"\[[^\]]*\]", "", x).strip() for x in texto.splitlines()) if s]
    if len(linhas) >= 20 and len(set(linhas[-20:-1])) == 1:
        return True
    return re.search(r"(.{2,40}?)\1{24,}$", texto[-1200:], re.S) is not None


class PararLaco(StoppingCriteria):
    def __init__(self, proc, inicio):
        self.proc, self.inicio = proc, inicio

    def __call__(self, ids, scores, **resto):
        n = ids.shape[1] - self.inicio
        parar = n > 0 and n % 50 == 0 and em_laco(self.proc.decode(ids[0, self.inicio :], skip_special_tokens=True))
        return torch.full((ids.shape[0],), parar, device=ids.device, dtype=torch.bool)


def carregar():
    torch.cuda.set_per_process_memory_fraction(0.82)  # faltou memória: erro claro, em vez de travar o computador
    fora = ["audio_encoder", "audio_adapter", "deepstack_audio_merger_list", "lm_head"]
    quatro_bits = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=fora)
    modelo = MossMusicModel.from_pretrained(PESOS, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quatro_bits).eval()
    # No Windows o PyTorch não tem flash attention, e o modo eficiente recusa o agrupamento (gqa) que o
    # transformers pede. Sem ele a conta é a mesma; com ele sobram os modos que gastam 1,8 GB ou andam a 2 palavras/s.
    sdpa_attention.use_gqa_in_sdpa = lambda *a, **k: False
    torch.backends.cuda.enable_math_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    # só a última posição vira palavra: economiza 1 GB com a música inteira
    modelo.lm_head.register_forward_pre_hook(lambda m, entrada: (entrada[0][:, -1:, :],))
    return modelo


def perguntar(modelo, proc, som, pedido, maximo):
    entrada = proc(text=pedido, audios=[som], return_tensors="pt").to(modelo.lm_head.weight.device)
    entrada["audio_data"] = entrada["audio_data"].to(torch.bfloat16)
    entrada["audio_input_mask"] = entrada["input_ids"] == proc.audio_token_id
    inicio = entrada["input_ids"].shape[1]
    with torch.no_grad():
        ids = modelo.generate(**entrada, max_new_tokens=maximo, do_sample=False, use_cache=True, pad_token_id=151643,
                              stopping_criteria=StoppingCriteriaList([PararLaco(proc, inicio)]))
    return proc.decode(ids[0, inicio:], skip_special_tokens=True)


def main():
    som, taxa = soundfile.read(SOM, dtype="float32")
    assert taxa == 16000 and som.ndim == 1
    # direto pela classe do Qwen: o from_pretrained deles pede para executar código baixado com os pesos
    proc = MossMusicProcessor(Qwen2Tokenizer.from_pretrained(PESOS), enable_time_marker=True)
    modelo = carregar()
    dizer(passo="Ouvindo as partes da música")
    dizer(partes=perguntar(modelo, proc, som, PARTES, 900))
    pares = list(zip(CORTES, CORTES[1:]))
    for i, (a, b) in enumerate(pares, 1):
        dizer(passo=f"Escrevendo a letra, pedaço {i} de {len(pares)}")
        dizer(letra=perguntar(modelo, proc, som[int(a * taxa) : int(b * taxa)], LETRA, 700))


if __name__ == "__main__":
    main()
