"""Pede versos novos à IA de letras instalada no computador (um modelo GGUF no llama.cpp).

Roda como processo à parte, aberto pelo vigia de `ia.py`, e só com a biblioteca padrão.
"""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PASTA = Path(os.environ.get("ANALISADOR_VERSOS") or Path(__file__).resolve().parents[2] / "IA de letras")
PEDIDO = """Você é letrista e revisor de canções brasileiras. Leia a letra inteira. Escolha de 3 a 5 versos que podem melhorar: clichê, palavra vaga, frase comprida ou difícil de cantar, rima forçada. Não mexa nos versos que já são fortes. Para cada um, escreva uma versão nova que mantenha o sentido, a voz do autor, a rima com os versos vizinhos e quase o mesmo número de sílabas. Use português do Brasil natural, correto e cantável. Não inverta o sentido e não invente fatos novos. Responda em JSON: lista de {"verso": cópia exata, "novo": texto, "motivo": uma frase curta}.

Letra:
"""
FORMATO = {
    "type": "array", "minItems": 1, "maxItems": 5,
    "items": {"type": "object", "properties": {c: {"type": "string"} for c in ("verso", "novo", "motivo")},
              "required": ["verso", "novo", "motivo"], "additionalProperties": False},
}


def programa_e_modelo(pasta):
    """(llama-server, modelo.gguf) ou None se faltar algum."""
    programa = next(pasta.rglob("llama-server.exe" if os.name == "nt" else "llama-server"), None)
    modelo = next((p for p in sorted(pasta.rglob("*.gguf")) if "mmproj" not in p.name), None)
    return (programa, modelo) if programa and modelo else None


def instalada():
    return programa_e_modelo(PASTA) is not None


def comando(letra):
    return [sys.executable, "-X", "utf8", __file__, str(PASTA), str(letra)]


def main(pasta, letra):
    programa, modelo = programa_e_modelo(Path(pasta))
    abrir = urllib.request.build_opener(urllib.request.ProxyHandler({})).open  # é neste computador: sem proxy
    with socket.socket() as livre:
        livre.bind(("127.0.0.1", 0))
        porta = livre.getsockname()[1]
    endereco = f"http://127.0.0.1:{porta}"
    texto = Path(letra).read_text(encoding="utf-8")
    servidor = subprocess.Popen(
        [str(programa), "-m", str(modelo), "--host", "127.0.0.1", "--port", str(porta), "-ngl", "99", "-c", "12288", "-np", "1", "--jinja", "--reasoning-budget", "0"],
        stdin=subprocess.DEVNULL, stdout=sys.stderr)
    try:
        while True:  # quem limita o tempo total é o vigia
            if servidor.poll() is not None:
                raise SystemExit("O llama-server fechou antes de responder.")
            try:
                abrir(f"{endereco}/health", timeout=5).close()
                break
            except OSError:
                time.sleep(0.5)
        print(json.dumps({"passo": "Escrevendo os versos"}), flush=True)
        corpo = {
            "messages": [{"role": "user", "content": PEDIDO + texto}],
            "temperature": 0.7, "seed": secrets.randbelow(2**31), "max_tokens": 2000,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "versos", "schema": FORMATO}},
        }
        pedido = urllib.request.Request(f"{endereco}/v1/chat/completions", json.dumps(corpo).encode(), {"Content-Type": "application/json"})
        with abrir(pedido, timeout=600) as resposta:
            conteudo = json.load(resposta)["choices"][0]["message"]["content"]
        print(json.dumps({"versos": json.loads(conteudo)}), flush=True)
    finally:
        servidor.kill()
        servidor.wait()


if __name__ == "__main__":
    main(*sys.argv[1:])
