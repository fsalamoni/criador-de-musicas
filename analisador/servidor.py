"""Servidor local: recebe a música, devolve o relatório e guarda o histórico.

O áudio fica só em arquivo temporário durante a análise. O que se guarda é o relatório.
"""

import json
import os
import re
import shutil
import socket
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import motor

PASTA = Path(os.environ.get("ANALISADOR_PASTA", Path.home() / "Analisador de hits"))
LIMITE = 200 * 1024 * 1024

app = FastAPI(title="Analisador de potencial de hit", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
uma_por_vez = threading.Lock()  # ponytail: uma análise por vez; fila quando houver vários usuários


@app.middleware("http")
async def recusar_envio_grande(pedido: Request, seguir):
    if int(pedido.headers.get("content-length") or 0) > LIMITE:
        return JSONResponse({"detail": "O arquivo passa de 200 MB."}, 413)
    return await seguir(pedido)


def segundos(texto):
    """Aceita "1:05", "65" ou vazio."""
    texto = texto.strip()
    if not texto:
        return None
    achado = re.fullmatch(r"(?:(\d{1,2}):)?(\d{1,3})", texto)
    if not achado:
        raise HTTPException(422, "Escreva o tempo como 1:05.")
    return int(achado[1] or 0) * 60.0 + int(achado[2])


def sem_numero_da_faixa(nome):
    """Tira "12. ", "03 - " ou "03_" do nome do arquivo, mas não mexe em "99 problemas"."""
    return re.sub(r"^\d{1,3}(?:\s*[.)]\s+|\s+-\s+|_+|[.)](?=[^\W\d_]))(?=.*[^\W\d_])", "", nome)


@app.get("/")
def pagina():
    return FileResponse(Path(__file__).with_name("pagina.html"), headers={"Cache-Control": "no-cache"})


@app.post("/api/analises")
def criar(
    arquivo: Annotated[UploadFile, File()],
    titulo: Annotated[str, Form(max_length=200)] = "",
    genero: Annotated[str, Form(max_length=60)] = "",
    letra: Annotated[str, Form(max_length=20000)] = "",
    instrumental: Annotated[bool, Form()] = False,
    voz_em: Annotated[str, Form(max_length=8)] = "",
    refroes_em: Annotated[str, Form(max_length=120)] = "",
):
    voz = segundos(voz_em)
    refroes = [segundos(t) for t in re.split(r"[,;\s]+", refroes_em) if t]
    titulo = titulo.strip() or sem_numero_da_faixa(Path(arquivo.filename or "Sem título").stem)
    with tempfile.TemporaryDirectory() as pasta:
        caminho = Path(pasta) / "musica"
        with caminho.open("wb") as destino:
            shutil.copyfileobj(arquivo.file, destino)
        do_arquivo = not instrumental and not letra.strip() and motor.letra_do_arquivo(caminho)
        letra = do_arquivo or letra
        try:
            with uma_por_vez:
                relatorio = motor.analisar(
                    caminho, letra=letra, titulo=titulo, instrumental=instrumental, voz_em=voz, refroes_em=refroes
                )
        except motor.ErroDeAudio as erro:
            raise HTTPException(422, str(erro)) from None
    relatorio |= {
        "id": uuid.uuid4().hex,
        "titulo": titulo,
        "genero": genero.strip(),
        "letra": letra,
        "letra_do_arquivo": bool(do_arquivo),
        "instrumental": instrumental,
        "quando": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    PASTA.mkdir(parents=True, exist_ok=True)
    (PASTA / f"{relatorio['id']}.json").write_text(json.dumps(relatorio, ensure_ascii=False), encoding="utf-8")
    return relatorio


@app.get("/api/analises")
def listar():
    resumo = []
    for arquivo in PASTA.glob("*.json"):
        try:
            dados = json.loads(arquivo.read_text(encoding="utf-8"))
            resumo.append({campo: dados[campo] for campo in ("id", "titulo", "genero", "nota", "quando")})
        except (ValueError, KeyError, TypeError, OSError):
            continue  # arquivo estranho na pasta não pode derrubar o histórico
    return sorted(resumo, key=lambda x: x["quando"], reverse=True)


@app.get("/api/analises/{codigo}")
def abrir(codigo: str):
    caminho = PASTA / f"{codigo}.json"
    if not re.fullmatch(r"[0-9a-f]{32}", codigo) or not caminho.is_file():
        raise HTTPException(404, "Relatório não encontrado.")
    return FileResponse(caminho, media_type="application/json")


def main():
    import uvicorn
    import webbrowser

    porta = int(os.environ.get("ANALISADOR_PORTA", "8770"))
    with socket.socket() as teste:
        if teste.connect_ex(("127.0.0.1", porta)) == 0:  # já aberto: só mostra a página
            webbrowser.open(f"http://127.0.0.1:{porta}")
            return
    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{porta}"]).start()
    uvicorn.run(app, host="127.0.0.1", port=porta, log_level="warning")


if __name__ == "__main__":
    main()
