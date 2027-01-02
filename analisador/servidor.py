"""Servidor local: recebe a música, devolve o relatório e guarda o histórico.

O áudio fica só em arquivo temporário enquanto é analisado. O que se guarda é o relatório.
"""

import hashlib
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

import librosa
import soundfile
from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import hits, ia, motor, sugestoes, versos

PASTA = Path(os.environ.get("ANALISADOR_PASTA", Path.home() / "Analisador de hits"))
LIMITE = 200 * 1024 * 1024
OCUPADA = "A IA já está trabalhando em uma música. Espere terminar."

app = FastAPI(title="Analisador de potencial de hit", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
uma_por_vez = threading.Lock()  # ponytail: uma análise por vez; fila quando houver vários usuários
ia_ocupada = threading.Lock()
trocar_versos = threading.Lock()
escuta = {"estado": None}  # a última vez que uma IA trabalhou: "ouvindo", "pronto" ou "erro"


@app.middleware("http")
async def recusar_envio(pedido: Request, seguir):
    if int(pedido.headers.get("content-length") or 0) > LIMITE:
        return JSONResponse({"detail": "O arquivo passa de 200 MB."}, 413)
    if pedido.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none") and pedido.method == "POST":
        return JSONResponse({"detail": "Pedido vindo de outro site."}, 403)  # ninguém de fora pausa o ACE Music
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


def caminho_do_relatorio(codigo):
    caminho = PASTA / f"{codigo}.json"
    if not re.fullmatch(r"[0-9a-f]{32}", codigo) or not caminho.is_file():
        raise HTTPException(404, "Relatório não encontrado.")
    return caminho


def ler_relatorio(codigo):
    return json.loads(caminho_do_relatorio(codigo).read_text(encoding="utf-8"))


def guardar(relatorio):
    PASTA.mkdir(parents=True, exist_ok=True)
    (PASTA / f"{relatorio['id']}.json").write_text(json.dumps(relatorio, ensure_ascii=False), encoding="utf-8")


def marca_do_arquivo(caminho):
    with caminho.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()[:32]


def ler_base():
    itens = []
    for arquivo in (PASTA / "base de hits").glob("*.json"):
        try:
            item = json.loads(arquivo.read_text(encoding="utf-8"))
            if {"id", "titulo", "genero"} <= item.keys() and {c[0] for c in hits.CAMPOS} <= item["numeros"].keys():
                itens.append(item)
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            continue  # arquivo estranho na pasta não pode derrubar a análise
    return sorted(itens, key=lambda x: x["titulo"].lower())


@app.get("/api/base")
def ver_base():
    return {"minimo": hits.MINIMO, "hits": [{c: h[c] for c in ("id", "titulo", "genero")} for h in ler_base()]}


@app.post("/api/base")
def juntar_a_base(arquivo: Annotated[UploadFile, File()], genero: Annotated[str, Form(max_length=60)]):
    """Mede um hit que a pessoa tem e guarda só os números. O mesmo arquivo de novo troca o registro anterior."""
    if not hits.grupo(genero.strip()):
        raise HTTPException(422, "Escolha o gênero da base.")
    with tempfile.TemporaryDirectory() as pasta:
        caminho = Path(pasta) / "musica"
        with caminho.open("wb") as destino:
            shutil.copyfileobj(arquivo.file, destino)
        try:
            with uma_por_vez:
                numeros = motor.avaliar(motor.medir(*motor.ler(caminho)))["numeros"]
        except motor.ErroDeAudio as erro:
            raise HTTPException(422, str(erro)) from None
        item = {"id": marca_do_arquivo(caminho), "titulo": sem_numero_da_faixa(Path(arquivo.filename or "Sem título").stem),
                "genero": hits.grupo(genero.strip()), "numeros": numeros}
    (PASTA / "base de hits").mkdir(parents=True, exist_ok=True)
    (PASTA / "base de hits" / f"{item['id']}.json").write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
    return item


@app.delete("/api/base/{codigo}", status_code=204)
def tirar_da_base(codigo: str):
    caminho = PASTA / "base de hits" / f"{codigo}.json"
    if not re.fullmatch(r"[0-9a-f]{32}", codigo) or not caminho.is_file():
        raise HTTPException(404, "Este hit não está mais na base.")
    caminho.unlink()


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
    ia_de: Annotated[str, Form(max_length=32)] = "",
    com_ia: Annotated[bool, Form()] = False,
):
    """Analisa e devolve o relatório. Com `com_ia`, responde logo e a IA segue ouvindo: ver `/api/ia`.

    `ia_de` é o relatório de onde reaproveitar o que as IAs já fizeram, para recalcular sem pedir de novo.
    """
    voz = segundos(voz_em)
    refroes = [segundos(t) for t in re.split(r"[,;\s]+", refroes_em) if t]
    titulo = titulo.strip() or sem_numero_da_faixa(Path(arquivo.filename or "Sem título").stem)
    dados = {"titulo": titulo, "genero": genero.strip(), "letra": letra, "instrumental": instrumental}
    antigo = ler_relatorio(ia_de) if ia_de else {}
    dados["versos"] = antigo.get("versos") or []
    if com_ia and not ia.instalada():
        raise HTTPException(422, "A IA não está instalada neste computador.")
    if com_ia and not ia_ocupada.acquire(blocking=False):
        raise HTTPException(409, OCUPADA)
    try:
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "musica"
            with caminho.open("wb") as destino:
                shutil.copyfileobj(arquivo.file, destino)
            dados["marca"] = marca_do_arquivo(caminho)
            dados["do_arquivo"] = "" if instrumental or letra.strip() else motor.letra_do_arquivo(caminho)
            try:
                with uma_por_vez:
                    audio, sr = motor.ler(caminho)
                    medidas = motor.medir(audio, sr)
            except motor.ErroDeAudio as erro:
                raise HTTPException(422, str(erro)) from None
        if not com_ia:
            return relatar(medidas, dados, voz, refroes, antigo.get("ia"))
        escuta.clear()
        escuta.update(estado="ouvindo", passo="Preparando")
        threading.Thread(target=ouvir_com_ia, args=(audio, sr, medidas, dados, voz, refroes), daemon=True).start()
    except BaseException:
        if com_ia:
            ia_ocupada.release()
        raise
    return JSONResponse(escuta, 202)


def relatar(medidas, dados, voz, refroes, ouvido=None):
    """Dá a nota e guarda o relatório. O que a pessoa informou vale mais que o que a IA ouviu."""
    ouvido = ouvido or {"partes": [], "refroes": [], "letra": ""}
    da_ia = {"refroes": bool(ouvido["refroes"]) and not refroes, "letra": False}
    letra = dados["letra"]
    if not dados["instrumental"] and not letra.strip():
        letra = dados["do_arquivo"] or ouvido["letra"]
        da_ia["letra"] = bool(letra) and not dados["do_arquivo"]
    genero = hits.grupo(dados["genero"])
    base = [h["numeros"] for h in ler_base() if h["genero"] == genero and h["id"] != dados["marca"]]  # não se compara com ela mesma
    relatorio = motor.avaliar(
        medidas, letra=motor.medir_letra(letra, dados["titulo"]), titulo=dados["titulo"],
        instrumental=dados["instrumental"], voz_em=voz, refroes_em=refroes or ouvido["refroes"],
        comparar=lambda numeros: hits.comparar(numeros, base))
    relatorio |= {
        "id": uuid.uuid4().hex,
        "titulo": dados["titulo"],
        "genero": dados["genero"],
        "base": {"genero": genero, "hits": len(base), "minimo": hits.MINIMO},
        "letra": letra,
        "letra_do_arquivo": bool(dados["do_arquivo"]),
        "letra_da_ia": da_ia["letra"],
        "refroes_informados": bool(refroes),
        "refroes_da_ia": da_ia["refroes"],
        "ia": ouvido if ouvido["partes"] else None,
        "instrumental": dados["instrumental"],
        "quando": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    relatorio["sugestoes"] = sugestoes.sugerir(relatorio)
    relatorio["versos"] = sugestoes.conferir_versos([], letra, dados["versos"])
    guardar(relatorio)
    return relatorio


def ouvir_com_ia(audio, sr, medidas, dados, voz, refroes):
    duracao = medidas["duracao"]
    falta_letra = not (dados["instrumental"] or dados["letra"].strip() or dados["do_arquivo"])
    try:
        with tempfile.TemporaryDirectory() as pasta:
            som = Path(pasta) / "som.wav"
            soundfile.write(som, librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=16000), 16000)
            resposta = ia.ouvir(som, falta_letra, lambda passo: escuta.update(passo=passo))
        partes = ia.ler_partes(resposta["partes"], duracao)
        if not partes:
            raise ia.ErroDaIA(" ".join(filter(None, ["A IA respondeu de um jeito que não deu para usar. Nada mudou.", resposta["aviso"]])))
        inicios = [p["em"] for p in partes if p["nome"] == "Refrão"]
        ouvido = {
            "partes": partes,
            # com um refrão só, a estimativa do som, que exige repetição, é mais segura
            "refroes": motor.encostar_na_virada(medidas["timbre"], inicios) if len(inicios) > 1 else [],
            "letra": ia.ler_letra(resposta["letra"]),
        }
        relatorio = relatar(medidas, dados, voz, refroes, ouvido)
        escuta.update(estado="pronto", id=relatorio["id"], aviso=resposta["aviso"])
    except ia.ErroDaIA as erro:
        escuta.update(estado="erro", erro=str(erro))
    except Exception as erro:  # a página espera uma resposta: nunca deixar "ouvindo" para sempre
        escuta.update(estado="erro", erro=f"A IA falhou: {erro}")
    finally:
        ia_ocupada.release()


@app.post("/api/analises/{codigo}/versos", status_code=202)
def pedir_versos(codigo: str):
    """Responde logo; a IA segue escrevendo: ver `/api/ia`. Os versos aceitos ficam, os outros dão lugar aos novos."""
    relatorio = ler_relatorio(codigo)
    if not relatorio.get("sugestoes") or relatorio["instrumental"] or not relatorio["letra"].strip():
        raise HTTPException(422, "Este relatório não tem letra. Analise de novo com a letra colada.")
    if not versos.instalada():
        raise HTTPException(422, "A IA de versos não está instalada neste computador.")
    if not ia_ocupada.acquire(blocking=False):
        raise HTTPException(409, OCUPADA)
    escuta.clear()
    escuta.update(estado="ouvindo", passo="Preparando")
    threading.Thread(target=escrever_versos, args=(codigo, relatorio["letra"]), daemon=True).start()
    return escuta


def escrever_versos(codigo, letra):
    try:
        with tempfile.TemporaryDirectory() as pasta:
            entrada = Path(pasta) / "letra.txt"
            entrada.write_text(letra, encoding="utf-8")
            resposta, erro = ia.chamar(versos.comando(entrada), entrada, versos.PASTA / "raio-x.log", lambda passo: escuta.update(passo=passo), memoria_mb=7600)
        if "versos" not in resposta:
            raise ia.ErroDaIA(" ".join(filter(None, [erro or "A IA parou sem responder.", resposta["aviso"]])))
        with trocar_versos:
            relatorio = ler_relatorio(codigo)
            aceitos = [v for v in relatorio.get("versos") or [] if v["aceito"]]
            relatorio["versos"] = sugestoes.conferir_versos(resposta["versos"], letra, aceitos)
            guardar(relatorio)
        if len(relatorio["versos"]) == len(aceitos):
            resposta["aviso"] = " ".join(filter(None, ["A IA não trouxe nenhum verso que desse para usar. Peça de novo.", resposta["aviso"]]))
        escuta.update(estado="pronto", id=codigo, aviso=resposta["aviso"])
    except ia.ErroDaIA as erro:
        escuta.update(estado="erro", erro=str(erro))
    except Exception as erro:  # a página espera uma resposta: nunca deixar "ouvindo" para sempre
        escuta.update(estado="erro", erro=f"A IA falhou: {erro}")
    finally:
        ia_ocupada.release()


@app.put("/api/analises/{codigo}/versos")
def escolher_verso(codigo: str, novo: Annotated[str, Body()], aceito: Annotated[bool, Body()]):
    with trocar_versos:
        relatorio = ler_relatorio(codigo)
        verso = next((v for v in relatorio.get("versos") or [] if v["novo"] == novo), None)
        if not verso:
            raise HTTPException(404, "Este verso não está mais no relatório.")
        verso["aceito"] = aceito
        guardar(relatorio)
    return verso


@app.get("/api/ia")
def situacao_da_ia():
    return {"instalada": ia.instalada(), "versos": versos.instalada()} | escuta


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
    return FileResponse(caminho_do_relatorio(codigo), media_type="application/json")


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
