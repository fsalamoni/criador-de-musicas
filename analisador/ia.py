"""Ouve a música com a IA instalada no computador (MOSS-Music), fora do processo do Raio-X.

O Raio-X abre um vigia (este mesmo arquivo, só com a biblioteca padrão) e o vigia abre a IA, com o
Python dela. Quem pausa e religa o ACE Music é o vigia: se o Raio-X fechar no meio, a entrada do
vigia acaba, e ele encerra a IA e religa tudo do mesmo jeito.
"""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

WINDOWS = os.name == "nt"
PASTA = Path(os.environ.get("ANALISADOR_IA") or Path(__file__).resolve().parents[2] / "IA que ouve")
LIMITE_S = 30 * 60
NOMES = [  # a ordem importa: "pré-refrão" também contém "refrão"
    ("Pré-refrão", r"pr[eé][ -]?(chorus|refr)"), ("Refrão", r"chorus|refr"), ("Intro", r"intro"), ("Verso", r"vers|estrofe"),
    ("Ponte", r"bridge|ponte"), ("Instrumental", r"inst|solo|interl"), ("Final", r"outro|final|end"),
]


class ErroDaIA(Exception):
    """Problema que a pessoa consegue entender e resolver."""


def python_da_ia():
    return PASTA / ".venv" / ("Scripts/python.exe" if WINDOWS else "bin/python")


def instalada():
    return all(p.exists() for p in (python_da_ia(), PASTA / "pesos", PASTA / "MOSS-Music"))


def comando(som, com_letra):
    return [str(python_da_ia()), "-X", "utf8", str(Path(__file__).with_name("ia_modelo.py")), str(PASTA), str(som), json.dumps(com_letra)]


def comandos_do_ace():
    """Como conferir, pausar e religar o ACE Music; None se ele não está instalado."""
    ace = shutil.which("acemusic") or shutil.which("acemusic", path=str(Path.home() / ".local" / "bin"))
    if not ace:
        return None
    religar = [[ace, "service", "start", "-q"]]
    if WINDOWS:  # pela tarefa do Windows, quando existe, ele volta fora do alcance deste processo
        religar.insert(0, ["schtasks", "/run", "/tn", "ACE Music service"])
    return {"estado": [ace, "ps", "--json"], "pausar": [ace, "service", "stop"], "religar": religar}


# ---------- leitura do que a IA respondeu ----------


def ler_partes(texto, duracao):
    """[{"nome", "em", "ate"}], com vizinhas de mesmo nome juntas; vazio se a resposta não servir."""
    instante = r"(?:(\d+):)?(\d+(?:\.\d+)?)\s*s?"
    partes, coberto = [], 0.0
    for linha in texto.splitlines():
        achado = re.match(rf"\s*\[\s*{instante}\s*-\s*{instante}\s*\]\W*(.+)", linha)
        if not achado:
            continue
        em, ate = (int(achado[i] or 0) * 60 + float(achado[i + 1]) for i in (1, 3))
        rotulo = achado[5].split(":")[0].lower()
        nome = next((n for n, padrao in NOMES if re.match(padrao, rotulo)), None)
        if not nome or not em < ate <= duracao + 3 or (partes and em < partes[-1]["ate"] - 1):
            continue
        coberto += ate - em
        if partes and partes[-1]["nome"] == nome:
            partes[-1]["ate"] = ate
        else:
            partes.append({"nome": nome, "em": em, "ate": ate})
    return partes if len(partes) >= 3 and coberto >= 0.7 * duracao else []


def ler_letra(texto):
    """Um verso por linha, sem os tempos. Linha fora do formato cai; repetição sem fim é cortada.

    Os tempos são ignorados de propósito: eles às vezes travam, e o texto continua certo.
    """
    letra, seguidas = [], 0
    for linha in texto.splitlines():
        verso = re.fullmatch(r"\s*\[\d+:\d+[^\]]*\]\s*(.*\w.*)", linha)
        if not verso or len(verso[1]) > 200:
            continue
        seguidas = seguidas + 1 if letra and letra[-1] == verso[1].strip() else 1
        if seguidas > 8:  # dois refrões de quatro linhas iguais passam; mais que isso é a IA travada
            break
        letra.append(verso[1].strip())
    return "\n".join(letra)


# ---------- lado do Raio-X ----------


def chamar(modelo, entrada, log, avisar, memoria_mb=0):
    """Roda o comando `modelo` pelo vigia. Devolve (o que ele respondeu, erro ou None); `entrada` é apagada no fim."""
    ordem = {"modelo": modelo, "entrada": str(entrada), "ace": comandos_do_ace(), "limite_s": LIMITE_S, "log": str(log), "memoria_mb": memoria_mb}
    opcoes = {"creationflags": subprocess.CREATE_NO_WINDOW} if WINDOWS else {"start_new_session": True}
    resposta, erro = {"aviso": None}, None
    with subprocess.Popen([sys.executable, __file__, json.dumps(ordem)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, **opcoes) as vigia:
        for linha in vigia.stdout:
            recado = json.loads(linha)
            if "passo" in recado:
                avisar(recado["passo"])
            elif "erro" in recado:
                erro = erro or recado["erro"]
            else:
                resposta |= recado
    return resposta, erro


def ouvir(som, com_letra, avisar):
    """Devolve {"partes": texto, "letra": texto, "aviso": texto ou None}."""
    resposta, erro = chamar(comando(som, com_letra), som, PASTA / "raio-x.log", avisar, memoria_mb=11000)
    resposta = {"partes": "", "letra": ""} | resposta
    if not resposta["partes"]:
        raise ErroDaIA(" ".join(filter(None, [erro or "A IA parou sem responder.", resposta["aviso"]])))
    if erro and com_letra:
        resposta |= {"letra": "", "aviso": " ".join(filter(None, ["A IA não terminou a letra.", erro, resposta["aviso"]]))}
    return resposta


# ---------- vigia ----------


def dizer(**recado):
    try:
        os.write(1, (json.dumps(recado) + "\n").encode())
    except OSError:
        pass  # o Raio-X fechou: ainda falta religar o ACE Music


def estado_do_ace(ace):
    """"desligado", "parado" ou "gerando"."""
    saida = subprocess.run(ace["estado"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL).stdout
    dados = json.loads(saida)
    if not dados["running"]:
        return "desligado"
    return "gerando" if dados["busy"] or dados["generating"] else "parado"


def religar_ace(ace, espera_s=300):
    for tentativa in ace["religar"]:
        try:
            if subprocess.run(tentativa, capture_output=True, timeout=espera_s, stdin=subprocess.DEVNULL).returncode:
                continue
        except (OSError, subprocess.SubprocessError):
            continue
        fim = time.monotonic() + espera_s
        while time.monotonic() < fim:
            try:
                if estado_do_ace(ace) != "desligado":
                    return True
            except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                pass  # recém-ligado ele demora a responder; ligar de novo faria carregar tudo duas vezes
            time.sleep(2)
    return False


def encerrar(processo):
    if processo.poll() is None:
        if WINDOWS:  # o python do .venv abre outro: derruba os dois
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(processo.pid)], capture_output=True)
        else:
            os.killpg(processo.pid, signal.SIGKILL)
    processo.wait()


def memoria_livre():
    """MB livres na placa NVIDIA com mais espaço; None se não der para saber."""
    try:
        saida = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, timeout=20, stdin=subprocess.DEVNULL).stdout
        return max(map(int, saida.split()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def rodar_modelo(ordem, soltou):
    livre = memoria_livre()
    if livre is not None and livre < ordem.get("memoria_mb", 0):
        return dizer(erro=f"A placa de vídeo tem {livre / 1024:.0f} GB livres, e a IA precisa de uns {ordem['memoria_mb'] / 1024:.0f} GB. "
                          "Feche o programa que está usando a placa e tente de novo.")
    dizer(passo="Carregando a IA")
    with open(ordem["log"], "wb") as log:
        modelo = subprocess.Popen(ordem["modelo"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log, start_new_session=True)

        def repassar():
            for linha in modelo.stdout:
                try:
                    dizer(**json.loads(linha))
                except (ValueError, TypeError):
                    continue  # mensagem solta de alguma biblioteca

        leitor = threading.Thread(target=repassar, daemon=True)
        leitor.start()
        fim = time.monotonic() + ordem["limite_s"]
        try:
            while modelo.poll() is None and not soltou.wait(0.3):
                if time.monotonic() > fim:
                    dizer(erro="A IA demorou demais e foi encerrada.")
                    break
        finally:
            encerrar(modelo)
        leitor.join(10)
    if modelo.returncode and not soltou.is_set():
        dizer(erro=f"A IA parou com erro. Os detalhes estão em {ordem['log']}.")


def vigiar(ordem):
    soltou = threading.Event()

    def esperar_o_raio_x():
        while os.read(0, 1024):
            pass
        soltou.set()

    threading.Thread(target=esperar_o_raio_x, daemon=True).start()
    ace = ordem["ace"]
    try:
        estado = estado_do_ace(ace) if ace else "desligado"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return dizer(erro="Não consegui conferir se o ACE Music está gerando uma música, então não comecei.")
    if estado == "gerando":
        return dizer(erro="O ACE Music está gerando uma música. Espere terminar e tente de novo.")
    try:
        if estado == "parado":
            dizer(passo="Pausando o ACE Music")
            subprocess.run(ace["pausar"], capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
        if not soltou.is_set():
            rodar_modelo(ordem, soltou)
    except (OSError, subprocess.SubprocessError) as erro:
        dizer(erro=f"Não consegui abrir a IA: {erro}")
    finally:
        Path(ordem["entrada"]).unlink(missing_ok=True)  # se o Raio-X fechou, ninguém mais apaga
        if estado == "parado":
            dizer(passo="Religando o ACE Music")
            if not religar_ace(ace):
                dizer(aviso="O ACE Music não voltou sozinho. Abra-o de novo.")


if __name__ == "__main__":
    vigiar(json.loads(sys.argv[1]))
