"""Testes sem rede: uma música sintética com refrão em posição conhecida."""

import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient

from analisador import hits, ia, motor, servidor, sugestoes, versos

SR = 22050


def acorde(notas, segundos, ganho):
    t = np.arange(int(segundos * SR)) / SR
    som = sum(np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t) for f in notas)
    batida = np.exp(-12 * (t % 0.5))
    ruido = np.random.default_rng(1).normal(size=len(t)) * np.exp(-60 * (t % 0.5))
    return ganho * (som * (0.3 + batida) / len(notas) + 0.5 * ruido)


@pytest.fixture(scope="module")
def musica(tmp_path_factory):
    """Verso 0-32, refrão 32-56, verso 56-88, refrão 88-112, final 112-128."""
    verso = np.concatenate([acorde(n, 4, 0.1) for n in
                            [(262, 330, 392), (294, 349, 440), (277, 370, 415), (311, 392, 466)] * 2])
    refrao = np.concatenate([acorde(n, 4, 0.35) for n in
                             [(349, 440, 523), (392, 494, 587), (330, 415, 494), (440, 554, 659), (370, 466, 554), (415, 523, 622)]])
    outro_verso = np.concatenate([acorde(n, 4, 0.1) for n in
                                  [(330, 392, 494), (262, 311, 392), (349, 415, 523), (277, 349, 415)] * 2])
    final = acorde((262, 392, 523), 16, 0.05)
    som = np.concatenate([verso, refrao, outro_verso, refrao, final])
    caminho = tmp_path_factory.mktemp("som") / "teste.wav"
    soundfile.write(caminho, np.stack([som, som], 1), SR)
    return caminho


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    monkeypatch.setattr(servidor, "PASTA", tmp_path)
    return TestClient(servidor.app, base_url="http://127.0.0.1")


def test_acha_o_refrao_e_o_andamento(musica):
    r = motor.analisar(musica, instrumental=True)
    assert [round(x) for x in r["refroes"]] == pytest.approx([32, 88], abs=3)
    assert r["bpm"] in range(118, 123)
    assert 0 <= r["nota"] <= 100


def partes(*planta):
    """Curvas de melodia e timbre, 2 pontos por segundo: cada letra é uma parte diferente."""
    sorteio = np.random.default_rng(0)
    parte = {nome: (sorteio.random((12, 2 * s)), sorteio.normal(size=(12, 2 * s)) + 3 * sorteio.normal(size=(12, 1))) for nome, s in planta}
    return [np.concatenate([parte[nome][i] for nome, _ in planta], axis=1) for i in (0, 1)]


def test_refrao_curto_e_com_subida_de_tom():
    """Refrões de 15 s em 45, 105 e 140 s, com pré-refrão igual antes dos dois primeiros."""
    planta = [("a", 35), ("pre", 10), ("R", 15), ("b", 35), ("pre", 10), ("R", 15), ("ponte", 20), ("R", 15), ("fim", 15)]
    melodia, timbre = partes(*planta)
    voz = np.full(melodia.shape[1], 0.9)
    assert motor.achar_refroes(melodia, timbre, voz) == pytest.approx([45, 105, 140], abs=3)
    melodia[:, 280:310] = np.roll(melodia[:, 280:310], 2, axis=0)  # último refrão um tom acima
    assert motor.achar_refroes(melodia, timbre, voz) == pytest.approx([45, 105, 140], abs=3)


def test_sem_repeticao_nao_inventa_refrao():
    melodia, timbre = partes(*[(nome, 20) for nome in "abcdefgh"])
    assert motor.achar_refroes(melodia, timbre, np.full(320, 0.9)) == []


def test_voz_fraca_continua_mas_ruido_nao_vira_canto():
    voz = np.full(100, 0.02)
    voz[20:24], voz[24:50] = 0.7, 0.12  # começa clara e segue por baixo da banda
    voz[70:80] = 0.12  # fraca do início ao fim: não conta
    cantado = motor.firmar_voz(voz) > 0.3
    assert cantado[20:49].all() and not cantado[:18].any() and not cantado[52:].any()


@pytest.mark.parametrize("terca, tom", [(311.1, "Dó menor"), (329.6, "Dó maior")])
def test_tom_com_guitarra_distorcida(terca, tom):
    """O 5º harmônico do dó é um mi: não pode transformar dó menor em dó maior."""
    t = np.arange(SR * 12) / SR
    nota = lambda f, n: sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, n))
    sexta, setima = (207.7, 233.1) if tom == "Dó menor" else (220.0, 246.9)
    som = 2 * nota(130.8, 12) + nota(196.0, 12) + nota(terca, 4) + 0.5 * nota(sexta, 4) + 0.5 * nota(setima, 4) + 0.5 * nota(174.6, 4)
    assert motor.tonalidade(som.astype(np.float32))[0] == tom


def test_titulo_sem_numero_da_faixa():
    limpar = servidor.sem_numero_da_faixa
    for nome in ("12. Laura", "12.Laura", "03 - Laura", "03_Laura", "3) Laura"):
        assert limpar(nome) == "Laura"
    for nome in ("99 problemas", "24-7", "7.5 graus", "1 - 0", "1989", "100% você", "3-6-9 amor"):
        assert limpar(nome) == nome


def uslt(versao, codigo, texto):
    zero = "\0".encode("utf-16-le" if codigo == 1 else "utf-8")
    letra = texto.encode(("latin-1", "utf-16", "utf-16-be", "utf-8")[codigo])
    quadro = bytes([codigo]) + b"por" + (b"\xff\xfe" if codigo == 1 else b"") + zero + letra
    base = 7 if versao == 4 else 8
    tamanho = lambda n, bits, k: bytes(n >> bits * i & (1 << bits) - 1 for i in reversed(range(k)))
    if versao == 2:
        corpo = b"ULT" + tamanho(len(quadro), 8, 3) + quadro
    else:
        corpo = b"TIT2" + tamanho(3, base, 4) + b"\0\0\0oi" + b"USLT" + tamanho(len(quadro), base, 4) + b"\0\0" + quadro
    corpo += bytes(20)
    return b"ID3" + bytes([versao, 0, 0]) + tamanho(len(corpo), 7, 4) + corpo


@pytest.mark.parametrize("versao, codigo", [(2, 0), (3, 1), (3, 0), (4, 3)])
def test_letra_dentro_do_mp3(tmp_path, versao, codigo):
    letra = "[Refrão]\nAção e coração\n" * 12
    arquivo = tmp_path / "a.mp3"
    arquivo.write_bytes(uslt(versao, codigo, letra))
    assert motor.letra_do_arquivo(arquivo) == letra.strip()
    arquivo.write_bytes(uslt(versao, codigo, letra)[:60])  # cortado: não pode quebrar
    motor.letra_do_arquivo(arquivo)
    arquivo.write_bytes(b"RIFF1234WAVE")
    assert motor.letra_do_arquivo(arquivo) == ""


def test_letra_do_arquivo_so_entra_sem_letra_colada(cliente, musica, monkeypatch):
    monkeypatch.setattr(motor, "letra_do_arquivo", lambda caminho: "Uma\nDuas\nTrês\nUma")
    enviar = lambda **dados: cliente.post("/api/analises", files={"arquivo": ("01. Uma.wav", musica.open("rb"))}, data=dados).json()
    r = enviar()
    assert r["letra_do_arquivo"] is True and r["letra"].startswith("Uma") and r["titulo"] == "Uma"
    r = enviar(letra="Minha\nPrópria\nLetra\nAqui")
    assert r["letra_do_arquivo"] is False and r["letra"].startswith("Minha")


def test_contas_da_nota_fecham(musica):
    r = motor.analisar(musica, instrumental=True)
    avaliados = [b for b in r["blocos"] if b["nota"] is not None]
    assert r["peso_avaliado"] == sum(b["peso"] for b in avaliados) == 80  # sem base de gênero
    perdido = sum(x["ganho"] for x in r["medidas"])
    assert r["nota"] + perdido == pytest.approx(100, abs=2)
    ganhos = [x["ganho"] for x in r["correcoes"]]
    assert ganhos == sorted(ganhos, reverse=True)


def test_entrada_da_voz_ignora_fala_solta():
    voz = np.zeros(200)
    voz[10:12] = 0.9  # um "ei!" aos 5 s
    voz[60:120] = 0.6
    assert motor.entrada_da_voz(voz) == 30
    assert motor.entrada_da_voz(np.zeros(200)) is None


def test_tempo_informado_vence_a_deteccao(musica):
    r = motor.analisar(musica, voz_em=3.0, refroes_em=[90.0, 30.0])
    assert r["entrada_voz"] == 3.0 and r["refroes"] == [30.0, 90.0]


def test_letra():
    letra = "[Verso]\nEu vou\nNão sei\n[Refrão]\nDespedida, amor\nDespedida, amor"
    assert motor.medir_letra(letra, "Despedida") == {
        "repetidas": 0.5, "titulo": 2, "gancho": {"frase": "Despedida, amor", "vezes": 2}}
    assert motor.medir_letra("só uma linha", "x") is None


def test_volume_no_spotify():
    assert motor.volume_no_spotify(-9, 0) == -14  # alta: abaixa
    assert motor.volume_no_spotify(-20, -5) == -16  # exemplo da página do Spotify
    assert motor.volume_no_spotify(-17, 0.3) == -17  # sem folga de pico, fica baixa


def test_resumo_e_prontidao(musica):
    r = motor.analisar(musica, instrumental=True)
    assert r["resumo"]["nota_possivel"] > r["nota"]
    assert r["resumo"]["risco"].startswith(r["correcoes"][0]["nome"])
    assert {p["nome"]: p["ok"] for p in r["prontidao"]}["Duração"] is True  # 2:08
    assert r["melhores_30"][1] - r["melhores_30"][0] == 30


def test_envio_guarda_e_reabre(cliente, musica):
    with musica.open("rb") as f:
        resposta = cliente.post("/api/analises", files={"arquivo": ("Minha.wav", f)}, data={"instrumental": "true", "refroes_em": "0:32, 1:28"})
    assert resposta.status_code == 200, resposta.text
    r = resposta.json()
    assert r["titulo"] == "Minha" and r["refroes"] == [32, 88]
    assert cliente.get("/api/analises").json()[0]["id"] == r["id"]
    assert cliente.get(f"/api/analises/{r['id']}").json()["nota"] == r["nota"]


def test_recusas(cliente, tmp_path):
    falso = cliente.post("/api/analises", files={"arquivo": ("a.mp3", b"isto nao e audio")})
    assert falso.status_code == 422 and "áudio" in falso.json()["detail"]
    curto = tmp_path / "c.wav"
    soundfile.write(curto, np.zeros(SR), SR)
    assert "30 segundos" in cliente.post("/api/analises", files={"arquivo": curto.open("rb")}).json()["detail"]
    tempo_ruim = cliente.post("/api/analises", files={"arquivo": curto.open("rb")}, data={"voz_em": "abc"})
    assert tempo_ruim.status_code == 422
    assert cliente.get("/api/analises/..%2Fsegredo").status_code == 404
    assert cliente.get("/", headers={"host": "site-malicioso.com"}).status_code == 400


# ---------- sugestões e prompt ----------

LETRA_LIVRE = """A casa dorme
E eu não sei de nada

Volta pra mim
Meu girassol

O dia nasce
Eu conto as horas e as janelas e as pessoas que passaram por aqui
A rua canta

Volta pra mim
Meu girassol"""


def relatorio_de(letra, fracas=(), **outros):
    nomes = ["Entrada da voz", "Primeiro refrão", "Brilho do som"]
    return {"titulo": "Girassol", "genero": "Pop", "letra": letra, "instrumental": False, "bpm": 96, "tom": "Lá♭ menor", "tom_estimado": False,
            "gancho": None, "duracao": 300, "medidas": [{"nome": n, "valor": 0.2 if n in fracas else 1} for n in nomes]} | outros


def test_prompt_monta_a_letra_e_aplica_as_sugestoes():
    s = sugestoes.sugerir(relatorio_de(LETRA_LIVRE, ["Entrada da voz", "Brilho do som"]))
    ace = s["ace"]
    assert ace["letra"].startswith("[Intro]\nVolta pra mim\n\n[Verse 1]\nA casa dorme\nE eu não sei de nada\n\n[Chorus]\nVolta pra mim\nMeu girassol\n\n[Verse 2]")
    assert ace["letra"].endswith("[Final Chorus]\nVolta pra mim\nMeu girassol")
    assert ace["estilo"] == "Pop, 96 BPM, Ab minor, sung in Brazilian Portuguese, vocals enter within the first 5 seconds, no long intro, bright open mix"
    assert ace["duracao"] == "4:00" and ace["avisos"] == []
    assert [d["onde"] for d in s["letra"]] == ["Começo", "Final", "Verso comprido"]


def test_prompt_respeita_etiquetas_limites_e_instrumental():
    com_etiqueta = "[Pré-Refrão]\nSobe\n[Refrão 1 - banda toda]\nOutra coisa\n[Solo]\n[Verso 2]\nFim"
    s = sugestoes.sugerir(relatorio_de(com_etiqueta))
    assert s["ace"]["letra"].startswith("[Pre-Chorus]\nSobe\n\n[Chorus 1 - banda toda]\nOutra coisa\n\n[Instrumental Break]\n\n[Verse 2]\nFim")
    assert "não está no refrão" in s["letra"][-1]["texto"]
    com_intro = sugestoes.sugerir(relatorio_de("[Intro - sem voz]\n[Verso 1]\nAnda\n[Refrão]\nGirassol\n[Instrumental Solo - guitarra]", ["Entrada da voz"]))
    assert com_intro["ace"]["letra"].startswith("[Intro]\nGirassol\n\n[Verse 1]\nAnda") and "[Instrumental Break - guitarra]" in com_intro["ace"]["letra"]
    enorme = sugestoes.sugerir(relatorio_de("\n".join(f"verso numero {i}" for i in range(500))))
    assert "5000" in enorme["ace"]["avisos"][0]
    vazio = sugestoes.sugerir(relatorio_de("", tom_estimado=True))
    assert vazio["letra"] == [] and vazio["ace"]["letra"] == "" and "minor" not in vazio["ace"]["estilo"]
    sem_voz = sugestoes.sugerir(relatorio_de(LETRA_LIVRE, instrumental=True))
    assert "no vocals" in sem_voz["ace"]["estilo"] and not sem_voz["ace"]["letra"] and not sem_voz["letra"]


# ---------- IA de mentira: nada aqui usa a placa nem o ACE Music de verdade ----------

PARTES = "[0.00s-30.00s] intro1\n[20.00s-22.00s] (chorus1): fora de ordem\n[30.00s-45.00s] (chorus1): x\n[45.00s-56.00s] Refrão 2\n[56.00s-85.50s] verse1\n[85.50s-112.00s] chorus3\n[112.00s-128.00s] outro1"
LETRA = "[00:01.00 - 00:04.00] Teste, amor\n[00:04.00 - 00:04.00] Não sei\nAqui está a letra:\n[00:05] Teste, amor\n[00:07] Vou embora"

ACE_FALSO = """
import json, pathlib, sys
arquivo = pathlib.Path(__file__).with_suffix(".txt")
estado = arquivo.read_text().split()
demora = arquivo.with_suffix(".demora")
if sys.argv[1] == "estado" and len(estado) > 2 and not demora.exists():
    demora.touch()  # acabou de ligar: a primeira consulta falha
elif sys.argv[1] == "estado":
    print(json.dumps({"running": estado[-1] != "desligado", "busy": estado[-1] == "gerando", "generating": []}))
else:
    arquivo.write_text(" ".join([*estado, sys.argv[1]]))
"""


@pytest.fixture
def ia_falsa(tmp_path, monkeypatch):
    """Devolve (preparar(codigo_do_modelo, estado_do_ace), arquivo com o que aconteceu com o ACE)."""
    ace, diario, modelo = tmp_path / "ace.py", tmp_path / "ace.txt", tmp_path / "modelo.py"
    ace.write_text(ACE_FALSO)
    chamar = lambda *a: [sys.executable, str(ace), *a]

    def preparar(codigo, estado="ligado"):
        modelo.write_text("import json, os, sys, time\ndizer = lambda **r: print(json.dumps(r), flush=True)\n" + codigo, encoding="utf-8")
        diario.write_text(estado)

    monkeypatch.setattr(ia, "PASTA", tmp_path)
    monkeypatch.setattr(ia, "instalada", lambda: True)
    monkeypatch.setattr(ia, "comando", lambda som, com_letra: [sys.executable, "-X", "utf8", str(modelo), str(som), json.dumps(com_letra)])
    monkeypatch.setattr(ia, "comandos_do_ace", lambda: {"estado": chamar("estado"), "pausar": chamar("desligado"), "religar": [["nao-existe"], chamar("ligado"), chamar("ligado")]})
    return preparar, diario


def pedir_ia(cliente, musica, **dados):
    """Envia, espera a IA terminar e devolve a situação final."""
    with musica.open("rb") as f:
        resposta = cliente.post("/api/analises", files={"arquivo": ("Teste.wav", f)}, data={"com_ia": "true"} | dados)
    assert resposta.status_code == 202, resposta.text
    for _ in range(200):
        s = cliente.get("/api/ia").json()
        if s["estado"] != "ouvindo":
            return s
        time.sleep(0.1)
    raise AssertionError("a IA não terminou")


RESPONDER = f"print('aviso solto')\ndizer(partes={PARTES!r})\nassert os.path.getsize(sys.argv[1]) > 1000\nif json.loads(sys.argv[2]): dizer(letra={LETRA!r})\n"


def test_ia_vira_sugestao_e_a_mao_vale_mais(cliente, musica, ia_falsa):
    preparar, diario = ia_falsa
    preparar(RESPONDER)
    s = pedir_ia(cliente, musica)
    assert s["estado"] == "pronto" and s["aviso"] is None, s
    r = cliente.get(f"/api/analises/{s['id']}").json()
    assert r["refroes"] == pytest.approx([32, 88], abs=1.5) and r["refroes_da_ia"] and not r["refroes_informados"]  # 30 e 85,5 na virada
    assert [p["nome"] for p in r["ia"]["partes"]] == ["Intro", "Refrão", "Verso", "Refrão", "Final"]
    assert r["letra_da_ia"] and r["gancho"]["frase"] == "Teste, amor"
    assert diario.read_text() == "ligado desligado ligado"

    def refazer(**dados):
        with musica.open("rb") as f:
            return cliente.post("/api/analises", files={"arquivo": ("Teste.wav", f)}, data={"ia_de": r["id"]} | dados).json()

    de_novo = refazer(voz_em="0:10")  # recalcular não perde o que a IA ouviu
    assert de_novo["refroes"] == r["refroes"] and de_novo["letra_da_ia"] and de_novo["ia"] == r["ia"]
    a_mao = refazer(refroes_em="0:40, 1:30", letra="Minha\nPrópria\nLetra\nAqui")
    assert a_mao["refroes"] == [40, 90] and a_mao["refroes_informados"] and not a_mao["refroes_da_ia"]
    assert a_mao["letra"].startswith("Minha") and not a_mao["letra_da_ia"]


def test_ia_nao_escreve_letra_que_ja_existe(cliente, musica, ia_falsa):
    ia_falsa[0](RESPONDER + "assert sys.argv[2] == 'false'")
    s = pedir_ia(cliente, musica, letra="Minha\nPrópria\nLetra\nAqui", refroes_em="0:40, 1:30")
    r = cliente.get(f"/api/analises/{s['id']}").json()
    assert s["aviso"] is None and r["refroes"] == [40, 90] and not r["letra_da_ia"]


@pytest.mark.parametrize("codigo, estado, depois, mensagem", [
    (RESPONDER, "gerando", "gerando", "gerando uma música"),  # recusa sem encostar no ACE Music
    ("raise MemoryError", "ligado", "ligado desligado ligado", "parou com erro"),
    ("dizer(partes='Não consigo dividir.')", "ligado", "ligado desligado ligado", "não deu para usar"),
    ("dizer(partes='x')", "desligado", "desligado", "não deu para usar"),  # estava desligado: continua
])
def test_ia_que_falha_nao_muda_nada(cliente, musica, ia_falsa, codigo, estado, depois, mensagem):
    preparar, diario = ia_falsa
    preparar(codigo, estado)
    s = pedir_ia(cliente, musica)
    assert s["estado"] == "erro" and mensagem in s["erro"]
    assert diario.read_text() == depois and cliente.get("/api/analises").json() == []
    assert servidor.ia_ocupada.acquire(blocking=False)  # dá para tentar de novo
    servidor.ia_ocupada.release()


def test_ia_que_para_no_meio_da_letra(cliente, musica, ia_falsa):
    ia_falsa[0](f"dizer(partes={PARTES!r})\nsys.exit(1)")
    s = pedir_ia(cliente, musica)
    r = cliente.get(f"/api/analises/{s['id']}").json()
    assert "não terminou a letra" in s["aviso"] and r["refroes_da_ia"] and r["letra"] == ""


def test_raio_x_fechado_no_meio_religa_o_ace(tmp_path, ia_falsa):
    preparar, diario = ia_falsa
    preparar("open(sys.argv[1] + '.pid', 'w').write(str(os.getpid()))\ntime.sleep(60)")
    som, pid = tmp_path / "som.wav", tmp_path / "som.wav.pid"
    som.write_bytes(b"x")
    ordem = {"modelo": ia.comando(som, False), "entrada": str(som), "ace": ia.comandos_do_ace(), "limite_s": 60, "log": str(tmp_path / "log")}
    vigia = subprocess.Popen([sys.executable, ia.__file__, json.dumps(ordem)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    while not (pid.exists() and pid.read_text()):
        assert vigia.poll() is None
        time.sleep(0.05)
    vigia.stdout.close()  # o Raio-X sumiu: nem lê nem escreve mais
    vigia.stdin.close()
    vigia.wait(30)
    assert diario.read_text() == "ligado desligado ligado" and not som.exists()
    if os.name == "nt":
        assert pid.read_text() not in subprocess.run(["tasklist", "/FI", f"PID eq {pid.read_text()}"], capture_output=True, text=True).stdout
    else:
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)


def test_partes_e_letra_da_ia():
    assert ia.ler_partes("[00:00 - 00:30] Intro: guitarra\n[00:30 - 01:00] pré-refrão: sobe\n[01:00 - 01:40] refrão: tudo", 100) == [
        {"nome": "Intro", "em": 0, "ate": 30}, {"nome": "Pré-refrão", "em": 30, "ate": 60}, {"nome": "Refrão", "em": 60, "ate": 100}]
    assert ia.ler_partes("[00:00 - 00:10] Intro\n[00:10 - 00:20] verso\n[00:20 - 00:30] refrão", 100) == []  # só um pedaço da música
    assert ia.ler_letra("[00:01] Volta\n" + "[00:05] Ná nananá\n" * 40 + "[01:00] inventado").splitlines() == ["Volta"] + ["Ná nananá"] * 8


def test_ia_recusa_outro_site_e_quem_nao_tem(cliente, musica, monkeypatch):
    monkeypatch.setattr(ia, "instalada", lambda: False)
    enviar = lambda **h: cliente.post("/api/analises", files={"arquivo": ("a.wav", b"x")}, data={"com_ia": "true"}, headers=h)
    assert cliente.get("/api/ia").json()["instalada"] is False
    assert enviar().status_code == 422 and "instalada" in enviar().json()["detail"]
    assert enviar(**{"sec-fetch-site": "cross-site"}).status_code == 403


LLAMA_FALSO = """#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
RESPOSTA = {resposta!r}

class Pedido(BaseHTTPRequestHandler):
    def responder(self, dados):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(dados).encode())

    def do_GET(self):
        self.responder({{}})

    def do_POST(self):
        corpo = json.loads(self.rfile.read(int(self.headers["content-length"])))
        assert "Meu girassol" in corpo["messages"][0]["content"]
        self.responder({{"choices": [{{"message": {{"content": RESPOSTA}}}}]}})

HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Pedido).serve_forever()
"""


@pytest.mark.skipif(os.name == "nt", reason="o llama-server de mentira é um script com shebang")
def test_versos_da_ia_sao_conferidos_e_escolhidos_um_a_um(cliente, musica, ia_falsa, tmp_path, monkeypatch):
    ia_falsa[0]("")
    pasta = tmp_path / "letras"
    pasta.mkdir()
    monkeypatch.setattr(versos, "PASTA", pasta)
    with musica.open("rb") as f:
        r = cliente.post("/api/analises", files={"arquivo": ("Teste.wav", f)}, data={"letra": LETRA_LIVRE}).json()
    rota = f"/api/analises/{r['id']}/versos"
    assert r["versos"] == [] and cliente.post(rota).status_code == 422 and not cliente.get("/api/ia").json()["versos"]

    def pedir(*itens):
        programa = pasta / "llama-server"
        programa.write_text(LLAMA_FALSO.format(python=sys.executable, resposta=json.dumps([dict(zip(("verso", "novo", "motivo"), i)) for i in itens])))
        programa.chmod(0o755)
        (pasta / "modelo.gguf").touch()
        assert cliente.post(rota).status_code == 202
        for _ in range(200):
            s = cliente.get("/api/ia").json()
            if s["estado"] != "ouvindo":
                return s, cliente.get(f"/api/analises/{r['id']}").json()["versos"]
            time.sleep(0.1)
        raise AssertionError("a IA não terminou")

    s, lista = pedir(("meu girassol!", "Meu sol de abril", "x"), ("não existe", "Outro", "x"), ("A casa dorme", "Volta pra mim", "já existe"), ("A rua canta", "A rua chama", "x"))
    assert s["estado"] == "pronto" and s["aviso"] is None, s
    assert [(v["verso"], v["novo"], v["aceito"]) for v in lista] == [("Meu girassol", "Meu sol de abril", False), ("A rua canta", "A rua chama", False)]
    assert cliente.put(rota, json={"novo": "Meu sol de abril", "aceito": True}).json()["aceito"]
    assert cliente.put(rota, json={"novo": "sumiu", "aceito": True}).status_code == 404
    s, lista = pedir(("Meu girassol", "Minha flor", "já trocado"), ("A casa dorme", "A casa cala", "x"))
    assert [(v["novo"], v["aceito"]) for v in lista] == [("Meu sol de abril", True), ("A casa cala", False)]
    with musica.open("rb") as f:
        outro = cliente.post("/api/analises", files={"arquivo": ("Teste.wav", f)}, data={"letra": LETRA_LIVRE, "ia_de": r["id"]}).json()
    assert outro["versos"] == lista
    assert "aviso" in pedir()[0] and pedir()[0]["aviso"].startswith("A IA não trouxe")
    (pasta / "llama-server").write_text("#!/bin/sh\nexit 3\n")
    cliente.post(rota)
    while (s := cliente.get("/api/ia").json())["estado"] == "ouvindo":
        time.sleep(0.1)
    assert s["estado"] == "erro" and "raio-x.log" in s["erro"]


def hit(**outros):
    return {"bpm": 120, "duracao": 200, "entrada_voz": 8, "primeiro_refrao": 45, "refroes": 3, "destaque": 2, "forca5": -6, "forca30": -4,
            "firmeza": 0.4, "ataques_por_s": 3, "brilho": 2000, "lufs": -9} | outros


def test_comparacao_com_os_hits():
    base = [hit(bpm=100 + 4 * i, duracao=180 + 5 * i, entrada_voz=None if i == 0 else 4 + i) for i in range(12)]
    assert hits.comparar(hit(), base[:9]) == (None, [])
    comum, _ = hits.comparar(hit(), base)
    assert comum["valor"] == 1
    estranha, tabela = hits.comparar(hit(duracao=420, bpm=60, entrada_voz=60, brilho=600), base)
    assert estranha["valor"] == 0 and "metade dos hits fica de" in estranha["dica"]
    assert {x["nome"] for x in tabela if not x["dentro"]} == {"Duração", "Andamento", "Entrada da voz", "Brilho do som"}
    sem_voz, tabela = hits.comparar(hit(entrada_voz=None), base)
    assert sem_voz["valor"] == 1 and "Entrada da voz" not in {x["nome"] for x in tabela}


def test_base_de_hits_guarda_so_numeros_e_entra_na_nota(cliente, musica):
    def enviar(rota, **dados):
        with musica.open("rb") as f:
            return cliente.post(rota, files={"arquivo": ("03 - Teste.wav", f)}, data=dados)

    assert enviar("/api/base", genero="Outro").status_code == 422
    item = enviar("/api/base", genero="Rock").json()
    enviar("/api/base", genero="Rock")
    assert cliente.get("/api/base").json()["hits"] == [{"id": item["id"], "titulo": "Teste", "genero": "Pop e rock nacional"}]
    pasta = servidor.PASTA / "base de hits"
    assert [p.name for p in pasta.iterdir()] == [f"{item['id']}.json"]
    for i in range(10):
        (pasta / f"{i:032x}.json").write_text(json.dumps(item | {"id": f"{i:032x}"}))
    (pasta / "lixo.json").write_text("[]")
    r = enviar("/api/analises", genero="Pop").json()
    assert r["base"] == {"genero": "Pop e rock nacional", "hits": 10, "minimo": 10}  # ela mesma não conta
    assert r["peso_avaliado"] == 100 and len(r["comparacao"]) >= 8
    assert enviar("/api/analises", genero="Funk").json()["peso_avaliado"] == 80
    assert cliente.delete(f"/api/base/{item['id']}").status_code == 204
    assert cliente.delete(f"/api/base/{item['id']}").status_code == 404


@pytest.mark.skipif(os.name == "nt", reason="o nvidia-smi de mentira é um script com shebang")
def test_placa_cheia_nao_abre_a_ia(cliente, musica, ia_falsa, tmp_path, monkeypatch):
    preparar, diario = ia_falsa
    preparar(RESPONDER)
    programa = tmp_path / "nvidia-smi"
    programa.write_text("#!/bin/sh\necho 4096\n")
    programa.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    s = pedir_ia(cliente, musica)
    assert s["estado"] == "erro" and "4 GB livres" in s["erro"]
    assert diario.read_text() == "ligado desligado ligado"
