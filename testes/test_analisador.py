"""Testes sem rede: uma música sintética com refrão em posição conhecida."""

import numpy as np
import pytest
import soundfile
from fastapi.testclient import TestClient

from analisador import motor, servidor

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
