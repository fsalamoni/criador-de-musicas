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
