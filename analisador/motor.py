"""Mede uma música e calcula a nota do Raio-X.

Cada medida vira um valor de 0 a 1 e vale parte dos pontos do seu bloco. Os pesos e
limites são uma proposta inicial: veja `evidencia` em cada medida para saber se o
limite veio de um estudo, de uma norma oficial ou de convenção do mercado.
"""

import math
import re
import subprocess
import tempfile
import unicodedata
import warnings
from pathlib import Path

import librosa
import numpy as np
import onnxruntime
import pyloudnorm
import soundfile
from scipy.signal import find_peaks, resample_poly

SR = 22050
HOP = 512
GRADE = 0.5  # segundos por ponto nas curvas
DURACAO_MIN, DURACAO_MAX = 30, 15 * 60

BLOCOS = {
    "comeco": ("Começo que segura", 25),
    "refrao": ("Refrão e repetição", 20),
    "genero": ("Parecida, mas não igual", 20),
    "energia": ("Energia e clima", 15),
    "trecho": ("Trecho para vídeo", 10),
    "tecnica": ("Qualidade técnica", 10),
}


class ErroDeAudio(ValueError):
    """Problema no arquivo, com mensagem pronta para mostrar à pessoa."""


def tempo(segundos):
    return f"{int(segundos) // 60}:{int(segundos) % 60:02d}"


def numero(valor, casas=1):
    return f"{valor:.{casas}f}".replace(".", ",")


# ---------- leitura ----------


def ler(caminho):
    """Devolve (amostras [n, canais], taxa). Usa o FFmpeg só no que o libsndfile não lê."""
    try:
        info = soundfile.info(caminho)
        if info.duration > DURACAO_MAX:
            raise ErroDeAudio("A música passa de 15 minutos.")
        audio, sr = soundfile.read(caminho, dtype="float32", always_2d=True)
    except soundfile.LibsndfileError:
        with tempfile.TemporaryDirectory() as pasta:
            wav = Path(pasta) / "a.wav"
            comando = ["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-i", str(caminho)]
            comando += ["-vn", "-t", str(DURACAO_MAX + 1), "-c:a", "pcm_f32le", str(wav)]
            try:
                subprocess.run(comando, check=True, capture_output=True, timeout=120)
            except FileNotFoundError:
                raise ErroDeAudio("Não consegui abrir este formato. Envie em MP3, WAV ou FLAC.") from None
            except subprocess.SubprocessError:
                raise ErroDeAudio("Este arquivo não parece ser um áudio válido.") from None
            audio, sr = soundfile.read(wav, dtype="float32", always_2d=True)
    duracao = len(audio) / sr
    if duracao < DURACAO_MIN:
        raise ErroDeAudio("A música precisa ter pelo menos 30 segundos.")
    if duracao > DURACAO_MAX:
        raise ErroDeAudio("A música passa de 15 minutos.")
    if not np.isfinite(audio).all() or np.abs(audio).max() < 1e-4:
        raise ErroDeAudio("O arquivo está em silêncio ou corrompido.")
    return audio[:, :2], sr


def letra_do_arquivo(caminho):
    """Letra guardada no MP3 (quadro USLT do ID3v2.2 a 2.4) ou texto vazio."""
    def inteiro(b, bits):
        return sum(x << bits * i for i, x in enumerate(reversed(b)))

    with open(caminho, "rb") as arquivo:
        cabecalho = arquivo.read(10)
        if len(cabecalho) < 10 or cabecalho[:3] != b"ID3" or cabecalho[3] not in (2, 3, 4):
            return ""
        versao, opcoes = cabecalho[3], cabecalho[5]
        dados = arquivo.read(inteiro(cabecalho[6:], 7))
    if opcoes & 0x80 and versao < 4:
        dados = dados.replace(b"\xff\x00", b"\xff")
    i = 0
    if opcoes & 0x40 and versao > 2:  # cabeçalho estendido
        i = inteiro(dados[:4], 7) if versao == 4 else inteiro(dados[:4], 8) + 4
    nome, topo = (3, 6) if versao == 2 else (4, 10)
    while i + topo <= len(dados) and dados[i]:
        tamanho = inteiro(dados[i + nome : i + 2 * nome], 7 if versao == 4 else 8)
        quadro = dados[i + topo : i + topo + tamanho]
        if dados[i : i + nome] in (b"USLT", b"ULT"):
            formato = dados[i + 9] if versao > 2 else 0
            if formato & (0x0C if versao == 4 else 0xC0):  # comprimido ou cifrado
                return ""
            if versao == 4 and formato & 0x01:
                quadro = quadro[4:]
            if versao == 4 and formato & 0x02:
                quadro = quadro.replace(b"\xff\x00", b"\xff")
            if len(quadro) < 5 or quadro[0] > 3:
                return ""
            codigo = ("latin-1", "utf-16", "utf-16-be", "utf-8")[quadro[0]]
            texto = quadro[4:].decode(codigo, "replace").partition("\0")[2]  # antes do zero vem a descrição
            return texto.strip("\ufeff\0 \r\n").replace("\r\n", "\n").replace("\r", "\n")[:20000]
        i += topo + tamanho
    return ""


# ---------- medidas do som ----------


def curva_de_voz(mono, sr):
    """Probabilidade de voz a cada GRADE segundos, pelo Silero VAD (MIT).

    O modelo foi feito para fala. Em canto com banda ele erra mais, então o resultado
    é usado em janelas longas e a pessoa pode corrigir o tempo na página.
    """
    opcoes = onnxruntime.SessionOptions()
    opcoes.intra_op_num_threads = 1
    modelo = onnxruntime.InferenceSession(
        str(Path(__file__).with_name("voz.onnx")), opcoes, providers=["CPUExecutionProvider"]
    )
    som = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
    estado = np.zeros((2, 1, 128), np.float32)
    contexto = np.zeros(64, np.float32)
    taxa = np.array(16000, np.int64)
    probabilidades = []
    for i in range(0, len(som) - 511, 512):
        quadro = som[i : i + 512]
        entrada = np.concatenate([contexto, quadro])[None]
        saida, estado = modelo.run(None, {"input": entrada, "state": estado, "sr": taxa})
        probabilidades.append(float(saida[0, 0]))
        contexto = quadro[-64:]
    return np.array(probabilidades), 512 / 16000


def na_grade(valores, passo, pontos):
    """Média dos valores em cada ponto da grade de tempo."""
    limites = np.round(np.arange(pontos + 1) * GRADE / passo).astype(int)
    limites = np.minimum(limites, len(valores))
    soma = np.concatenate([[0], np.cumsum(valores)])
    return (soma[limites[1:]] - soma[limites[:-1]]) / np.maximum(limites[1:] - limites[:-1], 1)


def media_movel(x, n):
    return np.convolve(x, np.ones(n) / n, mode="same")


def entrada_da_voz(voz):
    """Primeiro instante cantado em que a voz se mantém pelos 8 s seguintes."""
    n = int(8 / GRADE)
    for i in np.flatnonzero(voz > 0.3):
        if voz[i : i + n].mean() > 0.3:
            return float(i * GRADE)
    return None


def faixas(mascara, minimo):
    """Trechos [início, fim] em segundos onde a máscara vale, com a duração mínima."""
    bordas = np.diff(np.concatenate([[0], mascara.astype(int), [0]]))
    pares = zip(np.flatnonzero(bordas == 1), np.flatnonzero(bordas == -1))
    return [[float(a * GRADE), float(b * GRADE)] for a, b in pares if (b - a) * GRADE >= minimo]


def firmar_voz(voz):
    """Canto com banda oscila muito no detector de fala: começa em 0,2 e segue até cair de 0,08."""
    suave = media_movel(voz, 3)
    cantado = np.zeros(len(voz), bool)
    for a, b in faixas(suave > 0.08, 0):
        i, j = int(a / GRADE), int(b / GRADE)
        cantado[i:j] = suave[i:j].max() > 0.2
    return np.where(cantado, np.maximum(voz, 0.5), np.minimum(voz, 0.3))


def semelhanca(x):
    """Quanto cada segundo se parece com cada outro: linha = distância, coluna = instante."""
    x = x - x.mean(axis=1, keepdims=True)
    x = x / (np.linalg.norm(x, axis=0) + 1e-9)
    todos = x.T @ x
    n = len(todos)
    saida = np.full((n, n), -1.0)
    for d in range(n):
        saida[d, : n - d] = np.diagonal(todos, d)
    return saida


def achar_refroes(melodia, timbre, voz, desde=0.0, janela_s=12, antes_s=8, distancia_s=30):
    """Inícios, em segundos, do trecho cantado que volta 3 vezes (ou 2, se não houver 3).

    O que marca o começo é a semelhança surgir ali: antes de cada refrão vem uma parte
    diferente (pré-refrão, ponte, solo), então as voltas só ficam iguais a partir dele.

    ponytail: devolve no máximo 3 refrões e custa n³ na duração, em passos de 1 s.
    """
    vezes = round(1 / GRADE)
    n = len(voz) // vezes
    por_segundo = lambda x: x[..., : n * vezes].reshape(*x.shape[:-1], n, vezes).mean(axis=-1)
    timbre = por_segundo(timbre)
    timbre = (timbre - timbre.mean(axis=1, keepdims=True)) / (timbre.std(axis=1, keepdims=True) + 1e-9)
    igual = (semelhanca(por_segundo(melodia)) + semelhanca(timbre)) / 2
    virada = np.zeros(n + 1)  # troca de timbre: 6 s depois contra 6 s antes
    for i in range(6, n - 5):
        virada[i] = np.linalg.norm(timbre[:, i : i + 6].mean(axis=1) - timbre[:, i - 6 : i].mean(axis=1))
    virada /= virada.max() + 1e-9
    soma_voz = np.concatenate([[0], np.cumsum(np.minimum(por_segundo(voz) * 2, 1))])
    primeiro = min(max(int(desde), 0), n)

    def melhor(curvas, voltas):
        """Maior nota entre as curvas (uma por linha); `voltas` são as distâncias até as repetições."""
        fim = n - janela_s - voltas[-1]
        t = np.arange(primeiro, max(int(fim.max()) + 1, primeiro))
        if not len(t):
            return -9.0, 0.0, []
        soma = np.concatenate([np.zeros((len(curvas), 1)), np.cumsum(curvas, axis=1)], axis=1)
        media = lambda a, b: (soma[:, b] - soma[:, a]) / np.maximum(b - a, 1)
        dentro = media(t, t + janela_s)
        salto = media(t, t + antes_s) - media(np.maximum(t - antes_s, 0), t)
        inicios = np.stack([np.broadcast_to(t + np.reshape(v, (-1, 1)), dentro.shape) for v in [0, *voltas]])
        ate = np.minimum(inicios + janela_s, n)
        canto = ((soma_voz[ate] - soma_voz[np.minimum(inicios, n)]) / janela_s).mean(axis=0)
        nota = dentro + 1.5 * np.clip(salto, -0.5, 0.5) + 0.3 * canto + 0.5 * virada[np.minimum(inicios, n)].mean(axis=0)
        nota[t > fim[:, None]] = -9
        i, j = np.unravel_index(nota.argmax(), nota.shape)
        return float(nota[i, j]), float(dentro[i, j]), [float(x) for x in inicios[:, i, j]]

    distancias = np.arange(distancia_s, n - janela_s)
    if not len(distancias):
        return []
    dois = melhor(igual[distancias], [distancias])
    tres = (-9.0, 0.0, [])
    for d in distancias:
        outras = np.arange(d + distancia_s, n - janela_s)
        if len(outras):
            fim_a_fim = np.full((len(outras), n), -1.0)
            fim_a_fim[:, : n - d] = igual[outras - d, d:]
            curvas = np.minimum(np.minimum(igual[d], igual[outras]), fim_a_fim)
            tres = max(tres, melhor(curvas, [np.full(len(outras), d), outras]))
    if tres[1] > 0.35 * max(dois[1], 0.5):
        return tres[2]
    return dois[2] if dois[1] > 0.45 else []


def encostar_na_virada(timbre, tempos):
    """Leva cada tempo à maior troca de timbre dos 4 s seguintes: a IA costuma marcar 2 a 3 s antes."""
    timbre = (timbre - timbre.mean(axis=1, keepdims=True)) / (timbre.std(axis=1, keepdims=True) + 1e-9)
    n = round(4 / GRADE)

    def troca(i):  # 4 s depois contra 4 s antes
        if i < n or i + n > timbre.shape[1]:
            return 0.0
        return float(np.linalg.norm(timbre[:, i : i + n].mean(axis=1) - timbre[:, i - n : i].mean(axis=1)))

    return [max(range(round(t / GRADE), round(t / GRADE) + n + 1), key=troca) * GRADE for t in tempos]


def achar_trecho(volume, voz, refroes, duracao, janela_s=15):
    """Melhor janela de 15 s para vídeo curto: cantada, forte, começando em uma virada."""
    n = int(janela_s / GRADE)
    total = len(volume) - n
    voz_suave = np.clip(voz * 2, 0, 1)
    melhor = (0.0, 0.0)
    for i in range(max(total, 1)):
        inicio = i * GRADE
        if inicio + janela_s > duracao:
            break
        forca = np.interp(volume[i : i + n].mean(), [-9, 1], [0, 1])
        canto = np.interp(voz_suave[i : i + n].mean(), [0, 0.5], [0, 1])
        gancho = 1.0 if any(abs(inicio - r) <= 1 for r in refroes) else 0.0
        antes = volume[max(0, i - 3) : i].mean() if i else volume[0] - 6
        virada = np.interp(volume[i : i + 3].mean() - antes, [0, 3], [0, 1])
        nota = 0.3 * forca + 0.35 * canto + 0.25 * gancho + 0.1 * virada
        if nota > melhor[1]:
            melhor = (inicio, float(nota))
    return melhor


def tonalidade(mono):
    """Tom mais provável e se ele ganha com folga do segundo colocado.

    Só até 2 kHz e sem elevar ao quadrado: acima disso os harmônicos da guitarra distorcida
    inventam uma terça maior. Perfis no molde de Temperley, com a sétima menor do rock e do pop.
    """
    espectro = np.abs(librosa.stft(mono, n_fft=4096, hop_length=2048))
    frequencias = librosa.fft_frequencies(sr=SR, n_fft=4096)
    espectro[(frequencias < 60) | (frequencias > 2000)] = 0
    media = librosa.feature.chroma_stft(S=espectro, sr=SR, norm=1).mean(axis=1)
    maior = np.array([5, 2, 3.5, 2, 4.5, 4, 2, 4.5, 2, 3.5, 1.5, 4])
    menor = np.array([5, 2, 3.5, 4.5, 2, 4, 2, 4.5, 3.5, 2, 3.5, 2.5])
    notas = ["Dó", "Dó♯", "Ré", "Mi♭", "Mi", "Fá", "Fá♯", "Sol", "Lá♭", "Lá", "Si♭", "Si"]
    opcoes = sorted(
        (float(np.corrcoef(np.roll(perfil, t), media)[0, 1]), f"{notas[t]} {modo}")
        for t in range(12)
        for perfil, modo in ((maior, "maior"), (menor, "menor"))
    )
    return opcoes[-1][1], opcoes[-1][0] - opcoes[-2][0]


def medir(audio, sr):
    """Todas as medidas brutas, sem julgamento."""
    duracao = len(audio) / sr
    pontos = int(duracao / GRADE)
    canais = librosa.resample(audio.T, orig_sr=sr, target_sr=SR)
    mono = canais.mean(axis=0)
    espectro = np.abs(librosa.stft(mono, n_fft=2048, hop_length=HOP))
    passo = HOP / SR

    rms = librosa.feature.rms(S=espectro, frame_length=2048)[0]
    volume = 10 * np.log10(na_grade(rms**2, passo, pontos) + 1e-10)
    frequencias = librosa.fft_frequencies(sr=SR, n_fft=2048)
    regiao_da_voz = ((frequencias > 250) & (frequencias < 2000))[:, None]
    melodia = librosa.feature.chroma_stft(S=(espectro * regiao_da_voz) ** 2, sr=SR)
    melodia = np.array([na_grade(linha, passo, pontos) for linha in melodia])
    mel = librosa.feature.melspectrogram(S=espectro**2, sr=SR)
    timbre = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)[1:]
    timbre = np.array([na_grade(linha, passo, pontos) for linha in timbre])
    voz = na_grade(*curva_de_voz(mono, SR), pontos)

    ataques = librosa.onset.onset_strength(S=librosa.power_to_db(mel))
    # find_peaks no lugar de librosa.onset e librosa.beat: as versões com numba derrubam o
    # processo (segfault em peak_pick) com o numpy 2.5.
    batidas, _ = find_peaks(ataques, prominence=ataques.std(), distance=3)
    ac = librosa.autocorrelate(ataques - ataques.mean())
    ac = ac / (ac[0] + 1e-9)
    atrasos = np.arange(int(0.27 / passo), int(1.1 / passo))  # pulso entre 55 e 220 BPM
    firmeza = float(ac[atrasos].max())
    andamentos = 60 / (atrasos * passo)
    preferencia = np.exp(-0.5 * np.log2(andamentos / 115) ** 2)
    atraso = float(atrasos[int(np.argmax(np.maximum(ac[atrasos], 0) * preferencia))])
    for vezes in (2, 4, 8):  # um quadro erra até 3 BPM; medir várias batidas de uma vez afina
        perto = np.arange(int(atraso * vezes) - 2, int(atraso * vezes) + 4)
        atraso = float(perto[int(np.argmax(ac[perto]))]) / vezes
    bpm = 60 / (atraso * passo)
    brilho = float(np.median(librosa.feature.spectral_centroid(S=espectro, sr=SR)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lufs = float(pyloudnorm.Meter(sr).integrated_loudness(audio))
    pico = 20 * math.log10(float(np.abs(resample_poly(audio, 4, 1, axis=0)).max()) + 1e-9)
    no_teto = np.abs(audio) >= 0.999 * np.abs(audio).max()
    seguidas = no_teto[:-2] & no_teto[1:-1] & no_teto[2:]
    achatadas = float(seguidas.any(axis=1).sum() / duracao)
    fase = 1.0
    if audio.shape[1] == 2 and audio[:, 0].std() > 1e-6 and audio[:, 1].std() > 1e-6:
        fase = float(np.corrcoef(audio[:, 0], audio[:, 1])[0, 1])

    tom, folga_do_tom = tonalidade(mono)
    return {
        "duracao": duracao,
        "volume": volume - np.percentile(volume, 75),
        "voz": firmar_voz(voz),
        "entrada_voz": entrada_da_voz(voz),  # na curva original: a firmada confunde introdução com canto
        "melodia": melodia,
        "timbre": timbre,
        "bpm": float(bpm),
        "tom": tom,
        "folga_do_tom": folga_do_tom,
        "ataques_por_s": len(batidas) / duracao,
        "firmeza": firmeza,
        "brilho": brilho,
        "lufs": lufs,
        "pico": pico,
        "achatadas": achatadas,
        "fase": fase,
    }


# ---------- letra ----------


def simplificar(texto):
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", texto).split())


def medir_letra(letra, titulo):
    """Parte das linhas que se repete e quantas vezes o título é cantado."""
    sem_marcas = re.sub(r"\[[^\]\n]*\]", "", letra)
    linhas = [s for s in map(simplificar, sem_marcas.splitlines()) if s]
    if len(linhas) < 4:
        return None
    repetidas = sum(linhas.count(s) > 1 for s in linhas) / len(linhas)
    nome = simplificar(titulo)
    corpo = " ".join(linhas)
    vezes = len(re.findall(rf"\b{re.escape(nome)}\b", corpo)) if nome else None
    gancho = max(linhas, key=linhas.count)
    original = next(s.strip() for s in sem_marcas.splitlines() if simplificar(s) == gancho)
    return {
        "repetidas": repetidas,
        "titulo": vezes,
        "gancho": {"frase": original, "vezes": linhas.count(gancho)} if linhas.count(gancho) > 1 else None,
    }


# ---------- leitura do relatório ----------


def volume_no_spotify(lufs, pico):
    """Volume em que o Spotify toca a música: abaixa o que passa de -14 LUFS e só aumenta
    o que está baixo até o pico chegar a -1 dBTP.
    https://support.spotify.com/artists/article/loudness-normalization/
    """
    ganho = -14 - lufs
    if ganho > 0:
        ganho = min(ganho, max(-1 - pico, 0))
    return lufs + ganho


def prontidao(lufs, pico, duracao, refrao):
    toca = volume_no_spotify(lufs, pico)
    if lufs > -14:
        volume = f"{numero(lufs)} LUFS. O Spotify abaixa para -14."
    elif toca < -14.5:
        volume = f"{numero(lufs)} LUFS. Os picos impedem o Spotify de aumentar até -14: ela toca a {numero(toca)}, mais baixa que as outras."
    else:
        volume = f"{numero(lufs)} LUFS. Toca no volume padrão do Spotify."
    itens = [
        ("Volume", -15 <= lufs <= -8, volume),
        ("Duração", 120 <= duracao <= 240, f"{tempo(duracao)}. A faixa comum de lançamento fica entre 2:00 e 4:00."),
        ("Refrão cedo", refrao is not None and refrao <= 30,
         "Não achei o refrão." if refrao is None else f"Primeiro refrão em {tempo(refrao)}. A referência é até 0:30."),
    ]
    return [{"nome": n, "ok": bool(ok), "texto": t} for n, ok, t in itens]


def resumir(medidas, correcoes, nota):
    """Ponto forte, maior risco e primeira providência, tirados das próprias medidas."""
    fortes = [x for x in medidas if x["bloco"] != "tecnica" and x["valor"] >= 0.7]
    forte = max(fortes, key=lambda x: x["peso"] * x["valor"], default=None)
    risco = correcoes[0] if correcoes else None
    return {
        "forte": forte and f"{forte['nome']}: {forte['mostra']}.",
        "risco": risco and f"{risco['nome']}: {risco['mostra']}. A referência é {risco['ideal']}.",
        "fazer": risco and risco["dica"],
        "nota_possivel": round(nota + risco["ganho"]) if risco else None,
    }


# ---------- nota ----------


def medida(bloco, nome, pontos, valor, mostra, ideal, evidencia, dica, em=None):
    valor = float(np.clip(valor, 0, 1))
    return {
        "bloco": bloco,
        "nome": nome,
        "peso": pontos,
        "valor": round(valor, 3),
        "mostra": mostra,
        "ideal": ideal,
        "evidencia": evidencia,
        "dica": dica,
        "em": em,
    }


def avaliar(m, letra=None, titulo="", instrumental=False, refroes_em=None, voz_em=None, comparar=None):
    """Transforma as medidas em relatório: nota, blocos, correções e linha do tempo.

    `comparar` recebe os números da música e devolve (medida do bloco "genero" ou None, tabela): ver `hits.py`.
    """
    f = np.interp
    duracao, volume, voz = m["duracao"], m["volume"], m["voz"]
    entrada = None if instrumental else (voz_em if voz_em is not None else m["entrada_voz"])
    canto = np.zeros_like(voz) if instrumental else voz
    if refroes_em:
        refroes = sorted({r for r in refroes_em if r < duracao - 5})
    else:
        refroes = achar_refroes(m["melodia"], m["timbre"], canto, max((entrada or 0) - 2, 0))
        if refroes and entrada is not None:
            refroes[0] = max(refroes[0], entrada)
    lista, contraste = [], None

    if entrada is not None:
        lista.append(medida(
            "comeco", "Entrada da voz", 10, f(entrada, [5, 20], [1, 0]), tempo(entrada), "até 0:05", "estudo",
            f"A voz só entra em {tempo(entrada)}. Um quarto das músicas é pulado nos primeiros 5 segundos: "
            "encurte a introdução ou abra com uma frase do refrão.", 0))
    if refroes:
        lista.append(medida(
            "comeco", "Primeiro refrão", 8, f(refroes[0], [30, 75], [1, 0]), tempo(refroes[0]), "até 0:30", "convenção",
            f"O primeiro refrão aparece em {tempo(refroes[0])}. Corte versos ou instrumentais antes dele, "
            "ou antecipe um pedaço do refrão.", refroes[0]))
    n5, n30 = int(5 / GRADE), int(30 / GRADE)
    forca5, forca30 = float(volume[:n5].mean()), float(volume[:n30].mean())
    lista.append(medida(
        "comeco", "Força dos 5 primeiros segundos", 4, f(forca5, [-14, -4], [0, 1]), f"{numero(forca5)} dB", "até 4 dB abaixo do auge",
        "convenção", "O começo é muito mais baixo que o resto da música. Traga um elemento marcante já no primeiro compasso.", 0))
    lista.append(medida(
        "comeco", "Energia até os 30 segundos", 3, f(forca30, [-12, -4], [0, 1]), f"{numero(forca30)} dB", "até 4 dB abaixo do auge",
        "convenção", "A música demora a ganhar corpo. Faça a banda ou a batida crescer antes dos 30 segundos.", 5))

    if refroes:
        vezes = len(refroes)
        lista.append(medida(
            "refrao", "Quantidade de refrões", 7, f(vezes, [1, 2, 3], [0.2, 0.6, 1]), f"{vezes}", "3 ou mais", "estudo",
            "O refrão aparece poucas vezes. Repita-o mais uma vez, de preferência no final.", refroes[-1]))
        dentro = np.zeros(len(volume), bool)
        for r in refroes:
            dentro[int(r / GRADE) : int((r + 16) / GRADE)] = True
        antes = ~dentro
        antes[: int((entrada or 0) / GRADE)] = False
        contraste = float(volume[dentro].mean() - np.median(volume[antes])) if antes.sum() > 10 else 0.0
        lista.append(medida(
            "refrao", "Destaque do refrão", 5, f(contraste, [0, 3], [0.2, 1]), f"{numero(contraste)} dB", "3 dB acima do verso", "convenção",
            "O refrão soa quase igual ao verso. Esvazie o verso ou some vozes, graves e percussão quando o refrão chega.", refroes[0]))
    else:
        lista.append(medida(
            "refrao", "Quantidade de refrões", 12, 0.1, "não identificado", "3 ou mais", "estudo",
            "Não achei um trecho forte que se repita. Se a música tem refrão, informe o tempo dele e analise de novo.", None))
    if letra and not instrumental:
        rep = letra["repetidas"]
        dica = ("Quase toda a letra se repete, e repetição em excesso atrapalhou nos estudos. Varie os versos." if rep > 0.7 else
                "A letra repete pouco. Um verso curto que volta no refrão ajuda a pessoa a cantar junto.")
        lista.append(medida(
            "refrao", "Repetição na letra", 5, f(rep, [0, 0.35, 0.7, 1], [0, 1, 1, 0.3]), f"{rep * 100:.0f}% das linhas", "35% a 70%",
            "estudo", dica))
        if letra["titulo"] is not None:
            lista.append(medida(
                "refrao", "Título cantado", 3, f(letra["titulo"], [0, 3], [0, 1]), f"{letra['titulo']} vezes", "3 ou mais", "convenção",
                "O nome da música quase não aparece na letra. Quem ouve precisa conseguir procurar a música depois."))

    lista.append(medida(
        "energia", "Batida firme", 7, f(m["firmeza"], [0.1, 0.45], [0, 1]), f"{m['firmeza'] * 100:.0f}%", "45% ou mais", "aproximada",
        "O pulso está pouco marcado. Reforce bumbo, caixa ou a mão direita do violão para o corpo acompanhar."))
    lista.append(medida(
        "energia", "Movimento", 4, f(m["ataques_por_s"], [1, 3.5], [0, 1]), f"{numero(m['ataques_por_s'])} ataques/s", "3,5 ou mais", "aproximada",
        "O arranjo tem poucos ataques. Percussão leve ou um contracanto rítmico dá movimento."))
    lista.append(medida(
        "energia", "Brilho do som", 4, f(m["brilho"], [1000, 2200], [0, 1]), f"{m['brilho']:.0f} Hz", "2200 Hz ou mais", "aproximada",
        "O som está escuro. Abra os agudos da voz, dos pratos e dos violões na mixagem."))

    inicio_trecho, nota_trecho = achar_trecho(volume, voz, refroes, duracao)
    lista.append(medida(
        "trecho", "Melhor trecho de 15 segundos", 10, nota_trecho, f"{tempo(inicio_trecho)} a {tempo(inicio_trecho + 15)}",
        "cantado, forte e começando em uma virada", "convenção",
        f"O melhor trecho para vídeo, em {tempo(inicio_trecho)}, ainda é fraco sozinho. Ele precisa de uma frase completa e de impacto no primeiro segundo.",
        inicio_trecho))

    lufs, pico = m["lufs"], m["pico"]
    lista.append(medida(
        "tecnica", "Volume geral", 3, f(lufs, [-22, -15, -8, -5], [0, 1, 1, 0.3]), f"{numero(lufs)} LUFS", "-15 a -8 LUFS", "norma",
        "O Spotify ajusta tudo para -14 LUFS. " + ("Sua música está baixa: aumente na masterização." if lufs < -15 else
        "A sua está comprimida demais: ela vai tocar mais baixa e sem impacto.")))
    lista.append(medida(
        "tecnica", "Pico real", 3, f(pico, [-1, 0.5], [1, 0]), f"{numero(pico)} dBTP", "até -1 dBTP", "norma",
        "Os picos passam do limite pedido pelo Spotify e podem distorcer ao converter. Ponha o limitador em -1 dBTP."))
    lista.append(medida(
        "tecnica", "Distorção por corte", 2, f(m["achatadas"], [0.2, 5], [1, 0]), f"{numero(m['achatadas'])} por segundo", "nenhuma", "norma",
        "Há ondas cortadas no teto, sinal de distorção. Reduza o ganho antes do limitador."))
    lista.append(medida(
        "tecnica", "Som no celular", 2, f(m["fase"], [0, 0.4], [0, 1]), f"{m['fase'] * 100:.0f}% em fase", "40% ou mais", "convenção",
        "Parte do som some em caixas mono, como a do celular. Diminua os efeitos de abertura estéreo."))

    numeros = {
        "bpm": m["bpm"], "duracao": duracao, "entrada_voz": entrada, "primeiro_refrao": refroes[0] if refroes else None,
        "refroes": len(refroes), "destaque": contraste, "forca5": forca5, "forca30": forca30, "firmeza": m["firmeza"],
        "ataques_por_s": m["ataques_por_s"], "brilho": m["brilho"], "lufs": lufs,
    }
    numeros = {k: None if v is None else round(float(v), 3) for k, v in numeros.items()}
    do_genero, comparacao = comparar(numeros) if comparar else (None, [])
    if do_genero:
        lista.append(do_genero)

    blocos = []
    for chave, (nome, peso) in BLOCOS.items():
        minhas = [x for x in lista if x["bloco"] == chave]
        soma = sum(x["peso"] for x in minhas)
        nota = sum(x["peso"] * x["valor"] for x in minhas) / soma * 100 if soma else None
        blocos.append({"chave": chave, "nome": nome, "peso": peso, "nota": None if nota is None else round(nota)})
    avaliados = [b for b in blocos if b["nota"] is not None]
    peso_total = sum(b["peso"] for b in avaliados)
    nota = round(sum(b["peso"] * b["nota"] for b in avaliados) / peso_total)

    pesos = {b["chave"]: b["peso"] for b in blocos}
    for x in lista:
        soma = sum(y["peso"] for y in lista if y["bloco"] == x["bloco"])
        x["ganho"] = round(pesos[x["bloco"]] * x["peso"] / soma * (1 - x["valor"]) / peso_total * 100, 1)
    correcoes = sorted((x for x in lista if x["ganho"] >= 1 and x["valor"] < 0.8), key=lambda x: -x["ganho"])

    atencao = []
    if entrada is not None:
        cantado = media_movel((voz > 0.3).astype(float), int(4 / GRADE)) > 0.1
        for a, b in faixas(~cantado, 15):
            if a > entrada and b < duracao - 15:
                atencao.append({"em": a, "ate": b, "texto": f"Cerca de {b - a:.0f} s sem voz clara. Trecho longo assim convida a pular: encurte ou ponha um gancho."})

    trecho_30 = achar_trecho(volume, voz, refroes, duracao, janela_s=30)[0]
    return {
        "versao": 2,
        "resumo": resumir(lista, correcoes, nota),
        "prontidao": prontidao(lufs, pico, duracao, refroes[0] if refroes else None),
        "gancho": letra["gancho"] if letra and not instrumental else None,
        "melhores_30": [trecho_30, min(trecho_30 + 30, duracao)],
        "nota": nota,
        "peso_avaliado": peso_total,
        "blocos": blocos,
        "medidas": lista,
        "numeros": numeros,
        "comparacao": comparacao,
        "correcoes": correcoes,
        "atencao": atencao,
        "duracao": round(duracao, 1),
        "bpm": round(m["bpm"]),
        "tom": m["tom"],
        "tom_estimado": m["folga_do_tom"] < 0.05,
        "entrada_voz": entrada,
        "refroes": refroes,
        "refroes_informados": bool(refroes_em),
        "voz_informada": voz_em is not None,
        "trecho": [inicio_trecho, inicio_trecho + 15],
        "grade": GRADE,
        "curva_volume": [round(float(x), 1) for x in volume],
        "curva_voz": [round(float(x), 2) for x in voz],
    }


def analisar(caminho, letra="", titulo="", **opcoes):
    audio, sr = ler(caminho)
    return avaliar(medir(audio, sr), letra=medir_letra(letra, titulo), titulo=titulo, **opcoes)
