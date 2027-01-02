"""Base de hits de cada gênero: só os números medidos em músicas que a pessoa tem, nunca o áudio."""

import numpy as np

from .motor import medida, numero, tempo

MINIMO = 10  # com menos hits, a faixa comum muda demais a cada música nova
GRUPOS = {"Pop": "Pop e rock nacional", "Rock": "Pop e rock nacional", "Outro": ""}
CAMPOS = [  # (chave, nome, como mostrar, menor diferença que conta)
    ("bpm", "Andamento", lambda v: f"{v:.0f} BPM", 5),
    ("duracao", "Duração", tempo, 10),
    ("entrada_voz", "Entrada da voz", tempo, 2),
    ("primeiro_refrao", "Primeiro refrão", tempo, 5),
    ("refroes", "Refrões encontrados", lambda v: f"{v:.0f}", 1),
    ("destaque", "Destaque do refrão", lambda v: f"{numero(v)} dB", 0.5),
    ("forca5", "Força dos 5 primeiros segundos", lambda v: f"{numero(v)} dB", 1),
    ("forca30", "Energia até os 30 segundos", lambda v: f"{numero(v)} dB", 1),
    ("firmeza", "Batida firme", lambda v: f"{v * 100:.0f}%", 0.05),
    ("ataques_por_s", "Movimento", lambda v: f"{numero(v)} ataques/s", 0.3),
    ("brilho", "Brilho do som", lambda v: f"{v:.0f} Hz", 100),
    ("lufs", "Volume geral", lambda v: f"{numero(v)} LUFS", 1),
]


def grupo(genero):
    return GRUPOS.get(genero, genero)


def afastamentos(numeros, hits):
    """{chave: quantas "larguras comuns" a música está do meio dos hits}, com teto para uma medida só não decidir."""
    saida = {}
    for chave, _, _, minima in CAMPOS:
        valores = [h[chave] for h in hits if h[chave] is not None]
        if numeros[chave] is None or len(valores) < MINIMO - 1:
            continue
        baixo, meio, alto = np.percentile(valores, [25, 50, 75])
        saida[chave] = min(abs(numeros[chave] - meio) / max((alto - baixo) / 2, minima), 4.0)
    return saida


def comparar(numeros, hits):
    """(medida do bloco "genero", tabela) ou (None, []) se a base ainda é pequena.

    A nota é cheia quando pelo menos 1 em cada 4 hits é tão diferente do comum quanto a música. Ser
    parecida demais não tira pontos: estes números não dizem se uma música copia outra.
    """
    if len(hits) < MINIMO:
        return None, []
    meus = afastamentos(numeros, hits)
    distancia = np.mean(list(meus.values()))
    dos_hits = [np.mean([*afastamentos(h, hits[:i] + hits[i + 1 :]).values()]) for i, h in enumerate(hits)]
    iguais_ou_mais = float(np.mean([d >= distancia for d in dos_hits]))
    tabela = []
    for chave, nome, mostrar, minima in CAMPOS:
        if chave not in meus:
            continue
        baixo, alto = np.percentile([h[chave] for h in hits if h[chave] is not None], [25, 75])
        folga = max(minima - (alto - baixo) / 2, 0)
        tabela.append({"nome": nome, "sua": mostrar(numeros[chave]), "hits": f"{mostrar(baixo)} a {mostrar(alto)}",
                       "dentro": bool(baixo - folga <= numeros[chave] <= alto + folga), "afastamento": round(float(meus[chave]), 2)})
    tabela.sort(key=lambda x: -x["afastamento"])
    fora = ([x for x in tabela if not x["dentro"]] or tabela)[:2]
    dica = "O que mais foge do comum: " + "; ".join(f"{x['nome'].lower()}, {x['sua']} (metade dos hits fica de {x['hits']})" for x in fora) + ". Mude só se não for uma escolha sua."
    return medida("genero", "Parecida com os hits do gênero", 20, np.interp(iguais_ou_mais, [0, 0.25], [0, 1]),
                  f"{sum(x['dentro'] for x in tabela)} de {len(tabela)} medidas na faixa comum",
                  "tão dentro do comum quanto 3 em cada 4 hits", "aproximada", dica), tabela
