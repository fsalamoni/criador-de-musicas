"""Sugestões para a letra e o prompt para copiar no ACE Music Pro online. Não gera música.

Tudo sai das medidas e da própria letra, por regra. Versos novos só vêm da IA de letras (`versos.py`),
e aqui eles são apenas conferidos.
"""

import re
from statistics import median

from .motor import simplificar, tempo

# Limites do modo Custom com o ACE Music v1 e v1.1:
# https://acemusic.ai/help/articles/create-a-song-with-your-own-lyrics/
MAX_ESTILO, MAX_LETRA = 1000, 5000

# Em inglês: o guia do ACE Music diz que é a combinação mais segura, com a letra no idioma da música.
PEDIDOS = {
    "Entrada da voz": "vocals enter within the first 5 seconds, no long intro",
    "Primeiro refrão": "short first verse, first chorus by 0:30",
    "Força dos 5 primeiros segundos": "opens strong with the main hook",
    "Energia até os 30 segundos": "energy builds quickly in the first 30 seconds",
    "Quantidade de refrões": "chorus returns at least three times",
    "Destaque do refrão": "sparse verses, big full-band chorus with stacked vocal harmonies",
    "Batida firme": "tight steady groove with clear kick and snare",
    "Movimento": "light percussion adding rhythmic movement",
    "Brilho do som": "bright open mix",
}
NOTAS = dict(zip(["Dó", "Dó♯", "Ré", "Mi♭", "Mi", "Fá", "Fá♯", "Sol", "Lá♭", "Lá", "Si♭", "Si"],
                 ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]))
ETIQUETAS = [  # a ordem importa: "pré-refrão" também contém "refrão"
    ("Pre-Chorus", r"pr[eé][ -]?(chorus|refr)"), ("Post-Chorus", r"p[oó]s[t]?[ -]?(chorus|refr)"),
    ("Final Chorus", r"(final chorus|refr\w+ final|[uú]ltimo refr)"), ("Chorus", r"(chorus|refr|coro)"),
    ("Intro", r"intro"), ("Verse", r"(vers|estrofe)"), ("Bridge", r"(bridge|ponte)"),
    ("Instrumental Break", r"(inst\w*[ -]+(solo|break)|inst|solo|interl)"), ("Outro", r"(outro|final|fim)"),
]


def traduzir(etiqueta):
    """"Refrão 2 - só voz" vira "Chorus 2 - só voz"; o que não conhece fica como está."""
    for nome, padrao in ETIQUETAS:
        achado = re.match(padrao + r"\w*", etiqueta.strip(), re.I)
        if achado:
            return nome + etiqueta.strip()[achado.end():]
    return etiqueta.strip()


def achar_bloco_repetido(linhas):
    """(tamanho, [inícios]) do bloco de 2 a 8 linhas seguidas que mais cobre a letra ao voltar."""
    chaves = [simplificar(x) for x in linhas]
    melhor = (0, 0, [])
    for k in range(2, 9):
        vistos = {}
        for i in range(len(chaves) - k + 1):
            inicios = vistos.setdefault(tuple(chaves[i : i + k]), [])
            if not inicios or i >= inicios[-1] + k:
                inicios.append(i)
        for bloco, inicios in vistos.items():
            if len(set(bloco)) > 1 and len(inicios) > 1:
                melhor = max(melhor, (k * len(inicios), k, inicios))
    return melhor[1], melhor[2]


def dividir(letra):
    """[(etiqueta, [linhas])]. Com etiquetas na letra, usa as dela; sem, acha o refrão pela repetição."""
    partes = []
    if re.search(r"^\s*\[[^\]\n]+\]", letra, re.M):
        for linha in map(str.strip, letra.splitlines()):
            achado = re.fullmatch(r"\[([^\]]+)\]\s*(.*)", linha)
            if achado:
                partes.append((traduzir(achado[1]), [achado[2]] if achado[2] else []))
            elif linha:
                if not partes:
                    partes.append(("Verse", []))
                partes[-1][1].append(linha)
        return partes
    linhas, comeca = [], set()
    for linha in map(str.strip, letra.splitlines()):
        if simplificar(linha):
            linhas.append(linha)
        else:
            comeca.add(len(linhas))
    tamanho, refroes = achar_bloco_repetido(linhas)
    i = versos = 0
    while i < len(linhas):
        if i in refroes:
            partes.append(("Chorus", linhas[i : i + tamanho]))
            i += tamanho
            continue
        fim = min([c for c in [*comeca, *refroes] if c > i], default=len(linhas))
        versos += 1
        partes.append((f"Verse {versos}", linhas[i:fim]))
        i = fim
    return partes


def silabas(linha):
    """Contagem aproximada: grupos de vogais, juntando o encontro entre palavras, como no canto."""
    return len(re.findall(r"[aeiouy]+", re.sub(r"(?<=[aeiouy]) (?=h?[aeiouy])", "", simplificar(linha))))


def eh_refrao(nome):
    return re.match(r"(Final )?Chorus", nome) is not None


def conferir_versos(da_ia, letra, manter=()):
    """Junta aos versos de `manter` os da IA que dá para trocar: o antigo existe na letra e o novo é novidade."""
    linhas = {simplificar(x): x for _, bloco in reversed(dividir(letra)) for x in reversed(bloco)}
    prontos = [v for v in manter if simplificar(v["verso"]) in linhas]
    trocados = {simplificar(v["verso"]) for v in prontos}
    usados = {simplificar(v["novo"]) for v in prontos} | set(linhas)
    for item in da_ia:
        antigo, novo = simplificar(item["verso"]), " ".join(item["novo"].split())
        if antigo not in linhas or antigo in trocados or not simplificar(novo) or simplificar(novo) in usados or len(novo) > 200 or "[" in novo:
            continue
        trocados.add(antigo)
        usados.add(simplificar(novo))
        prontos.append({"verso": linhas[antigo], "novo": novo, "motivo": " ".join(item["motivo"].split())[:300], "aceito": False})
    return prontos


def sugerir(relatorio):
    """{"letra": [{"onde", "texto"}], "ace": {"titulo", "estilo", "letra", "duracao", "avisos"}}."""
    fracas = {x["nome"] for x in relatorio["medidas"] if x["valor"] < 0.8}
    instrumental, titulo = relatorio["instrumental"], relatorio["titulo"]
    partes = [] if instrumental else dividir(relatorio["letra"])
    dicas, avisos = [], []

    refroes = [linhas for nome, linhas in partes if eh_refrao(nome) and linhas]
    cantadas = [(nome, linhas) for nome, linhas in partes if linhas]
    montada = list(partes)
    if refroes:
        refrao = refroes[0]
        gancho = (relatorio["gancho"] or {}).get("frase")
        gancho = gancho if gancho in refrao else refrao[0]
        if fracas & {"Entrada da voz", "Primeiro refrão"} and not eh_refrao(cantadas[0][0]) and simplificar(cantadas[0][1][0]) != simplificar(gancho):
            dicas.append({"onde": "Começo", "texto": f"Abra com “{gancho}”, do refrão, para a voz entrar já com a parte que gruda.", "aplicada": True})
            if montada[0][0].startswith("Intro") and not montada[0][1]:  # o gancho toma o lugar da introdução sem voz
                montada.pop(0)
            montada.insert(0, ("Intro", [gancho]))
        if len(refroes) < 3:
            dicas.append({"onde": "Final", "texto": f"O refrão aparece {len(refroes)} {'vez' if len(refroes) == 1 else 'vezes'} na letra. Repita-o no fim.", "aplicada": True})
            montada.append(("Final Chorus", refrao))
        nome = simplificar(titulo)
        if nome and nome not in simplificar(" ".join(refrao)):
            dicas.append({"onde": "Refrão", "texto": f"O título “{titulo}” não está no refrão. Troque uma linha por uma frase que o cante, de preferência a última.", "aplicada": False})
    elif cantadas:
        dicas.append({"onde": "Refrão", "texto": "Não achei um bloco da letra que volte igual. Escolha os 2 a 4 versos mais fortes e repita-os depois de cada estrofe. Se o refrão já existe, marque com [Refrão].", "aplicada": False})
    longas = {}
    for nome, linhas in cantadas:
        normal = median(map(silabas, linhas))
        for linha in linhas:
            n = silabas(linha)
            if len(linhas) > 2 and n >= 14 and n > 1.5 * normal:
                longas.setdefault(simplificar(linha), (n, normal, linha, nome))
    for n, normal, linha, nome in sorted(longas.values(), key=lambda x: -x[0])[:3]:
        dicas.append({"onde": "Verso comprido", "texto": f"“{linha}” tem umas {n} sílabas, e as linhas em volta têm umas {normal:.0f}. Corte palavras ou divida em duas.", "aplicada": False})

    em_texto = lambda blocos: "\n\n".join("\n".join([f"[{nome}]", *linhas]) for nome, linhas in blocos)
    letra = em_texto(montada)
    if len(letra) > MAX_LETRA and montada != partes:
        letra, dicas = em_texto(partes), [d | {"aplicada": False} for d in dicas]
    if len(letra) > MAX_LETRA:
        avisos.append(f"A letra tem {len(letra)} caracteres, e o ACE Music aceita {MAX_LETRA}. Corte antes de colar.")
    if not letra and not instrumental:
        avisos.append("Sem a letra, o prompt leva só o estilo. Analise de novo com a letra colada.")

    estilo = [relatorio["genero"], f"{relatorio['bpm']} BPM"]
    if not relatorio["tom_estimado"]:
        nota, modo = relatorio["tom"].split()
        estilo.append(f"{NOTAS[nota]} {'major' if modo == 'maior' else 'minor'}")
    if instrumental:
        estilo.append("instrumental, no vocals")
    elif re.search(r"\b(não|você|é|está|coração|pra)\b", letra, re.I):
        estilo.append("sung in Brazilian Portuguese")
    so_cantada = {"Entrada da voz", "Destaque do refrão"}
    estilo += [pedido for nome, pedido in PEDIDOS.items() if nome in fracas and not (instrumental and nome in so_cantada)]
    return {
        "letra": dicas,
        "ace": {
            "titulo": titulo[:80],
            "estilo": ", ".join(filter(None, estilo))[:MAX_ESTILO],
            "letra": letra,
            "duracao": tempo(min(max(relatorio["duracao"], 120), 240)),
            "avisos": avisos,
        },
    }
