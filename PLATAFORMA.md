# Criador de músicas

Plataforma de criação de músicas construída sobre o [ACE Music V1 Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash). Este repositório começa como uma cópia completa do original (histórico incluído), para que as atualizações de lá possam ser trazidas para cá.

## O que já vem pronto da base

- **Modelo**: gera músicas inteiras (até 10 min, 48 kHz estéreo, 30 idiomas, com letra ou instrumental) a partir de uma descrição.
- **Serviço com API HTTP** (`acemusic service start`, porta 23765): criar música, acompanhar o progresso, baixar FLAC/MP3/WAV, biblioteca, covers. Referência: [docs/API.md](docs/API.md).
- **Página web** (`src/web/`) e **app desktop** (`src/desktop/`), ambos clientes desse serviço.
- **Linha de comando** `acemusic` e uma skill para agentes ([skills/acemusic](skills/acemusic/SKILL.md)).

## Onde roda

| Parte | Requisito |
| --- | --- |
| Gerar músicas (modelo) | GPU NVIDIA/AMD com 8 GB ou mais, ou Mac com Apple silicon; cerca de 13 GB de disco. Detalhes em [docs/INSTALL.md](docs/INSTALL.md). |
| Desenvolver o código (Rust, web, testes sem modelo) | Qualquer máquina com Rust, Python 3.11+ e `uv`. `cargo build --locked` compila o programa. |

O serviço só aceita conexões do próprio computador e não tem login. Para abrir a plataforma a outras pessoas é preciso uma camada na frente dele (login, fila por usuário, limites) e um servidor com GPU. Ver [docs/API.md#basics](docs/API.md#basics) sobre `ACEMUSIC_ALLOWED_HOSTS` e proxy.

## Rodar no seu computador (com GPU)

O modelo roda no computador; a interface é uma página web aberta no navegador desse computador. Com 16 GB de GPU e 32 GB de RAM a configuração padrão cabe com folga (o mínimo é 8 GB).

```sh
git clone https://github.com/fsalamoni/criador-de-musicas
cd criador-de-musicas
# siga "Installing from source" em docs/INSTALL.md, depois:
acemusic run --example 009 -o teste.flac
```

Depois do primeiro `run`, a página fica em http://127.0.0.1:23765.

## Como funciona

1. Você escreve uma **descrição** (gênero, voz, instrumentos, clima) e, se quiser, a **letra**.
2. Um modelo de linguagem (Qwen3.5 2B "em loop") escreve um **plano** da música (andamento, tom, duração, estrutura), opcionalmente uma **partitura** em ABC, e depois 25 "tokens de música" por segundo.
3. Um segundo modelo (DiT) e um decodificador transformam esses tokens em **áudio 48 kHz estéreo**, em janelas de ~30 s. Por isso a música começa a tocar antes de terminar de ser escrita.
4. Tudo fica num **serviço** local (`acemusic service start`) com API HTTP; a página web, o app desktop e a linha de comando são só clientes dele. As músicas ficam numa biblioteca local e podem ser exportadas em FLAC, MP3 ou WAV.

## Como aprimorar para o seu uso

**Sem mexer no código (melhor resultado com menos esforço)**

- **Descrição em inglês, letra em português.** É a combinação mais segura. Descreva o som (gênero específico, voz, instrumentos, clima, produção), não cite artistas. Guia completo: [docs/PROMPTING.md](docs/PROMPTING.md).
- **Letra com marcações de seção** (`[Verse]`, `[Chorus]`, `[Bridge]`…) e refrões escritos por extenso cada vez que aparecem.
- **Fixe por valor o que precisa ser exato**: duração (`--duration`, até 600 s), andamento (`bpm`), tom (`keyscale`), compasso. Para jingles de 15 a 30 s isso é essencial.
- **Varie a semente** (`--seed`) antes de reescrever um prompt quase certo; cada semente é uma música diferente.
- **Retake** (`acemusic retake ID --at 20`): mantém o começo bom e refaz o resto.
- **Cover** (`--cover musica.mp3`): mantém melodia e acordes de uma música e muda o estilo.
- **Partitura** (`--abc`): gera melodia e acordes primeiro; você edita e reaproveita a melodia em outros estilos.
- **LoRA**: adaptadores da comunidade no Hugging Face mudam o estilo do modelo (botão **LoRA ＋** na página).
- A página já tem tradução para **português (pt-BR)** e 8 exemplos em português entre os 200.

**Mexendo no código (onde a plataforma vira sua)**

| Ideia | Onde |
| --- | --- |
| Seus próprios modelos de prompt (ex.: jingle de loja, vinheta de podcast, música de espera) | `acemusic/data/examples.json` |
| Marca, cores e textos da página | `src/web/` (`index.html`, `style.css`, `translations.js`) |
| Gerar em lote para clientes (uma planilha → várias músicas) | um script que chama a API: [docs/API.md](docs/API.md) |
| Abrir para outras pessoas pela internet | uma camada com login e fila na frente do serviço, num servidor com GPU |

## Trazer atualizações do original

```sh
git remote add upstream https://github.com/ACE-Music/ACE-Music-V1-Flash   # uma vez
git fetch upstream
git merge upstream/main
```

## CI

Os workflows herdados (`.github/workflows/`) compilam instaladores em macOS, Windows e Linux e foram **desativados** enquanto o repositório era privado, para não gastar os minutos pagos do GitHub Actions. Em repositório público os minutos são gratuitos: reative cada workflow na aba *Actions*.

## Licenças

O código é Apache 2.0 ([LICENSE](LICENSE)). Os pesos do modelo seguem a [ACE Music v1 Flash Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE): leia antes de vender músicas ou oferecer a plataforma comercialmente.
