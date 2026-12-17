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
