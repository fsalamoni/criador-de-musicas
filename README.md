# Raio-X da música

Analisa uma música autoral e mostra o que a aproxima ou afasta dos hits: uma nota de 0 a 100, uma linha do tempo e uma lista de correções em ordem de impacto. Roda no seu computador e abre no navegador.

A nota **não é chance de virar hit**. Ela mede características da gravação. A fama do artista, a divulgação e o acaso pesam muito e ficam fora dela.

## Instalar e abrir no Windows

1. Instale o [uv](https://docs.astral.sh/uv/getting-started/installation/), que cuida do Python e das bibliotecas.
2. Baixe este repositório (botão **Code**, **Download ZIP**) e extraia.
3. Dê dois cliques em `abrir.bat`. Na primeira vez ele baixa as bibliotecas e pode levar alguns minutos.

O navegador abre em `http://127.0.0.1:8770`. Para encerrar, feche a janela preta. No Mac ou Linux, use `uv run analisador`.

Não precisa de placa de vídeo. MP3, WAV, FLAC e OGG funcionam direto; M4A precisa do FFmpeg instalado. Os relatórios ficam em `Analisador de hits`, na sua pasta de usuário. O áudio não é guardado.

### Ouvir com a IA (opcional)

Se o [MOSS-Music](https://github.com/OpenMOSS/MOSS-Music) estiver instalado no computador, o relatório ganha o botão **Ouvir com a IA**. Ela divide a música em partes, marca os refrões e, quando não há letra, escreve uma. Com a letra, o relatório mostra a frase que gruda. A nota é recalculada, e o relatório diz o que veio da IA. O que você corrigiu à mão sempre vale mais. Nada sai do computador.

- Precisa de uma placa NVIDIA com uns 12 GB de memória livres e leva alguns minutos por música.
- O Raio-X procura a pasta `IA que ouve` ao lado da pasta dele, ou a que estiver na variável `ANALISADOR_IA`. Dentro dela ficam `.venv` (o Python da IA), `MOSS-Music` (o código) e `pesos` (o modelo). O Raio-X não instala nem baixa nada disso.
- Se o ACE Music estiver aberto e parado, ele é pausado e religado no fim, mesmo se der erro ou se você fechar o Raio-X no meio. Se estiver gerando uma música, a IA não começa.

### Sugestões e prompt para o ACE Music Pro online

O Raio-X não cria música. Ele aponta mudanças na letra (abrir com o refrão, repeti-lo no fim, cantar o título, encurtar versos compridos) e monta os campos Title, Style e Lyrics para colar no modo Custom do [acemusic.ai](https://acemusic.ai/create/). Essas sugestões saem de regras sobre as medidas e a sua letra, sem inventar versos. Instrumentos e tipo de voz ficam para você completar.

### Versos novos, pela IA (opcional)

Com uma IA de letras instalada, o relatório ganha **Pedir versos à IA**. Ela aponta de 3 a 5 versos e propõe outra versão de cada um. Você marca os que quer, e só esses entram na letra do prompt. A sua letra e a nota não mudam. Ela erra: confira se o sentido continua o mesmo.

- O Raio-X procura a pasta `IA de letras` ao lado da pasta dele, ou a que estiver na variável `ANALISADOR_VERSOS`. Dentro dela ficam o [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`) e um modelo `.gguf`. Testado com o [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf), que ocupa uns 8,5 GB da placa.
- Roda no seu computador. A letra não sai dele.

## Como a nota é feita

| Bloco | Peso | O que mede |
| --- | --- | --- |
| Começo que segura | 25 | entrada da voz, primeiro refrão, força dos 5 e dos 30 segundos iniciais |
| Refrão e repetição | 20 | quantidade e destaque do refrão; repetição e título, se a letra for enviada |
| Parecida, mas não igual | 20 | distância dos hits do gênero, medidos por você (ver abaixo) |
| Energia e clima | 15 | firmeza da batida, movimento, brilho |
| Trecho para vídeo | 10 | força do melhor trecho de 15 segundos |
| Qualidade técnica | 10 | volume, pico real, distorção, som em mono |

Enquanto a base do gênero tem menos de 10 hits, a nota usa os outros 80 pontos e é convertida para 100. Os pesos e limites são uma proposta inicial, ainda não testada contra hits brasileiros. Cada medida do relatório diz se a referência vem de estudo, norma, convenção do mercado ou estimativa nossa. As fontes estão no [documento da pesquisa](https://claude.ai/artifact/Wu8aLdXouUtx1zjwRwbYwK).

Antes dos blocos, o relatório traz um resumo (ponto forte, maior risco, o que fazer primeiro), os melhores 30 segundos, a frase mais repetida da letra e três checagens de gravação: volume, duração e refrão cedo. Nada disso muda a nota.

### Base de hits

O Raio-X não traz músicas nem números de ninguém. Em **Base de hits para comparar**, na tela inicial, você junta os hits que tem no computador. Cada um é medido com a mesma régua da sua música, e só os números ficam guardados, na pasta `base de hits` dos relatórios. Pop e rock usam uma base só.

Com 10 hits ou mais, o bloco "Parecida, mas não igual" entra na nota. Ela é cheia quando pelo menos 1 em cada 4 hits é tão diferente do comum quanto a sua música, e cai quando ela foge mais que isso. Ser parecida demais não tira pontos, porque estas medidas não dizem se há cópia. Os refrões e a entrada da voz dos hits são estimados pelo sistema, sem correção.

Use arquivos que você tem o direito de usar. A lei brasileira não tem uma exceção clara para medir músicas com fim comercial: consulte um advogado antes de vender um produto com uma base pronta.

### Limites conhecidos

- A entrada da voz e os refrões são estimados. Confira ouvindo e corrija na própria página.
- O detector de voz foi treinado em fala, então trechos cantados suaves podem aparecer como "sem voz".
- O relatório mostra até 3 refrões. Com só 2 na música, o começo marcado costuma cair antes do certo.
- O tom aparece como estimativa quando duas opções empatam. Maior e menor com as mesmas notas ainda podem se confundir.
- Sem letra colada, o sistema usa a que estiver dentro do MP3 e avisa no relatório.
- A IA também erra: os tempos podem sair uns 3 segundos fora, e a letra pode ter palavras trocadas.

## Desenvolvimento

`uv run pytest` roda os testes (uns 40 segundos, sem rede nem placa de vídeo). `analisador/motor.py` mede e dá a nota, `servidor.py` é a API local e `pagina.html` é a tela. `hits.py` compara com a base. `sugestoes.py` faz as sugestões de letra e o prompt. `ia.py` pausa o ACE Music e chama a IA, que roda em `ia_modelo.py` com o Python dela. `versos.py` pede os versos ao llama.cpp. Os testes usam IAs de mentira.

## Plataforma anterior

O criador de músicas sobre o ACE Music está parado, não apagado. A última versão, com o estúdio de faixas e o guia da plataforma, está no [histórico](https://github.com/fsalamoni/criador-de-musicas/tree/eb9f764).

## Licenças

O MOSS-Music, que é opcional e não vem junto, é publicado com a licença Apache 2.0. O mesmo vale para o Gemma 4. O llama.cpp usa a licença MIT.

O detector de voz `analisador/voz.onnx` é o [Silero VAD](https://github.com/snakers4/silero-vad), licença MIT, com o texto em `analisador/voz.LICENSE`. As bibliotecas usadas permitem uso comercial.
