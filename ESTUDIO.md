# Estúdio

O Estúdio agora é o da versão oficial 0.3.3: abra uma música pronta e clique **Faixas**. Lá ficam a separação em até 12 faixas (modelos audio.cpp), o mixer, a transcrição para MIDI com piano roll, o canto sintetizado e a transcrição da letra. A troca de voz (SoulX-Singer) foi tirada do menu: no teste de 21/12 a voz não ficou boa. A documentação dele é a oficial: [docs/APP.md](docs/APP.md) e [docs/API.md](docs/API.md#stems).

Esta versão acrescenta ao Estúdio oficial:

- **Stems + Reaper (ZIP)**, ao lado de **Exportar a mixagem em WAV**, depois de separar: todas as faixas em WAV 32 bits float, no volume da música (somadas dão a música), um projeto `project.rpp` que abre tudo alinhado no Reaper, a letra e `song.json` com BPM, tom e compasso. Outros programas (Ableton, FL Studio, Logic, Pro Tools) importam os WAV direto.
- **Volume de entrega** no menu de download de qualquer música: volume de audição (o padrão), streaming −14 LUFS, podcast −16 LUFS ou TV/rádio −23 LUFS. Nos volumes de entrega os picos ficam abaixo de −1 dBTP.
- **Refazer um trecho**, logo abaixo da música (veja abaixo).
- **Separações anteriores**, ao lado do botão Separar: separar de novo não apaga mais a separação anterior (nem as vozes trocadas, notas e letras dela). Ela fica guardada na pasta da música, em `stems-archive/`, e escolhê-la na lista a traz de volta (a atual é guardada no lugar). Uma separação interrompida porque o serviço fechou recomeça sozinha quando ele abre.
- O **contador de caracteres** embaixo da letra e a memória dos **passos do DiT** entre visitas.
- Um **(i)** ao lado de cada seção e campo de **Editar plano** e **Configurações avançadas**: passe o mouse para ler o que ele faz e como muda a música; um clique deixa o texto aberto até clicar em outro lugar. Em português e inglês (os outros idiomas mostram o inglês).

## Voz

Embaixo da letra, **Voz** escolhe quem canta: automático (pelo texto, como antes), um cantor, dueto (Voz A e Voz B, com quem canta cada trecho) ou solista + coral. Cada voz tem gênero, extensão (grave, média, aguda) e característica (calorosa, rouca, suave…). Na hora de gerar, a escolha é escrita em inglês no fim da descrição e na tag de cada trecho cantado (`[Verse 1 - Deep Raspy Male Vocal]`), que é como as letras do treino dizem quem canta; as caixas de texto não mudam. O gênero sai certo quase sempre, mas o timbre exato ainda varia de uma música para outra, porque o modelo não guarda cantores.

## Refazer um trecho

Abra **Refazer um trecho** embaixo da música, preencha **Início** e **Fim** e clique **Refazer do início ao fim (ACE-Step 1.5)**. O [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) Turbo (MIT) escreve de novo só esse trecho, com a mesma descrição e letra, e o resto da gravação fica intacto, com transições de 50 ms nas emendas. A nova versão vai para a biblioteca ao lado da original; cada clique sorteia outra tentativa.

- **Estender**: com Fim depois do fim da música (até 600 s no total), o mesmo botão continua a música a partir do Início. Ponha o Início alguns segundos antes do fim atual, para o modelo ouvir de onde continuar.
- Precisa do ACE-Step 1.5 baixado uma vez: `acemusic setup --model ace-step-1.5 --step-lm 0.6B --step-dit turbo`.
- Os dois modelos não cabem juntos numa GPU de 16 GB, então o serviço tira o Flash da placa, refaz o trecho e carrega o Flash de novo (uns 2 minutos). Nesse meio-tempo nenhuma música nova começa, e o botão recusa se houver música na fila.
- O modelo ouve só o trecho e 30 s de cada lado; o resto da música não passa por ele, e o volume volta ao do original.
- Medido numa RTX 5060 Ti 16 GB (Windows, 20/12/2026): refazer 15 s de uma música de 5:12 leva 142–156 s, com pico de 15,8 GB na placa (antes da janela de 30 s eram 17 minutos e ~28 GB); estender uma música de 60 s até 80 s, 129 s. Cerca de 1,5 min desse tempo é recarregar o Flash. Fora do trecho o áudio sai idêntico ao original (resíduo abaixo de −89 dB) e no mesmo volume.

## Tamanho do texto

Descrição e letra juntas cabem em 4.096 caracteres, o tamanho com que o modelo foi treinado: passando disso, o fim da letra se perderia. O formulário mostra a contagem embaixo da letra e não envia acima do limite. Tags longas entre colchetes, como `[Vocal Rhythm: ...]`, gastam bastante desse espaço.

## API

`GET /api/sessions/{id}/stems/all.zip`, `POST /api/sessions/{id}/repaint` e `?lufs=-14` nos downloads; ver [docs/API.md](docs/API.md).
