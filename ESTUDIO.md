# Estúdio

Abra uma música pronta e expanda **Estúdio** logo abaixo dela.

1. **Separar em faixas** divide a música em voz, bateria, baixo, guitarra, piano e outros. Somadas, as seis faixas dão a música original.
2. Cada faixa tem mudo (M), solo (S), volume, pan, EQ de três bandas (graves em 200 Hz, médios em 1 kHz, agudos em 5 kHz) e envio para reverb. Clique duas vezes num controle para zerá-lo.
3. Abaixo das faixas: início e fim do trecho, fade in, fade out e um compressor no master.
4. **Baixar mixagem (WAV)** renderiza a mixagem no navegador em WAV 24 bits. **Salvar mixagem na biblioteca** guarda a mixagem como uma música nova, que depois pode ser baixada com o volume de entrega.
5. **Faixas + projeto Reaper (ZIP)** traz as faixas em WAV 24 bits e um projeto que abre tudo alinhado no Reaper. Outros programas (Ableton, FL Studio, Logic, Pro Tools) importam os WAV direto.

O menu de **download** de qualquer música agora tem o volume de entrega: volume de audição (o padrão), streaming −14 LUFS, podcast −16 LUFS ou TV/rádio −23 LUFS. Nos volumes de entrega os picos ficam abaixo de −1 dBTP.

## O separador

A primeira separação instala o [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (MIT) num ambiente próprio, junto dos dados do serviço, e baixa dois modelos. Esse ambiente usa o PyTorch do próprio ACE Music, então roda na mesma GPU. Precisa de internet só nessa primeira vez.

| Passo | Modelo | Faixas | Pesos |
| --- | --- | --- | --- |
| 1 | Mel-Band RoFormer de voz (Kimberley Jensen) | voz, instrumental | da comunidade: confira os termos antes de vender |
| 2 | HT-Demucs 6 faixas (Meta), sobre o instrumental | bateria, baixo, guitarra, piano, outros | MIT |

*Outros* é a música menos as outras cinco faixas: o que os modelos não pegam (voz que vazou, efeitos) vai para lá, para nada se perder.

O modelo de música continua carregado enquanto o separador roda. Se faltar memória na GPU, a separação recomeça na CPU, que é mais lenta.

Medido em 19/12/2026 numa RTX 5060 Ti 16 GB (Windows, torch 2.14 cu130), com o serviço ligado e o modelo de música na GPU, numa música de 312 s:

| | Tempo |
| --- | --- |
| Instalar o separador (pip com cache) | 19 s |
| Primeira separação, baixando os modelos (~970 MB) | 174 s |
| Separações seguintes | 73 a 93 s (cerca de 4x mais rápido que a música) |

Coube na GPU junto com o modelo de música (a placa chegou a 15,2–16,0 GB no total) e não precisou da CPU.

As faixas ficam guardadas com a música (pasta `stems/`) e são reaproveitadas.

## Refazer um trecho

Preencha **Início** e **Fim** no Estúdio e clique **Refazer do início ao fim (ACE-Step 1.5)**. O [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) Turbo (MIT) escreve de novo só esse trecho, com a mesma descrição e letra, e o resto da gravação fica intacto, com transições de 50 ms nas emendas. A nova versão vai para a biblioteca ao lado da original; cada clique sorteia outra tentativa.

- **Estender**: com Fim depois do fim da música (até 600 s no total), o mesmo botão continua a música a partir do Início. Ponha o Início alguns segundos antes do fim atual, para o modelo ouvir de onde continuar.
- Precisa do ACE-Step 1.5 baixado uma vez: `acemusic setup --model ace-step-1.5 --step-lm 0.6B --step-dit turbo`.
- Os dois modelos não cabem juntos numa GPU de 16 GB, então o serviço tira o Flash da placa, refaz o trecho e carrega o Flash de novo (uns 2 minutos). Nesse meio-tempo nenhuma música nova começa, e o botão recusa se houver música na fila.
- O modelo ouve só o trecho e 30 s de cada lado; o resto da música não passa por ele, e o volume volta ao do original.
- Medido numa RTX 5060 Ti 16 GB (Windows, 20/12/2026): refazer 15 s de uma música de 5:12 leva 142–156 s, com pico de 15,8 GB na placa (antes da janela de 30 s eram 17 minutos e ~28 GB); estender uma música de 60 s até 80 s, 129 s. Cerca de 1,5 min desse tempo é recarregar o Flash. Fora do trecho o áudio sai idêntico ao original (resíduo abaixo de −89 dB) e no mesmo volume.

## Tamanho do texto

Descrição e letra juntas cabem em 4.096 caracteres, o tamanho com que o modelo foi treinado: passando disso, o fim da letra se perderia. O formulário mostra a contagem embaixo da letra e não envia acima do limite. Tags longas entre colchetes, como `[Vocal Rhythm: ...]`, gastam bastante desse espaço.

## API

Ver [docs/API.md](docs/API.md#stems): `POST /api/sessions/{id}/stems`, `GET /api/sessions/{id}/stems/{faixa}`, `GET /api/sessions/{id}/stems/all.zip` e `?lufs=-14` nos downloads.
