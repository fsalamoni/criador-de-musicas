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

O que sobrar de voz no instrumental vai para *outros*, para nada se perder.

O modelo de música continua carregado enquanto o separador roda. Se faltar memória na GPU, a separação recomeça na CPU, que é mais lenta. A velocidade ainda não foi medida numa GPU; registre aqui com a máquina quando medir.

As faixas ficam guardadas com a música (pasta `stems/`) e são reaproveitadas.

## API

Ver [docs/API.md](docs/API.md#stems): `POST /api/sessions/{id}/stems`, `GET /api/sessions/{id}/stems/{faixa}`, `GET /api/sessions/{id}/stems/all.zip` e `?lufs=-14` nos downloads.
