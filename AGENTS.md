# Notas para agentes

- Interface, relatório e documentação em português do Brasil, sem prometer chance de hit.
- Só entram componentes cuja licença permita venda (nada de Essentia, MuQ ou MERT). Nada de dados ou API do Spotify: as regras deles proíbem análise e treino.
- `librosa.beat` e `librosa.onset.onset_detect` derrubam o processo com o numpy 2.5 (segfault no numba). Use `scipy.signal`.
- Mudou um limite ou peso em `motor.py`: rode `uv run pytest` e confira com uma música de verdade.
