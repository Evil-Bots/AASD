# AASD

## Instalacja

```bash
pip install -r requirements.txt
```

Jeśli chcesz używać modelu Gemini, musisz ustawić zmienną środowiskową `GEMINI_API_KEY` na swój klucz API Gemini. Możesz to zrobić ustawiając ją w .env lub za pomocą PowerShell:

```powershell
$env:GEMINI_API_KEY = "your_api_key_here"
```

Istnieją inne zmienne konfiguracyjne, określone w pliku config.py.

## Uruchomienie

W jednym terminalu uruchom serwer spade:

```bash
spade run
```

W drugim terminalu uruchom aplikację, podając materiały z pytaniami – pliki (PDF, PNG, JPG, WEBP, TXT) albo foldery oraz (opcjonalnie) katalog z zaufanymi źródłami:

```bash
python main.py <pdf_path | folder> [-t | --trusted <wyklad.pdf | folder_z_wykladami>]
```
np:
```bash
python main.py data/weryfikacja/ -t data/wyklady/
```

Aby uruchomić wszystkie testy z folderu `data/` należy uruchomić skrypt:
```bash
python data/run_tests.py
```
Wyniki każdego uruchomienia trafiają do osobnego folderu `results/<data_godzina>/`.

Flaga `--no-verify` pomija weryfikację odpowiedzi.

```bash
python main.py <pdf_path | folder> --no-verify
```

### Uwagi

Gdzie zdobyć klucz do API Gemini: https://aistudio.google.com/api-keys

OLLAMA

```bash
winget install Ollama.Ollama
```

```bash
ollama pull qwen2.5vl:7b
```

Model embeddingów (DEDUPLICATOR, VERIFIER):

```bash
ollama pull bge-m3
```

```bash
ollama run qwen2.5vl:7b "ok"
ollama ps
```

```bash
Select-String -Path "$env:LOCALAPPDATA\Ollama\server.log" -Pattern "inference compute|cuda|vram|error|failed"
```
