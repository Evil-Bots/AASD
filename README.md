# AASD
## Instalacja
```bash
pip install -r requirements.txt
```
## Uruchomienie
W jednym terminalu uruchom serwer spade:
```bash
spade run
```
W drugim terminalu uruchom aplikację:
```bash
python main.py <pdf_path> 
```

### Uwagi
Gdzie zdobyć klucz do API Gemini: https://aistudio.google.com/api-keys


OLLALAMA
```bash
winget install Ollama.Ollama
```
```bash
ollama pull qwen2.5vl:7b
```
```bash
ollama run qwen2.5vl:7b "ok"
ollama ps
```
```bash
Select-String -Path "$env:LOCALAPPDATA\Ollama\server.log" -Pattern "inference compute|cuda|vram|error|failed"
```
